//! D3D12 WARP recording microbenchmark; no title files or hardware adapter.
use super::{SmallWrite, MAX_PENDING_WRITES, assemble_block, can_coalesce_span, coalesce_exact_spans_into};
use std::hint::black_box;
use std::time::Instant;
use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4,
};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

const COUNT: usize = 13_400;

#[derive(Clone, Copy)]
struct Copy {
    at: u64,
    offset: u64,
    len: u64,
    // Required between disjoint waves of overlapping writes in the baseline.
    barrier_before: bool,
}

struct Plan {
    data: Vec<u8>,
    copies: Vec<Copy>,
}

fn fixture(pattern: &str) -> (Plan, Plan, Vec<u8>) {
    let len = if pattern == "overlap" { 96 } else { 64 };
    let mut baseline = Plan { data: Vec::new(), copies: Vec::new() };
    let mut candidate = Plan { data: Vec::new(), copies: Vec::new() };
    let mut writes = Vec::new();
    let mut blocks = Vec::new();
    let mut assembled = Vec::new();

    for first in (0..COUNT).step_by(MAX_PENDING_WRITES) {
        let n = (COUNT - first).min(MAX_PENDING_WRITES);
        assert_eq!(n % 2, 0);
        writes.clear();
        for j in 0..n {
            let i = first + j;
            let at = match pattern {
                "adjacent" => i * len,
                "sparse" => i * (len + 64),
                "interleaved" => (i / 2) * len + (i % 2) * (COUNT / 2 * len + 256),
                // Two waves within each batch: writes within each wave are
                // disjoint; the second wave overwrites 64 bytes of each first
                // wave write. Batches touch disjoint destination ranges.
                "overlap" => first / 2 * 128 + (j % (n / 2)) * 128 + (j / (n / 2)) * 32,
                _ => unreachable!(),
            };
            let offset = baseline.data.len();
            for k in 0..len {
                let v = ((offset + k) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                baseline.data.push(((v ^ (v >> 31) ^ (v >> 47)) >> 17) as u8);
            }
            baseline.copies.push(Copy {
                at: at as u64, offset: offset as u64, len: len as u64,
                barrier_before: pattern == "overlap" && j == n / 2,
            });
            writes.push(SmallWrite { at: at as u64, scratch_off: offset as u32, len: len as u32 });
        }
        // Actual production grouping and exact snapshot assembly; all work
        // is done before timing. Each batch respects the metadata limit.
        coalesce_exact_spans_into(&mut writes, &mut blocks);
        for b in &blocks {
            let group = &mut writes[b.first..b.first + b.count];
            assemble_block(b.start, b.end, group, &baseline.data, &mut assembled, |_, _| {
                panic!("unexpected gap in exact coalescer");
            });
            let c = Copy {
                at: b.start, offset: candidate.data.len() as u64, len: b.end - b.start,
                barrier_before: false,
            };
            candidate.data.extend_from_slice(&assembled);
            // One synthetic upload arena, like Feed::queued's existing
            // merge of adjacent staging pieces. All lengths are 16B aligned.
            if let Some(prev) = candidate.copies.last_mut()
                && let Some(merged) = can_coalesce_span(
                    Some(0), prev.offset, prev.at, prev.len, 1, Some(0), c.offset, c.at, c.len,
                )
            {
                prev.len = merged;
            } else {
                candidate.copies.push(c);
            }
        }
    }
    let extent = baseline.copies.iter().map(|c| c.at + c.len).max().unwrap() as usize + 64;
    let mut expected = vec![0xA5; extent];
    let mut touched = vec![false; extent];
    for c in &baseline.copies {
        let (at, off, len) = (c.at as usize, c.offset as usize, c.len as usize);
        expected[at..at + len].copy_from_slice(&baseline.data[off..off + len]);
        touched[at..at + len].fill(true);
    }
    // Prove no gap copies or overlapping candidate commands. The actual
    // device readback below also compares all bytes, including untouched gaps.
    let mut candidate_seen = vec![false; extent];
    for c in &candidate.copies {
        let (at, len) = (c.at as usize, c.len as usize);
        assert!(touched[at..at + len].iter().all(|&b| b));
        assert!(candidate_seen[at..at + len].iter().all(|&b| !b));
        candidate_seen[at..at + len].fill(true);
    }
    assert_eq!(candidate_seen, touched);
    assert_eq!(baseline.copies.len(), COUNT);
    assert!(candidate.copies.len() <= COUNT);
    if pattern == "sparse" {
        assert_eq!(candidate.copies.len(), COUNT);
    } else {
        assert!(candidate.copies.len() < COUNT);
    }
    (baseline, candidate, expected)
}

fn buffer(device: &ID3D12Device, size: usize, ty: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: ty,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
        ..Default::default()
    };
    let mut result = None;
    // SAFETY: descriptors and out pointer are valid.
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut result) }
        .expect("WARP test buffer");
    result.unwrap()
}

fn upload(device: &ID3D12Device, data: &[u8]) -> ID3D12Resource {
    let res = buffer(device, data.len(), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    // SAFETY: mapped buffer covers data.len(), and is unmapped before use.
    unsafe {
        let mut ptr = std::ptr::null_mut();
        res.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut ptr)).unwrap();
        assert!(!ptr.is_null());
        std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u8>(), data.len());
        res.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: data.len() }));
    }
    res
}

struct Recorder {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    value: u64,
}

impl Recorder {
    fn new() -> Self {
        // Explicit WARP device: fail visibly if the software adapter is absent.
        // SAFETY: standard creation calls; no hardware fallback.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).expect("DXGI factory");
            let adapter: IDXGIAdapter = factory.EnumWarpAdapter().expect("WARP adapter required");
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).expect("WARP D3D12 device required");
            let device = device.unwrap();
            let ty = D3D12_COMMAND_LIST_TYPE_DIRECT;
            let queue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() }).unwrap();
            let allocator = device.CreateCommandAllocator(ty).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, ty, &allocator, None::<&ID3D12PipelineState>).unwrap();
            list.Close().unwrap();
            let fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            Self { device, queue, allocator, list, fence, value: 0 }
        }
    }

    fn begin(&self) {
        // SAFETY: prior list is closed and, if submitted, fence-completed.
        unsafe {
            self.allocator.Reset().unwrap();
            self.list.Reset(&self.allocator, None::<&ID3D12PipelineState>).unwrap();
        }
    }

    fn order_writes(&self, dest: &ID3D12Resource) {
        // Explicit state transitions order WAW hazards on the direct queue;
        // use legacy barriers supported by older WARP runtimes.
        unsafe {
            self.list.ResourceBarrier(&[crate::host::transition(dest, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            self.list.ResourceBarrier(&[crate::host::transition(dest, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
        }
    }

    fn record(&self, dest: &ID3D12Resource, src: &ID3D12Resource, plan: &Plan) {
        // SAFETY: list is open, resources are valid in COPY_DEST and
        // GENERIC_READ, all ranges fit; write ordering is explicit.
        for c in &plan.copies {
            if c.barrier_before {
                self.order_writes(dest);
            }
            unsafe { self.list.CopyBufferRegion(dest, c.at, src, c.offset, c.len) };
        }
    }

    fn close(&self) {
        // SAFETY: the list is open.
        unsafe { self.list.Close().unwrap() };
    }

    fn execute(&mut self) {
        // SAFETY: caller keeps resources alive through this fence; list is closed.
        unsafe {
            self.queue.ExecuteCommandLists(&[Some(self.list.cast::<ID3D12CommandList>().unwrap())]);
            self.value += 1;
            self.queue.Signal(&self.fence, self.value).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            let waited = self.fence.SetEventOnCompletion(self.value, event)
                .map(|()| WaitForSingleObject(event, 10_000));
            CloseHandle(event).unwrap();
            assert_eq!(waited.unwrap(), WAIT_OBJECT_0, "WARP copy readback fence");
            self.device.GetDeviceRemovedReason().unwrap();
            assert_eq!(self.fence.GetCompletedValue(), self.value);
        }
    }

    fn verify(&mut self, plan: &Plan, src: &ID3D12Resource, dest: &ID3D12Resource,
              init: &ID3D12Resource, back: &ID3D12Resource, expected: &[u8]) {
        self.begin();
        let size = expected.len();
        // SAFETY: buffers are live and sized appropriately; explicit
        // transitions restore the destination state for future recordings.
        unsafe { self.list.CopyBufferRegion(dest, 0, init, 0, size as u64) };
        self.order_writes(dest);
        self.record(dest, src, plan);
        unsafe {
            self.list.ResourceBarrier(&[crate::host::transition(dest, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            self.list.CopyBufferRegion(back, 0, dest, 0, size as u64);
            self.list.ResourceBarrier(&[crate::host::transition(dest, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
        }
        self.close();
        self.execute();
        // SAFETY: queue completed, CPU maps only the readback range.
        unsafe {
            let mut ptr = std::ptr::null_mut();
            back.Map(0, Some(&D3D12_RANGE { Begin: 0, End: size }), Some(&mut ptr)).unwrap();
            assert!(!ptr.is_null());
            let matches = std::slice::from_raw_parts(ptr.cast::<u8>(), size) == expected;
            back.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            assert!(matches, "WARP copy byte parity");
        }
    }
}

#[test]
#[ignore = "manual release benchmark: WARP software adapter required"]
fn perflab_warp_copy() {
    assert!(!cfg!(debug_assertions), "run perflab_warp_copy in release mode");
    let mut recorder = Recorder::new();
    for pattern in ["interleaved", "overlap", "adjacent", "sparse"] {
        let (baseline, candidate, expected) = fixture(pattern);
        let plans = [baseline, candidate];
        let size = expected.len();
        let src = plans.each_ref().map(|p| upload(&recorder.device, &p.data));
        let init = upload(&recorder.device, &vec![0xA5; size]);
        let dest = buffer(&recorder.device, size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
        let back = buffer(&recorder.device, size, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        for i in [0, 1] {
            recorder.verify(&plans[i], &src[i], &dest, &init, &back, &expected);
        }
        // Both actual command streams were executed and read back above.
        // Timed samples only record the commands (including the two state
        // transitions per overlap wave). Reset/close/submit/fence excluded.
        // The raw baseline intentionally has 13,400 calls even for adjacent
        // writes; production already merges some of those before recording.
        for i in [0, 1, 1, 0] {
            recorder.begin();
            recorder.record(&dest, &src[i], &plans[i]);
            recorder.close();
        }
        let mut samples = [0; 2];
        for _ in 0..8 {
            for i in [0, 1, 1, 0] {
                // Sum eight independent recordings to reduce timer
                // quantization for the one-command candidate. Reset and
                // close remain outside every timed interval.
                const RECORDINGS: usize = 8;
                let mut ns = 0;
                for _ in 0..RECORDINGS {
                    recorder.begin();
                    let start = Instant::now();
                    recorder.record(black_box(&dest), black_box(&src[i]), black_box(&plans[i]));
                    ns += start.elapsed().as_nanos();
                    recorder.close();
                }
                assert!(ns > 0, "WARP recording below timer resolution");
                let arm = if i == 0 { "baseline" } else { "candidate" };
                let sample = samples[i];
                samples[i] += 1;
                let copies_per_recording = plans[i].copies.len();
                let copies = copies_per_recording * RECORDINGS;
                let bytes = plans[i].copies.iter().map(|c| c.len).sum::<u64>() * RECORDINGS as u64;
                let barriers = plans[i].copies.iter().filter(|c| c.barrier_before).count() * 2 * RECORDINGS;
                let staging = plans[i].data.len();
                // No Rust scratch is allocated during recording; driver
                // allocation and fixture preparation are not measured here.
                println!(
                    "PERFLAB {{\"case\":\"warp_{pattern}_{COUNT}\",\"arm\":\"{arm}\",\"sample\":{sample},\"ns\":{ns},\"copies\":{copies},\"bytes\":{bytes},\"scratch_bytes\":0,\"staging_bytes\":{staging},\"barriers\":{barriers},\"recordings\":{RECORDINGS},\"copies_per_recording\":{copies_per_recording}}}"
                );
            }
        }
    }
}
