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

// One reusable, persistently mapped UPLOAD resource. Neither arm reads from
// write-combined memory; source snapshots are ordinary cached CPU memory.
struct MappedUpload {
    resource: ID3D12Resource,
    ptr: *mut u8,
    size: usize,
}

impl MappedUpload {
    fn new(device: &ID3D12Device, size: usize) -> Self {
        let resource = buffer(device, size, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        let mut ptr = std::ptr::null_mut();
        // SAFETY: the resource stays live and mapped until Drop.
        unsafe { resource.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut ptr)) }.unwrap();
        assert!(!ptr.is_null());
        Self { resource, ptr: ptr.cast(), size }
    }

    fn snapshot(&mut self, offset: usize, bytes: &[u8]) {
        assert!(offset + bytes.len() <= self.size);
        // SAFETY: disjoint allocated CPU input and writable mapped range.
        super::take(bytes.as_ptr() as usize, unsafe { self.ptr.add(offset) }, bytes.len());
    }

    fn write(&mut self, offset: usize, bytes: &[u8]) {
        assert!(offset + bytes.len() <= self.size);
        // SAFETY: disjoint cached snapshot and writable mapped upload range.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr.add(offset), bytes.len()) };
    }
}

impl Drop for MappedUpload {
    fn drop(&mut self) {
        // SAFETY: no submitted list still references the resource (the
        // readback path fences each batch; measured lists are never submitted).
        unsafe { self.resource.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: self.size })) };
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Direct,
    Forced,
    Adaptive,
}

struct Stage {
    pending: Vec<SmallWrite>,
    pending_min_at: u64,
    pending_max_end: u64,
    blocks: Vec<super::CoalescedBlock>,
    scratch: super::SnapshotScratch,
    block_buf: Vec<u8>,
    queued: Vec<Copy>,
    used: usize,
    cuts: usize,
    flushes: usize,
    buffered: usize,
    predictor: super::OverlapPredictor,
}

impl Default for Stage {
    fn default() -> Self {
        Self {
            pending: Vec::new(),
            pending_min_at: u64::MAX,
            pending_max_end: 0,
            blocks: Vec::new(),
            scratch: super::SnapshotScratch::new(),
            block_buf: Vec::new(),
            queued: Vec::new(),
            used: 0,
            cuts: 0,
            flushes: 0,
            buffered: 0,
            predictor: super::OverlapPredictor::new(),
        }
    }
}

impl Stage {
    fn cut(&mut self, len: usize) -> usize {
        let off = self.used;
        self.used += len.next_multiple_of(16);
        self.cuts += 1;
        off
    }

    fn push(&mut self, at: u64, offset: usize, len: usize) {
        let (offset, len) = (offset as u64, len as u64);
        // Both arms keep the existing staging merge. At most 4096 cuts
        // per batch, so the pieces counter cannot overflow.
        if let Some(prev) = self.queued.last_mut()
            && let Some(merged) = can_coalesce_span(
                Some(0), prev.offset, prev.at, prev.len, 1, Some(0), offset, at, len,
            )
        {
            prev.len = merged;
        } else {
            self.queued.push(Copy { at, offset, len, barrier_before: false });
        }
    }

    fn flush(&mut self, upload: &mut MappedUpload) {
        if self.pending.is_empty() {
            return;
        }
        self.flushes += 1;
        coalesce_exact_spans_into(&mut self.pending, &mut self.blocks);
        for i in 0..self.blocks.len() {
            let b = self.blocks[i];
            let len = (b.end - b.start) as usize;
            let offset = self.cut(len);
            let group = &mut self.pending[b.first..b.first + b.count];
            if b.has_overlap {
                assemble_block(b.start, b.end, group, self.scratch.as_slice(), &mut self.block_buf, |_, _| {
                    panic!("exact coalescer emitted an unannounced gap");
                });
                upload.write(offset, &self.block_buf);
            } else if group.len() > 1 && let Some(bytes) = super::linear_snapshot(&b, group, self.scratch.as_slice()) {
                upload.write(offset, bytes);
            } else {
                let mut cursor = b.start;
                for w in group.iter() {
                    assert_eq!(w.at, cursor);
                    let src = w.scratch_off as usize;
                    let len = w.len as usize;
                    upload.write(offset + (w.at - b.start) as usize, &self.scratch.as_slice()[src..src + len]);
                    cursor += len as u64;
                }
                assert_eq!(cursor, b.end);
            }
            self.push(b.start, offset, len);
        }
        self.pending.clear();
        self.pending_min_at = u64::MAX;
        self.pending_max_end = 0;
        self.blocks.clear();
        self.scratch.clear();
        // Same retention limits as the production flush.
        if self.pending.capacity() > MAX_PENDING_WRITES {
            self.pending.shrink_to(MAX_PENDING_WRITES);
        }
        if self.blocks.capacity() > MAX_PENDING_WRITES {
            self.blocks.shrink_to(MAX_PENDING_WRITES);
        }
        assert!(self.scratch.bytes.capacity() <= super::SCRATCH_CAP);
        assert!(self.block_buf.capacity() <= super::MAX_SPAN_BYTES as usize);
    }

    fn prepare(&mut self, upload: &mut MappedUpload, ats: &[u64], payload: &[u8], len: usize, mode: Mode) {
        self.queued.clear();
        self.used = 0;
        self.cuts = 0;
        self.flushes = 0;
        self.buffered = 0;
        for (&at, bytes) in ats.iter().zip(payload.chunks_exact(len)) {
            // Same production decision and observation points: observe
            // every successful snapshot, including buffered writes.
            let coalesce = mode == Mode::Forced
                || (mode == Mode::Adaptive && self.predictor.buffering());
            if coalesce {
                if super::pending_over_cap(self.pending.len(), self.scratch.len(), len) {
                    self.flush(upload);
                }
                let off = self.scratch.len();
                // Production retains the initialized backing allocation
                // across flushes, exposing only the live snapshot prefix.
                let snapshot = self.scratch.append(len);
                super::take(bytes.as_ptr() as usize, snapshot.as_mut_ptr(), len);
                self.pending_min_at = self.pending_min_at.min(at);
                self.pending_max_end = self.pending_max_end.max(at + len as u64);
                self.pending.push(SmallWrite { at, scratch_off: off as u32, len: len as u32 });
                self.buffered += 1;
            } else {
                // After a phase exit, pending snapshots can still be live.
                // Match Feed::queue: flush only before a conflicting direct
                // write, and leave disjoint pending snapshots for the drain.
                if !self.pending.is_empty()
                    && super::pending_conflicts(
                        &self.pending,
                        self.pending_min_at,
                        self.pending_max_end,
                        at,
                        at + len as u64,
                        0,
                    )
                {
                    self.flush(upload);
                }
                let offset = self.cut(len);
                upload.snapshot(offset, bytes);
                self.push(at, offset, len);
            }
            if mode == Mode::Adaptive {
                self.predictor.observe(at, len);
            }
        }
        self.flush(upload);
        if mode == Mode::Adaptive {
            self.predictor.finish_submission(!self.pending.is_empty());
        }
        assert!(self.used <= upload.size);
    }

    fn emit(&self, emit: impl FnMut(bool, u64, u64, u64)) -> u128 {
        crate::host::perflab_record_copies(self.queued.len(), |i| {
            let c = self.queued[i];
            (c.at, c.offset, c.len)
        }, emit)
    }
}

#[derive(Default, Debug, PartialEq, Eq)]
struct EndToEndCounters {
    copies: usize,
    bytes: u64,
    barriers: usize,
    cuts: usize,
    flushes: usize,
    staging_bytes: usize,
    scratch_bytes: usize,
    buffered: usize,
    buffered_submissions: usize,
}

#[derive(Default)]
struct EndToEndSample {
    stage_ns: u128,
    plan_ns: u128,
    record_ns: u128,
    close_ns: u128,
    counters: EndToEndCounters,
}

impl EndToEndSample {
    fn stage_counters(&mut self, stage: &Stage) {
        self.counters.cuts += stage.cuts;
        self.counters.flushes += stage.flushes;
        self.counters.buffered += stage.buffered;
        self.counters.buffered_submissions += usize::from(stage.buffered != 0);
        self.counters.staging_bytes = self.counters.staging_bytes.max(stage.used);
        self.counters.scratch_bytes = self.counters.scratch_bytes.max(
            stage.scratch.bytes.capacity() + stage.block_buf.capacity(),
        );
    }

    fn copy(&mut self, barrier: bool, len: u64) {
        self.counters.copies += 1;
        self.counters.bytes += len;
        self.counters.barriers += usize::from(barrier) * 2;
    }
}

struct BatchFixture {
    ats: Vec<u64>,
    payload: Vec<u8>,
    len: usize,
    batch: usize,
    extent: usize,
}

impl BatchFixture {
    fn new(pattern: &str, len: usize, batch: usize) -> Self {
        // Repeat the same address pattern inside each submission; the
        // chronological snapshots differ across all 13,400 announcements.
        // This permits one <=12 MiB upload arena reused after every fence.
        let ats: Vec<u64> = (0..COUNT).map(|index| {
            let i = index % batch;
            let shape = if pattern == "mixed" {
                if index / batch % 2 == 0 { "overlap" } else { "adjacent" }
            } else {
                pattern
            };
            (match shape {
                "adjacent" => i * len,
                "overlap" => i * (len / 2),
                "interleaved" => (i / 2) * len + (i % 2) * (batch.div_ceil(2) * len + 256),
                "sparse" => i * (len + 64),
                // Adversarial switch inside the same submission: the
                // initial 64 overlapping writes are followed by disjoint
                // ranges. The latter must not alias the initial ranges.
                "overlap_then_sparse" => {
                    if i < 64 { i * (len / 2) } else { i * (len + 64) }
                }
                // Opposite switch: a conservative probe should miss the
                // later benefit rather than penalize the initial disjoint data.
                "sparse_then_overlap" => {
                    if i < 64 { i * (len + 64) }
                    else { 64 * (len + 64) + (i - 64) * (len / 2) }
                }
                _ => unreachable!(),
            }) as u64
        }).collect();
        let extent = ats.iter().copied().max().unwrap() as usize + len + 64;
        assert!(batch * len <= 12 << 20 && extent <= 13 << 20);
        let payload = (0..COUNT * len).map(|i| {
            let v = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            ((v ^ (v >> 31) ^ (v >> 47)) >> 17) as u8
        }).collect();
        Self { ats, payload, len, batch, extent }
    }

    fn submission(&self, first: usize) -> (&[u64], &[u8]) {
        let n = (COUNT - first).min(self.batch);
        (&self.ats[first..first + n], &self.payload[first * self.len..(first + n) * self.len])
    }

    fn verify(&self, recorder: &mut Recorder, upload: &mut MappedUpload, stage: &mut Stage,
              dest: &ID3D12Resource, back: &ID3D12Resource, init: &ID3D12Resource,
              mode: Mode) -> EndToEndCounters {
        let mut sample = EndToEndSample::default();
        for first in (0..COUNT).step_by(self.batch) {
            let (ats, payload) = self.submission(first);
            stage.prepare(upload, ats, payload, self.len, mode);
            sample.stage_counters(stage);
            let mut expected = vec![0xA5; self.extent];
            let mut touched = vec![false; self.extent];
            for (&at, bytes) in ats.iter().zip(payload.chunks_exact(self.len)) {
                let at = at as usize;
                expected[at..at + bytes.len()].copy_from_slice(bytes);
                touched[at..at + bytes.len()].fill(true);
            }
            let mut plan = Plan { data: Vec::new(), copies: Vec::new() };
            // Materialize the exact host-emitted commands only for untimed
            // verification. The measured path emits directly into D3D12.
            stage.emit(|barrier, at, offset, len| {
                assert!(touched[at as usize..(at + len) as usize].iter().all(|&b| b));
                plan.copies.push(Copy { at, offset, len, barrier_before: barrier });
                sample.copy(barrier, len);
            });
            recorder.verify(&plan, &upload.resource, dest, init, back, &expected);
        }
        sample.counters
    }

    fn measure(&self, recorder: &Recorder, upload: &mut MappedUpload, stage: &mut Stage,
               dest: &ID3D12Resource, mode: Mode) -> EndToEndSample {
        let mut sample = EndToEndSample::default();
        for first in (0..COUNT).step_by(self.batch) {
            let (ats, payload) = self.submission(first);
            recorder.begin();
            let start = Instant::now();
            stage.prepare(black_box(&mut *upload), black_box(ats), black_box(payload), self.len, mode);
            sample.stage_ns += start.elapsed().as_nanos();
            let start = Instant::now();
            let plan_ns = stage.emit(|barrier, at, offset, len| {
                if barrier {
                    recorder.order_writes(dest);
                }
                // SAFETY: list is open, both resources remain live,
                // all ranges fit; production run boundaries order WAW.
                unsafe { recorder.list.CopyBufferRegion(dest, at, &upload.resource, offset, len) };
                sample.copy(barrier, len);
            });
            let elapsed = start.elapsed().as_nanos();
            sample.plan_ns += plan_ns;
            sample.record_ns += elapsed.saturating_sub(plan_ns);
            let start = Instant::now();
            recorder.close();
            sample.close_ns += start.elapsed().as_nanos();
            // The closed list is discarded before reusing its arena.
            // No GPU is executing measured commands.
            sample.stage_counters(stage);
        }
        sample
    }
}

fn run_e2e_case(recorder: &mut Recorder, pattern: &str, len: usize, batch: usize, adaptive: bool) {
    let fixture = BatchFixture::new(pattern, len, batch);
    let mut upload = MappedUpload::new(&recorder.device, batch * len);
    let init = self::upload(&recorder.device, &vec![0xA5; fixture.extent]);
    let dest = buffer(&recorder.device, fixture.extent, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
    let back = buffer(&recorder.device, fixture.extent, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    let mut arms = [Stage::default(), Stage::default()];
    let modes = [Mode::Direct, if adaptive { Mode::Adaptive } else { Mode::Forced }];
    let expected = [0, 1].map(|i| {
        fixture.verify(recorder, &mut upload, &mut arms[i], &dest, &back, &init, modes[i])
    });
    assert_eq!(expected[0].bytes, (COUNT * len) as u64);
    assert!(expected[1].bytes <= expected[0].bytes);
    assert_eq!(expected[0].scratch_bytes, 0);
    if pattern == "adjacent" || pattern == "sparse" {
        assert_eq!(expected[0].copies, expected[1].copies);
    }
    if adaptive {
        match pattern {
            "adjacent" | "sparse" | "interleaved" | "sparse_then_overlap" => {
                // A disjoint probe must stay on the original path.
                assert_eq!(expected[0], expected[1]);
            }
            "overlap" => {
                assert_eq!(expected[1].buffered_submissions, COUNT.div_ceil(batch));
                assert_eq!(
                    expected[1].buffered,
                    COUNT - COUNT.div_ceil(batch) * super::OverlapPredictor::PROBE as usize,
                );
            }
            "overlap_then_sparse" => {
                let submissions = COUNT.div_ceil(batch);
                assert_eq!(expected[1].buffered_submissions, submissions);
                // Each submission starts with 64 overlapping writes.
                // Buffering must stop early in the ensuing sparse phase,
                // not remain enabled until the next successful drain.
                let prefix = 64 - super::OverlapPredictor::PROBE as usize;
                assert_eq!(
                    expected[1].buffered,
                    submissions * (prefix + super::OverlapPredictor::EXIT_MISSES as usize),
                );
            }
            "mixed" => {
                // A completed submission must reset the decision; the
                // following adjacent submission must not inherit buffering.
                assert_eq!(expected[1].buffered_submissions, COUNT.div_ceil(batch).div_ceil(2));
                assert!(expected[1].buffered > 0 && expected[1].buffered < COUNT);
            }
            _ => unreachable!(),
        }
    } else if batch * len > super::SCRATCH_CAP {
        assert!(expected[1].flushes > COUNT.div_ceil(batch));
    }
    for i in [0, 1, 1, 0] {
        let warm = fixture.measure(recorder, &mut upload, &mut arms[i], &dest, modes[i]);
        assert_eq!(warm.counters, expected[i]);
    }
    let mut samples = [0; 2];
    let case = if adaptive {
        format!("warp_e2e_adaptive_{pattern}_{len}B_{COUNT}_batch_{batch}")
    } else {
        format!("warp_e2e_{pattern}_{len}B_{COUNT}_batch_{batch}")
    };
    for _ in 0..4 {
        for i in [0, 1, 1, 0] {
            let m = fixture.measure(recorder, &mut upload, &mut arms[i], &dest, modes[i]);
            assert_eq!(m.counters, expected[i]);
            let ns = m.stage_ns + m.plan_ns + m.record_ns + m.close_ns;
            assert!(ns > 0);
            let sample = samples[i];
            samples[i] += 1;
            let arm = if i == 0 { "baseline" } else { "candidate" };
            let c = m.counters;
            let extra = if adaptive {
                format!(",\"buffered_writes\":{},\"buffered_submissions\":{}", c.buffered, c.buffered_submissions)
            } else {
                String::new()
            };
            println!(
                "PERFLAB {{\"case\":\"{case}\",\"arm\":\"{arm}\",\"sample\":{sample},\"ns\":{ns},\"stage_ns\":{},\"plan_ns\":{},\"record_ns\":{},\"close_ns\":{},\"copies\":{},\"bytes\":{},\"barriers\":{},\"cuts\":{},\"flushes\":{},\"scratch_bytes\":{},\"staging_bytes\":{}{extra}}}",
                m.stage_ns, m.plan_ns, m.record_ns, m.close_ns,
                c.copies, c.bytes, c.barriers, c.cuts, c.flushes, c.scratch_bytes, c.staging_bytes,
            );
        }
    }
}

#[test]
#[ignore = "manual release benchmark: WARP software adapter required"]
fn perflab_warp_e2e() {
    assert!(!cfg!(debug_assertions), "run perflab_warp_e2e in release mode");
    let mut recorder = Recorder::new();
    for len in [2048, 3072] {
        for batch in [2048, 4096] {
            for pattern in ["adjacent", "interleaved", "overlap", "sparse"] {
                run_e2e_case(&mut recorder, pattern, len, batch, false);
            }
        }
    }
}

#[test]
#[ignore = "manual release benchmark: WARP software adapter required"]
fn perflab_warp_adaptive() {
    assert!(!cfg!(debug_assertions), "run perflab_warp_adaptive in release mode");
    let mut recorder = Recorder::new();
    for len in [2048, 3072] {
        for pattern in [
            "adjacent", "interleaved", "overlap", "sparse", "mixed",
            "overlap_then_sparse", "sparse_then_overlap",
        ] {
            run_e2e_case(&mut recorder, pattern, len, 2048, true);
        }
        // Explicit scratch-cap cases for repeated and alternating submissions.
        for pattern in ["overlap", "mixed"] {
            run_e2e_case(&mut recorder, pattern, len, 4096, true);
        }
    }
}
