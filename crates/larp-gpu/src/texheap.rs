//! Host textures for the textures the title places, cut from heaps that
//! stay.
//!
//! A committed texture is an allocation of the graphics kernel's on
//! Microsoft's runtime, and the title places textures by the thousand a
//! second while it streams: a capture of a drive had 171,774 of them in
//! 150 s at 0.31 ms each on the title's render thread, 72% of the time of
//! its long frames. A texture placed in a heap that
//! is there already asks the kernel for nothing.
//!
//! The heaps and their pieces are D3D12 Memory Allocator's (`d3d12ma/`,
//! built by `build.rs`), behind the functions here: heaps of [`BLOCK`]
//! bytes in two pools of the layer's, by what they may hold
//! (`d3d12ma/shim.cpp` has why the pools are the layer's and their heaps of
//! one size), and a piece taken back when the host destroys the texture
//! placed in it (the piece is the texture's private data).
//!
//! Whether a heap may be made for a texture is the budget's word
//! (`crate::cardmem::may_grow`): while the card's use with one more heap is
//! at or under the target, it may; from there a texture takes free space of
//! the heaps there are, which `crate::mips` holds free by dropping kept
//! textures. A texture that finds no room there has a heap made all the
//! same, counted: it is one the title shows. A texture larger than its
//! pool's heaps has a heap of its own, counted; without the budget's word
//! it first takes room in the heaps there are where one can hold it, and a
//! heap of its own made all the same is counted past the target as well.
//!
//! A texture that takes 128 KiB or less at the default 64 KiB is placed
//! on 4 KiB instead where the host allows it and it then takes less
//! (`d3d12ma/shim.cpp` `on_4k`): the title streams tens of thousands of
//! textures smaller than 64 KiB, and at the default each takes that. They
//! have heaps of their own, so that their coming and going leaves the
//! larger textures' heaps whole spaces.
//! Counted with the budget's line (`crate::cardmem`).
//!
//! The layer lets a texture go only once the submissions that name
//! it have finished, so a piece is not taken again while the card may use
//! it. A piece holds what the texture before it held: the levels a
//! placement shows are uploaded before they are read
//! (`crate::texevents`).

use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATES, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
use windows::core::{HRESULT, Interface};

unsafe extern "C" {
    fn larp_d3d12ma_create(
        device: *mut c_void,
        adapter: *mut c_void,
        block: u64,
        split: i32,
        tuning: i32,
        compact: i32,
        heaps: *mut *mut c_void,
    ) -> HRESULT;
    fn larp_d3d12ma_texture(
        heaps: *mut c_void,
        device: *mut c_void,
        desc: *const D3D12_RESOURCE_DESC,
        state: i32,
        grow: i32,
        texture: *mut *mut c_void,
        bytes: *mut u64,
        how: *mut u32,
        saved: *mut u64,
        heap_id: *mut u64,
        pool: *mut u32,
        diag: *mut PlacementDiag,
    ) -> HRESULT;
    fn larp_d3d12ma_piece_stats(texture: *mut c_void, out: *mut u64) -> i32;
    fn larp_d3d12ma_relocate(
        heaps: *mut c_void,
        device: *mut c_void,
        source: *mut c_void,
        state: i32,
        avoid_heap: u64,
        source_pool: u32,
        source_bytes: u64,
        expected_live: u64,
        expected_count: u64,
        texture: *mut *mut c_void,
        bytes: *mut u64,
        heap_id: *mut u64,
        pool: *mut u32,
        diag: *mut PlacementDiag,
    ) -> HRESULT;
    fn larp_d3d12ma_compact_pool_stats(
        heaps: *mut c_void,
        blocks: *mut u64,
        block_bytes: *mut u64,
        alloc_bytes: *mut u64,
        alloc_counts: *mut u64,
    );
    fn larp_d3d12ma_bytes(heaps: *mut c_void, all: *mut u64, taken: *mut u64);
    fn larp_d3d12ma_blocks(heaps: *mut c_void, count: *mut u64, bytes: *mut u64);
    fn larp_d3d12ma_counts(heaps: *mut c_void, allocations: *mut u64, blocks: *mut u64);
    #[cfg(test)]
    fn larp_d3d12ma_destroy(heaps: *mut c_void);
}

// Keep in sync with d3d12ma/placement_diag.h. The pool wait and native heap
// call are nested inside AllocateMemory, not additional exclusive costs.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
struct PlacementDiag {
    info_us: u64,
    allocate_us: u64,
    pool_wait_us: u64,
    heap_us: u64,
    placed_us: u64,
    info_calls: u64,
    allocate_calls: u64,
    heap_calls: u64,
    placed_calls: u64,
    heap_active_max: u64,
    heap_overlap_max: u64,
    placed_active_max: u64,
    placed_overlap_max: u64,
}
const _: () = assert!(size_of::<PlacementDiag>() == 13 * size_of::<u64>());

const PLACEMENT_MIN_US: u64 = 5_000;
const PLACEMENT_CAPACITY: usize = 32;
static PLACEMENT_LOST: AtomicU64 = AtomicU64::new(0);
static PLACEMENT_EVENTS: Mutex<[Option<PlacementEvent>; PLACEMENT_CAPACITY]> =
    Mutex::new([None; PLACEMENT_CAPACITY]);

#[derive(Clone, Copy)]
struct PlacementEvent {
    source: &'static str,
    began: Instant,
    ended: Instant,
    frame: u64,
    end_frame: u64,
    thread: u32,
    native_us: u64,
    bytes: u64,
    how: u32,
    pool: u32,
    hr: i32,
    diag: PlacementDiag,
}

struct PlacementProbe {
    began: Instant,
    frame: u64,
    diag: PlacementDiag,
}

impl PlacementProbe {
    fn new() -> Option<Self> {
        crate::perf_flags::heap_v31_placement_diag().then(|| Self {
            began: Instant::now(),
            frame: crate::frame::current(),
            diag: PlacementDiag::default(),
        })
    }

    fn out(probe: &mut Option<Self>) -> *mut PlacementDiag {
        probe.as_mut().map_or(std::ptr::null_mut(), |p| &mut p.diag)
    }

    fn complete(self, ended: Instant, source: &'static str, bytes: u64, how: u32, pool: u32, hr: HRESULT) {
        let native_us = ended.saturating_duration_since(self.began).as_micros() as u64;
        if native_us < PLACEMENT_MIN_US {
            return;
        }
        let event = PlacementEvent {
            source, began: self.began, ended, frame: self.frame,
            end_frame: crate::frame::current(),
            // SAFETY: reads the current OS thread ID.
            thread: unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() },
            native_us, bytes, how, pool, hr: hr.0, diag: self.diag,
        };
        match PLACEMENT_EVENTS.try_lock() {
            Ok(mut events) => {
                if let Some(slot) = events.iter_mut().find(|e| e.is_none()) {
                    *slot = Some(event);
                    return;
                }
                // Retain the longest requests if a burst fills the buffer.
                if let Some(slot) = events.iter_mut().min_by_key(|e| e.map_or(0, |e| e.native_us))
                    && slot.is_some_and(|e| e.native_us < native_us)
                {
                    *slot = Some(event);
                }
                PLACEMENT_LOST.fetch_add(1, Relaxed);
            }
            Err(_) => { PLACEMENT_LOST.fetch_add(1, Relaxed); }
        }
    }
}

/// Periodic report independent of the CPUFlow stream diagnostic flag.
/// Buffering is bounded and never waits on the placement path.
pub(crate) fn report_placement_diag() {
    if !crate::perf_flags::heap_v31_placement_diag() {
        return;
    }
    let mut batch = match PLACEMENT_EVENTS.try_lock() {
        Ok(mut events) => std::mem::replace(&mut *events, [None; PLACEMENT_CAPACITY]),
        Err(_) => return,
    };
    let lost = PLACEMENT_LOST.swap(0, Relaxed);
    if batch.iter().all(Option::is_none) && lost == 0 {
        return;
    }
    let now = Instant::now();
    batch.sort_unstable_by_key(|e| e.map(|e| e.began));
    tracing::info!(lost, "heap_v31 placement diagnostics: slow requests (wall time; pool_wait/heap nested in allocate)");
    for event in batch.into_iter().flatten() {
        let d = event.diag;
        tracing::info!(
            source = event.source, frame = event.frame, end_frame = event.end_frame,
            thread = event.thread, native_us = event.native_us,
            start_age_us = now.saturating_duration_since(event.began).as_micros() as u64,
            end_age_us = now.saturating_duration_since(event.ended).as_micros() as u64,
            bytes = event.bytes, how = event.how, pool = event.pool, hr = event.hr,
            allocation_info_us = d.info_us, allocate_memory_us = d.allocate_us,
            pool_lock_wait_us = d.pool_wait_us, create_heap_us = d.heap_us,
            create_placed_us = d.placed_us,
            info_calls = d.info_calls, allocate_calls = d.allocate_calls,
            heap_calls = d.heap_calls, placed_calls = d.placed_calls,
            heap_active_at_entry_max = d.heap_active_max,
            heap_other_overlaps_max = d.heap_overlap_max,
            placed_active_at_entry_max = d.placed_active_max,
            placed_other_overlaps_max = d.placed_overlap_max,
            "heap_v31 placement request"
        );
    }
}

/// Read-only snapshot for an allocation made by this allocator. Heap identity
/// is used only while the corresponding resources are held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PieceStats {
    pub(crate) heap: u64,
    pub(crate) bytes: u64,
    pub(crate) capacity: u64,
    pub(crate) allocated: u64,
    pub(crate) count: u64,
}

pub(crate) fn piece_stats(texture: &ID3D12Resource) -> Option<PieceStats> {
    // The shim includes its internal allocator lock wait.
    let _scope = crate::stream_diag::Scope::new("texheap.piece_stats");
    let mut out = [0u64; 5];
    // SAFETY: live resource and five writable integers; the shim holds the
    // private Allocation while reading its block under the allocator lock.
    if unsafe { larp_d3d12ma_piece_stats(texture.as_raw(), out.as_mut_ptr()) } == 0 {
        return None;
    }
    let [heap, bytes, capacity, allocated, count] = out;
    (heap != 0 && bytes != 0 && bytes <= allocated && allocated <= capacity && count != 0)
        .then_some(PieceStats { heap, bytes, capacity, allocated, count })
}

/// A host texture placed in [`BLOCK`] heaps, together with the D3D12 heap identity and pool index.
pub(crate) struct PlacedTexture {
    pub(crate) resource: ID3D12Resource,
    pub(crate) bytes: u64,
    pub(crate) heap_id: u64,
    pub(crate) pool: u8,
}

/// Per-pool occupancy summary from D3D12MA (`[0]` non-RT, `[1]` RT/DS, `[2]` 4 KiB small).
#[derive(Clone, Copy, Default)]
pub(crate) struct PoolStat {
    pub(crate) blocks: u64,
    pub(crate) block_bytes: u64,
    pub(crate) alloc_bytes: u64,
    #[allow(dead_code)]
    pub(crate) alloc_count: u64,
}

/// The size of a heap of the pools': textures of up to this are cut from
/// such heaps (the allocator's own default size for its heaps).
pub(crate) const BLOCK: u64 = 64 << 20;
/// Top-tier heap size with `LARP_TEX_BLOCK_MB=auto` on <= 8 GiB DXGI local
/// budget cards (8/16/16/32/32 MiB pools). Opt-in: not yet measured on a
/// native 8 GiB card.
const BLOCK_LOW_VRAM: u64 = 32 << 20;
/// DXGI local budget at or below which `auto` picks the smaller pools.
/// Conservative by design: DXGI budget can sit below physical VRAM when other
/// processes share the adapter, which is exactly when tighter blocks help most.
const LOW_VRAM_BUDGET: u64 = 8 << 30;

static ACTIVE_BLOCK: OnceLock<u64> = OnceLock::new();

/// `LARP_TEX_BLOCK_MB`: `8..=256` MiB as given; `auto` sizes by the local
/// budget; anything else, or unset, keeps [`BLOCK`].
fn select_block_size(override_mb: Option<&str>, budget: Option<u64>) -> u64 {
    let Some(raw) = override_mb.map(str::trim) else {
        return BLOCK;
    };
    if let Ok(mb) = raw.parse::<u64>()
        && (8..=256).contains(&mb)
    {
        return mb << 20;
    }
    let adaptive = raw.eq_ignore_ascii_case("auto");
    if adaptive && budget.is_some_and(|b| b <= LOW_VRAM_BUDGET) { BLOCK_LOW_VRAM } else { BLOCK }
}

/// One flag controls both parts of the previous VRAM heap experiment.
fn select_split(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

pub(crate) fn heap_fix_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let enabled = select_split(std::env::var("LARP_VRAM_HEAP_FIX").ok().as_deref());
        tracing::info!(enabled, "VRAM heap experiment (LARP_VRAM_HEAP_FIX)");
        enabled
    })
}

/// The heap sizes of the shim's pools for a top block of `block`
/// (`larp_d3d12ma_create`): `[medium, targets, 4 KiB, large, xlarge]`, the
/// last two `0` (not made) without `split`. Without `split`, or under 16 MiB,
/// every pool's heaps are a whole block.
fn pool_blocks(block: u64, split: bool) -> [u64; 5] {
    if !split {
        return [block, block, block, 0, 0];
    }
    let (tiny, med) = if block >= 16 << 20 { (block / 4, block / 2) } else { (block, block) };
    [med, block, tiny, med, block]
}

pub(crate) fn block_size(host: &crate::host::Host) -> u64 {
    *ACTIVE_BLOCK.get_or_init(|| {
        if !heap_fix_enabled() { return BLOCK; }
        let env = std::env::var("LARP_TEX_BLOCK_MB").ok();
        let budget = host.video_memory().map(|[b, ..]| b);
        select_block_size(env.as_deref(), budget)
    })
}

/// The allocator and its pools (the shim's `Heaps`), kept for the run.
struct Allocator(*mut c_void);
// SAFETY: D3D12 Memory Allocator's allocator is made for use from any
// thread (its own locks).
unsafe impl Send for Allocator {}
// SAFETY: as above.
unsafe impl Sync for Allocator {}

static ALLOCATOR: OnceLock<Option<Allocator>> = OnceLock::new();
static CREATED: AtomicU64 = AtomicU64::new(0);

fn allocator(host: &crate::host::Host) -> Option<&'static Allocator> {
    ALLOCATOR
        .get_or_init(|| {
            let block = block_size(host);
            let split = heap_fix_enabled();
            // SAFETY: plain queries and object creation; the allocator
            // holds the device and the adapter it is given.
            let made = unsafe {
                (|| -> windows::core::Result<Allocator> {
                    let adapter: IDXGIAdapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?
                        .EnumAdapterByLuid(host.device.GetAdapterLuid())?;
                    let mut allocator = std::ptr::null_mut();
                    larp_d3d12ma_create(host.device.as_raw(), adapter.as_raw(), block, split.into(),
                        crate::perf_flags::heap_tuning().into(),
                        crate::texevents::texheap_compact_enabled().into(), &mut allocator)
                        .ok()?;
                    Ok(Allocator(allocator))
                })()
            };
            match made {
                Ok(allocator) => {
                    let [med, top, tiny, ..] = pool_blocks(block, split);
                    if split {
                        tracing::info!(
                            "placed textures: host textures cut from D3D12 Memory Allocator's size-segregated pools \
                             (top block {} MB, med {} MB, tiny {} MB), a heap made while the card's budget allows",
                            top >> 20,
                            med >> 20,
                            tiny >> 20
                        );
                    } else {
                        tracing::info!(
                            "placed textures: host textures cut from D3D12 Memory Allocator's heaps of {} MB, a heap \
                             made while the card's budget allows",
                            top >> 20
                        );
                    }
                    Some(allocator)
                }
                Err(e) => {
                    tracing::error!(error = %e, "placed textures: no allocator for their host textures: none is made");
                    None
                }
            }
        })
        .as_ref()
}

/// A host texture of `desc` (the host's layout) in `state`, placed in a
/// piece of a heap of the allocator's (module comment: whether one may be
/// made for it). `None`, said once, if the allocator or the host refuses
/// it.
#[track_caller]
pub(crate) fn texture(
    host: &crate::host::Host,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<PlacedTexture> {
    // Inclusive placement path; native placement and budget query are nested.
    let _scope = crate::stream_diag::Scope::new("texheap.texture");
    let allocator = allocator(host)?;
    let mut texture = std::ptr::null_mut();
    let (mut bytes, mut how, mut saved) = (0u64, 0u32, 0u64);
    let (mut heap_id, mut pool) = (0u64, 0xFFu32);
    let grow = {
        let _scope = crate::stream_diag::Scope::new("texheap.may_grow");
        crate::cardmem::may_grow(block_size(host))
    };
    // SAFETY: the allocator and the device are live; `desc` is a whole
    // description the caller holds; the out pointers are ours.
    let (made, placement) = unsafe {
        // Includes allocator lock wait, heap growth and resource creation in the shim.
        let _scope = crate::stream_diag::Scope::new("texheap.native_place");
        let mut probe = PlacementProbe::new();
        let made = larp_d3d12ma_texture(
            allocator.0,
            host.device.as_raw(),
            desc,
            state.0,
            grow.into(),
            &mut texture,
            &mut bytes,
            &mut how,
            &mut saved,
            &mut heap_id,
            &mut pool,
            PlacementProbe::out(&mut probe),
        );
        (made, probe.map(|p| (p, Instant::now())))
    };
    if let Some((probe, ended)) = placement {
        probe.complete(ended, "texture", bytes, how, pool, made);
    }
    if made.is_err() || texture.is_null() {
        crate::mips::note_trim_shortage();
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                error = %windows::core::Error::from(made),
                bytes,
                "placed textures: a host texture could not be placed in a heap: none is made (said once)"
            );
        });
        return None;
    }
    // 3: a heap of its own, made past the budget's target.
    if how & 1 != 0 {
        crate::mips::note_trim_shortage();
        crate::cardmem::add(crate::cardmem::PAST_TARGET, 1);
    }
    if how & 2 != 0 {
        crate::cardmem::add(crate::cardmem::OWN_HEAP, 1);
    }
    if crate::hostmem::diagnostics_enabled() { CREATED.fetch_add(1, Relaxed); }
    crate::cardmem::add(crate::cardmem::PLACED, 1);
    if how & 4 != 0 {
        crate::cardmem::add(crate::cardmem::PLACED_SMALL, 1);
        crate::cardmem::add(crate::cardmem::PLACED_SMALL_SAVED, saved);
    }
    crate::made::at("texture placed in a heap", bytes);
    // SAFETY: a reference the call gave us.
    Some(PlacedTexture {
        resource: unsafe { ID3D12Resource::from_raw(texture) },
        bytes,
        heap_id,
        pool: pool.min(0xFF) as u8,
    })
}

/// Copies the source allocation's exact description into a denser existing
/// heap of the same pool. No new heap, no cross-pool fallback.
pub(crate) fn relocate(
    host: &crate::host::Host,
    source: &ID3D12Resource,
    avoid_heap: u64,
    source_pool: u8,
    source_bytes: u64,
    expected_live: u64,
    expected_count: u64,
) -> Option<PlacedTexture> {
    if !crate::texevents::texheap_compact_enabled() {
        return None;
    }
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let mut texture = std::ptr::null_mut();
    let (mut bytes, mut heap_id, mut pool) = (0u64, 0u64, 0xFFu32);
    // SAFETY: live source, allocator and device; writable out pointers.
    let (made, placement) = unsafe {
        let _scope = crate::stream_diag::Scope::new("texheap.native_relocate");
        let mut probe = PlacementProbe::new();
        let made = larp_d3d12ma_relocate(
            allocator.0,
            host.device.as_raw(),
            source.as_raw(),
            windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COPY_DEST.0,
            avoid_heap,
            u32::from(source_pool),
            source_bytes,
            expected_live,
            expected_count,
            &mut texture,
            &mut bytes,
            &mut heap_id,
            &mut pool,
            PlacementProbe::out(&mut probe),
        );
        (made, probe.map(|p| (p, Instant::now())))
    };
    if let Some((probe, ended)) = placement {
        probe.complete(ended, "relocate", bytes, 0, pool, made);
    }
    if made.is_err() || texture.is_null() {
        return None;
    }
    // SAFETY: a reference returned by the relocation shim.
    let resource = unsafe { ID3D12Resource::from_raw(texture) };
    crate::host::name(&resource, || "compacted placed texture".to_string());
    crate::host::note_texture("placed texture", &resource);
    Some(PlacedTexture { resource, bytes, heap_id, pool: pool.min(0xFF) as u8 })
}

/// Per-pool statistics for pools `[0]` (non-RT), `[1]` (RT/DS), and `[2]` (4 KiB small).
pub(crate) fn pool_stats() -> Option<[PoolStat; 3]> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let mut blocks = [0u64; 3];
    let mut block_bytes = [0u64; 3];
    let mut alloc_bytes = [0u64; 3];
    let mut alloc_counts = [0u64; 3];
    // SAFETY: the allocator is live and arrays hold 3 elements each.
    unsafe {
        larp_d3d12ma_compact_pool_stats(
            allocator.0,
            blocks.as_mut_ptr(),
            block_bytes.as_mut_ptr(),
            alloc_bytes.as_mut_ptr(),
            alloc_counts.as_mut_ptr(),
        );
    }
    Some(std::array::from_fn(|i| PoolStat {
        blocks: blocks[i],
        block_bytes: block_bytes[i],
        alloc_bytes: alloc_bytes[i],
        alloc_count: alloc_counts[i],
    }))
}

/// The bytes of the heaps on the card and, of them, those in pieces taken
/// (the allocator's own counts); `None` before the first texture. A piece
/// given back is free space of its heap, for the next texture: the heap
/// itself goes back to the system only when it is empty, so letting
/// textures go lowers the second figure and, as a rule, not the card's
/// memory in use.
pub(crate) fn bytes() -> Option<[u64; 2]> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let (mut heaps, mut taken) = (0u64, 0u64);
    // Includes allocator lock wait; nested in the growth and trim queries.
    let _scope = crate::stream_diag::Scope::new("texheap.bytes");
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe { larp_d3d12ma_bytes(allocator.0, &mut heaps, &mut taken) };
    Some([heaps, taken])
}

/// The pools' heaps, their count and bytes, and the bytes of all the
/// allocator's heaps (the rest are heaps of one texture); `None` before
/// the first texture. A pass over the heaps: for a line, not a frame.
pub(crate) fn blocks() -> Option<[u64; 3]> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let (mut count, mut pooled, mut all, mut taken) = (0u64, 0u64, 0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe {
        larp_d3d12ma_blocks(allocator.0, &mut count, &mut pooled);
        larp_d3d12ma_bytes(allocator.0, &mut all, &mut taken);
    }
    Some([count, pooled, all])
}

#[cfg(test)]
mod tests {
    use std::ffi::c_void;

    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS, D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, D3D12_RESOURCE_DESC,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COMMON, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12CreateDevice, ID3D12Device, ID3D12Resource,
    };
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
    use windows::core::Interface;

    use super::{
        BLOCK, BLOCK_LOW_VRAM, LOW_VRAM_BUDGET, larp_d3d12ma_blocks, larp_d3d12ma_create, larp_d3d12ma_destroy,
        larp_d3d12ma_texture, pool_blocks, select_block_size, select_split,
    };

    unsafe extern "C" {
        fn larp_d3d12ma_pool_stats(heaps: *mut c_void, index: u32, count: *mut u64, bytes: *mut u64, pieces: *mut u64);
    }

    const KIB: u64 = 1 << 10;
    const MIB: u64 = 1 << 20;

    #[test]
    fn the_default_block_size_does_not_depend_on_the_budget() {
        for budget in [Some(4 << 30), Some(6 << 30), Some(LOW_VRAM_BUDGET), Some(12 << 30), None] {
            assert_eq!(select_block_size(None, budget), BLOCK, "{budget:?}");
        }
    }

    #[test]
    fn auto_block_size_transitions_at_8gib_dxgi_budget() {
        let auto = Some("auto");
        assert_eq!(select_block_size(auto, Some(6 << 30)), BLOCK_LOW_VRAM);
        assert_eq!(select_block_size(Some(" AUTO "), Some(LOW_VRAM_BUDGET)), BLOCK_LOW_VRAM);
        assert_eq!(select_block_size(auto, Some(LOW_VRAM_BUDGET + 1)), BLOCK);
        assert_eq!(select_block_size(auto, Some(12 << 30)), BLOCK);
        assert_eq!(select_block_size(auto, None), BLOCK);
    }

    /// The startup line's sizes: under 16 MiB (`LARP_TEX_BLOCK_MB` 8..15)
    /// every pool's heaps are a whole block, as the shim makes them.
    #[test]
    fn pool_blocks_match_the_shim_below_16_mib() {
        assert_eq!(pool_blocks(BLOCK, false), [BLOCK, BLOCK, BLOCK, 0, 0]);
        for mb in [8, 15] {
            assert_eq!(pool_blocks(mb * MIB, true), [mb * MIB; 5], "{mb} MiB");
        }
        assert_eq!(pool_blocks(16 * MIB, true), [8 * MIB, 16 * MIB, 4 * MIB, 8 * MIB, 16 * MIB]);
        assert_eq!(pool_blocks(BLOCK, true), [32 * MIB, 64 * MIB, 16 * MIB, 32 * MIB, 64 * MIB]);
    }

    #[test]
    fn block_size_override_validates_8_to_256_mib() {
        assert_eq!(select_block_size(Some("8"), Some(16 << 30)), 8 << 20);
        assert_eq!(select_block_size(Some("256"), Some(6 << 30)), 256 << 20);
        assert_eq!(select_block_size(Some("7"), Some(6 << 30)), BLOCK);
        assert_eq!(select_block_size(Some("257"), Some(16 << 30)), BLOCK);
        assert_eq!(select_block_size(Some("bad"), Some(6 << 30)), BLOCK);
    }

    #[test]
    fn the_size_split_is_opt_in() {
        assert!(!select_split(None));
        assert!(!select_split(Some("")));
        assert!(!select_split(Some("0")));
        assert!(select_split(Some("1")));
        assert!(select_split(Some(" 1 ")));
    }

    /// The shim's allocator on a WARP device: the real `larp_d3d12ma_create`
    /// and `larp_d3d12ma_texture`, not a copy of their rules.
    struct Shim {
        device: ID3D12Device,
        heaps: *mut c_void,
        kept: Vec<ID3D12Resource>,
    }

    impl Drop for Shim {
        fn drop(&mut self) {
            // The textures hold their pieces: they go first, then the
            // pools, their heaps and the allocator.
            self.kept.clear();
            // SAFETY: made by `larp_d3d12ma_create`, destroyed once, with
            // no texture left in it.
            unsafe { larp_d3d12ma_destroy(self.heaps) };
        }
    }

    /// What one placement gave: the pool whose pieces grew (`None`: a heap
    /// of its own), the piece's bytes, `how` and `saved`.
    #[derive(Debug, PartialEq)]
    struct Placed {
        pool: Option<u32>,
        bytes: u64,
        how: u32,
    }

    impl Shim {
        fn new(block: u64, split: bool) -> Self {
            Self::with_options(block, split, true, !split)
        }

        fn with_options(block: u64, split: bool, tuning: bool, compact: bool) -> Self {
            // SAFETY: plain DXGI/D3D12 calls with valid out pointers; the
            // allocator holds the device and adapter it is given.
            unsafe {
                let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).expect("a DXGI factory");
                let adapter: IDXGIAdapter = factory.EnumWarpAdapter().expect("the WARP adapter");
                let mut device: Option<ID3D12Device> = None;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).expect("a WARP device");
                let device = device.expect("a WARP device");
                let mut heaps = std::ptr::null_mut();
                larp_d3d12ma_create(device.as_raw(), adapter.as_raw(), block, split.into(), tuning.into(), compact.into(), &mut heaps)
                    .ok()
                    .expect("the allocator and its pools");
                Self { device, heaps, kept: Vec::new() }
            }
        }

        /// `[count, bytes, pieces]` of pool `index`.
        fn pool(&self, index: u32) -> [u64; 3] {
            let mut stats = [0u64; 3];
            let [count, bytes, pieces] = &mut stats;
            // SAFETY: the allocator is live; the out pointers are ours.
            unsafe { larp_d3d12ma_pool_stats(self.heaps, index, count, bytes, pieces) };
            stats
        }

        fn samples_supported(&self, count: u32) -> bool {
            let mut levels = D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleCount: count,
                ..Default::default()
            };
            // SAFETY: a plain query into a structure of ours of its size.
            let asked = unsafe {
                self.device.CheckFeatureSupport(
                    D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS,
                    (&raw mut levels).cast(),
                    size_of_val(&levels) as u32,
                )
            };
            asked.is_ok() && levels.NumQualityLevels > 0
        }

        /// The bytes the device answers for `desc` at the default alignment.
        fn size(&self, desc: &D3D12_RESOURCE_DESC) -> u64 {
            // SAFETY: a plain query of a whole description.
            unsafe { self.device.GetResourceAllocationInfo(0, &[*desc]) }.SizeInBytes
        }

        /// Places `desc` through `larp_d3d12ma_texture`; `Err` with its
        /// HRESULT where it is refused.
        fn place(&mut self, desc: &D3D12_RESOURCE_DESC, grow: bool) -> Result<Placed, windows::core::HRESULT> {
            self.place_with_diag(desc, grow, std::ptr::null_mut())
        }

        fn place_with_diag(&mut self, desc: &D3D12_RESOURCE_DESC, grow: bool,
                           diag: *mut super::PlacementDiag) -> Result<Placed, windows::core::HRESULT> {
            let before: Vec<u64> = (0..5).map(|i| self.pool(i)[2]).collect();
            let mut texture = std::ptr::null_mut();
            let (mut bytes, mut how, mut saved) = (0u64, 0u32, 0u64);
            // SAFETY: the allocator and the device are live; the
            // description and the out pointers are ours.
            let made = unsafe {
                larp_d3d12ma_texture(
                    self.heaps,
                    self.device.as_raw(),
                    desc,
                    D3D12_RESOURCE_STATE_COMMON.0,
                    grow.into(),
                    &mut texture,
                    &mut bytes,
                    &mut how,
                    &mut saved,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    diag,
                )
            };
            if made.is_err() {
                return Err(made);
            }
            assert!(!texture.is_null());
            // SAFETY: a reference the call gave us; kept so its piece stays taken.
            self.kept.push(unsafe { ID3D12Resource::from_raw(texture) });
            let grew: Vec<u32> = (0..5).filter(|&i| self.pool(i)[2] > before[i as usize]).collect();
            assert!(grew.len() <= 1, "pieces taken in pools {grew:?}");
            if how & 4 != 0 {
                assert_eq!(saved + bytes, 64 * KIB, "a texture on 4 KiB saves what 64 KiB would have taken");
            }
            Ok(Placed { pool: grew.first().copied(), bytes, how })
        }
    }

    fn texture(width: u64, height: u32, samples: u32, target: bool) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: width,
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: samples, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: if target { D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET } else { D3D12_RESOURCE_FLAG_NONE },
        }
    }

    #[test]
    fn placement_diagnostics_distinguish_new_heap_from_reused_pool_on_warp() {
        let mut shim = Shim::new(BLOCK, false);
        let desc = texture(512, 512, 1, false);
        let mut first = super::PlacementDiag::default();
        let a = shim.place_with_diag(&desc, true, &mut first).expect("first texture");
        assert_eq!(a.pool, Some(0));
        assert_eq!(first.info_calls, 1);
        assert_eq!(first.allocate_calls, 1);
        assert!(first.heap_calls >= 1);
        assert_eq!(first.placed_calls, 1);
        assert!(first.heap_active_max >= 1);
        assert!(first.placed_active_max >= 1);
        assert!(first.allocate_us >= first.pool_wait_us + first.heap_us);

        let mut second = super::PlacementDiag::default();
        let b = shim.place_with_diag(&desc, false, &mut second).expect("reuse existing heap");
        assert_eq!(a, b);
        assert_eq!(second.info_calls, 1);
        assert_eq!(second.allocate_calls, 1);
        assert_eq!(second.heap_calls, 0);
        assert_eq!(second.heap_us, 0);
        assert_eq!(second.heap_active_max, 0);
        assert_eq!(second.heap_overlap_max, 0);
        assert_eq!(second.placed_calls, 1);
        assert!(second.placed_active_max >= 1);
        assert!(second.allocate_us >= second.pool_wait_us);
        assert_eq!(shim.pool(0)[0], 1);
    }

    /// Every size boundary of `place()` at the three block sizes (8 MiB,
    /// the <= 8 GiB budget's 32 MiB, the default 64 MiB), the pools' heap
    /// sizes, the 4 KiB path, and targets of 1, 2, 4 and 8 samples, through
    /// the shim on a WARP device.
    #[test]
    fn shim_routes_textures_to_their_pools_on_warp() {
        for block in [8 * MIB, 15 * MIB, BLOCK_LOW_VRAM, BLOCK] {
            let mut shim = Shim::new(block, true);
            let non_target_most = block.min(16 * MIB);
            // (width, height, bytes at the default alignment) of
            // R8G8B8A8 textures of one level: 64 KiB tiles of 128 x 128.
            let cases: [(u64, u32, u64); 7] = [
                (128, 256, 128 * KIB),
                (512, 512, MIB),
                (512, 640, MIB + 256 * KIB),
                (1024, 1024, 4 * MIB),
                (1024, 1152, 4 * MIB + 512 * KIB),
                (2048, 2048, 16 * MIB),
                (2048, 2176, 17 * MIB),
            ];
            for (width, height, bytes) in cases {
                let desc = texture(width, height, 1, false);
                assert_eq!(shim.size(&desc), bytes, "{width}x{height}");
                let pool = if bytes > non_target_most {
                    None
                } else if bytes <= MIB {
                    Some(0)
                } else if bytes <= 4 * MIB {
                    Some(3)
                } else {
                    Some(4)
                };
                let how = if pool.is_none() { 2 } else { 0 };
                let placed = shim.place(&desc, true).unwrap_or_else(|e| panic!("{width}x{height} at {block}: {e}"));
                assert_eq!(placed, Placed { pool, bytes, how }, "{width}x{height}, block {} MiB", block / MIB);
            }

            // A texture smaller than 64 KiB is placed on 4 KiB, in pool 2.
            let small = shim.place(&texture(64, 64, 1, false), true).expect("a small texture");
            assert_eq!((small.pool, small.how), (Some(2), 4), "block {} MiB", block / MIB);
            assert!(small.bytes < 64 * KIB);

            // Targets: pool 1 up to the block, a heap of their own above,
            // and placed (not refused) at every sample count the device has.
            let rows = u32::try_from(block / (2048 * 4)).unwrap();
            let at_block = shim.place(&texture(2048, rows, 1, true), true).expect("a target of a block");
            assert_eq!(at_block, Placed { pool: Some(1), bytes: block, how: 0 });
            let over = shim.place(&texture(2048, rows + 128, 1, true), true).expect("a target over a block");
            assert_eq!((over.pool, over.how), (None, 2));
            assert!(shim.samples_supported(4), "4 samples of R8G8B8A8 are required of every device");
            for samples in [1, 2, 4, 8] {
                if !shim.samples_supported(samples) {
                    continue;
                }
                let placed = shim
                    .place(&texture(256, 256, samples, true), true)
                    .unwrap_or_else(|e| panic!("a target of {samples} samples, block {} MiB: {e}", block / MIB));
                assert_eq!((placed.pool, placed.how), (Some(1), 0), "{samples} samples");
            }

            // The pools' heap sizes: [medium, targets, 4 KiB, large, xlarge].
            let sizes: Vec<u64> = (0..5).map(|i| shim.pool(i)).map(|[count, bytes, _]| bytes / count.max(1)).collect();
            assert_eq!(sizes, pool_blocks(block, true), "block {} MiB", block / MIB);
            let (mut count, mut bytes) = (0, 0);
            // SAFETY: the allocator is live; the out pointers are ours.
            unsafe { larp_d3d12ma_blocks(shim.heaps, &mut count, &mut bytes) };
            assert_eq!(bytes, (0..5).map(|i| shim.pool(i)[1]).sum::<u64>());
        }
    }

    /// Without `LARP_VRAM_HEAP_FIX=1` (the default) the shim keeps the three
    /// pools of one block size: every texture that is not a target nor on
    /// 4 KiB in pool 0 up to a block, a heap of its own above, and pools 3
    /// and 4 never made.
    #[test]
    fn shim_relocation_refuses_stale_or_unprofitable_placements_without_growth() {
        // Compaction alone retains best-fit and can relocate without heap tuning.
        let mut shim = Shim::with_options(8 * MIB, false, false, true);
        let desc = texture(512, 512, 1, false);
        for _ in 0..9 {
            let placed = shim.place(&desc, true).expect("one MiB texture");
            assert_eq!(placed.pool, Some(0));
            assert_eq!(placed.bytes, MIB);
        }
        let dense_heap = super::piece_stats(&shim.kept[0]).unwrap().heap;
        let source = shim.kept.last().unwrap().clone();
        let stats = super::piece_stats(&source).unwrap();
        assert_ne!(dense_heap, stats.heap);
        assert_eq!(stats.allocated, MIB);
        assert_eq!(shim.pool(0)[0], 2);

        let attempt = |pool: u32, live: u64, count: u64| {
            let mut raw = std::ptr::null_mut();
            let (mut bytes, mut heap, mut landed) = (0u64, 0u64, 0xFFu32);
            // SAFETY: real WARP device, live source and allocator, valid out pointers.
            let hr = unsafe {
                super::larp_d3d12ma_relocate(
                    shim.heaps, shim.device.as_raw(), source.as_raw(),
                    windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COPY_DEST.0,
                    stats.heap, pool, stats.bytes, live, count,
                    &mut raw, &mut bytes, &mut heap, &mut landed,
                    std::ptr::null_mut(),
                )
            };
            if hr.is_err() {
                assert!(raw.is_null());
                return Err(hr);
            }
            assert!(!raw.is_null());
            Ok((unsafe { ID3D12Resource::from_raw(raw) }, bytes, heap, landed))
        };
        // Full destination and only the sparse source has room.
        assert!(attempt(0, stats.allocated, stats.count).is_err());
        assert!(attempt(2, stats.allocated, stats.count).is_err());
        assert!(attempt(0, stats.allocated, stats.count + 1).is_err());
        assert_eq!(shim.pool(0)[0], 2);
        // Release one texture in the fuller block. It now has exactly room
        // for the original source allocation, without growing either pool.
        shim.kept.remove(0);
        let mut raw = std::ptr::null_mut();
        let (mut bytes, mut heap, mut landed) = (0u64, 0u64, 0xFFu32);
        let hr = unsafe {
            super::larp_d3d12ma_relocate(
                shim.heaps, shim.device.as_raw(), source.as_raw(),
                windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COPY_DEST.0,
                stats.heap, 0, stats.bytes, stats.allocated, stats.count,
                &mut raw, &mut bytes, &mut heap, &mut landed,
                std::ptr::null_mut(),
            )
        };
        hr.ok().expect("relocate into the fuller existing block");
        assert!(!raw.is_null());
        let target = unsafe { ID3D12Resource::from_raw(raw) };
        assert_eq!((bytes, heap, landed), (MIB, dense_heap, 0));
        assert_eq!(shim.pool(0)[0], 2);
        assert_eq!(super::piece_stats(&target).unwrap().allocated, 8 * MIB);
        drop(target);
        drop(source);
    }

    #[test]
    fn shim_piece_stats_describe_the_containing_heap() {
        let mut shim = Shim::new(BLOCK, false);
        let desc = texture(512, 512, 1, false);
        let a = shim.place(&desc, true).expect("first texture");
        let b = shim.place(&desc, true).expect("second texture");
        let first = super::piece_stats(&shim.kept[0]).expect("first allocation statistics");
        let second = super::piece_stats(&shim.kept[1]).expect("second allocation statistics");
        assert_eq!(first.heap, second.heap);
        assert_eq!(first.capacity, BLOCK);
        assert_eq!(first.bytes, a.bytes);
        assert_eq!(second.bytes, b.bytes);
        assert_eq!(first.count, 2);
        assert_eq!(first.allocated, a.bytes + b.bytes);
        shim.kept.pop();
        let remaining = super::piece_stats(&shim.kept[0]).expect("remaining allocation statistics");
        assert_eq!(remaining.count, 1);
        assert_eq!(remaining.allocated, a.bytes);
    }

    #[test]
    fn shim_without_split_keeps_three_pools_of_a_block() {
        for block in [8 * MIB, BLOCK] {
            let mut shim = Shim::new(block, false);
            let at = |b: u64| (b / MIB) as u32;
            for (width, height) in [(512, 512), (1024, 1024), (2048, 2048), (2048, 2176)] {
                let desc = texture(width, height, 1, false);
                let bytes = shim.size(&desc);
                let pool = (bytes <= block).then_some(0);
                let how = if pool.is_none() { 2 } else { 0 };
                assert_eq!(
                    shim.place(&desc, true),
                    Ok(Placed { pool, bytes, how }),
                    "{width}x{height} ({} MiB), block {} MiB",
                    at(bytes),
                    at(block)
                );
            }
            let small = shim.place(&texture(64, 64, 1, false), true).expect("a small texture");
            assert_eq!((small.pool, small.how), (Some(2), 4));
            let target = shim.place(&texture(256, 256, 4, true), true).expect("a target of 4 samples");
            assert_eq!((target.pool, target.how), (Some(1), 0));
            let sizes: Vec<u64> = (0..5).map(|i| shim.pool(i)).map(|[count, bytes, _]| bytes / count.max(1)).collect();
            assert_eq!(sizes, pool_blocks(block, false), "block {} MiB", at(block));
        }
    }

    /// Without `grow` a texture takes room in the heaps there are, and a
    /// heap is made all the same only where there is none (`how` 1).
    #[test]
    fn shim_tuning_off_preserves_rc4_placement_and_own_heap_accounting() {
        let mut shim = Shim::with_options(8 * MIB, false, false, false);
        let desc = texture(512, 512, 1, false);
        assert_eq!(shim.place(&desc, false).map(|p| (p.pool, p.how)), Ok((Some(0), 1)));
        assert_eq!(shim.place(&desc, false).map(|p| (p.pool, p.how)), Ok((Some(0), 0)));
        assert_eq!(shim.pool(0)[0], 1);
        assert_eq!(shim.pool(3), [0; 3]);
        assert_eq!(shim.pool(4), [0; 3]);
        let over = texture(2048, 2176, 1, false);
        assert!(shim.size(&over) > 8 * MIB);
        // RC4 reports only OWN_HEAP for an oversize texture, even without grow.
        assert_eq!(shim.place(&over, false).map(|p| (p.pool, p.how)), Ok((None, 2)));
    }

    #[test]
    fn shim_split_is_independent_of_heap_tuning() {
        let mut shim = Shim::with_options(BLOCK, true, false, false);
        assert_eq!(shim.place(&texture(1024, 1024, 1, false), true).map(|p| p.pool), Ok(Some(3)));
        assert_eq!(shim.place(&texture(2048, 2176, 1, false), false).map(|p| (p.pool, p.how)), Ok((None, 3)));
    }

    #[test]
    fn shim_without_grow_makes_a_heap_only_when_none_has_room() {
        let mut shim = Shim::new(BLOCK_LOW_VRAM, true);
        let desc = texture(512, 512, 1, false);
        assert_eq!(shim.place(&desc, false).map(|p| (p.pool, p.how)), Ok((Some(0), 1)));
        assert_eq!(shim.place(&desc, false).map(|p| (p.pool, p.how)), Ok((Some(0), 0)));
        assert_eq!(shim.pool(0)[0], 1);
    }

    /// Without `grow` a texture over the xlarge size takes room in the
    /// xlarge pool's heaps where one has it; where none has, and for one
    /// over a block, its own heap is made all the same and counted as
    /// both (`how` 3). With `grow` it has its own heap (`how` 2).
    #[test]
    fn shim_without_grow_places_large_textures_in_heaps_there_are() {
        let mut shim = Shim::new(BLOCK, true);
        let large = texture(2048, 2176, 1, false);
        assert_eq!(shim.size(&large), 17 * MIB);
        assert_eq!(shim.place(&large, false), Ok(Placed { pool: None, bytes: 17 * MIB, how: 3 }));
        assert_eq!(shim.place(&large, true), Ok(Placed { pool: None, bytes: 17 * MIB, how: 2 }));
        // A heap of the xlarge pool, with 48 MiB free.
        let xlarge = shim.place(&texture(2048, 2048, 1, false), true).expect("a 16 MiB texture");
        assert_eq!((xlarge.pool, xlarge.how), (Some(4), 0));
        assert_eq!(shim.place(&large, false), Ok(Placed { pool: Some(4), bytes: 17 * MIB, how: 0 }));
        assert_eq!(shim.pool(4)[0], 1, "no heap made for it");
        // Over a block no heap has room: its own, past the target.
        let over = texture(2048, 8320, 1, false);
        assert!(shim.size(&over) > BLOCK);
        assert_eq!(shim.place(&over, false).map(|p| (p.pool, p.how)), Ok((None, 3)));
        let target = texture(2048, 8320, 1, true);
        assert_eq!(shim.place(&target, false).map(|p| (p.pool, p.how)), Ok((None, 3)));
    }
}

/// Successful texture creations since start, current allocator allocations and
/// current allocator blocks. The two sources are not synchronized.
pub(crate) fn lifetime_counts() -> Option<[u64; 3]> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let (mut allocations, mut blocks) = (0u64, 0u64);
    // SAFETY: live allocator and valid output pointers.
    unsafe { larp_d3d12ma_counts(allocator.0, &mut allocations, &mut blocks) };
    Some([CREATED.load(Relaxed), allocations, blocks])
}
