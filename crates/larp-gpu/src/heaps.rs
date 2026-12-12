//! Host buffers cut from heaps of ours, for the buffers a frame makes and
//! lets go.
//!
//! A committed buffer is an allocation of the graphics kernel's on
//! Microsoft's runtime (`crate::made`): made and freed every frame by the
//! hundred, they keep the card at paging work. A placed buffer is a piece of
//! a heap that stays: making one maps nothing, and letting it go gives its
//! piece back for the next. vkd3d-proton cuts its buffers so by itself.
//!
//! A piece is whole multiples of 64 KiB, the alignment D3D12 places a
//! buffer on; it is given back when the host destroys the buffer, by a
//! private-data object of the buffer's that the host releases then (as
//! `crate::host`'s `Gone`). The layer lets a buffer go only once the
//! submissions that name it have finished (`crate::host::retire`, a list's
//! reset), so a piece is never taken again while the card may use it.
//!
//! What a piece holds when it is taken again is what the buffer before it
//! held: a committed buffer starts zeroed, a placed one does not. So only
//! buffers whose taker writes every byte it reads later are cut here: upload
//! memory the CPU fills, read-back buffers a copy fills, ray tracing's
//! structures, scratch, decoded inputs, instance arrays and compacted sizes
//! (zeroed by their maker), and a list's indirect arguments. Host copies of
//! title memory, which are read where nothing was written, stay committed
//! (the fed graphics heap's is placed over a heap of its own, new and
//! zeroed: `Host::uav_buffer_in_heap`).
//!
//! A piece may also be taken with no buffer in it ([`Tiles`]): the memory
//! that tiles of a reserved buffer are mapped to, ray tracing's structure
//! memory and positions' pool (`crate::sparse`), whose takers write every
//! byte before it is read too.
//!
//! **Heaps go back.** A piece is taken from the fullest heap that has room
//! for it, so that pieces gather in few heaps and the others empty. A heap
//! with every piece free is released, but for one spare of each kind kept
//! empty for the next buffers: made and let go every frame, they would
//! otherwise make and release a heap at the boundary, also while the card's
//! use is past the layer's target, where it stays on a small card. So
//! memory the reserved buffers give back is the card's again, but for one
//! heap. The opt-in V2.7 upload policy can retain one additional empty
//! upload heap while host RAM permits. A heap's number stays its own while it lives (pieces name it); a released
//! one's number is taken by the next heap made. Releasing is safe once every
//! piece is free: a buffer's piece is given back when the host destroys the
//! buffer, and a [`Tiles`] only once no tile is mapped to it and no
//! submission may use it.
//!
//! **The lock.** `POOLS` protects the table of heaps and their free pieces.
//! The driver call that makes a heap is made with no pool lock held; the heap is
//! installed under the lock afterwards, its number looked for again there
//! ([`take`]). A heap is released after the lock is let go ([`put_back`]).

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// A heap's size, and the largest buffer cut from one (larger ones are
/// committed, as before).
const HEAP: u64 = 128 << 20;
const MOST: u64 = 32 << 20;

/// The piece a buffer of `size` bytes takes (whole 64 KiB steps); `None`
/// where it is larger than [`MOST`] (the caller commits it).
fn piece_len(size: u64) -> Option<u64> {
    let len = size.max(1).next_multiple_of(STEP);
    (len <= MOST).then_some(len)
}
/// What a buffer is placed on (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const STEP: u64 = 64 << 10;

/// Where a buffer's memory is and how it is reached.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Kind {
    /// The card's memory; shaders may write it.
    Card = 0,
    /// Upload memory, mapped for writing.
    Upload = 1,
    /// Read-back memory.
    ReadBack = 2,
    /// System memory the CPU maps (write-back) and shaders read and write
    /// (`Host::shared_buffer`'s).
    Shared = 3,
}

impl Kind {
    /// Where its heaps lie, for `crate::hostmem`.
    fn place(self) -> crate::hostmem::Place {
        if self == Kind::Card { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc }
    }
}

struct Heap {
    heap: ID3D12Heap,
    free: Free,
    empty_since_ms: Option<u64>,
}

impl Heap {
    fn empty(&self) -> bool {
        self.free.empty(HEAP)
    }

    fn note_reuse(&mut self, kind: Kind) {
        if kind == Kind::Upload {
            if let Some(born) = self.empty_since_ms.take() {
                reserve_v30::reserve_reused(reserve_now_ms(), born, HEAP, 0, 0);
            }
        }
    }

    fn note_empty(&mut self, kind: usize) {
        if kind == Kind::Upload as usize && reserve_tracking() && self.empty() {
            self.empty_since_ms = Some(reserve_now_ms());
        }
    }

    fn note_trim(&self, kind: usize) {
        if kind == Kind::Upload as usize {
            if let Some(born) = self.empty_since_ms {
                reserve_v30::reserve_trimmed(reserve_now_ms(), born, HEAP);
            }
        }
    }
}

/// A heap's free pieces, apart from the heap (no device needed to test them).
struct Free {
    /// Offset to length, none touching another.
    pieces: BTreeMap<u64, u64>,
    /// Their bytes.
    bytes: u64,
}

impl Free {
    /// A new heap of `size` bytes whose first piece, `len` bytes at 0, is taken.
    fn first_taken(size: u64, len: u64) -> Free {
        let mut pieces = BTreeMap::new();
        if size > len {
            pieces.insert(len, size - len);
        }
        Free {
            pieces,
            bytes: size - len,
        }
    }

    /// The first suitable free piece (RC4), or best fit when explicitly enabled.
    fn fit(&self, len: u64) -> Option<(u64, u64)> {
        self.fit_policy(len, crate::perf_flags::heap_tuning())
    }

    // Existence checks never need the tightest hole or its address.
    fn has_fit(&self, len: u64) -> bool {
        self.bytes >= len && self.pieces.values().any(|&n| n >= len)
    }

    fn fit_policy(&self, len: u64, best_fit: bool) -> Option<(u64, u64)> {
        self.fit_policy_counted::<false>(len, best_fit, &mut SearchWork::default())
    }

    fn fit_policy_counted<const COUNT: bool>(&self, len: u64, best_fit: bool, work: &mut SearchWork) -> Option<(u64, u64)> {
        let mut pieces = self.pieces.iter().inspect(|_| {
            if COUNT { work.holes += 1; }
        });
        let piece = if best_fit {
            pieces.filter(|&(_, &n)| n >= len).min_by_key(|&(_, &n)| n)
        } else {
            pieces.find(|&(_, &n)| n >= len)
        };
        piece.map(|(&at, &n)| (at, n))
    }

    // Same first/best-fit choice, including the first offset on ties.
    // An exact-size hole is already optimal; no reason to scan the rest.
    fn fit_fast(&self, len: u64, best_fit: bool) -> Option<(u64, u64)> {
        self.fit_fast_counted::<false>(len, best_fit, &mut SearchWork::default())
    }

    fn fit_fast_counted<const COUNT: bool>(&self, len: u64, best_fit: bool, work: &mut SearchWork) -> Option<(u64, u64)> {
        if self.bytes < len { return None; }
        let mut best: Option<(u64, u64)> = None;
        for (&at, &n) in &self.pieces {
            if COUNT { work.holes += 1; }
            if n < len { continue; }
            if !best_fit || n == len { return Some((at, n)); }
            if best.is_none_or(|(_, size)| n < size) {
                best = Some((at, n));
            }
        }
        best
    }

    /// `len` bytes taken from the front of the free piece of `n` at `at` ([`Free::fit`]'s).
    fn take(&mut self, at: u64, n: u64, len: u64) {
        self.pieces.remove(&at);
        if n > len {
            self.pieces.insert(at + len, n - len);
        }
        self.bytes -= len;
    }

    /// A piece free again: joined with the free pieces beside it.
    fn give_back(&mut self, mut at: u64, mut len: u64) {
        self.bytes += len;
        if let Some((&before, &n)) = self.pieces.range(..at).next_back()
            && before + n == at
        {
            self.pieces.remove(&before);
            at = before;
            len += n;
        }
        if let Some(&n) = self.pieces.get(&(at + len)) {
            self.pieces.remove(&(at + len));
            len += n;
        }
        self.pieces.insert(at, len);
    }

    /// Every piece of a heap of `size` bytes is free.
    fn empty(&self, size: u64) -> bool {
        self.bytes == size
    }
}

// Skip heaps which cannot fit, or cannot beat the fullest fitting heap
// already found. Input is in stable slot order, preserving tie behavior.
fn fullest_fit_fast<'a>(
    heaps: impl Iterator<Item = (usize, &'a Free)>,
    len: u64,
    best_fit: bool,
) -> Option<(u64, usize, u64, u64)> {
    fullest_fit_fast_counted::<false>(heaps, len, best_fit, &mut SearchWork::default())
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct SearchWork {
    heaps: u64,
    holes: u64,
}

type SearchChoice = Option<(u64, usize, u64, u64)>;

fn fullest_fit_fast_counted<'a, const COUNT: bool>(
    heaps: impl Iterator<Item = (usize, &'a Free)>,
    len: u64,
    best_fit: bool,
    work: &mut SearchWork,
) -> SearchChoice {
    let mut best: Option<(u64, usize, u64, u64)> = None;
    for (i, free) in heaps {
        if COUNT { work.heaps += 1; }
        if free.bytes < len || best.is_some_and(|(bytes, ..)| free.bytes >= bytes) {
            continue;
        }
        let fit = if COUNT {
            free.fit_fast_counted::<true>(len, best_fit, work)
        } else {
            free.fit_fast(len, best_fit)
        };
        if let Some((at, n)) = fit {
            best = Some((free.bytes, i, at, n));
            if free.bytes == len { break; }
        }
    }
    best
}

// Same stable slot order and hole-selection rule as the V2.8 probe.
fn fullest_fit_legacy<'a, const COUNT: bool>(
    heaps: impl Iterator<Item = (usize, &'a Free)>,
    len: u64,
    best_fit: bool,
    work: &mut SearchWork,
) -> SearchChoice {
    heaps.filter_map(|(i, free)| {
        if COUNT { work.heaps += 1; }
        let (at, n) = free.fit_policy_counted::<COUNT>(len, best_fit, work)?;
        Some((free.bytes, i, at, n))
    }).min_by_key(|&(free, ..)| free)
}

#[path = "heap_search_diag.rs"]
mod search_diag;
#[path = "heap_pool_lock.rs"]
mod pool_lock;
#[path = "heap_trace.rs"]
pub(crate) mod trace;
#[path = "heap_reserve_v30.rs"]
pub(crate) mod reserve_v30;

pub(crate) fn reserve_now_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis().min(u128::from(u64::MAX)) as u64
}

fn reserve_tracking() -> bool {
    crate::perf_flags::heap_v30_adaptive() || crate::perf_flags::heap_v30_diag()
}

// Only evidence from the existing standby worker/texture arena consumption.
// The flag is initialized outside the pool lock.
static PREDICTED_DEMAND_MS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note_predicted_demand() {
    PREDICTED_DEMAND_MS.store(reserve_now_ms().saturating_add(1), Ordering::Relaxed);
}

fn predicted_demand(now: u64) -> bool {
    let stamp = PREDICTED_DEMAND_MS.load(Ordering::Relaxed);
    stamp != 0 && now.saturating_sub(stamp - 1) <= 2000
}

#[derive(Default)]
struct Pool {
    /// By number; `None`: released, the number free for the next heap made.
    heaps: Vec<Option<Heap>>,
    /// Said once: no more heaps of this kind can be made.
    refused: bool,
    /// Optional second empty upload heap, enabled by the periodic RAM sample.
    keep_extra_empty: bool,
    /// One speculative empty heap being made, counted against the spare cap.
    precreate_reserved: bool,
}
// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Pool {}

static POOLS: Mutex<[Pool; 4]> = Mutex::new([
    Pool { heaps: Vec::new(), refused: false, keep_extra_empty: false, precreate_reserved: false },
    Pool { heaps: Vec::new(), refused: false, keep_extra_empty: false, precreate_reserved: false },
    Pool { heaps: Vec::new(), refused: false, keep_extra_empty: false, precreate_reserved: false },
    Pool { heaps: Vec::new(), refused: false, keep_extra_empty: false, precreate_reserved: false },
]);

/// Buffers placed, buffers given back, pieces lost (a buffer that took no
/// private data), heaps released.
static COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

// Mandatory upload growth misses take this gate; optional precreation only
// tries it. Never acquire it with POOLS held; existing allocations, piece
// returns and trimming do not take it.
static UPLOAD_GROWTH: Mutex<()> = Mutex::new(());
// In the opt-in experiment the optional creator may release the mandatory
// gate after reserving capacity. It retains this independent gate and the
// reservation until installation or discard, bounding concurrency to 1+1.
static OPTIONAL_GROWTH: Mutex<()> = Mutex::new(());
static MANDATORY_PENDING: AtomicU32 = AtomicU32::new(0);
static OPTIONAL_IN_FLIGHT: AtomicU32 = AtomicU32::new(0);
// Deferred optional starts, mandatory overlap, redundant mandatory makes,
// failed mandatory makes recovered from capacity that appeared meanwhile.
static PRIORITY_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

// V3.1 diagnostics are independent of priority scheduling. Measure the same
// slow requests and driver calls with priority enabled and disabled.
struct GrowthLatency {
    count: AtomicU64,
    total_us: AtomicU64,
    max_us: AtomicU64,
    // Upper bounds in microseconds, plus a final overflow bucket.
    buckets: [AtomicU64; 8],
}

impl GrowthLatency {
    const fn new() -> Self {
        Self {
            count: AtomicU64::new(0),
            total_us: AtomicU64::new(0),
            max_us: AtomicU64::new(0),
            buckets: [const { AtomicU64::new(0) }; 8],
        }
    }

    fn record(&self, us: u64) {
        let bucket = [100, 500, 1000, 2000, 5000, 10000, 50000]
            .iter().position(|&bound| us <= bound).unwrap_or(7);
        self.buckets[bucket].fetch_add(1, Ordering::Relaxed);
        self.total_us.fetch_add(us, Ordering::Relaxed);
        self.max_us.fetch_max(us, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
    }

    fn report(&self, operation: &str) {
        tracing::info!(
            operation,
            count = self.count.load(Ordering::Relaxed),
            total_us = self.total_us.load(Ordering::Relaxed),
            max_us = self.max_us.load(Ordering::Relaxed),
            buckets_us_100_500_1000_2000_5000_10000_50000_over =
                ?self.buckets.each_ref().map(|n| n.load(Ordering::Relaxed)),
            "heap V3.1 growth latency cumulative"
        );
    }
}

static V31_REQUEST_LATENCY: [GrowthLatency; 2] = [const { GrowthLatency::new() }; 2];
static V31_DRIVER_LATENCY: [GrowthLatency; 2] = [const { GrowthLatency::new() }; 2];
static V31_DRIVER_ACTIVE: AtomicU32 = AtomicU32::new(0);
static V31_DRIVER_PEAK: AtomicU32 = AtomicU32::new(0);
static V31_DRIVER_OVERLAP: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static V31_OPTIONAL_AVOIDED: AtomicU64 = AtomicU64::new(0);
static V31_OPTIONAL_REDUNDANT: AtomicU64 = AtomicU64::new(0);

fn growth_elapsed_us(start: std::time::Instant) -> u64 {
    start.elapsed().as_micros().min(u128::from(u64::MAX)) as u64
}

// Counts overlapping CreateHeap calls in this allocator, not concurrency
// inside the driver. Its implementation can still serialize these calls.
struct DriverActivity<'a> {
    active: &'a AtomicU32,
    latency: &'a GrowthLatency,
    started: std::time::Instant,
}

impl<'a> DriverActivity<'a> {
    fn begin(active: &'a AtomicU32, peak: &AtomicU32, overlap: &[AtomicU64; 2],
        latency: &'a [GrowthLatency; 2], optional: bool) -> Self {
        let role = usize::from(optional);
        let previous = active.fetch_add(1, Ordering::SeqCst);
        peak.fetch_max(previous + 1, Ordering::Relaxed);
        if previous != 0 { overlap[role].fetch_add(1, Ordering::Relaxed); }
        Self { active, latency: &latency[role], started: std::time::Instant::now() }
    }
}

impl Drop for DriverActivity<'_> {
    fn drop(&mut self) {
        let us = growth_elapsed_us(self.started);
        self.active.fetch_sub(1, Ordering::SeqCst);
        self.latency.record(us);
    }
}
// Logical placed Upload bytes, including reservations before resource
// creation. This is not the physical working set or committed fallback.
static UPLOAD_LIVE: AtomicU64 = AtomicU64::new(0);
static UPLOAD_PEAK: AtomicU64 = AtomicU64::new(0);

fn upload_taken(kind: Kind, len: u64) {
    if kind == Kind::Upload && crate::perf_flags::heap_arena_diag() {
        let live = UPLOAD_LIVE.fetch_add(len, Ordering::Relaxed) + len;
        UPLOAD_PEAK.fetch_max(live, Ordering::Relaxed);
    }
}

struct PendingMandatory<'a>(Option<&'a AtomicU32>);
impl<'a> PendingMandatory<'a> {
    fn new(counter: &'a AtomicU32, enabled: bool) -> Self {
        if enabled {
            counter.fetch_add(1, Ordering::SeqCst);
            Self(Some(counter))
        } else { Self(None) }
    }
}
impl Drop for PendingMandatory<'_> {
    fn drop(&mut self) {
        if let Some(counter) = self.0 { counter.fetch_sub(1, Ordering::SeqCst); }
    }
}

fn priority_ram_ok(available: Option<u64>, before: bool, priority: bool) -> bool {
    if !priority { return precreate_ram_ok(available, before); }
    let floor = EXTRA_UPLOAD_RAM_FLOOR + (if before { HEAP } else { 0 }) + HEAP;
    available.is_some_and(|bytes| bytes >= floor)
}

fn optional_deferred(priority: bool) -> bool {
    if priority && MANDATORY_PENDING.load(Ordering::SeqCst) != 0 {
        PRIORITY_STATS[0].fetch_add(1, Ordering::Relaxed);
        true
    } else { false }
}

// Best-effort owner at the instant a waiter first encounters contention,
// not a claim that the same thread held the gate throughout the wait.
static GROWTH_OWNER: AtomicU64 = AtomicU64::new(0);
static GROWTH_WAIT_BY_OWNER: [[AtomicU64; 3]; 3] =
    [const { [const { AtomicU64::new(0) }; 3] }; 3];
static GROWTH_LOG_BUDGET: AtomicU32 = AtomicU32::new(16);

struct GrowthGuard<'a> {
    guard: Option<std::sync::MutexGuard<'a, ()>>,
    tracking: bool,
    waited: Option<(u64, u64, u32)>,
}

impl<'a> GrowthGuard<'a> {
    fn new(guard: std::sync::MutexGuard<'a, ()>, tracking: bool, optional: bool, waited: Option<(u64, u64, u32)>) -> Self {
        if tracking {
            // SAFETY: reads the current thread identifier.
            let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
            let role = if optional { 2u64 } else { 1u64 };
            GROWTH_OWNER.store((role << 32) | u64::from(tid), Ordering::Release);
        }
        Self { guard: Some(guard), tracking, waited }
    }
}

impl Drop for GrowthGuard<'_> {
    fn drop(&mut self) {
        if self.tracking { GROWTH_OWNER.store(0, Ordering::Release); }
        drop(self.guard.take());
        if let Some((owner, us, waiter)) = self.waited {
            let role = ((owner >> 32) as usize).min(2);
            let s = &GROWTH_WAIT_BY_OWNER[role];
            s[0].fetch_add(1, Ordering::Relaxed);
            s[1].fetch_add(us, Ordering::Relaxed);
            s[2].fetch_max(us, Ordering::Relaxed);
            if us >= 2000 && GROWTH_LOG_BUDGET.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1)).is_ok() {
                tracing::info!(initial_owner_role = role, initial_owner_thread = owner as u32,
                    waiter_thread = waiter, wait_us = us, "heap growth gate contention");
            }
        }
    }
}

#[derive(Default)]
struct GrowthStats {
    misses: AtomicU64,
    contended: AtomicU64,
    wait_us: AtomicU64,
    max_wait_us: AtomicU64,
    recheck_hits: AtomicU64,
    recheck_refused: AtomicU64,
    creates: AtomicU64,
    failed: AtomicU64,
}

static UPLOAD_GROWTH_STATS: GrowthStats = GrowthStats {
    misses: AtomicU64::new(0),
    contended: AtomicU64::new(0),
    wait_us: AtomicU64::new(0),
    max_wait_us: AtomicU64::new(0),
    recheck_hits: AtomicU64::new(0),
    recheck_refused: AtomicU64::new(0),
    creates: AtomicU64::new(0),
    failed: AtomicU64::new(0),
};

// Cumulative: actual CreateHeap attempts, installs, successful makes discarded,
// driver failures, busy gate, refused, RAM pressure, cap, and already fit.
static PRECREATE_STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
const PRE_ATTEMPT: usize = 0;
const PRE_INSTALLED: usize = 1;
const PRE_DISCARDED: usize = 2;
const PRE_FAILED: usize = 3;
const PRE_BUSY: usize = 4;
const PRE_REFUSED: usize = 5;
const PRE_PRESSURE: usize = 6;
const PRE_CAP: usize = 7;
const PRE_FIT: usize = 8;

fn pre_count(index: usize) {
    PRECREATE_STATS[index].fetch_add(1, Ordering::Relaxed);
}

/// Cumulative bounded counters, read without the growth or pool locks.
pub(crate) fn report_upload_growth() {
    search_diag::report();
    pool_lock::report();
    trace::report();
    if reserve_tracking() { reserve_v30::report(); }
    if crate::perf_flags::heap_arena_diag() {
        tracing::info!(live_placed_bytes = UPLOAD_LIVE.load(Ordering::Relaxed),
            peak_placed_bytes = UPLOAD_PEAK.load(Ordering::Relaxed), "heap upload piece capacity cumulative");
    }
    if crate::perf_flags::heap_lock_diag() {
        GROWTH_LOG_BUDGET.store(16, Ordering::Relaxed);
        for (role, s) in GROWTH_WAIT_BY_OWNER.iter().enumerate() {
            let [waits, wait_us, max_wait_us] = s.each_ref().map(|n| n.load(Ordering::Relaxed));
            if waits != 0 {
                tracing::info!(initial_owner_role = role, waits, wait_us, max_wait_us,
                    "heap growth gate owner cumulative");
            }
        }
    }
    if crate::perf_flags::heap_priority_growth() || crate::perf_flags::heap_v30_predict() {
        let [deferred, mandatory_overlap, redundant_makes, failure_reused, failure_not_latched] =
            PRIORITY_STATS.each_ref().map(|n| n.load(Ordering::Relaxed));
        tracing::info!(deferred, mandatory_overlap, redundant_makes, failure_reused, failure_not_latched,
            "heap priority growth cumulative");
    }
    if crate::perf_flags::heap_v31_growth_diag() {
        V31_REQUEST_LATENCY[0].report("upload piece request: growth miss, no piece");
        V31_REQUEST_LATENCY[1].report("upload piece request: growth miss, piece returned");
        V31_DRIVER_LATENCY[0].report("upload CreateHeap: mandatory");
        V31_DRIVER_LATENCY[1].report("upload CreateHeap: optional");
        let [mandatory_overlap, optional_overlap] =
            V31_DRIVER_OVERLAP.each_ref().map(|n| n.load(Ordering::Relaxed));
        tracing::info!(
            active = V31_DRIVER_ACTIVE.load(Ordering::Relaxed),
            peak = V31_DRIVER_PEAK.load(Ordering::Relaxed),
            mandatory_overlap, optional_overlap,
            optional_avoided = V31_OPTIONAL_AVOIDED.load(Ordering::Relaxed),
            optional_redundant_bytes = V31_OPTIONAL_REDUNDANT.load(Ordering::Relaxed).saturating_mul(HEAP),
            optional_discarded_bytes = PRECREATE_STATS[PRE_DISCARDED].load(Ordering::Relaxed).saturating_mul(HEAP),
            mandatory_redundant_bytes = PRIORITY_STATS[2].load(Ordering::Relaxed).saturating_mul(HEAP),
            "heap V3.1 growth concurrency and redundancy cumulative"
        );
    }
    if !crate::perf_flags::heap_v28() { return; }
    let s = &UPLOAD_GROWTH_STATS;
    tracing::info!(
        misses = s.misses.load(Ordering::Relaxed),
        contended = s.contended.load(Ordering::Relaxed),
        wait_us = s.wait_us.load(Ordering::Relaxed),
        max_wait_us = s.max_wait_us.load(Ordering::Relaxed),
        recheck_hits = s.recheck_hits.load(Ordering::Relaxed),
        recheck_refused = s.recheck_refused.load(Ordering::Relaxed),
        creates = s.creates.load(Ordering::Relaxed),
        failed = s.failed.load(Ordering::Relaxed),
        "heap V2.8: upload growth cumulative"
    );
    if crate::perf_flags::heap_v28_precreate() {
        let [attempted, installed, discarded, failed, busy, refused, pressure, cap, already_fit] =
            PRECREATE_STATS.each_ref().map(|n| n.load(Ordering::Relaxed));
        tracing::info!(
            attempted, installed, discarded, failed, busy, refused, pressure, cap, already_fit,
            "heap V2.8: optional upload heap precreation cumulative"
        );
    }
}

enum Probe<T> {
    Fit(T),
    Refused,
    Miss,
}

enum GrowthPermit<'a, T> {
    Fit(T),
    Refused,
    Create(GrowthGuard<'a>),
}

/// A slow-path caller rechecks after acquiring the gate. The creator must
/// publish its reserved piece before returning; the gate is then dropped
/// before its caller places/maps a resource.
fn singleflight<'a, T>(
    gate: &'a Mutex<()>,
    stats: &GrowthStats,
    probe: impl FnOnce() -> Probe<T>,
) -> GrowthPermit<'a, T> {
    stats.misses.fetch_add(1, Ordering::Relaxed);
    let tracking = std::ptr::eq(stats, &UPLOAD_GROWTH_STATS) && crate::perf_flags::heap_lock_diag();
    let mut waited = None;
    let guard = match gate.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            stats.contended.fetch_add(1, Ordering::Relaxed);
            let owner = if tracking { GROWTH_OWNER.load(Ordering::Acquire) } else { 0 };
            let began = std::time::Instant::now();
            let _diag = crate::stream_diag::Scope::new("heaps.upload_growth_wait");
            let guard = gate.lock().unwrap_or_else(|e| e.into_inner());
            let us = began.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
            stats.wait_us.fetch_add(us, Ordering::Relaxed);
            stats.max_wait_us.fetch_max(us, Ordering::Relaxed);
            trace::wait(us.saturating_mul(1000));
            if tracking {
                // SAFETY: current thread identifier.
                let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
                waited = Some((owner, us, tid));
            }
            guard
        }
    };
    let guard = GrowthGuard::new(guard, tracking, false, waited);
    match probe() {
        Probe::Fit(piece) => {
            stats.recheck_hits.fetch_add(1, Ordering::Relaxed);
            GrowthPermit::Fit(piece)
        }
        Probe::Refused => {
            stats.recheck_refused.fetch_add(1, Ordering::Relaxed);
            GrowthPermit::Refused
        }
        Probe::Miss => {
            stats.creates.fetch_add(1, Ordering::Relaxed);
            GrowthPermit::Create(guard)
        }
    }
}

fn measured_pool(kind: usize, op: pool_lock::Op) -> pool_lock::Guard {
    let wait = (kind == Kind::Upload as usize).then(|| crate::stream_diag::Scope::new("heaps.upload_pools_wait"));
    let guard = pool_lock::lock(kind, op);
    drop(wait);
    guard
}

const EXTRA_UPLOAD_RAM_FLOOR: u64 = 2 << 30;

fn extra_upload_spare(available: Option<u64>) -> bool {
    available.is_some_and(|bytes| bytes >= EXTRA_UPLOAD_RAM_FLOOR)
}

fn empty_limit(kind: usize, keep_extra: bool, over_target: bool) -> usize {
    if over_target && kind == Kind::Card as usize {
        0
    } else if kind == Kind::Upload as usize && keep_extra {
        2
    } else {
        1
    }
}

const UPLOAD_EMPTY_CAP: usize = 2;

fn retained_empty_limit(limit: usize, reserved: bool) -> usize {
    // On low RAM the legacy one-spare limit is already at most this value.
    limit.min(UPLOAD_EMPTY_CAP - usize::from(reserved))
}

fn precreate_ram_ok(available: Option<u64>, before: bool) -> bool {
    let floor = EXTRA_UPLOAD_RAM_FLOOR + if before { HEAP } else { 0 };
    available.is_some_and(|bytes| bytes >= floor)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrecreateDecision {
    Fit,
    Refused,
    Cap,
    Make,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PriorityFailure {
    Deferred,
    AlreadyRefused,
    RefusedNow,
}

fn precreate_decision(fit: bool, refused: bool, empty: usize, limit: usize, reserved: bool) -> PrecreateDecision {
    if fit {
        PrecreateDecision::Fit
    } else if refused {
        PrecreateDecision::Refused
    } else if reserved || empty >= limit.min(UPLOAD_EMPTY_CAP) {
        PrecreateDecision::Cap
    } else {
        PrecreateDecision::Make
    }
}

impl Pool {
    // Called with the same pool lock that protects reservation publication.
    fn priority_failure(&mut self) -> PriorityFailure {
        if self.precreate_reserved {
            PriorityFailure::Deferred
        } else if self.refused {
            PriorityFailure::AlreadyRefused
        } else {
            self.refused = true;
            PriorityFailure::RefusedNow
        }
    }

    fn precreate_decision(&self, len: u64, reserved: bool) -> PrecreateDecision {
        let fast_exists = crate::perf_flags::heap_fast_exists();
        let fit = self.heaps.iter().flatten().any(|h| {
            if fast_exists { h.free.has_fit(len) } else { h.free.fit(len).is_some() }
        });
        let empty = self.heaps.iter().flatten().filter(|h| h.empty()).count();
        precreate_decision(fit, self.refused, empty,
            empty_limit(Kind::Upload as usize, self.keep_extra_empty, false), reserved)
    }

    fn install(&mut self, made: Heap) -> usize {
        match self.heaps.iter().position(Option::is_none) {
            Some(i) => {
                self.heaps[i] = Some(made);
                i
            }
            None => {
                self.heaps.push(Some(made));
                self.heaps.len() - 1
            }
        }
    }
}

/// Reservation is set under POOLS before the driver call; returns/trim see
/// it until the new heap is installed or discarded outside POOLS. Dropping
/// it on failure/unwind leaves the mandatory allocator usable.
struct PrecreateReservation(bool);

impl PrecreateReservation {
    fn complete(&mut self, pool: &mut Pool) {
        debug_assert!(self.0 && pool.precreate_reserved);
        pool.precreate_reserved = false;
        trace::event(trace::Event::ReserveEnd,1,1,0,0,0);
        self.0 = false;
    }
}

impl Drop for PrecreateReservation {
    fn drop(&mut self) {
        if self.0 {
            let mut pool=pool_lock::lock(Kind::Upload as usize, pool_lock::Op::ReleaseReservation);
            pool.precreate_reserved = false;
            trace::event(trace::Event::ReserveEnd,1,0,0,0,0);
        }
    }
}

fn try_precreate_gate(gate: &Mutex<()>) -> Option<std::sync::MutexGuard<'_, ()>> {
    match gate.try_lock() {
        Ok(guard) => Some(guard),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// Remove only completely empty slots beyond the spare limit. Live slots
/// and their indices are untouched. The caller drops returned heaps unlocked.
fn trim_spares<T>(slots: &mut [Option<T>], keep: usize, empty: impl Fn(&T) -> bool) -> Vec<T> {
    slots.iter_mut().filter(|h| h.as_ref().is_some_and(&empty))
        .skip(keep).filter_map(Option::take).collect()
}

/// A piece of `len` bytes of a heap of `kind`: the heap, its number and the
/// offset. Taken from the fullest heap with a free piece that long (module
/// comment, "Heaps go back"), first fit within it; a heap is made when none
/// has room.
///
/// `POOLS` protects the table only: the heap is made with no pool lock held, so
/// that a creation (a driver call of 128 MiB) never holds up the buffers the
/// host gives back ([`put_back`]) or another take that finds room. The made
/// heap is then installed under the lock, in a free number looked for again
/// (one may have been released meanwhile), with its first piece cut from it.
/// A heap is in `POOLS` only once installed, so nothing cuts from it or
/// releases it before. V2.8 serializes mandatory upload growth and rechecks
/// room under POOLS, while other kinds and V2.7 keep the previous behavior.
#[track_caller]
fn take(device: &ID3D12Device, kind: Kind, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    take_with_growth(device, kind, len, true)
}

#[track_caller]
fn take_with_growth(device: &ID3D12Device, kind: Kind, len: u64, grow: bool) -> Option<(ID3D12Heap, usize, u64)> {
    // Start before the initial probe; record only actual growth misses.
    let started = (grow && kind == Kind::Upload && crate::perf_flags::heap_v31_growth_diag())
        .then(std::time::Instant::now);
    // Resolve diagnostics/policy flags before the first pool acquisition.
    if kind == Kind::Upload && reserve_tracking() { let _ = reserve_now_ms(); }
    match probe_piece(kind, len) {
        Probe::Fit(piece) => return Some(piece),
        Probe::Refused => return None,
        Probe::Miss if !grow => return None,
        Probe::Miss => {}
    }
    let result = if kind == Kind::Upload && crate::perf_flags::heap_v28() {
        let _pending = PendingMandatory::new(&MANDATORY_PENDING, crate::perf_flags::heap_priority_growth()
            || crate::perf_flags::heap_v30_predict());
        match singleflight(
            &UPLOAD_GROWTH,
            &UPLOAD_GROWTH_STATS,
            || probe_piece_inner(kind, len, false),
        ) {
            GrowthPermit::Fit(piece) => Some(piece),
            GrowthPermit::Refused => None,
            GrowthPermit::Create(guard) => {
                let made = create_heap_piece(device, kind, len);
                drop(guard);
                if made.is_none() {
                    UPLOAD_GROWTH_STATS.failed.fetch_add(1, Ordering::Relaxed);
                }
                made
            }
        }
    } else {
        create_heap_piece(device, kind, len)
    };
    if let Some(started) = started {
        V31_REQUEST_LATENCY[usize::from(result.is_some())].record(growth_elapsed_us(started));
    }
    result
}

#[inline]
fn choose_piece(pool: &Pool, len: u64, fast_fit: bool) -> SearchChoice {
    if fast_fit {
        fullest_fit_fast(
            pool.heaps.iter().enumerate().filter_map(|(i, h)| Some((i, &h.as_ref()?.free))),
            len,
            crate::perf_flags::heap_tuning(),
        )
    } else { pool
        .heaps
        .iter()
        .enumerate()
        .filter_map(|(i, h)| {
            let h = h.as_ref()?;
            let (at, n) = h.free.fit(len)?;
            Some((h.free.bytes, i, at, n))
        })
        .min_by_key(|&(free, ..)| free) }
}

fn probe_piece(kind: Kind, len: u64) -> Probe<(ID3D12Heap, usize, u64)> {
    probe_piece_inner(kind, len, true)
}

fn probe_piece_inner(kind: Kind, len: u64, allow_sample: bool) -> Probe<(ID3D12Heap, usize, u64)> {
    let fast_fit = crate::perf_flags::heap_v29_fast_fit();
    let sample = if allow_sample { search_diag::sample(kind) } else { None };
    // Allocate scratch only on sampled requests and before taking a pool lock.
    let mut snapshot = sample.map(|_| search_diag::Snapshot::new());
    let wait = sample.map(|_| std::time::Instant::now());
    let mut pool = measured_pool(kind as usize, pool_lock::Op::Probe);
    let wait_ns = wait.map(|at| search_diag::ns(at.elapsed())).unwrap_or(0);
    let capture_ns = snapshot.as_mut().map_or(0, |snapshot| {
        let start = std::time::Instant::now();
        snapshot.capture(&pool);
        search_diag::ns(start.elapsed())
    });
    // The real search is authoritative and runs exactly once under the lock.
    let fullest = choose_piece(&pool, len, fast_fit);
    let outcome = if fullest.is_some() { 1 } else if pool.refused { 2 } else { 0 };
    let (heap_id, offset) = fullest.map_or((0,0), |(_, i, at, _)| (trace::heap_id(kind as usize,i),at));
    trace::event(trace::Event::Probe,kind as u64,len,outcome,heap_id,offset);
    let result = if let Some((_, i, at, n)) = fullest
        && let Some(h) = pool.heaps[i].as_mut()
    {
        h.note_reuse(kind);
        h.free.take(at, n, len);
        trace::event(trace::Event::Alloc,heap_id,at,len,trace::current_id(),0);
        upload_taken(kind, len);
        Probe::Fit((h.heap.clone(), i, at))
    } else if pool.refused {
        Probe::Refused
    } else {
        trace::miss();
        Probe::Miss
    };
    drop(pool);
    // Never replay during the singleflight recheck, which owns the growth gate.
    if let (Some(order), Some(snapshot)) = (sample, snapshot) {
        let measured = search_diag::compare_snapshot(snapshot, len, order, fast_fit, fullest, wait_ns, capture_ns);
        search_diag::record(kind, order, measured);
    }
    result
}

#[track_caller]
fn create_heap_piece(device: &ID3D12Device, kind: Kind, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    let priority = kind == Kind::Upload && crate::perf_flags::heap_priority_growth();
    if priority && OPTIONAL_IN_FLIGHT.load(Ordering::SeqCst) != 0 {
        PRIORITY_STATS[1].fetch_add(1, Ordering::Relaxed);
    }
    let mut created = make_heap(device, kind);
    // A speculative make may have published capacity during the mandatory
    // driver call. Reuse it instead of installing an unnecessary heap.
    if priority {
        let (result, reused, warn) = {
            let mut pool = measured_pool(kind as usize, pool_lock::Op::Install);
            let choice = choose_piece(&pool, len, crate::perf_flags::heap_v29_fast_fit());
            // Record the actual post-driver recheck before any allocation or
            // refusal changes the state. Replay can verify the exact fit.
            let outcome = if choice.is_some() { 1 } else if pool.refused { 2 } else { 0 };
            let (heap_id, offset) = choice.map_or((0, 0), |(_, i, at, _)| (trace::heap_id(kind as usize, i), at));
            trace::event(trace::Event::Probe, kind as u64, len, outcome, heap_id, offset);
            if outcome == 0 { trace::miss(); }
            if let Some((_, i, at, n)) = choice
                && let Some(h) = pool.heaps[i].as_mut()
            {
                h.note_reuse(kind);
                h.free.take(at, n, len);
                trace::event(trace::Event::Alloc,trace::heap_id(kind as usize,i),at,len,trace::current_id(),0);
                upload_taken(kind, len);
                (Some((h.heap.clone(), i, at)), true, false)
            } else if let Some(heap) = created.take() {
                let number = pool.install(Heap { heap: heap.clone(), free: Free::first_taken(HEAP, len), empty_since_ms: None });
                trace::event(trace::Event::HeapInstall,trace::heap_id(kind as usize,number),HEAP,kind as u64,0,0);
                trace::event(trace::Event::Alloc,trace::heap_id(kind as usize,number),0,len,trace::current_id(),1);
                upload_taken(kind, len);
                (Some((heap, number, 0)), false, false)
            } else {
                // A failed mandatory create must not permanently refuse the
                // pool while a reserved optional heap may still be published,
                // including the interval before its driver call.
                let failure = pool.priority_failure();
                if failure == PriorityFailure::Deferred {
                    PRIORITY_STATS[4].fetch_add(1, Ordering::Relaxed);
                }
                let warn = failure == PriorityFailure::RefusedNow;
                if warn { trace::event(trace::Event::Refused,kind as u64,0,0,0,0); }
                (None, false, warn)
            }
        };
        // The fit decision and installation/refusal above are atomic with
        // respect to optional publication. Never release a driver heap locked.
        if warn {
            tracing::warn!(kind = kind as usize, "no heap for placed buffers: buffers of this kind are committed from now on");
        }
        if reused {
            if let Some(heap) = created {
                PRIORITY_STATS[2].fetch_add(1, Ordering::Relaxed);
                crate::hostmem::heap_of_pieces_gone(kind.place(), HEAP);
                COUNT[3].fetch_add(1, Ordering::Relaxed);
                let _diag = crate::stream_diag::Scope::new("heaps.upload_release_redundant");
                drop(heap);
            } else {
                PRIORITY_STATS[3].fetch_add(1, Ordering::Relaxed);
            }
        }
        return result;
    }
    let Some(heap) = created else {
        let warn = {
            let mut pool = measured_pool(kind as usize, pool_lock::Op::Install);
            let warn = !pool.refused;
            pool.refused = true;
            if warn { trace::event(trace::Event::Refused,kind as u64,0,0,0,0); }
            warn
        };
        if warn {
            tracing::warn!(kind = kind as usize, "no heap for placed buffers: buffers of this kind are committed from now on");
        }
        return None;
    };
    let made = Heap {
        heap: heap.clone(),
        free: Free::first_taken(HEAP, len),
        empty_since_ms: None,
    };
    let number = {
        let mut pool = measured_pool(kind as usize, pool_lock::Op::Install);
        let number = pool.install(made);
        trace::event(trace::Event::HeapInstall,trace::heap_id(kind as usize,number),HEAP,kind as u64,0,0);
        trace::event(trace::Event::Alloc,trace::heap_id(kind as usize,number),0,len,trace::current_id(),1);
        upload_taken(kind, len);
        number
    };
    Some((heap, number, 0))
}

/// Driver creation, accounting and residency are shared by mandatory and
/// optional paths. Only the mandatory caller can set the refusal latch.
#[track_caller]
fn make_heap(device: &ID3D12Device, kind: Kind) -> Option<ID3D12Heap> {
    make_heap_with_origin(device, kind, false)
}

#[track_caller]
fn make_heap_with_origin(device: &ID3D12Device, kind: Kind, optional: bool) -> Option<ID3D12Heap> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: HEAP,
        Properties: match kind {
            Kind::Card => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Kind::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            Kind::ReadBack => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            Kind::Shared => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = {
        let _diag = (kind == Kind::Upload).then(|| crate::stream_diag::Scope::new("heaps.upload_create_heap"));
        let _origin = crate::perf_flags::heap_lock_diag().then(|| crate::stream_diag::Scope::new(
            if optional { "heaps.create_optional" } else { "heaps.create_mandatory" }
        ));
        let forecast = kind == Kind::Upload && (crate::perf_flags::heap_v30_predict() || crate::perf_flags::heap_v30_standby());
        let began = (crate::perf_flags::heap_search_diag() || crate::perf_flags::heap_lock_diag() || forecast).then(std::time::Instant::now);
        let driver_id = trace::id();
        trace::growth();
        trace::event(trace::Event::DriverBegin,driver_id,kind as u64,HEAP,u64::from(optional),trace::current_id());
        let activity = (kind == Kind::Upload && crate::perf_flags::heap_v31_growth_diag())
            .then(|| DriverActivity::begin(&V31_DRIVER_ACTIVE, &V31_DRIVER_PEAK, &V31_DRIVER_OVERLAP,
                &V31_DRIVER_LATENCY, optional));
        let result = unsafe { device.CreateHeap(&desc, &mut heap) };
        drop(activity);
        let ok = result.is_ok() && heap.is_some();
        trace::event(trace::Event::DriverEnd,driver_id,kind as u64,HEAP,u64::from(optional),u64::from(ok));
        if let Some(began) = began {
            let elapsed = began.elapsed();
            search_diag::driver_create(kind, optional, search_diag::ns(elapsed), ok);
            if forecast && ok {
                reserve_v30::observe_create(reserve_now_ms(),elapsed.as_millis().min(u128::from(u64::MAX)) as u64);
            }
        }
        result
    };
    let heap = made.ok().and(heap)?;
    crate::made::at("heap of placed buffers", HEAP);
    crate::hostmem::heap_of_pieces(kind.place(), HEAP);
    crate::residency::set_heap(
        device,
        &heap,
        if kind == Kind::Card { crate::residency::Priority::Critical } else { crate::residency::Priority::Low },
    );
    crate::host::name(&heap, || "a heap of placed buffers".into());
    Some(heap)
}

/// Gives a placed buffer's piece back ([`put_back`]), counted.
fn give(kind: usize, heap: usize, at: u64, len: u64) {
    put_back(kind, heap, at, len);
    COUNT[1].fetch_add(1, Ordering::Relaxed);
}

/// A piece free again: joined with the free pieces beside it. A heap it
/// leaves empty is released unless it is its kind's spare (module comment,
/// "Heaps go back").
fn put_back(kind: usize, heap: usize, at: u64, len: u64) {
    let over_target = crate::perf_flags::heap_tuning() && kind == Kind::Card as usize
        && crate::cardmem::figures().is_some_and(|f| f.used > f.target());
    let released = {
        let mut pool = measured_pool(kind, pool_lock::Op::Return);
        let Some(Some(h)) = pool.heaps.get_mut(heap) else { return };
        h.free.give_back(at, len);
        trace::event(trace::Event::Free,trace::heap_id(kind,heap),at,len,0,0);
        h.note_empty(kind);
        if kind == Kind::Upload as usize && crate::perf_flags::heap_arena_diag() {
            UPLOAD_LIVE.fetch_sub(len, Ordering::Relaxed);
        }
        let limit = retained_empty_limit(empty_limit(kind, pool.keep_extra_empty, over_target), pool.precreate_reserved);
        let other_empty = || pool.heaps.iter().enumerate()
            .filter(|(i, h)| *i != heap && h.as_ref().is_some_and(Heap::empty)).take(limit).count();
        if pool.heaps[heap].as_ref().is_some_and(Heap::empty) && other_empty() >= limit {
            let removed = pool.heaps[heap].take();
            if let Some(h) = &removed { h.note_trim(kind); }
            trace::event(trace::Event::HeapRemove,trace::heap_id(kind,heap),kind as u64,0,0,0);
            removed
        } else {
            None
        }
    };
    // Dropped outside the lock: the host's release of the heap.
    if let Some(h) = released {
        let place = if kind == Kind::Card as usize { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc };
        crate::hostmem::heap_of_pieces_gone(place, HEAP);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        let _diag = (kind == Kind::Upload as usize).then(|| crate::stream_diag::Scope::new("heaps.upload_release_heap"));
        drop(h);
    }
}

/// Periodically refresh the optional upload spare policy. Sample RAM before
/// taking POOLS and release only fully empty surplus heaps after unlocking.
/// A failed memory query conservatively restores the legacy one-spare rule.
fn trim_upload_spares() {
    if !crate::perf_flags::heap_v27() { return; }
    let available = crate::host::available_physical_ram();
    trace::event(trace::Event::Ram,available.unwrap_or(u64::MAX),0,0,0,0);
    let adaptive = crate::perf_flags::heap_v30_adaptive();
    let now = if adaptive { reserve_now_ms() } else { 0 };
    let (released, changed, kept_empty, keep_extra) = {
        let mut pool = pool_lock::lock(Kind::Upload as usize, pool_lock::Op::Trim);
        let keep_extra = if adaptive {
            reserve_v30::reserve_limit(reserve_v30::AdaptiveInput {
                available_ram: available, previous_limit: if pool.keep_extra_empty {2} else {1},
                recently_reused: reserve_v30::recently_reused(now), predicted_demand: predicted_demand(now),
            }) == 2
        } else { extra_upload_spare(available) };
        let changed = pool.keep_extra_empty != keep_extra;
        pool.keep_extra_empty = keep_extra;
        trace::event(trace::Event::ReserveLimit,1,if keep_extra {2}else{1},u64::from(pool.precreate_reserved),available.unwrap_or(u64::MAX),0);
        let limit = retained_empty_limit(empty_limit(Kind::Upload as usize, keep_extra, false), pool.precreate_reserved);
        let mut released = Vec::new();
        let mut retained = 0;
        for (i, slot) in pool.heaps.iter_mut().enumerate() {
            if !slot.as_ref().is_some_and(Heap::empty) { continue; }
            if retained < limit { retained += 1; continue; }
            if let Some(h) = slot.take() {
                h.note_trim(Kind::Upload as usize);
                trace::event(trace::Event::HeapRemove,trace::heap_id(Kind::Upload as usize,i),Kind::Upload as u64,0,0,0);
                released.push(h);
            }
        }
        let kept_empty = pool.heaps.iter().flatten().filter(|h| h.empty()).count();
        (released, changed, kept_empty, keep_extra)
    };
    if changed || kept_empty > 1 || !released.is_empty() {
        tracing::info!(
            keep_extra,
            kept_empty,
            available_mib = ?available.map(|bytes| bytes >> 20),
            released = released.len(),
            "heap V2.7: optional second empty upload heap (128 MiB)"
        );
    }
    for h in released {
        crate::hostmem::heap_of_pieces_gone(crate::hostmem::Place::Pc, HEAP);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        let _diag = crate::stream_diag::Scope::new("heaps.upload_release_heap");
        drop(h);
    }
}

/// Releases any completely empty card-buffer heaps (even the spare) while VRAM
/// use is above the layer's target.
pub(crate) fn trim_empty() {
    trim_upload_spares();
    if !crate::perf_flags::heap_tuning() { return; }
    if !crate::cardmem::figures().is_some_and(|f| f.used > f.target()) {
        return;
    }
    let released: Vec<Heap> = {
        let mut pool = pool_lock::lock(Kind::Card as usize, pool_lock::Op::Trim);
        let mut out = Vec::new();
        for (i, slot) in pool.heaps.iter_mut().enumerate() {
            if slot.as_ref().is_some_and(Heap::empty)
                && let Some(h) = slot.take()
            {
                trace::event(trace::Event::HeapRemove,trace::heap_id(Kind::Card as usize,i),Kind::Card as u64,0,0,0);
                out.push(h);
            }
        }
        out
    };
    if !released.is_empty() {
        let count = released.len() as u64;
        for _ in 0..count {
            crate::hostmem::heap_of_pieces_gone(crate::hostmem::Place::Card, HEAP);
        }
        COUNT[3].fetch_add(count, Ordering::Relaxed);
        drop(released);
        tracing::info!(
            released = count,
            freed_mb = (count * HEAP) >> 20,
            "heaps: released empty card buffer heaps under VRAM pressure"
        );
    }
}

/// The piece a placed buffer lies in, given back when the host destroys the
/// buffer: private data of the buffer, a minimal COM object (its first
/// field the table of `IUnknown`'s three methods). Its bytes are counted in
/// `pool` (`crate::hostmem`) while it is taken.
#[repr(C)]
struct Piece {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: crate::hostmem::Pool,
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Piece::query, add_ref: Piece::add_ref, release: Piece::release };

/// The key of a [`Piece`] in a buffer's private data.
const KEY: GUID = GUID::from_u128(0x8f3a_2c51_6d0b_4e7a_9c14_5b2e_71d8_a6f3);

impl Piece {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Piece`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Piece::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        unsafe { &*this.cast::<Piece>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        let left = unsafe { &*this.cast::<Piece>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `buffer`.
            let piece = unsafe { Box::from_raw(this.cast::<Piece>()) };
            crate::hostmem::piece_back(piece.pool, piece.kind.place(), piece.len);
            give(piece.kind as usize, piece.heap, piece.at, piece.len);
        }
        left
    }
}

/// A buffer of `size` bytes of `kind` for `pool`, placed in a heap of ours,
/// starting in `state` with `flags`; `None` where it is too large for one
/// or no heap can be made (the caller makes a committed one, as before).
/// Its bytes are not zeroed.
#[track_caller]
pub(crate) fn buffer(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    buffer_with_growth(device, kind, pool, size, state, flags, true)
}

/// Speculative upload staging may use existing free pieces only. A miss
/// never creates a heap, changes the refusal latch, or commits a buffer.
#[track_caller]
pub(crate) fn upload_existing(
    device: &ID3D12Device,
    pool: crate::hostmem::Pool,
    size: u64,
) -> Option<ID3D12Resource> {
    buffer_with_growth(
        device,
        Kind::Upload,
        pool,
        size,
        D3D12_RESOURCE_STATE_GENERIC_READ,
        D3D12_RESOURCE_FLAG_NONE,
        false,
    )
}

/// Distinguish an authoritative no-fit from an actual driver failure or
/// permanent growth refusal (neither of which should trigger short retries).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UploadAheadError {
    NoFit,
    Failed,
}

/// Prepare capacity without taking a piece. Only the single ahead worker
/// calls this after an existing-only miss; mandatory growth never calls it.
pub(crate) fn prepare_upload_heap(device: &ID3D12Device, size: u64) -> Result<(), UploadAheadError> {
    use UploadAheadError::{Failed, NoFit};
    if !crate::perf_flags::heap_v28_precreate() || size > MOST {
        return Err(Failed);
    }
    let len = piece_len(size).ok_or(Failed)?;
    let mut trace_scope = trace::Scope::with_flags(trace::Source::Precreate,len,Kind::Upload as u64);
    let priority = crate::perf_flags::heap_priority_growth();
    let growth_diag = crate::perf_flags::heap_v31_growth_diag();
    let defer = priority || crate::perf_flags::heap_v30_predict();
    let _ = crate::perf_flags::heap_fast_exists();
    // Keep an independent optional gate until the reservation is completed.
    let _optional = if priority {
        let Some(guard) = try_precreate_gate(&OPTIONAL_GROWTH) else {
            pre_count(PRE_BUSY);
            return Err(NoFit);
        };
        Some(guard)
    } else { None };
    if optional_deferred(defer) { return Err(NoFit); }
    let Some(raw_gate) = try_precreate_gate(&UPLOAD_GROWTH) else {
        pre_count(PRE_BUSY);
        return Err(NoFit);
    };
    let mut gate = Some(GrowthGuard::new(raw_gate, crate::perf_flags::heap_lock_diag(), true, None));
    if optional_deferred(defer) { return Err(NoFit); }
    let available = crate::host::available_physical_ram();
    trace::event(trace::Event::Ram,available.unwrap_or(u64::MAX),0,0,0,0);
    if !priority_ram_ok(available, true, priority) {
        pre_count(PRE_PRESSURE);
        return Err(Failed);
    }
    {
        let mut pool = measured_pool(Kind::Upload as usize, pool_lock::Op::Reserve);
        match pool.precreate_decision(len, pool.precreate_reserved) {
            PrecreateDecision::Fit => { pre_count(PRE_FIT); trace_scope.success(); return Ok(()); }
            PrecreateDecision::Refused => { pre_count(PRE_REFUSED); return Err(Failed); }
            PrecreateDecision::Cap => { pre_count(PRE_CAP); return Err(NoFit); }
            PrecreateDecision::Make => {
                pool.precreate_reserved = true;
                trace::event(trace::Event::ReserveBegin,1,1,if pool.keep_extra_empty {2}else{1},0,0);
            }
        }
    }
    // Keep the reservation until installation or the unlocked driver release.
    // Declared outside any POOLS guard, so failure cannot recursively lock it.
    let mut reservation = PrecreateReservation(true);
    // The table lock may have been contended; sample again just before
    // entering the driver, without holding POOLS.
    if priority { drop(gate.take()); }
    let available = crate::host::available_physical_ram();
    trace::event(trace::Event::Ram,available.unwrap_or(u64::MAX),0,0,0,0);
    if !priority_ram_ok(available, true, priority) {
        pre_count(PRE_PRESSURE);
        return Err(Failed);
    }
    if optional_deferred(defer) { return Err(NoFit); }
    // No quiet-period delay. A demand arriving after this point can enter
    // the mandatory gate, but still only one mandatory create is allowed.
    if priority {
        // Capacity or the spare policy may have changed during the fresh
        // RAM query. Never hold POOLS during the driver call.
        let pool = measured_pool(Kind::Upload as usize, pool_lock::Op::Reserve);
        match pool.precreate_decision(len, false) {
            PrecreateDecision::Fit => {
                pre_count(PRE_FIT);
                if growth_diag {
                    V31_OPTIONAL_AVOIDED.fetch_add(1, Ordering::Relaxed);
                }
                trace_scope.success();
                return Ok(());
            }
            PrecreateDecision::Refused => { pre_count(PRE_REFUSED); return Err(Failed); }
            PrecreateDecision::Cap => { pre_count(PRE_CAP); return Err(NoFit); }
            PrecreateDecision::Make => {}
        }
    }
    if optional_deferred(priority) { return Err(NoFit); }
    let _in_flight = PendingMandatory::new(&OPTIONAL_IN_FLIGHT, priority);
    pre_count(PRE_ATTEMPT);
    let Some(heap) = make_heap_with_origin(device, Kind::Upload, true) else {
        pre_count(PRE_FAILED);
        return Err(Failed);
    };
    let available = crate::host::available_physical_ram();
    trace::event(trace::Event::Ram,available.unwrap_or(u64::MAX),0,0,0,0);
    let result = {
        let mut pool = measured_pool(Kind::Upload as usize, pool_lock::Op::Install);
        if !priority_ram_ok(available, false, priority) {
            pre_count(PRE_PRESSURE);
            Err(Failed)
        } else {
            // Exclude our own reservation: this would replace it, not add
            // another empty heap. Recheck current spare policy and capacity.
            match pool.precreate_decision(len, false) {
                PrecreateDecision::Fit => {
                    pre_count(PRE_FIT);
                    if growth_diag {
                        V31_OPTIONAL_REDUNDANT.fetch_add(1, Ordering::Relaxed);
                    }
                    Ok(())
                }
                PrecreateDecision::Refused => { pre_count(PRE_REFUSED); Err(Failed) }
                PrecreateDecision::Cap => { pre_count(PRE_CAP); Err(NoFit) }
                PrecreateDecision::Make => {
                    let number = pool.install(Heap { heap, free: Free::first_taken(HEAP, 0),
                        empty_since_ms: reserve_tracking().then(reserve_now_ms) });
                    trace::event(trace::Event::HeapInstall,trace::heap_id(Kind::Upload as usize,number),HEAP,Kind::Upload as u64,1,0);
                    reservation.complete(&mut pool);
                    pre_count(PRE_INSTALLED);
                    trace_scope.success();
                    return Ok(());
                }
            }
        }
    };
    pre_count(PRE_DISCARDED);
    crate::hostmem::heap_of_pieces_gone(Kind::Upload.place(), HEAP);
    COUNT[3].fetch_add(1, Ordering::Relaxed);
    {
        let _diag = crate::stream_diag::Scope::new("heaps.upload_release_heap");
        drop(heap);
    }
    // Reservation drops before the remaining gate(s), after driver release.
    if result.is_ok() { trace_scope.success(); }
    result
}

/// Like upload_existing, but classify the miss under the same POOLS lock
/// that searches and reserves pieces. No mandatory growth or refusal latch.
#[track_caller]
pub(crate) fn upload_existing_v28(
    device: &ID3D12Device,
    pool: crate::hostmem::Pool,
    size: u64,
) -> Result<ID3D12Resource, UploadAheadError> {
    if size > MOST {
        return Err(UploadAheadError::Failed);
    }
    let len = piece_len(size).ok_or(UploadAheadError::Failed)?;
    if reserve_tracking() { let _ = reserve_now_ms(); }
    let mut trace_scope = trace::Scope::with_flags(trace::Source::Physical,len,Kind::Upload as u64);
    let piece = match probe_piece(Kind::Upload, len) {
        Probe::Fit(piece) => piece,
        Probe::Miss => return Err(UploadAheadError::NoFit),
        Probe::Refused => return Err(UploadAheadError::Failed),
    };
    let result = place_piece(
        device,
        Kind::Upload,
        pool,
        size,
        D3D12_RESOURCE_STATE_GENERIC_READ,
        D3D12_RESOURCE_FLAG_NONE,
        false,
        len,
        piece,
    ).ok_or(UploadAheadError::Failed);
    if result.is_ok() { trace_scope.success(); }
    result
}

#[track_caller]
fn buffer_with_growth(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
    grow: bool,
) -> Option<ID3D12Resource> {
    let len = piece_len(size)?;
    let mut trace_scope = trace::Scope::with_flags(trace::Source::Physical,len,kind as u64 | (u64::from(grow)<<8));
    let piece = take_with_growth(device, kind, len, grow)?;
    let result = place_piece(device, kind, pool, size, state, flags, grow, len, piece);
    if result.is_some() { trace_scope.success(); }
    result
}

#[track_caller]
fn place_piece(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
    grow: bool,
    len: u64,
    (heap, number, at): (ID3D12Heap, usize, u64),
) -> Option<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a heap of ours and a piece of it nothing else lies in.
    let placed = {
        let _diag = (kind == Kind::Upload).then(|| crate::stream_diag::Scope::new("heaps.upload_create_placed"));
        unsafe { device.CreatePlacedResource(&heap, at, &desc, state, None, &mut made) }
    };
    let Some(buffer) = placed.as_ref().ok().and(made) else {
        give(kind as usize, number, at, len);
        static SAID: std::sync::Once = std::sync::Once::new();
        if grow {
            SAID.call_once(|| {
                tracing::warn!(
                    error = ?placed.err(),
                    size,
                    kind = kind as usize,
                    "a buffer could not be placed in a heap of ours: committed instead (said once)"
                );
            });
        }
        return None;
    };
    let piece = Box::into_raw(Box::new(Piece {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        pool,
        kind,
        heap: number,
        at,
        len,
    }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(piece.cast()) };
    // SAFETY: a plain call on a live buffer; the host takes a reference of
    // its own, and releases it when it destroys the buffer.
    if unsafe { buffer.SetPrivateDataInterface(&KEY, &unknown) }.is_err() {
        // The piece is given back when `unknown` goes, right here: keep it
        // out of the heap instead, so that nothing else is placed in it
        // while this buffer lives.
        std::mem::forget(unknown);
        COUNT[2].fetch_add(1, Ordering::Relaxed);
    }
    // Counted while taken; a lost piece stays counted, as it stays taken.
    crate::hostmem::piece(pool, kind.place(), len);
    COUNT[0].fetch_add(1, Ordering::Relaxed);
    Some(buffer)
}

/// A piece of a heap of ours with no buffer placed in it: memory that tiles of a reserved
/// resource are mapped to (`crate::sparse`). Counted in its pool (`crate::hostmem`) while it is
/// held, and given back when it is dropped: its holder drops it only once no tile is mapped to
/// it and no submission that may use it is running, so a piece is never another buffer's while
/// the card may reach it through a mapping.
/// A piece that was one buffer's is another's only in a later submission: D3D12 needs no
/// aliasing barrier there ("the synchronization definition of ExecuteCommandLists is equivalent
/// to an aliasing barrier", `CreatePlacedResource`), and a buffer needs no initialization.
pub(crate) struct Tiles {
    heap: ID3D12Heap,
    number: usize,
    at: u64,
    len: u64,
    kind: Kind,
    pool: crate::hostmem::Pool,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Tiles {}
// SAFETY: as above.
unsafe impl Sync for Tiles {}

impl Tiles {
    /// The heap it lies in.
    pub(crate) fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    /// Its offset in the heap, in bytes (on 64 KiB, a tile's size).
    pub(crate) fn at(&self) -> u64 {
        self.at
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        crate::hostmem::piece_back(self.pool, self.kind.place(), self.len);
        put_back(self.kind as usize, self.number, self.at, self.len);
    }
}

/// A piece of `len` bytes (whole 64 KiB tiles, at most the largest piece a buffer is cut from)
/// of a heap of `kind` for `pool`, with no buffer in it; `None` where it is larger or no heap
/// has room and none can be made.
pub(crate) fn tiles(device: &ID3D12Device, kind: Kind, pool: crate::hostmem::Pool, len: u64) -> Option<Tiles> {
    if len == 0 || !len.is_multiple_of(STEP) || len > MOST {
        return None;
    }
    let mut trace_scope = trace::Scope::with_flags(trace::Source::Tiles,len,kind as u64 | (1<<8));
    let (heap, number, at) = take(device, kind, len)?;
    crate::hostmem::piece(pool, kind.place(), len);
    trace_scope.success();
    Some(Tiles { heap, number, at, len, kind, pool })
}

/// For the line of `crate::made`: buffers placed and given back since the
/// start, pieces lost, heaps held, heaps released since the start.
pub(crate) fn counts() -> [u64; 5] {
    // One guard at a time: legacy mode shares one mutex across kinds.
    let heaps = (0..4).map(|kind| {
        pool_lock::lock(kind, pool_lock::Op::Count).heaps.iter().flatten().count() as u64
    }).sum();
    [
        COUNT[0].load(Ordering::Relaxed),
        COUNT[1].load(Ordering::Relaxed),
        COUNT[2].load(Ordering::Relaxed),
        heaps,
        COUNT[3].load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v29_pruned_search_preserves_fullest_fit_and_ties() {
        let heaps = [
            Free { pieces: BTreeMap::from([(0, STEP), (2 * STEP, STEP)]), bytes: 2 * STEP },
            Free { pieces: BTreeMap::from([(0, 4 * STEP), (5 * STEP, 2 * STEP)]), bytes: 6 * STEP },
            Free { pieces: BTreeMap::from([(0, 2 * STEP), (3 * STEP, 4 * STEP)]), bytes: 6 * STEP },
        ];
        let scan = |best_fit| fullest_fit_fast(heaps.iter().enumerate(), 2 * STEP, best_fit);
        assert_eq!(scan(true), Some((6 * STEP, 1, 5 * STEP, 2 * STEP)));
        assert_eq!(scan(false), Some((6 * STEP, 1, 0, 4 * STEP)));
        let tight = Free { pieces: BTreeMap::from([(0, 2 * STEP)]), bytes: 2 * STEP };
        assert_eq!(
            fullest_fit_fast(heaps.iter().chain(std::iter::once(&tight)).enumerate(), 2 * STEP, true),
            Some((2 * STEP, 3, 0, 2 * STEP))
        );
    }

    #[test]
    fn existence_check_preserves_first_and_best_fit_truth() {
        let mut free = Free::first_taken(HEAP, 0);
        for len in [STEP, 2 * STEP, MOST, HEAP, HEAP + STEP] {
            assert_eq!(free.has_fit(len), free.fit_policy(len, false).is_some());
            assert_eq!(free.has_fit(len), free.fit_policy(len, true).is_some());
        }
        free = Free { pieces: BTreeMap::from([(0, STEP), (2 * STEP, STEP)]), bytes: 2 * STEP };
        assert!(!free.has_fit(2 * STEP));
        assert!(free.has_fit(STEP));
    }

    #[test]
    fn priority_reservation_margin_and_pending_lifetime() {
        assert!(!priority_ram_ok(Some(EXTRA_UPLOAD_RAM_FLOOR + HEAP), true, true));
        assert!(priority_ram_ok(Some(EXTRA_UPLOAD_RAM_FLOOR + 2 * HEAP), true, true));
        let counter = AtomicU32::new(0);
        {
            let _a = PendingMandatory::new(&counter, true);
            let _b = PendingMandatory::new(&counter, true);
            let _off = PendingMandatory::new(&counter, false);
            assert_eq!(counter.load(Ordering::SeqCst), 2);
        }
        assert_eq!(counter.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn v31_priority_failure_cannot_latch_during_reserved_capacity() {
        let pool = Mutex::new(Pool::default());
        let reserved = std::sync::Barrier::new(2);
        let failed = std::sync::Barrier::new(2);
        let released = std::sync::Barrier::new(2);
        let (initial, during, after) = std::thread::scope(|scope| {
            let optional = scope.spawn(|| {
                let initial = {
                    let mut pool = pool.lock().unwrap();
                    let decision = pool.precreate_decision(MOST, false);
                    pool.precreate_reserved = true;
                    decision
                };
                reserved.wait();
                failed.wait();
                // Optional work aborts before CreateHeap or discards its
                // result. The next actual mandatory failure may latch.
                pool.lock().unwrap().precreate_reserved = false;
                released.wait();
                initial
            });
            let mandatory = scope.spawn(|| {
                reserved.wait();
                let during = {
                    let mut pool = pool.lock().unwrap();
                    (pool.priority_failure(), pool.refused, pool.precreate_decision(MOST, true))
                };
                failed.wait();
                released.wait();
                let mut pool = pool.lock().unwrap();
                let after = (pool.priority_failure(), pool.priority_failure(),
                    pool.precreate_decision(MOST, false));
                (during, after)
            });
            let (during, after) = mandatory.join().unwrap();
            (optional.join().unwrap(), during, after)
        });
        assert_eq!(initial, PrecreateDecision::Make);
        assert_eq!(during, (PriorityFailure::Deferred, false, PrecreateDecision::Cap));
        assert_eq!(after, (PriorityFailure::RefusedNow, PriorityFailure::AlreadyRefused,
            PrecreateDecision::Refused));
    }

    #[test]
    fn v31_driver_overlap_counts_only_concurrent_call_entries() {
        let active = AtomicU32::new(0);
        let peak = AtomicU32::new(0);
        let overlap = [const { AtomicU64::new(0) }; 2];
        let latency = [const { GrowthLatency::new() }; 2];
        let optional_entered = std::sync::Barrier::new(2);
        let mandatory_entered = std::sync::Barrier::new(2);
        let concurrent = std::thread::scope(|scope| {
            scope.spawn(|| {
                let _driver = DriverActivity::begin(&active, &peak, &overlap, &latency, true);
                optional_entered.wait();
                mandatory_entered.wait();
            });
            let mandatory = scope.spawn(|| {
                optional_entered.wait();
                let _driver = DriverActivity::begin(&active, &peak, &overlap, &latency, false);
                let concurrent = active.load(Ordering::SeqCst);
                mandatory_entered.wait();
                concurrent
            });
            mandatory.join().unwrap()
        });
        assert_eq!(concurrent, 2);
        assert_eq!(active.load(Ordering::SeqCst), 0);
        assert_eq!(peak.load(Ordering::Relaxed), 2);
        assert_eq!(overlap[0].load(Ordering::Relaxed), 1);
        assert_eq!(overlap[1].load(Ordering::Relaxed), 0);
        for stats in &latency {
            assert_eq!(stats.count.load(Ordering::Relaxed), 1);
            assert_eq!(stats.buckets.iter().map(|n| n.load(Ordering::Relaxed)).sum::<u64>(), 1);
        }
        drop(DriverActivity::begin(&active, &peak, &overlap, &latency, false));
        assert_eq!(overlap[0].load(Ordering::Relaxed), 1);
        assert_eq!(latency[0].count.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn optional_precreation_rechecks_fit_refusal_and_cap() {
        use PrecreateDecision::*;
        assert_eq!(precreate_decision(true, false, 0, 2, false), Fit);
        assert_eq!(precreate_decision(false, true, 0, 2, false), Refused);
        assert_eq!(precreate_decision(false, false, 2, 2, false), Cap);
        assert_eq!(precreate_decision(false, false, 1, 1, false), Cap);
        assert_eq!(precreate_decision(false, false, 0, 2, true), Cap);
        assert_eq!(precreate_decision(false, false, 0, 2, false), Make);
        let mut free = Free::first_taken(HEAP, 0);
        assert!(free.empty(HEAP));
        assert_eq!(free.fit_policy(MOST, false), Some((0, HEAP)));
        free.take(0, HEAP, MOST);
        assert!(!free.empty(HEAP));
    }

    #[test]
    fn optional_precreation_ram_reservation_and_busy_gate_are_bounded() {
        assert!(!precreate_ram_ok(None, true));
        assert!(!precreate_ram_ok(Some(EXTRA_UPLOAD_RAM_FLOOR + HEAP - 1), true));
        assert!(precreate_ram_ok(Some(EXTRA_UPLOAD_RAM_FLOOR + HEAP), true));
        assert!(!precreate_ram_ok(Some(EXTRA_UPLOAD_RAM_FLOOR - 1), false));
        assert!(precreate_ram_ok(Some(EXTRA_UPLOAD_RAM_FLOOR), false));
        assert_eq!(retained_empty_limit(2, true), 1);
        assert_eq!(retained_empty_limit(2, false), 2);
        assert_eq!(retained_empty_limit(1, true), 1);
        let mut slots = [Some(0), Some(1), Some(0)];
        assert_eq!(trim_spares(&mut slots, retained_empty_limit(2, true), |n| *n == 0), vec![0]);
        assert_eq!(slots, [Some(0), Some(1), None]);
        let gate = Mutex::new(());
        let held = gate.lock().unwrap();
        assert!(try_precreate_gate(&gate).is_none());
        drop(held);
        assert!(try_precreate_gate(&gate).is_some());
    }

    #[test]
    fn growth_recheck_reuses_fit_and_respects_refusal() {
        let gate = Mutex::new(());
        let stats = GrowthStats::default();
        assert!(matches!(singleflight(&gate, &stats, || Probe::Fit(7)), GrowthPermit::Fit(7)));
        assert!(gate.try_lock().is_ok());
        assert!(matches!(singleflight::<u64>(&gate, &stats, || Probe::Refused), GrowthPermit::Refused));
        assert!(gate.try_lock().is_ok());
        assert_eq!(stats.misses.load(Ordering::Relaxed), 2);
        assert_eq!(stats.recheck_hits.load(Ordering::Relaxed), 1);
        assert_eq!(stats.recheck_refused.load(Ordering::Relaxed), 1);
        assert_eq!(stats.creates.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn simultaneous_growth_misses_share_new_capacity() {
        // All eleven callers have already missed before entering the gate.
        // Model the real free-piece bookkeeping without a D3D12 device.
        let gate = Mutex::new(());
        let stats = GrowthStats::default();
        let pool = Mutex::new(Vec::<Free>::new());
        let barrier = std::sync::Barrier::new(11);
        let results = std::thread::scope(|scope| {
            let mut workers = Vec::new();
            for _ in 0..11 {
                workers.push(scope.spawn(|| {
                    barrier.wait();
                    match singleflight(&gate, &stats, || {
                        let mut heaps = pool.lock().unwrap();
                        for (i, free) in heaps.iter_mut().enumerate() {
                            if let Some((at, n)) = free.fit_policy(MOST, false) {
                                free.take(at, n, MOST);
                                return Probe::Fit((i, at));
                            }
                        }
                        Probe::Miss
                    }) {
                        GrowthPermit::Fit(piece) => piece,
                        GrowthPermit::Refused => unreachable!(),
                        GrowthPermit::Create(guard) => {
                            assert!(gate.try_lock().is_err());
                            let i = {
                                let mut heaps = pool.lock().unwrap();
                                let i = heaps.len();
                                heaps.push(Free::first_taken(HEAP, MOST));
                                i
                            };
                            drop(guard);
                            (i, 0)
                        }
                    }
                }));
            }
            workers.into_iter().map(|worker| worker.join().unwrap()).collect::<Vec<_>>()
        });
        assert_eq!(pool.lock().unwrap().len(), 3);
        assert_eq!(stats.misses.load(Ordering::Relaxed), 11);
        assert_eq!(stats.creates.load(Ordering::Relaxed), 3);
        assert_eq!(stats.recheck_hits.load(Ordering::Relaxed), 8);
        assert_eq!(results.iter().copied().collect::<std::collections::BTreeSet<_>>().len(), 11);
        assert!(results.iter().all(|&(_, at)| at.is_multiple_of(MOST) && at + MOST <= HEAP));
        assert!(gate.try_lock().is_ok());
    }

    #[test]
    fn growth_permit_keeps_gate_only_until_creation_returns() {
        let gate = Mutex::new(());
        let stats = GrowthStats::default();
        let GrowthPermit::Create(guard) = singleflight::<u64>(&gate, &stats, || Probe::Miss) else {
            panic!("missing capacity must allow mandatory growth");
        };
        assert!(gate.try_lock().is_err());
        // Failure publishes the refusal under the pool lock before releasing
        // the growth gate; a later waiter must not create another heap.
        drop(guard);
        assert!(gate.try_lock().is_ok());
        assert!(matches!(singleflight::<u64>(&gate, &stats, || Probe::Refused), GrowthPermit::Refused));
        assert_eq!(stats.creates.load(Ordering::Relaxed), 1);
        assert_eq!(stats.recheck_refused.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn extra_upload_spare_requires_ram_and_is_bounded() {
        assert!(!extra_upload_spare(None));
        assert!(!extra_upload_spare(Some(EXTRA_UPLOAD_RAM_FLOOR - 1)));
        assert!(extra_upload_spare(Some(EXTRA_UPLOAD_RAM_FLOOR)));
        assert_eq!(empty_limit(Kind::Upload as usize, false, false), 1);
        assert_eq!(empty_limit(Kind::Upload as usize, true, false), 2);
        for kind in [Kind::Card, Kind::ReadBack, Kind::Shared] {
            assert_eq!(empty_limit(kind as usize, true, false), 1);
        }
        assert_eq!(empty_limit(Kind::Card as usize, true, true), 0);
    }

    #[test]
    fn trimming_upload_spares_preserves_live_slots_and_one_spare() {
        let mut slots = [Some(0), Some(1), None, Some(0), Some(2), Some(0)];
        assert_eq!(trim_spares(&mut slots, 2, |n| *n == 0), vec![0]);
        assert_eq!(slots, [Some(0), Some(1), None, Some(0), Some(2), None]);
        assert_eq!(trim_spares(&mut slots, 1, |n| *n == 0), vec![0]);
        assert_eq!(slots, [Some(0), Some(1), None, None, Some(2), None]);
        assert!(trim_spares(&mut slots, 1, |n| *n == 0).is_empty());
    }

    #[test]
    fn a_piece_is_whole_steps_up_to_the_largest() {
        assert_eq!(piece_len(0), Some(STEP));
        assert_eq!(piece_len(STEP + 1), Some(2 * STEP));
        assert_eq!(piece_len(MOST - 1), Some(MOST));
        assert_eq!(piece_len(MOST), Some(MOST));
        // Larger buffers are committed, not placed.
        assert_eq!(piece_len(MOST + 1), None);
    }

    /// A heap as large as its largest piece: that piece fills it and
    /// leaves no free piece behind.
    #[test]
    fn a_heap_filled_by_one_piece_is_empty_once_it_is_back() {
        let mut free = Free::first_taken(MOST, MOST);
        assert!(free.pieces.is_empty());
        assert!(!free.empty(MOST));
        assert_eq!(free.fit(STEP), None);
        free.give_back(0, MOST);
        assert!(free.empty(MOST));
        assert_eq!(free.pieces.iter().collect::<Vec<_>>(), [(&0, &MOST)]);
    }

    #[test]
    fn a_heap_is_empty_only_after_its_last_piece_is_back() {
        let mut free = Free::first_taken(HEAP, STEP);
        let mut taken = vec![(0, STEP)];
        for len in [3 * STEP, 8 * STEP, 100 * STEP] {
            let (at, n) = free.fit(len).expect("room");
            free.take(at, n, len);
            taken.push((at, len));
        }
        // The rest of the heap, so that no byte is free.
        let (at, n) = free.fit(STEP).expect("room");
        free.take(at, n, n);
        taken.push((at, n));
        assert_eq!(free.bytes, 0);
        // Back out of order, the last one between two free pieces.
        for &i in &[0, 2, 4, 1] {
            let (at, len) = taken[i];
            free.give_back(at, len);
            assert!(!free.empty(HEAP));
        }
        let (at, len) = taken[3];
        free.give_back(at, len);
        assert!(free.empty(HEAP));
        assert_eq!(free.pieces.iter().collect::<Vec<_>>(), [(&0, &HEAP)]);
    }

    #[test]
    fn best_fit_picks_tightest_hole_over_earlier_larger_hole() {
        let free = Free {
            pieces: BTreeMap::from([(0, 10 * STEP), (20 * STEP, 4 * STEP), (40 * STEP, 20 * STEP)]),
            bytes: 34 * STEP,
        };
        let (at, n) = free.fit_policy(3 * STEP, true).expect("room");
        assert_eq!((at, n), (20 * STEP, 4 * STEP));
        assert_eq!(free.fit_policy(3 * STEP, false), Some((0, 10 * STEP)));
    }
}
