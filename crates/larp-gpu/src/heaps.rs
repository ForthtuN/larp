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
use std::time::{Duration, Instant};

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
    // V2.9: set only when the last piece is returned, cleared on any take.
    empty_since: Option<Instant>,
}

impl Heap {
    fn empty(&self) -> bool {
        self.free.empty(HEAP)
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

    fn fit_policy(&self, len: u64, best_fit: bool) -> Option<(u64, u64)> {
        let piece = if best_fit {
            self.pieces.iter().filter(|&(_, &n)| n >= len).min_by_key(|&(_, &n)| n)
        } else {
            self.pieces.iter().find(|&(_, &n)| n >= len)
        };
        piece.map(|(&at, &n)| (at, n))
    }

    // Same first/best-fit choice, including the first offset on ties.
    // An exact-size hole is already optimal; no reason to scan the rest.
    fn fit_fast(&self, len: u64, best_fit: bool) -> Option<(u64, u64)> {
        if self.bytes < len { return None; }
        let mut best: Option<(u64, u64)> = None;
        for (&at, &n) in &self.pieces {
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
    let mut best: Option<(u64, usize, u64, u64)> = None;
    for (i, free) in heaps {
        if free.bytes < len || best.is_some_and(|(bytes, ..)| free.bytes >= bytes) {
            continue;
        }
        if let Some((at, n)) = free.fit_fast(len, best_fit) {
            best = Some((free.bytes, i, at, n));
            if free.bytes == len { break; }
        }
    }
    best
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
    last_growth: Option<Instant>,
    last_cold_trim: Option<Instant>,
    cold_trim_backoff: Option<Instant>,
    cold_releases: u64,
    regrowth_after_trim: u64,
}
// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Pool {}

static POOLS: Mutex<[Pool; 4]> = Mutex::new([
    Pool::new(), Pool::new(), Pool::new(), Pool::new(),
]);

/// Buffers placed, buffers given back, pieces lost (a buffer that took no
/// private data), heaps released.
static COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

// Mandatory upload growth misses take this gate; optional precreation only
// tries it. Never acquire it with POOLS held; existing allocations, piece
// returns and trimming do not take it.
static UPLOAD_GROWTH: Mutex<()> = Mutex::new(());
// Optional growth must yield to mandatory demand. Once CreateHeap enters
// the driver it cannot be cancelled, so this is mitigation, not preemption.
static UPLOAD_PENDING_GROWTH: AtomicU32 = AtomicU32::new(0);
static UPLOAD_LAST_GROWTH_MS: AtomicU64 = AtomicU64::new(0);
const PRECREATE_QUIET_MS: u64 = 250;

fn growth_clock_ms() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    // 0 is the sentinel for no prior mandatory growth.
    1 + START.get_or_init(Instant::now).elapsed().as_millis().min(u128::from(u64::MAX - 1)) as u64
}

struct MandatoryGrowth;

impl MandatoryGrowth {
    fn begin() -> Self {
        UPLOAD_PENDING_GROWTH.fetch_add(1, Ordering::SeqCst);
        Self
    }
}

impl Drop for MandatoryGrowth {
    fn drop(&mut self) {
        UPLOAD_LAST_GROWTH_MS.fetch_max(growth_clock_ms(), Ordering::SeqCst);
        UPLOAD_PENDING_GROWTH.fetch_sub(1, Ordering::SeqCst);
    }
}

fn precreate_quiet(pending: u32, last: u64, now: u64) -> bool {
    pending == 0 && (last == 0 || now.saturating_sub(last) >= PRECREATE_QUIET_MS)
}

fn precreate_may_start() -> bool {
    !crate::perf_flags::heap_v29() || precreate_quiet(
        UPLOAD_PENDING_GROWTH.load(Ordering::SeqCst),
        UPLOAD_LAST_GROWTH_MS.load(Ordering::SeqCst),
        growth_clock_ms(),
    )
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
static PRECREATE_STATS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const PRE_ATTEMPT: usize = 0;
const PRE_INSTALLED: usize = 1;
const PRE_DISCARDED: usize = 2;
const PRE_FAILED: usize = 3;
const PRE_BUSY: usize = 4;
const PRE_REFUSED: usize = 5;
const PRE_PRESSURE: usize = 6;
const PRE_CAP: usize = 7;
const PRE_FIT: usize = 8;
const PRE_DEFERRED: usize = 9;

fn pre_count(index: usize) {
    PRECREATE_STATS[index].fetch_add(1, Ordering::Relaxed);
}

/// Cumulative bounded counters, read without the growth or pool locks.
pub(crate) fn report_upload_growth() {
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
        let [attempted, installed, discarded, failed, busy, refused, pressure, cap, already_fit, deferred] =
            PRECREATE_STATS.each_ref().map(|n| n.load(Ordering::Relaxed));
        tracing::info!(
            attempted, installed, discarded, failed, busy, refused, pressure, cap, already_fit, deferred,
            "heap V2.8: optional upload heap precreation cumulative"
        );
    }
    if crate::perf_flags::heap_v29() {
        report_v29_pools();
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
    Create(std::sync::MutexGuard<'a, ()>),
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
    let guard = match gate.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            stats.contended.fetch_add(1, Ordering::Relaxed);
            let began = std::time::Instant::now();
            let _diag = crate::stream_diag::Scope::new("heaps.upload_growth_wait");
            let guard = gate.lock().unwrap_or_else(|e| e.into_inner());
            let us = began.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
            stats.wait_us.fetch_add(us, Ordering::Relaxed);
            stats.max_wait_us.fetch_max(us, Ordering::Relaxed);
            guard
        }
    };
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

fn pools() -> std::sync::MutexGuard<'static, [Pool; 4]> {
    POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

fn upload_measured_pools(upload: bool) -> std::sync::MutexGuard<'static, [Pool; 4]> {
    let wait = upload.then(|| crate::stream_diag::Scope::new("heaps.upload_pools_wait"));
    let guard = pools();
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
    const fn new() -> Self {
        Self {
            heaps: Vec::new(), refused: false, keep_extra_empty: false, precreate_reserved: false,
            last_growth: None, last_cold_trim: None, cold_trim_backoff: None,
            cold_releases: 0, regrowth_after_trim: 0,
        }
    }

    fn precreate_decision(&self, len: u64, reserved: bool) -> PrecreateDecision {
        let fit = self.heaps.iter().flatten().any(|h| h.free.fit(len).is_some());
        let empty = self.heaps.iter().flatten().filter(|h| h.empty()).count();
        precreate_decision(fit, self.refused, empty,
            empty_limit(Kind::Upload as usize, self.keep_extra_empty, false), reserved)
    }

    fn install(&mut self, mut made: Heap) -> usize {
        if crate::perf_flags::heap_v29() {
            let now = Instant::now();
            if self.last_cold_trim.take().is_some_and(|at| now.saturating_duration_since(at) < COLD_REGROWTH_BACKOFF) {
                self.regrowth_after_trim += 1;
                self.cold_trim_backoff = Some(now + COLD_REGROWTH_BACKOFF);
            }
            self.last_growth = Some(now);
            if made.empty() {
                made.empty_since = Some(now);
            }
        }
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
        self.0 = false;
    }
}

impl Drop for PrecreateReservation {
    fn drop(&mut self) {
        if self.0 {
            pools()[Kind::Upload as usize].precreate_reserved = false;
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

const COLD_EMPTY_AGE: Duration = Duration::from_secs(60);
const COLD_CHECK_INTERVAL: Duration = Duration::from_secs(10);
const COLD_REGROWTH_BACKOFF: Duration = Duration::from_secs(120);
const COLD_SLOW_RELEASE: Duration = Duration::from_millis(16);
static LAST_COLD_CHECK: Mutex<Option<Instant>> = Mutex::new(None);

fn cold_trim_eligible(
    now: Instant,
    empty_since: Option<Instant>,
    last_growth: Option<Instant>,
    backoff_until: Option<Instant>,
) -> bool {
    empty_since.is_some_and(|at| now.saturating_duration_since(at) >= COLD_EMPTY_AGE)
        && last_growth.is_none_or(|at| now.saturating_duration_since(at) >= COLD_EMPTY_AGE)
        && backoff_until.is_none_or(|at| now >= at)
}

fn cold_spare_limit(kind: Kind) -> usize {
    // Keep a hot upload spare: streaming benefits from its ready capacity.
    usize::from(kind == Kind::Upload)
}

fn kind_name(kind: Kind) -> &'static str {
    match kind {
        Kind::Card => "card",
        Kind::Upload => "upload",
        Kind::ReadBack => "readback",
        Kind::Shared => "shared",
    }
}

// Fixed-size snapshot, copied under POOLS; never log while holding the lock.
#[derive(Default)]
struct PoolSnapshot {
    heaps: usize,
    empty: usize,
    partial_free: u64,
    largest_hole: u64,
    cold_releases: u64,
    regrowth_after_trim: u64,
    reserved: bool,
}

fn report_v29_pools() {
    let snapshots: [PoolSnapshot; 4] = {
        let pools = pools();
        std::array::from_fn(|i| {
            let pool = &pools[i];
            let mut s = PoolSnapshot {
                cold_releases: pool.cold_releases,
                regrowth_after_trim: pool.regrowth_after_trim,
                reserved: pool.precreate_reserved,
                ..Default::default()
            };
            for h in pool.heaps.iter().flatten() {
                s.heaps += 1;
                if h.empty() {
                    s.empty += 1;
                } else {
                    s.partial_free += h.free.bytes;
                }
                s.largest_hole = s.largest_hole.max(h.free.pieces.values().copied().max().unwrap_or(0));
            }
            s
        })
    };
    for (kind, s) in [Kind::Card, Kind::Upload, Kind::ReadBack, Kind::Shared].into_iter().zip(snapshots) {
        tracing::info!(
            kind = kind_name(kind),
            heaps = s.heaps,
            empty = s.empty,
            backing_mib = (s.heaps as u64 * HEAP) >> 20,
            empty_mib = (s.empty as u64 * HEAP) >> 20,
            partial_free_mib = s.partial_free >> 20,
            largest_hole_mib = s.largest_hole >> 20,
            cold_releases = s.cold_releases,
            regrowth_after_trim = s.regrowth_after_trim,
            precreate_reserved = s.reserved,
            "heap V2.9 placed-buffer pool"
        );
    }
}

// At most one extra whole-heap release per check. No movement of live
// pieces; the original surplus and card-pressure policies remain intact.
fn trim_cold_spares() {
    if !crate::perf_flags::heap_v29_trim() { return; }
    let now = Instant::now();
    {
        let mut last = LAST_COLD_CHECK.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_some_and(|at| now.saturating_duration_since(at) < COLD_CHECK_INTERVAL) {
            return;
        }
        *last = Some(now);
    }
    let released = {
        let mut pools = pools();
        let mut released = None;
        for kind in [Kind::ReadBack, Kind::Shared, Kind::Upload, Kind::Card] {
            let pool = &mut pools[kind as usize];
            if pool.precreate_reserved { continue; }
            let empty = pool.heaps.iter().flatten().filter(|h| h.empty()).count();
            if empty <= cold_spare_limit(kind) { continue; }
            let candidate = pool.heaps.iter().enumerate()
                .filter_map(|(i, h)| {
                    let h = h.as_ref()?;
                    (h.empty() && cold_trim_eligible(now, h.empty_since, pool.last_growth, pool.cold_trim_backoff))
                        .then(|| (i, h.empty_since.unwrap()))
                })
                .min_by_key(|&(_, at)| at);
            if let Some((i, _)) = candidate {
                let heap = pool.heaps[i].take().expect("empty heap under POOLS");
                pool.last_cold_trim = Some(now);
                pool.cold_releases += 1;
                released = Some((kind, heap));
                break;
            }
        }
        released
    };
    if let Some((kind, heap)) = released {
        crate::hostmem::heap_of_pieces_gone(kind.place(), HEAP);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        let began = Instant::now();
        {
            let _diag = crate::stream_diag::Scope::new("heaps.v29_cold_release");
            drop(heap);
        }
        let elapsed = began.elapsed();
        let slow_release_backoff = elapsed >= COLD_SLOW_RELEASE;
        if slow_release_backoff {
            // A driver release is noncancelable; if one was slow, avoid
            // adding repeated trim work to subsequent meter/frame ticks.
            *LAST_COLD_CHECK.lock().unwrap_or_else(|e| e.into_inner()) =
                Some(Instant::now() + COLD_REGROWTH_BACKOFF);
        }
        tracing::info!(
            kind = kind_name(kind),
            freed_mib = HEAP >> 20,
            release_us = elapsed.as_micros().min(u128::from(u64::MAX)) as u64,
            slow_release_backoff,
            "heap V2.9: released cold empty heap"
        );
    }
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
    match probe_piece(kind, len) {
        Probe::Fit(piece) => return Some(piece),
        Probe::Refused => return None,
        Probe::Miss if !grow => return None,
        Probe::Miss => {}
    }
    if kind == Kind::Upload && crate::perf_flags::heap_v28() {
        let _demand = crate::perf_flags::heap_v29().then(MandatoryGrowth::begin);
        match singleflight(
            &UPLOAD_GROWTH,
            &UPLOAD_GROWTH_STATS,
            || probe_piece(kind, len),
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
    }
}

fn probe_piece(kind: Kind, len: u64) -> Probe<(ID3D12Heap, usize, u64)> {
    let mut pools = upload_measured_pools(kind == Kind::Upload);
    let pool = &mut pools[kind as usize];
    let fullest = if crate::perf_flags::heap_v29_fast_fit() {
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
        .min_by_key(|&(free, ..)| free) };
    if let Some((_, i, at, n)) = fullest
        && let Some(h) = pool.heaps[i].as_mut()
    {
        h.free.take(at, n, len);
        h.empty_since = None;
        return Probe::Fit((h.heap.clone(), i, at));
    }
    if pool.refused {
        Probe::Refused
    } else {
        Probe::Miss
    }
}

#[track_caller]
fn create_heap_piece(device: &ID3D12Device, kind: Kind, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    let Some(heap) = make_heap(device, kind) else {
        let mut pools = upload_measured_pools(kind == Kind::Upload);
        let pool = &mut pools[kind as usize];
        if !pool.refused {
            pool.refused = true;
            tracing::warn!(kind = kind as usize, "no heap for placed buffers: buffers of this kind are committed from now on");
        }
        return None;
    };
    let made = Heap {
        heap: heap.clone(),
        free: Free::first_taken(HEAP, len),
        empty_since: None,
    };
    let number = upload_measured_pools(kind == Kind::Upload)[kind as usize].install(made);
    Some((heap, number, 0))
}

/// Driver creation, accounting and residency are shared by mandatory and
/// optional paths. Only the mandatory caller can set the refusal latch.
#[track_caller]
fn make_heap(device: &ID3D12Device, kind: Kind) -> Option<ID3D12Heap> {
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
        unsafe { device.CreateHeap(&desc, &mut heap) }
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
        let mut pools = upload_measured_pools(kind == Kind::Upload as usize);
        let pool = &mut pools[kind];
        let Some(Some(h)) = pool.heaps.get_mut(heap) else { return };
        h.free.give_back(at, len);
        if crate::perf_flags::heap_v29() && h.empty() {
            h.empty_since = Some(Instant::now());
        }
        let limit = retained_empty_limit(empty_limit(kind, pool.keep_extra_empty, over_target), pool.precreate_reserved);
        let other_empty = || pool.heaps.iter().enumerate()
            .filter(|(i, h)| *i != heap && h.as_ref().is_some_and(Heap::empty)).take(limit).count();
        if pool.heaps[heap].as_ref().is_some_and(Heap::empty) && other_empty() >= limit {
            pool.heaps[heap].take()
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
    let keep_extra = extra_upload_spare(available);
    let (released, changed, kept_empty) = {
        let mut pools = pools();
        let pool = &mut pools[Kind::Upload as usize];
        let changed = pool.keep_extra_empty != keep_extra;
        pool.keep_extra_empty = keep_extra;
        let limit = retained_empty_limit(empty_limit(Kind::Upload as usize, keep_extra, false), pool.precreate_reserved);
        let released = trim_spares(&mut pool.heaps, limit, Heap::empty);
        let kept_empty = pool.heaps.iter().flatten().filter(|h| h.empty()).count();
        (released, changed, kept_empty)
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
    trim_cold_spares();
    if !crate::perf_flags::heap_tuning() { return; }
    if !crate::cardmem::figures().is_some_and(|f| f.used > f.target()) {
        return;
    }
    let released: Vec<Heap> = {
        let mut pools = pools();
        let pool = &mut pools[Kind::Card as usize];
        let mut out = Vec::new();
        for slot in &mut pool.heaps {
            if slot.as_ref().is_some_and(Heap::empty)
                && let Some(h) = slot.take()
            {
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
    RamPressure(u64),
    RamUnknown(u64),
}

fn precreate_ram_failure(available: Option<u64>, before: bool) -> Option<UploadAheadError> {
    if precreate_ram_ok(available, before) {
        return None;
    }
    if !crate::perf_flags::heap_v29() {
        return Some(UploadAheadError::Failed);
    }
    let floor = EXTRA_UPLOAD_RAM_FLOOR + if before { HEAP } else { 0 };
    Some(match available {
        Some(_) => UploadAheadError::RamPressure(floor),
        None => UploadAheadError::RamUnknown(floor),
    })
}

/// Prepare capacity without taking a piece. Only the single ahead worker
/// calls this after an existing-only miss; mandatory growth never calls it.
pub(crate) fn prepare_upload_heap(device: &ID3D12Device, size: u64) -> Result<(), UploadAheadError> {
    use UploadAheadError::{Failed, NoFit};
    if !crate::perf_flags::heap_v28_precreate() || size > MOST {
        return Err(Failed);
    }
    let len = piece_len(size).ok_or(Failed)?;
    if !precreate_may_start() {
        pre_count(PRE_DEFERRED);
        return Err(NoFit);
    }
    let Some(_gate) = try_precreate_gate(&UPLOAD_GROWTH) else {
        pre_count(PRE_BUSY);
        return Err(NoFit);
    };
    if let Some(error) = precreate_ram_failure(crate::host::available_physical_ram(), true) {
        pre_count(PRE_PRESSURE);
        return Err(error);
    }
    if !precreate_may_start() {
        pre_count(PRE_DEFERRED);
        return Err(NoFit);
    }
    {
        let mut pools = upload_measured_pools(true);
        let pool = &mut pools[Kind::Upload as usize];
        match pool.precreate_decision(len, pool.precreate_reserved) {
            PrecreateDecision::Fit => { pre_count(PRE_FIT); return Ok(()); }
            PrecreateDecision::Refused => { pre_count(PRE_REFUSED); return Err(Failed); }
            PrecreateDecision::Cap => { pre_count(PRE_CAP); return Err(NoFit); }
            PrecreateDecision::Make => pool.precreate_reserved = true,
        }
    }
    // Keep the reservation until installation or the unlocked driver release.
    // Declared outside any POOLS guard, so failure cannot recursively lock it.
    let mut reservation = PrecreateReservation(true);
    // The table lock may have been contended; sample again just before
    // entering the driver, without holding POOLS.
    if let Some(error) = precreate_ram_failure(crate::host::available_physical_ram(), true) {
        pre_count(PRE_PRESSURE);
        return Err(error);
    }
    if !precreate_may_start() {
        pre_count(PRE_DEFERRED);
        return Err(NoFit);
    }
    pre_count(PRE_ATTEMPT);
    let Some(heap) = make_heap(device, Kind::Upload) else {
        pre_count(PRE_FAILED);
        return Err(Failed);
    };
    let available = crate::host::available_physical_ram();
    let result = {
        let mut pools = upload_measured_pools(true);
        let pool = &mut pools[Kind::Upload as usize];
        if let Some(error) = precreate_ram_failure(available, false) {
            pre_count(PRE_PRESSURE);
            Err(error)
        } else {
            // Exclude our own reservation: this would replace it, not add
            // another empty heap. Recheck current spare policy and capacity.
            match pool.precreate_decision(len, false) {
                PrecreateDecision::Fit => { pre_count(PRE_FIT); Ok(()) }
                PrecreateDecision::Refused => { pre_count(PRE_REFUSED); Err(Failed) }
                PrecreateDecision::Cap => { pre_count(PRE_CAP); Err(NoFit) }
                PrecreateDecision::Make => {
                    pool.install(Heap { heap, free: Free::first_taken(HEAP, 0), empty_since: None });
                    reservation.complete(pool);
                    pre_count(PRE_INSTALLED);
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
    // Reservation drops before the growth gate, after driver release.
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
    let piece = match probe_piece(Kind::Upload, len) {
        Probe::Fit(piece) => piece,
        Probe::Miss => return Err(UploadAheadError::NoFit),
        Probe::Refused => return Err(UploadAheadError::Failed),
    };
    place_piece(
        device,
        Kind::Upload,
        pool,
        size,
        D3D12_RESOURCE_STATE_GENERIC_READ,
        D3D12_RESOURCE_FLAG_NONE,
        false,
        len,
        piece,
    ).ok_or(UploadAheadError::Failed)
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
    let piece = take_with_growth(device, kind, len, grow)?;
    place_piece(device, kind, pool, size, state, flags, grow, len, piece)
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
    let (heap, number, at) = take(device, kind, len)?;
    crate::hostmem::piece(pool, kind.place(), len);
    Some(Tiles { heap, number, at, len, kind, pool })
}

/// For the line of `crate::made`: buffers placed and given back since the
/// start, pieces lost, heaps held, heaps released since the start.
pub(crate) fn counts() -> [u64; 5] {
    let heaps = pools().iter().map(|p| p.heaps.iter().flatten().count() as u64).sum();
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
    fn v29_cold_trim_requires_idle_empty_and_no_recent_growth() {
        let start = Instant::now();
        let now = start + COLD_EMPTY_AGE;
        assert!(!cold_trim_eligible(now, None, None, None));
        assert!(!cold_trim_eligible(now - Duration::from_millis(1), Some(start), None, None));
        assert!(cold_trim_eligible(now, Some(start), Some(start), None));
        assert!(!cold_trim_eligible(now, Some(start), Some(now), None));
        assert!(!cold_trim_eligible(now, Some(start), Some(start), Some(now + COLD_REGROWTH_BACKOFF)));
        assert!(cold_trim_eligible(now + COLD_REGROWTH_BACKOFF, Some(start), Some(start), Some(now + COLD_REGROWTH_BACKOFF)));
        assert_eq!(cold_spare_limit(Kind::Upload), 1);
        for kind in [Kind::Card, Kind::ReadBack, Kind::Shared] {
            assert_eq!(cold_spare_limit(kind), 0);
        }
    }

    #[test]
    fn v29_optional_growth_defers_during_or_after_mandatory_demand() {
        assert!(precreate_quiet(0, 0, 1));
        assert!(!precreate_quiet(1, 0, 1));
        assert!(!precreate_quiet(0, 1000, 1000 + PRECREATE_QUIET_MS - 1));
        assert!(precreate_quiet(0, 1000, 1000 + PRECREATE_QUIET_MS));
        assert!(!precreate_quiet(1, 1000, 1000 + PRECREATE_QUIET_MS));
        assert!(!precreate_quiet(0, 1000, 999));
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
