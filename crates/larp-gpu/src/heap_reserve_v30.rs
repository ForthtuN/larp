//! V3.0 upload reserve policy. No driver calls, timers, locks, heap scans,
//! or worker ownership here. The caller supplies process-relative monotonic
//! milliseconds, authoritative pool state and fence information.
//! The existing standby worker remains the sole optional creator.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(crate) const ARENA_BYTES: u64 = 32 << 20;
pub(crate) const HEAP_BYTES: u64 = 128 << 20;
pub(crate) const EMPTY_CAP: usize = 2;
const RAM_FLOOR: u64 = 2 << 30;
const RAM_RECOVER: u64 = RAM_FLOOR + (512 << 20);
const REUSE_RECENT_MS: u64 = 2_000;
const WINDOW_MS: u64 = 32;
// Driver creation latency remains useful much longer than consumption
// rate. Only the rate from the immediately preceding 32 ms window is used.
const LATENCY_RECENT_MS: u64 = 120_000;
const MAX_LEAD_MS: u64 = 100;
const LEAD_MARGIN_MS: u64 = 4;

#[derive(Clone, Copy, Debug)]
pub(crate) struct PredictionInput {
    /// Successfully consumed, placement-aligned arena bytes in a completed
    /// recent window. Dedicated buffers and failed requests are excluded.
    pub(crate) consumed_bytes: u64,
    pub(crate) window_ms: u64,
    /// Recent successful allocation latency (including driver/map work).
    pub(crate) create_ms: u64,
    /// Usable space in the current arena, not the size of the whole heap.
    pub(crate) remaining_bytes: u64,
}

/// Forecast crossing the end of the current arena during allocation lead
/// time. Never ask for more than one 32 MiB standby. This is a hint, not a
/// reservation, and cannot authorize heap creation or GPU memory reuse.
pub(crate) fn predict(input: PredictionInput) -> bool {
    if input.window_ms == 0 || input.consumed_bytes == 0 {
        return false;
    }
    let lead_ms = input.create_ms.max(1).saturating_add(LEAD_MARGIN_MS).min(MAX_LEAD_MS);
    let expected = (u128::from(input.consumed_bytes) * u128::from(lead_ms))
        .div_ceil(u128::from(input.window_ms))
        .min(u128::from(ARENA_BYTES)) as u64;
    expected >= input.remaining_bytes
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AdaptiveInput {
    pub(crate) available_ram: Option<u64>,
    /// Last authoritative empty-heap retention policy, not current occupancy.
    pub(crate) previous_limit: usize,
    pub(crate) recently_reused: bool,
    pub(crate) predicted_demand: bool,
}

/// The second empty heap is optional. Unknown/low RAM always restores one.
/// Re-enter the two-heap state only above the higher recovery threshold.
/// Recent proven use or forecast demand is required to enter the state.
/// Once established, do not cold-trim just because a burst ended.
pub(crate) fn reserve_limit(input: AdaptiveInput) -> usize {
    let Some(ram) = input.available_ram else { return 1 };
    if input.previous_limit < EMPTY_CAP && !input.recently_reused && !input.predicted_demand {
        return 1;
    }
    let floor = if input.previous_limit >= EMPTY_CAP { RAM_FLOOR } else { RAM_RECOVER };
    if ram >= floor { EMPTY_CAP } else { 1 }
}

/// The cap includes a speculative creation in flight. Existing trim code
/// must still remove only fully empty heaps and leave live slots untouched.
pub(crate) fn retained_limit(limit: usize, reserved: bool) -> usize {
    limit.min(EMPTY_CAP - usize::from(reserved))
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AdmissionInput {
    /// Sampled immediately before optional driver work. Unknown fails closed.
    pub(crate) available_ram: Option<u64>,
    pub(crate) empty_heaps: usize,
    pub(crate) reserved: bool,
    pub(crate) limit: usize,
    pub(crate) fits: bool,
    pub(crate) refused: bool,
    pub(crate) mandatory_pending: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Admission {
    Make,
    AlreadyFit,
    Refused,
    Busy,
    Pressure,
    Cap,
}

/// Optional admission only. Caller must hold the existing try-only growth
/// gate for its authoritative decision/reservation, and repeat the existing
/// RAM/fit/refusal/cap checks before publication. No sleep or quiet period.
/// `reserved` excludes this caller's own reservation on publication recheck.
pub(crate) fn admission(input: AdmissionInput) -> Admission {
    if input.fits { return Admission::AlreadyFit; }
    if input.refused { return Admission::Refused; }
    if input.mandatory_pending { return Admission::Busy; }
    if !input.available_ram.is_some_and(|ram| ram >= RAM_FLOOR + HEAP_BYTES) {
        return Admission::Pressure;
    }
    if input.reserved || input.empty_heaps >= input.limit.min(EMPTY_CAP) {
        return Admission::Cap;
    }
    Admission::Make
}

/// A required fence may be credited only after its completion. This is
/// advisory evidence, never authority to return a live piece to the pool.
/// Pass (0,0) for already-authoritative empty heaps where no fence is needed.
#[inline]
pub(crate) fn fence_ready(completed: u64, required: u64) -> bool {
    completed >= required
}

// Fixed-size atomic observations. Each rate word is (window index + 1,
// bytes), with a 32-bit saturating byte count. One recent COMPLETE window
// is published when a producer crosses a boundary. No work on idle timers.
struct Observations {
    current: AtomicU64,
    previous: AtomicU64,
    latency: AtomicU64,
    last_reuse: AtomicU64,
}

impl Observations {
    const fn new() -> Self {
        Self {
            current: AtomicU64::new(0),
            previous: AtomicU64::new(0),
            latency: AtomicU64::new(0),
            last_reuse: AtomicU64::new(0),
        }
    }

    fn observe_cut(&self, now_ms: u64, bytes: u64) {
        let Some(epoch) = epoch(now_ms) else { return };
        let bytes = bytes.min(u64::from(u32::MAX)) as u32;
        if bytes == 0 { return; }
        let mut old = self.current.load(Relaxed);
        // Bounded retry: concurrent observational loss is acceptable. The
        // real allocator never waits or depends on these counters.
        for _ in 0..4 {
            let (old_epoch, old_bytes) = unpack(old);
            if old_epoch > epoch { return; }
            let new = pack(epoch, if old_epoch == epoch {
                old_bytes.saturating_add(bytes)
            } else { bytes });
            match self.current.compare_exchange_weak(old, new, Relaxed, Relaxed) {
                Ok(_) => {
                    // A long gap invalidates the old rate; forecast also
                    // checks the exact epoch before using any published data.
                    if old_epoch != 0 && old_epoch.checked_add(1) == Some(epoch) {
                        self.previous.fetch_max(old, Relaxed);
                    }
                    return;
                }
                Err(next) => old = next,
            }
        }
    }

    fn observe_create(&self, now_ms: u64, latency_ms: u64) {
        // Use process-relative time. Fail closed if its 32-bit representation
        // is exhausted (~49 days); a future observation cannot wrap to fresh.
        let Some(stamp) = stamp(now_ms) else { return };
        let latency = latency_ms.max(1).min(u64::from(u32::MAX)) as u32;
        self.latency.fetch_max(pack(stamp, latency), Relaxed);
    }

    fn forecast(&self, now_ms: u64, remaining_bytes: u64) -> Option<bool> {
        let epoch = epoch(now_ms)?;
        let (previous_epoch, bytes) = unpack(self.previous.load(Relaxed));
        if previous_epoch == 0 || previous_epoch.checked_add(1) != Some(epoch) {
            return None;
        }
        let (stamp, latency) = unpack(self.latency.load(Relaxed));
        if stamp == 0 || now_ms.checked_sub(u64::from(stamp - 1))? > LATENCY_RECENT_MS {
            return None;
        }
        Some(predict(PredictionInput {
            consumed_bytes: u64::from(bytes),
            window_ms: WINDOW_MS,
            create_ms: u64::from(latency),
            remaining_bytes,
        }))
    }

    fn note_reuse(&self, now_ms: u64) {
        self.last_reuse.fetch_max(now_ms.saturating_add(1), Relaxed);
    }

    fn recently_reused(&self, now_ms: u64) -> bool {
        let last = self.last_reuse.load(Relaxed);
        last != 0 && now_ms.checked_sub(last - 1).is_some_and(|age| age <= REUSE_RECENT_MS)
    }
}

fn stamp(now_ms: u64) -> Option<u32> {
    u32::try_from(now_ms).ok()?.checked_add(1)
}

fn epoch(now_ms: u64) -> Option<u32> {
    stamp(now_ms / WINDOW_MS)
}

fn pack(stamp: u32, value: u32) -> u64 {
    (u64::from(stamp) << 32) | u64::from(value)
}

fn unpack(word: u64) -> (u32, u32) {
    ((word >> 32) as u32, word as u32)
}

static OBS: Observations = Observations::new();

/// Call after a successful arena cut, using actual aligned consumption.
/// Caller gates observation with heap_v30_predict().
#[inline]
pub(crate) fn observe_cut(now_ms: u64, bytes: u64) {
    OBS.observe_cut(now_ms, bytes);
}

/// Call after successful measured creation, including relevant driver/map
/// work. Caller gates with heap_v30_predict(). Do not sample failed/no-fit
/// host attempts or time spent waiting for unrelated queue locks.
#[inline]
pub(crate) fn observe_create(now_ms: u64, latency_ms: u64) {
    OBS.observe_create(now_ms, latency_ms);
}

/// None means stale/missing data: preserve the caller's existing refill
/// threshold. Some(true) permits an earlier request via the standby worker.
/// Some(false) is not a reason to suppress mandatory demand/recovery.
#[inline]
pub(crate) fn forecast(now_ms: u64, remaining_bytes: u64) -> Option<bool> {
    OBS.forecast(now_ms, remaining_bytes)
}

#[inline]
pub(crate) fn recently_reused(now_ms: u64) -> bool {
    OBS.recently_reused(now_ms)
}

struct Lifecycle {
    count: AtomicU64,
    bytes: AtomicU64,
    age_ms: AtomicU64,
    max_age_ms: AtomicU64,
    byte_ms: AtomicU64,
}

impl Lifecycle {
    const fn new() -> Self {
        Self {
            count: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            age_ms: AtomicU64::new(0),
            max_age_ms: AtomicU64::new(0),
            byte_ms: AtomicU64::new(0),
        }
    }

    fn record(&self, now_ms: u64, born_ms: u64, bytes: u64) {
        let age = now_ms.saturating_sub(born_ms);
        self.count.fetch_add(1, Relaxed);
        self.bytes.fetch_add(bytes, Relaxed);
        self.age_ms.fetch_add(age, Relaxed);
        self.max_age_ms.fetch_max(age, Relaxed);
        self.byte_ms.fetch_add(bytes.saturating_mul(age), Relaxed);
    }
}

static REUSED: Lifecycle = Lifecycle::new();
static TRIMMED: Lifecycle = Lifecycle::new();

/// First useful cut from an empty retained/precreated heap; count once per
/// empty interval. born_ms is the start of that empty interval, not when
/// a previously used heap was originally created. Fences are caller-owned.
pub(crate) fn reserve_reused(
    now_ms: u64, born_ms: u64, bytes: u64, completed_fence: u64, required_fence: u64,
) {
    if bytes == 0 || now_ms < born_ms || !fence_ready(completed_fence, required_fence) {
        return;
    }
    OBS.note_reuse(now_ms);
    REUSED.record(now_ms, born_ms, bytes);
}

/// An empty reserve interval ended unused; normal replacement of a live
/// arena does not qualify. Only call after authoritative removal.
pub(crate) fn reserve_trimmed(now_ms: u64, born_ms: u64, bytes: u64) {
    if bytes != 0 && now_ms >= born_ms {
        TRIMMED.record(now_ms, born_ms, bytes);
    }
}

/// Periodic report outside allocator locks. byte_ms accounts for completed
/// empty intervals only; currently live intervals are not included. Counters
/// are relaxed cumulative snapshots; rare u64 overflow wraps.
pub(crate) fn report() {
    for (outcome, stats) in [("reused", &REUSED), ("trimmed_unused", &TRIMMED)] {
        tracing::info!(
            outcome,
            count = stats.count.load(Relaxed),
            bytes = stats.bytes.load(Relaxed),
            age_ms = stats.age_ms.load(Relaxed),
            max_age_ms = stats.max_age_ms.load(Relaxed),
            byte_ms = stats.byte_ms.load(Relaxed),
            "heap V3.0 reserve empty intervals cumulative"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predicts_next_arena_from_real_consumption_and_latency() {
        let input = PredictionInput {
            consumed_bytes: 16 << 20, window_ms: 32, create_ms: 20,
            remaining_bytes: 12 << 20,
        };
        assert!(predict(input)); // 16 MiB/32 ms * 24 ms
        assert!(!predict(PredictionInput { remaining_bytes: 13 << 20, ..input }));
        assert!(!predict(PredictionInput { create_ms: 2, ..input }));
        assert!(!predict(PredictionInput { consumed_bytes: 0, ..input }));
        assert!(!predict(PredictionInput { window_ms: 0, ..input }));
        assert!(predict(PredictionInput { consumed_bytes: u64::MAX, create_ms: u64::MAX, remaining_bytes: ARENA_BYTES, ..input }));
    }

    #[test]
    fn observation_burst_then_idle_falls_back_without_stale_rate() {
        let obs = Observations::new();
        assert_eq!(obs.forecast(0, 0), None);
        obs.observe_create(0, 20);
        obs.observe_cut(1, 8 << 20);
        obs.observe_cut(20, 8 << 20);
        assert_eq!(obs.forecast(31, 1 << 20), None);
        obs.observe_cut(32, 1 << 20);
        assert_eq!(obs.forecast(32, 12 << 20), Some(true));
        assert_eq!(obs.forecast(32, 13 << 20), Some(false));
        assert_eq!(obs.forecast(64, 0), None);
        obs.observe_cut(96, 1 << 20);
        assert_eq!(obs.forecast(96, 0), None); // skipped a window
        obs.observe_cut(120_000, 1 << 20);
        obs.observe_cut(120_032, 1 << 20);
        assert_eq!(obs.forecast(120_032, 0), None); // latency stale
    }

    #[test]
    fn ram_and_reuse_hysteresis_preserves_hard_floor() {
        let input = AdaptiveInput {
            available_ram: Some(RAM_RECOVER), previous_limit: 1,
            recently_reused: true, predicted_demand: false,
        };
        assert_eq!(reserve_limit(input), 2);
        let middle = Some(RAM_FLOOR + HEAP_BYTES);
        assert_eq!(reserve_limit(AdaptiveInput { available_ram: middle, ..input }), 1);
        assert_eq!(reserve_limit(AdaptiveInput { available_ram: middle, previous_limit: 2, ..input }), 2);
        assert_eq!(reserve_limit(AdaptiveInput { available_ram: Some(RAM_FLOOR - 1), previous_limit: 2, ..input }), 1);
        assert_eq!(reserve_limit(AdaptiveInput { available_ram: None, previous_limit: 2, ..input }), 1);
        assert_eq!(reserve_limit(AdaptiveInput { recently_reused: false, ..input }), 1);
        assert_eq!(reserve_limit(AdaptiveInput { recently_reused: false, previous_limit: 2, ..input }), 2);
        assert_eq!(reserve_limit(AdaptiveInput { recently_reused: false, predicted_demand: true, ..input }), 2);
        let obs = Observations::new();
        assert!(!obs.recently_reused(0));
        obs.note_reuse(100);
        assert!(obs.recently_reused(100 + REUSE_RECENT_MS));
        assert!(!obs.recently_reused(101 + REUSE_RECENT_MS));
    }

    #[test]
    fn admission_never_exceeds_two_including_reservation() {
        let input = AdmissionInput {
            available_ram: Some(RAM_FLOOR + HEAP_BYTES), empty_heaps: 1,
            reserved: false, limit: 2, fits: false, refused: false, mandatory_pending: false,
        };
        assert_eq!(admission(input), Admission::Make);
        assert_eq!(admission(AdmissionInput { empty_heaps: 2, limit: usize::MAX, ..input }), Admission::Cap);
        assert_eq!(admission(AdmissionInput { reserved: true, ..input }), Admission::Cap);
        assert_eq!(admission(AdmissionInput { limit: 1, ..input }), Admission::Cap);
        assert_eq!(admission(AdmissionInput { available_ram: None, ..input }), Admission::Pressure);
        assert_eq!(admission(AdmissionInput { available_ram: Some(RAM_FLOOR + HEAP_BYTES - 1), ..input }), Admission::Pressure);
        assert_eq!(admission(AdmissionInput { mandatory_pending: true, ..input }), Admission::Busy);
        assert_eq!(admission(AdmissionInput { refused: true, ..input }), Admission::Refused);
        assert_eq!(admission(AdmissionInput { fits: true, ..input }), Admission::AlreadyFit);
        assert_eq!(retained_limit(2, true), 1);
        assert_eq!(retained_limit(2, false), 2);
        assert_eq!(retained_limit(1, true), 1);
    }

    #[test]
    fn fence_and_empty_interval_cost() {
        assert!(!fence_ready(9, 10));
        assert!(fence_ready(10, 10));
        assert!(fence_ready(11, 10));
        let life = Lifecycle::new();
        life.record(20, 10, HEAP_BYTES);
        life.record(40, 20, HEAP_BYTES);
        assert_eq!(life.count.load(Relaxed), 2);
        assert_eq!(life.bytes.load(Relaxed), 2 * HEAP_BYTES);
        assert_eq!(life.age_ms.load(Relaxed), 30);
        assert_eq!(life.max_age_ms.load(Relaxed), 20);
        assert_eq!(life.byte_ms.load(Relaxed), 30 * HEAP_BYTES);
    }
}
