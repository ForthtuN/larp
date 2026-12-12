//! Sampled counterfactual searches, not a second allocator. Exact visit
//! counts and selected tuples are the primary load-independent metrics.
//! CPU cycles are thread-accounted cycles, not CPU microseconds. Timings
//! include timer/API cost and cache effects; wall time includes scheduling.
use super::{Kind, Pool, SearchChoice, SearchWork, choose_piece, fullest_fit_fast_counted, fullest_fit_legacy};
use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

const SAMPLE_MASK: u64 = 511;
const MAX_SLOTS: usize = 64;
const MAX_HOLES: usize = 4096;
const PAIRS_PER_REPORT: u64 = 24;
const LABELS: [&str; 4] = ["card", "upload", "readback", "shared"];

thread_local! {
    static SEQ: Cell<[u64; 4]> = Cell::new(std::array::from_fn(|i| {
        // SAFETY: reads the calling thread identifier.
        let thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        (u64::from(thread).wrapping_mul(0x9e3779b97f4a7c15).rotate_right(19)
            .wrapping_add(i as u64 * 137)) & 1023
    }));
}

// One sample per thread/kind per block of 512, with staggered offsets.
// Alternate which algorithm goes first; keep the two orders separate.
fn sample_order(n: u64) -> Option<bool> {
    let block = n >> 9;
    let mix = block.wrapping_mul(0x9e3779b97f4a7c15).rotate_right(19);
    ((n & SAMPLE_MASK) == (mix & SAMPLE_MASK)).then_some(block & 1 != 0)
}

#[inline]
pub(super) fn sample(kind: Kind) -> Option<bool> {
    if !crate::perf_flags::heap_search_diag() { return None; }
    let order = SEQ.try_with(|seq| {
        let mut counters = seq.get();
        let n = counters[kind as usize];
        counters[kind as usize] = n.wrapping_add(1);
        seq.set(counters);
        sample_order(n)
    }).ok().flatten()?;
    let i = kind as usize;
    if BUDGET[i].fetch_update(Relaxed, Relaxed, |n| n.checked_sub(1)).is_err() {
        CAPPED[i].fetch_add(1, Relaxed);
        return None;
    }
    // Resolve the cached setting before acquiring POOLS.
    let _ = crate::perf_flags::heap_tuning();
    Some(order)
}

#[inline]
pub(super) fn ns(d: Duration) -> u64 {
    d.as_nanos().min(u128::from(u64::MAX)) as u64
}

fn cycles() -> Option<u64> {
    use windows_sys::Win32::System::Threading::GetCurrentThread;
    use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;
    let mut count = 0u64;
    // SAFETY: current-thread pseudo-handle and writable output.
    let ok = unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut count) };
    (ok != 0).then_some(count)
}

fn cycle_delta(start: Option<u64>, end: Option<u64>) -> Option<u64> {
    start.zip(end).and_then(|(a, b)| b.checked_sub(a)).filter(|&n| n != 0)
}

fn timed(f: impl FnOnce() -> SearchChoice) -> (SearchChoice, u64, Option<u64>) {
    let cpu = cycles();
    let start = Instant::now();
    let result = std::hint::black_box(f());
    let wall = ns(start.elapsed());
    let cpu = cycle_delta(cpu, cycles());
    (result, wall, cpu)
}

// Generate fixed-size, saturating cumulative counters. No heap allocation.
macro_rules! totals {
    ($($field:ident),+ $(,)?) => {
        #[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
        pub(super) struct Totals { $($field: u64,)+ max_observer_ns: u64 }
        impl Totals {
            const ZERO: Self = Self { $($field: 0,)+ max_observer_ns: 0 };
            fn add(&mut self, a: Self) {
                $(self.$field = self.$field.saturating_add(a.$field);)+
                self.max_observer_ns = self.max_observer_ns.max(a.max_observer_ns);
            }
        }
    }
}
totals!(
    samples, active_fast, matched, hits, requested_bytes,
    legacy_heaps, fast_heaps, legacy_holes, fast_holes,
    legacy_wall_ns, fast_wall_ns, cycle_pairs, legacy_cycles, fast_cycles,
    empty_wall_ns, empty_cycles, cycle_fast_wins, cycle_fast_losses,
    pool_acquire_ns, observer_ns, oversized,
);

static TOTALS: Mutex<[[Totals; 2]; 4]> = Mutex::new([[Totals::ZERO; 2]; 4]);
static DROPPED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static CAPPED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static BUDGET: [AtomicU64; 4] = [const { AtomicU64::new(PAIRS_PER_REPORT) }; 4];
// All driver create calls when enabled, not just slow events.
static CREATE: [[AtomicU64; 4]; 4] = [const { [const { AtomicU64::new(0) }; 4] }; 4];

pub(super) fn driver_create(kind: Kind, wall: u64, ok: bool) {
    let s = &CREATE[kind as usize];
    s[0].fetch_add(1, Relaxed);
    s[1].fetch_add(u64::from(!ok), Relaxed);
    s[2].fetch_add(wall, Relaxed);
    s[3].fetch_max(wall, Relaxed);
}

// Called under the original POOLS guard. No new lock, allocation, logging,
// heap creation or mutation. Only the configured search result is used.
pub(super) fn compare(
    pool: &Pool, len: u64, fast_first: bool, active_fast: bool,
    wait_ns: u64,
) -> (SearchChoice, Totals) {
    let observer = Instant::now();
    if pool.heaps.len() > MAX_SLOTS ||
        pool.heaps.iter().flatten().map(|h| h.free.pieces.len()).sum::<usize>() > MAX_HOLES
    {
        let elapsed = ns(observer.elapsed());
        return (choose_piece(pool, len, active_fast), Totals {
            oversized: 1, observer_ns: elapsed, max_observer_ns: elapsed, ..Totals::ZERO
        });
    }
    let best_fit = crate::perf_flags::heap_tuning();
    let heaps = || pool.heaps.iter().enumerate().filter_map(|(i, h)| Some((i, &h.as_ref()?.free)));
    // Time the real uncounted search functions. Count visits separately.
    let legacy = || choose_piece(pool, len, false);
    let fast = || choose_piece(pool, len, true);
    let (a, b) = if fast_first {
        let b = timed(fast);
        (timed(legacy), b)
    } else {
        let a = timed(legacy);
        (a, timed(fast))
    };
    let mut old = SearchWork::default();
    let mut new = SearchWork::default();
    let ac = fullest_fit_legacy::<true>(heaps(), len, best_fit, &mut old);
    let bc = fullest_fit_fast_counted::<true>(heaps(), len, best_fit, &mut new);
    let actual = if active_fast { b.0 } else { a.0 };
    // Empty timing region: calibration, never automatically subtracted.
    let (_, empty_wall, empty_cpu) = timed(|| None);
    let cycle_pair = a.2.zip(b.2).zip(empty_cpu);
    // Approximate added lock hold time above the configured search alone.
    let elapsed = ns(observer.elapsed()).saturating_sub(if active_fast { b.1 } else { a.1 });
    (actual, Totals {
        samples: 1, active_fast: u64::from(active_fast),
        matched: u64::from(a.0 == b.0 && ac == actual && bc == actual),
        hits: u64::from(actual.is_some()), requested_bytes: len,
        legacy_heaps: old.heaps, fast_heaps: new.heaps, legacy_holes: old.holes, fast_holes: new.holes,
        legacy_wall_ns: a.1, fast_wall_ns: b.1,
        cycle_pairs: u64::from(cycle_pair.is_some()),
        legacy_cycles: cycle_pair.map_or(0, |p| p.0.0), fast_cycles: cycle_pair.map_or(0, |p| p.0.1),
        empty_wall_ns: empty_wall, empty_cycles: cycle_pair.map_or(0, |p| p.1),
        cycle_fast_wins: u64::from(cycle_pair.is_some_and(|p| p.0.1 < p.0.0)),
        cycle_fast_losses: u64::from(cycle_pair.is_some_and(|p| p.0.1 > p.0.0)),
        pool_acquire_ns: wait_ns, observer_ns: elapsed, max_observer_ns: elapsed, oversized: 0,
    })
}

// Called only after unlocking POOLS. Never wait for the reporting lock.
pub(super) fn record(kind: Kind, fast_first: bool, sample: Totals) {
    if let Ok(mut totals) = TOTALS.try_lock() {
        totals[kind as usize][usize::from(fast_first)].add(sample);
    } else {
        DROPPED[kind as usize].fetch_add(1, Relaxed);
    }
}

pub(super) fn report() {
    if !crate::perf_flags::heap_search_diag() { return; }
    // The existing reporting cadence is approximately five seconds.
    for budget in &BUDGET { budget.store(PAIRS_PER_REPORT, Relaxed); }
    let snapshot = match TOTALS.try_lock() {
        Ok(t) => *t,
        Err(_) => return,
    };
    let best_fit = crate::perf_flags::heap_tuning();
    // Log only after releasing diagnostic lock. Never scan POOLS here.
    for (i, orders) in snapshot.into_iter().enumerate() {
        let [creates, create_failed, create_wall_ns, create_max_ns] =
            CREATE[i].each_ref().map(|a| a.load(Relaxed));
        let dropped = DROPPED[i].load(Relaxed);
        let capped = CAPPED[i].load(Relaxed);
        if creates != 0 || dropped != 0 || capped != 0 {
            tracing::info!(kind = LABELS[i], creates, create_failed, create_wall_ns, create_max_ns,
                dropped, capped, "heap paired search driver cumulative");
        }
        for (order, t) in orders.into_iter().enumerate() {
            if t.samples == 0 && t.oversized == 0 { continue; }
            tracing::info!(
                kind = LABELS[i], best_fit, fast_first = order != 0, samples = t.samples,
                active_fast = t.active_fast, matched = t.matched, hits = t.hits,
                requested_bytes = t.requested_bytes, legacy_heaps = t.legacy_heaps,
                fast_heaps = t.fast_heaps, legacy_holes = t.legacy_holes, fast_holes = t.fast_holes,
                legacy_wall_ns = t.legacy_wall_ns, fast_wall_ns = t.fast_wall_ns,
                cycle_pairs = t.cycle_pairs, legacy_cycles = t.legacy_cycles, fast_cycles = t.fast_cycles,
                empty_wall_ns = t.empty_wall_ns, empty_cycles = t.empty_cycles,
                cycle_fast_wins = t.cycle_fast_wins, cycle_fast_losses = t.cycle_fast_losses,
                pool_acquire_ns = t.pool_acquire_ns, observer_ns = t.observer_ns,
                max_observer_ns = t.max_observer_ns, oversized = t.oversized,
                "heap paired search cumulative"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{Free, STEP};
    use std::collections::BTreeMap;

    #[test]
    fn one_sample_per_block_and_alternating_order() {
        for block in 0..1024u64 {
            let selected: Vec<_> = (block * 512..(block + 1) * 512).filter_map(sample_order).collect();
            assert_eq!(selected, vec![block & 1 != 0]);
        }
    }

    #[test]
    fn aggregation_preserves_pairs_and_observer_max() {
        let mut a = Totals::ZERO;
        let b = Totals { samples: 1, matched: 1, cycle_pairs: 1, legacy_holes: 10,
            fast_holes: 4, observer_ns: 100, max_observer_ns: 100, ..Totals::ZERO };
        a.add(b);
        a.add(Totals { observer_ns: 40, max_observer_ns: 40, oversized: 1, ..Totals::ZERO });
        assert_eq!((a.samples, a.matched, a.cycle_pairs, a.legacy_holes, a.fast_holes), (1, 1, 1, 10, 4));
        assert_eq!((a.observer_ns, a.max_observer_ns, a.oversized), (140, 100, 1));
    }

    #[test]
    fn invalid_cycle_samples_are_not_zero_cost() {
        assert_eq!(cycle_delta(None, Some(100)), None);
        assert_eq!(cycle_delta(Some(100), Some(99)), None);
        assert_eq!(cycle_delta(Some(100), Some(100)), None);
        assert_eq!(cycle_delta(Some(100), Some(200)), Some(100));
    }

    #[test]
    fn counted_search_matches_uninstrumented_and_visits() {
        // One fragmented miss, one tight fit, one larger skipped heap.
        let heaps = [
            Free { pieces: BTreeMap::from([(0, STEP), (2 * STEP, STEP)]), bytes: 2 * STEP },
            Free { pieces: BTreeMap::from([(0, 2 * STEP)]), bytes: 2 * STEP },
            Free { pieces: BTreeMap::from([(0, 4 * STEP), (5 * STEP, 2 * STEP)]), bytes: 6 * STEP },
        ];
        for best_fit in [false, true] {
            let len = 2 * STEP;
            let mut a = SearchWork::default();
            let mut b = SearchWork::default();
            let old = fullest_fit_legacy::<true>(heaps.iter().enumerate(), len, best_fit, &mut a);
            let fast = fullest_fit_fast_counted::<true>(heaps.iter().enumerate(), len, best_fit, &mut b);
            let baseline = heaps.iter().enumerate().filter_map(|(i,h)| {
                let (at,n) = h.fit_policy(len,best_fit)?;
                Some((h.bytes,i,at,n))
            }).min_by_key(|&(free,..)| free);
            assert_eq!(old, baseline);
            assert_eq!(fast, baseline);
            assert_eq!(fast, super::super::fullest_fit_fast(heaps.iter().enumerate(),len,best_fit));
            assert_eq!(a, SearchWork { heaps: 3, holes: if best_fit { 5 } else { 4 } });
            assert_eq!(b, SearchWork { heaps: 2, holes: 3 });
        }
    }
}
