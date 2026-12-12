//! Standalone CPU-only heap laboratory. Actual Free/singleflight/policy helpers
//! are extracted from the checked-out production source by extract.py.
//! Heap lifecycle, driver latency and workload are models, not D3D12 tests.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

// Only external dependencies of the extracted pure helpers.
mod perf_flags {
    pub fn heap_tuning() -> bool { true }
}
mod stream_diag {
    pub struct Scope;
    impl Scope {
        pub fn new(_: &str) -> Self { Self }
    }
}

include!(env!("HEAP_HELPERS"));

const MIB: u64 = 1 << 20;
const TICK: Duration = Duration::from_millis(100);
const TICKS: usize = 4800;
const SEEDS: [u64; 3] = [17, 103, 20261212];
const KINDS: [Kind; 4] = [Kind::Card, Kind::Upload, Kind::ReadBack, Kind::Shared];

#[derive(Clone, Copy, Debug)]
enum Workload { Streaming, Fragmented, BurstIdle, Pressure, LongIdle, PressureIdle }

impl Workload {
    const ALL: [Self; 6] = [Self::Streaming, Self::Fragmented, Self::BurstIdle, Self::Pressure, Self::LongIdle, Self::PressureIdle];
    fn name(self) -> &'static str {
        match self {
            Self::Streaming => "streaming",
            Self::Fragmented => "fragmented",
            Self::BurstIdle => "burst_idle",
            Self::Pressure => "pressure",
            Self::LongIdle => "long_idle",
            Self::PressureIdle => "pressure_idle",
        }
    }
}

#[derive(Clone, Copy)]
struct Policy {
    name: &'static str,
    best_fit: bool,
    cold_trim: bool,
    fast_fit: bool,
    // Alternate cold-age policies are experiments in the lifecycle model.
    // Zero uses the exact current production helper.
    cold_age_secs: u64,
    pressure_age_secs: u64,
}

const POLICIES: [Policy; 7] = [
    Policy { name: "first_fit_v28_model", best_fit: false, cold_trim: false, fast_fit: false, cold_age_secs: 0, pressure_age_secs: 0 },
    Policy { name: "best_fit_v28_model", best_fit: true, cold_trim: false, fast_fit: false, cold_age_secs: 0, pressure_age_secs: 0 },
    Policy { name: "best_fit_v29_model", best_fit: true, cold_trim: true, fast_fit: false, cold_age_secs: 0, pressure_age_secs: 0 },
    Policy { name: "fast_best_fit_v29_model", best_fit: true, cold_trim: true, fast_fit: true, cold_age_secs: 0, pressure_age_secs: 0 },
    Policy { name: "cold_30_model", best_fit: true, cold_trim: true, fast_fit: true, cold_age_secs: 30, pressure_age_secs: 30 },
    Policy { name: "cold_adaptive_model", best_fit: true, cold_trim: true, fast_fit: true, cold_age_secs: 120, pressure_age_secs: 30 },
    Policy { name: "fast_best_fit_v28_model", best_fit: true, cold_trim: false, fast_fit: true, cold_age_secs: 0, pressure_age_secs: 0 },
];

fn model_cold_eligible(policy: Policy, now: Instant, empty_since: Option<Instant>,
    last_growth: Option<Instant>, backoff: Option<Instant>, pressure: bool) -> bool {
    if policy.cold_age_secs == 0 {
        return cold_trim_eligible(now, empty_since, last_growth, backoff);
    }
    let age = Duration::from_secs(if pressure { policy.pressure_age_secs } else { policy.cold_age_secs });
    empty_since.is_some_and(|at| now.saturating_duration_since(at) >= age)
        && last_growth.is_none_or(|at| now.saturating_duration_since(at) >= age)
        && backoff.is_none_or(|at| now >= at)
}

struct Rng(u64);
impl Rng {
    fn next(&mut self, n: u64) -> u64 {
        assert!(n > 0);
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

#[derive(Clone, Copy)]
enum Event {
    Allocate { id: u64, kind: Kind, size: u64 },
    Free(u64),
}

#[derive(Default)]
struct Tick {
    events: Vec<Event>,
    low_ram: bool,
    over_card_target: bool,
}

fn make_trace(workload: Workload, seed: u64, ticks: usize) -> Vec<Tick> {
    assert!(ticks >= 2 && seed != 0);
    let mut trace: Vec<Tick> = (0..ticks).map(|_| Tick::default()).collect();
    let mut rng = Rng(seed);
    let mut id = 0;
    for t in 0..ticks {
        let phase = t % 1200;
        let low_ram = matches!(workload, Workload::Pressure | Workload::PressureIdle) && phase >= 400 && phase < 850;
        let over_card_target = matches!(workload, Workload::Pressure | Workload::PressureIdle) && phase >= 550 && phase < 950;
        trace[t].low_ram = low_ram;
        trace[t].over_card_target = over_card_target;
        if t + 1 == ticks { continue; }
        let count = match workload {
            Workload::Streaming => 36 + rng.next(25),
            Workload::Fragmented => 40 + rng.next(24),
            Workload::BurstIdle if phase < 280 => 72 + rng.next(24),
            Workload::BurstIdle => 0,
            Workload::Pressure => 30 + rng.next(35),
            Workload::LongIdle if t % 2400 < 280 => 72 + rng.next(24),
            Workload::LongIdle => 0,
            Workload::PressureIdle if phase < 280 || phase >= 900 => 60 + rng.next(24),
            Workload::PressureIdle => 0,
        };
        for _ in 0..count {
            let k = rng.next(100);
            let kind = if k < 48 { Kind::Upload } else if k < 73 { Kind::Card }
                else if k < 91 { Kind::ReadBack } else { Kind::Shared };
            // Mostly small pieces, with occasional 8–32 MiB requests.
            let size = match rng.next(100) {
                0..=64 => 1 + rng.next(16 * STEP),
                65..=91 => 1 + rng.next(128 * STEP),
                _ => 1 + rng.next(MOST),
            };
            let lifetime = match workload {
                Workload::Fragmented if rng.next(100) < 6 => 90 + rng.next(260),
                Workload::Fragmented => 1 + rng.next(12),
                _ if kind == Kind::Upload => 1 + rng.next(5),
                _ => 1 + rng.next(18),
            };
            let free_at = (t + lifetime as usize).min(ticks - 1);
            trace[t].events.push(Event::Allocate { id, kind, size });
            trace[free_at].events.push(Event::Free(id));
            id += 1;
        }
    }
    trace
}

struct ModelHeap {
    free: Free,
    empty_since: Option<Instant>,
}

impl ModelHeap {
    fn empty(&self) -> bool { self.free.empty(HEAP) }
}

#[derive(Default)]
struct ModelPool {
    heaps: Vec<Option<ModelHeap>>,
    last_growth: Option<Instant>,
    last_cold_trim: Option<Instant>,
    backoff_until: Option<Instant>,
}

#[derive(Clone, Copy)]
struct Allocation {
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
}

#[derive(Default, Debug, PartialEq, Eq)]
struct Metrics {
    allocations: u64,
    creates: u64,
    releases: u64,
    cold_releases: u64,
    regrowths: u64,
    fragmented_misses: u64,
    peak_pc: u64,
    peak_card: u64,
    pc_byte_ticks: u128,
    card_byte_ticks: u128,
    empty_byte_ticks: u128,
    partial_free_byte_ticks: u128,
    peak_live: u64,
}

struct Model {
    policy: Policy,
    pools: [ModelPool; 4],
    live: BTreeMap<u64, Allocation>,
    live_bytes: u64,
    last_cold_check: Option<Instant>,
    metrics: Metrics,
}

impl Model {
    fn new(policy: Policy) -> Self {
        Self {
            policy,
            pools: std::array::from_fn(|_| ModelPool::default()),
            live: BTreeMap::new(),
            live_bytes: 0,
            last_cold_check: None,
            metrics: Metrics::default(),
        }
    }

    fn allocate(&mut self, id: u64, kind: Kind, size: u64, now: Instant) {
        let len = piece_len(size).expect("workload only uses placed-size allocations");
        let pool = &mut self.pools[kind as usize];
        // Same fullest-heap selection as probe_piece. The heap lifecycle
        // below is a model; the piece operations are production Rust.
        let fit = if self.policy.fast_fit {
            fullest_fit_fast(
                pool.heaps.iter().enumerate().filter_map(|(i, h)| Some((i, &h.as_ref()?.free))),
                len, self.policy.best_fit,
            )
        } else { pool.heaps.iter().enumerate().filter_map(|(i, h)| {
            let h = h.as_ref()?;
            let (at, hole) = h.free.fit_policy(len, self.policy.best_fit)?;
            Some((h.free.bytes, i, at, hole))
        }).min_by_key(|&(free, ..)| free) };
        let (heap, at) = if let Some((_, i, at, hole)) = fit {
            let h = pool.heaps[i].as_mut().unwrap();
            h.free.take(at, hole, len);
            h.empty_since = None;
            (i, at)
        } else {
            if pool.heaps.iter().flatten().map(|h| h.free.bytes).sum::<u64>() >= len {
                self.metrics.fragmented_misses += 1;
            }
            self.metrics.creates += 1;
            if pool.last_cold_trim.take().is_some_and(|at| now.saturating_duration_since(at) < COLD_REGROWTH_BACKOFF) {
                self.metrics.regrowths += 1;
                pool.backoff_until = Some(now + COLD_REGROWTH_BACKOFF);
            }
            pool.last_growth = Some(now);
            let h = ModelHeap { free: Free::first_taken(HEAP, len), empty_since: None };
            let i = if let Some(i) = pool.heaps.iter().position(Option::is_none) {
                pool.heaps[i] = Some(h);
                i
            } else {
                pool.heaps.push(Some(h));
                pool.heaps.len() - 1
            };
            (i, 0)
        };
        assert!(self.live.insert(id, Allocation { kind, heap, at, len }).is_none());
        self.live_bytes += len;
        self.metrics.allocations += 1;
        self.metrics.peak_live = self.metrics.peak_live.max(self.live_bytes);
    }

    fn free(&mut self, id: u64, now: Instant, low_ram: bool, over_target: bool) {
        let a = self.live.remove(&id).expect("free of live allocation");
        self.live_bytes -= a.len;
        let pool = &mut self.pools[a.kind as usize];
        let h = pool.heaps[a.heap].as_mut().expect("live heap was removed");
        h.free.give_back(a.at, a.len);
        if h.empty() {
            h.empty_since = Some(now);
            let limit = empty_limit(a.kind as usize, !low_ram, over_target);
            let other_empty = pool.heaps.iter().enumerate()
                .filter(|(i, h)| *i != a.heap && h.as_ref().is_some_and(ModelHeap::empty)).count();
            if other_empty >= limit {
                pool.heaps[a.heap] = None;
                self.metrics.releases += 1;
            }
        }
    }

    fn trim(&mut self, now: Instant, low_ram: bool, over_target: bool) {
        let upload = &mut self.pools[Kind::Upload as usize];
        let limit = empty_limit(Kind::Upload as usize, !low_ram, false);
        self.metrics.releases += trim_spares(&mut upload.heaps, limit, ModelHeap::empty).len() as u64;
        // Production V2.9 runs this before the legacy card-pressure trim.
        if self.policy.cold_trim && self.last_cold_check.is_none_or(|at| now.saturating_duration_since(at) >= COLD_CHECK_INTERVAL) {
            self.last_cold_check = Some(now);
            for kind in [Kind::ReadBack, Kind::Shared, Kind::Upload, Kind::Card] {
                let pool = &mut self.pools[kind as usize];
                if pool.heaps.iter().flatten().filter(|h| h.empty()).count() <= cold_spare_limit(kind) {
                    continue;
                }
                let candidate = pool.heaps.iter().enumerate().filter_map(|(i, h)| {
                    let h = h.as_ref()?;
                    (h.empty() && model_cold_eligible(self.policy, now, h.empty_since, pool.last_growth, pool.backoff_until,
                        if kind == Kind::Card { over_target } else { low_ram }))
                        .then(|| (i, h.empty_since.unwrap()))
                }).min_by_key(|&(_, at)| at);
                if let Some((i, _)) = candidate {
                    assert!(pool.heaps[i].take().unwrap().empty());
                    pool.last_cold_trim = Some(now);
                    self.metrics.releases += 1;
                    self.metrics.cold_releases += 1;
                    break;
                }
            }
        }
        if over_target {
            let card = &mut self.pools[Kind::Card as usize];
            self.metrics.releases += trim_spares(&mut card.heaps, 0, ModelHeap::empty).len() as u64;
        }
    }

    fn sample(&mut self) {
        let mut pc = 0;
        let mut card = 0;
        let mut empty = 0;
        let mut partial = 0;
        for kind in KINDS {
            for h in self.pools[kind as usize].heaps.iter().flatten() {
                if kind == Kind::Card { card += HEAP; } else { pc += HEAP; }
                if h.empty() { empty += HEAP; } else { partial += h.free.bytes; }
            }
        }
        self.metrics.peak_pc = self.metrics.peak_pc.max(pc);
        self.metrics.peak_card = self.metrics.peak_card.max(card);
        self.metrics.pc_byte_ticks += u128::from(pc);
        self.metrics.card_byte_ticks += u128::from(card);
        self.metrics.empty_byte_ticks += u128::from(empty);
        self.metrics.partial_free_byte_ticks += u128::from(partial);
    }

    // Independent interval accounting checks every byte of every live heap.
    // No adjacent free ranges, no holes, no overlapping pieces or stale IDs.
    fn validate(&self) {
        let mut live: [Vec<Vec<(u64, u64)>>; 4] =
            std::array::from_fn(|i| (0..self.pools[i].heaps.len()).map(|_| Vec::new()).collect());
        let mut live_bytes = 0;
        for a in self.live.values() {
            assert!(a.len > 0 && a.len <= MOST && a.len % STEP == 0 && a.at % STEP == 0);
            assert!(self.pools[a.kind as usize].heaps[a.heap].is_some());
            live[a.kind as usize][a.heap].push((a.at, a.len));
            live_bytes += a.len;
        }
        assert_eq!(live_bytes, self.live_bytes);
        for (pool, by_heap) in self.pools.iter().zip(live.iter_mut()) {
            for (slot, ranges) in pool.heaps.iter().zip(by_heap) {
                let Some(h) = slot else { assert!(ranges.is_empty()); continue; };
                let mut last_free_end = None;
                let mut free_bytes = 0;
                for (&at, &len) in &h.free.pieces {
                    assert!(len > 0 && at % STEP == 0 && len % STEP == 0);
                    assert!(last_free_end.is_none_or(|end| end < at));
                    last_free_end = Some(at + len);
                    free_bytes += len;
                    ranges.push((at, len));
                }
                assert_eq!(free_bytes, h.free.bytes);
                ranges.sort_unstable();
                let mut cursor = 0;
                for &(at, len) in ranges.iter() {
                    assert_eq!(at, cursor, "overlap or missing range");
                    cursor += len;
                }
                assert_eq!(cursor, HEAP);
                assert_eq!(h.empty_since.is_some(), h.empty());
            }
        }
    }
}

fn replay(trace: &[Tick], policy: Policy, validate_every: usize) -> Metrics {
    let start = Instant::now();
    let mut m = Model::new(policy);
    for (i, tick) in trace.iter().enumerate() {
        let now = start + TICK * i as u32;
        for event in &tick.events {
            match *event {
                Event::Allocate { id, kind, size } => m.allocate(id, kind, size, now),
                Event::Free(id) => m.free(id, now, tick.low_ram, tick.over_card_target),
            }
        }
        if i % 10 == 0 { m.trim(now, tick.low_ram, tick.over_card_target); }
        m.sample();
        if i % validate_every == 0 { m.validate(); }
    }
    m.validate();
    assert!(m.live.is_empty());
    assert_eq!(m.live_bytes, 0);
    let remaining = m.pools.iter().map(|p| p.heaps.iter().flatten().count() as u64).sum::<u64>();
    assert_eq!(m.metrics.creates, m.metrics.releases + remaining);
    m.metrics
}

fn mean_mib(byte_ticks: u128, ticks: usize) -> f64 {
    byte_ticks as f64 / ticks as f64 / MIB as f64
}

fn main() {
    println!("workload,seed,policy,allocations,creates,releases,cold_releases,regrowths,fragmented_misses,peak_pc_mib,peak_card_mib,avg_pc_mib,avg_card_mib,avg_empty_mib,avg_partial_free_mib,peak_live_mib,replay_ms");
    for workload in Workload::ALL {
        for seed in SEEDS {
            let trace = make_trace(workload, seed, TICKS);
            // Rotate order to reduce systematic first/last timing bias.
            for i in 0..POLICIES.len() {
                let policy = POLICIES[(i + seed as usize % POLICIES.len()) % POLICIES.len()];
                let began = Instant::now();
                let m = replay(&trace, policy, 64);
                let ms = began.elapsed().as_secs_f64() * 1000.0;
                println!("{},{},{},{},{},{},{},{},{},{},{},{:.3},{:.3},{:.3},{:.3},{},{:.3}",
                    workload.name(), seed, policy.name, m.allocations, m.creates, m.releases,
                    m.cold_releases, m.regrowths, m.fragmented_misses, m.peak_pc / MIB,
                    m.peak_card / MIB, mean_mib(m.pc_byte_ticks, trace.len()),
                    mean_mib(m.card_byte_ticks, trace.len()), mean_mib(m.empty_byte_ticks, trace.len()),
                    mean_mib(m.partial_free_byte_ticks, trace.len()), m.peak_live / MIB, ms);
            }
        }
    }
}

#[cfg(test)]
mod lab_tests {
    use super::*;

    // Independent 64 KiB bitmap oracle. Derive free runs from occupancy,
    // not from Free's BTreeMap or its coalescing implementation.
    fn oracle_runs(occupied: &[bool]) -> Vec<(u64, u64)> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < occupied.len() {
            if occupied[i] { i += 1; continue; }
            let start = i;
            while i < occupied.len() && !occupied[i] { i += 1; }
            out.push((start as u64 * STEP, (i - start) as u64 * STEP));
        }
        out
    }

    #[test]
    fn production_free_matches_bitmap_oracle() {
        for best_fit in [false, true] {
            for seed in SEEDS {
                let mut rng = Rng(seed);
                let mut free = Free::first_taken(HEAP, 0);
                let mut occupied = vec![false; (HEAP / STEP) as usize];
                let mut live: Vec<(u64, u64)> = Vec::new();
                for _ in 0..25_000 {
                    if !live.is_empty() && rng.next(100) < 48 {
                        let index = rng.next(live.len() as u64) as usize;
                        let (at, len) = live.swap_remove(index);
                        let range = &mut occupied[(at / STEP) as usize..((at + len) / STEP) as usize];
                        assert!(range.iter().all(|&b| b));
                        range.fill(false);
                        free.give_back(at, len);
                    } else {
                        let len = (1 + rng.next(MOST / STEP)) * STEP;
                        let runs = oracle_runs(&occupied);
                        let expected = if best_fit {
                            runs.iter().copied().filter(|&(_, n)| n >= len).min_by_key(|&(_, n)| n)
                        } else {
                            runs.iter().copied().find(|&(_, n)| n >= len)
                        };
                        let actual = free.fit_policy(len, best_fit);
                        assert_eq!(actual, expected);
                        assert_eq!(free.fit_fast(len, best_fit), expected);
                        if let Some((at, hole)) = actual {
                            let range = &mut occupied[(at / STEP) as usize..((at + len) / STEP) as usize];
                            assert!(range.iter().all(|&b| !b));
                            range.fill(true);
                            free.take(at, hole, len);
                            live.push((at, len));
                        }
                    }
                    let runs = oracle_runs(&occupied);
                    assert_eq!(free.pieces.iter().map(|(&at, &n)| (at, n)).collect::<Vec<_>>(), runs);
                    assert_eq!(free.bytes, runs.iter().map(|&(_, n)| n).sum::<u64>());
                }
                for (at, len) in live { free.give_back(at, len); }
                assert!(free.empty(HEAP));
                assert_eq!(free.pieces.iter().map(|(&at, &n)| (at, n)).collect::<Vec<_>>(), vec![(0, HEAP)]);
            }
        }
    }

    #[test]
    fn real_singleflight_waiter_rechecks_after_publication() {
        // The channel is just a start notification; wait for the real
        // contention counter before publishing capacity and unlocking.
        let gate = Mutex::new(());
        let stats = GrowthStats::default();
        let capacity = Mutex::new(None);
        let guard = gate.lock().unwrap();
        let (send, receive) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| {
                send.send(()).unwrap();
                match singleflight(&gate, &stats, || {
                    match *capacity.lock().unwrap() {
                        Some(n) => Probe::Fit(n),
                        None => Probe::Miss,
                    }
                }) {
                    GrowthPermit::Fit(n) => Some(n),
                    _ => None,
                }
            });
            let started = receive.recv_timeout(Duration::from_secs(5)).is_ok();
            let deadline = Instant::now() + Duration::from_secs(5);
            while started && stats.contended.load(Ordering::Relaxed) == 0 && Instant::now() < deadline {
                std::thread::yield_now();
            }
            let contended = stats.contended.load(Ordering::Relaxed);
            *capacity.lock().unwrap() = Some(42u32);
            // Unlock before any assertion can panic and join the waiter.
            drop(guard);
            let result = waiter.join().unwrap();
            assert!(started);
            assert_eq!(contended, 1);
            assert_eq!(result, Some(42));
            assert_eq!(stats.creates.load(Ordering::Relaxed), 0);
            assert_eq!(stats.recheck_hits.load(Ordering::Relaxed), 1);
        });
    }

    #[test]
    fn seeded_replay_is_deterministic_and_conserves_all_intervals() {
        for workload in Workload::ALL {
            let trace = make_trace(workload, 17, 240);
            for policy in POLICIES {
                let first = replay(&trace, policy, 1);
                let second = replay(&trace, policy, 7);
                assert_eq!(first, second);
            }
            assert_eq!(replay(&trace, POLICIES[2], 7), replay(&trace, POLICIES[3], 7));
            assert_eq!(replay(&trace, POLICIES[1], 7), replay(&trace, POLICIES[6], 7));
        }
    }

    #[test]
    fn v28_fast_fit_preserves_every_placement_and_pool_state() {
        // The correction candidate must preserve V2.8 retention, not merely
        // agree with V2.9's aggregate counters. Compare the chosen slot,
        // offset and length at EVERY allocation on paired traces.
        for workload in Workload::ALL {
            for seed in SEEDS {
                let trace = make_trace(workload, seed, TICKS);
                let start = Instant::now();
                let mut old = Model::new(POLICIES[1]);
                let mut fast = Model::new(POLICIES[6]);
                for (i, tick) in trace.iter().enumerate() {
                    let now = start + TICK * i as u32;
                    for event in &tick.events {
                        match *event {
                            Event::Allocate { id, kind, size } => {
                                old.allocate(id, kind, size, now);
                                fast.allocate(id, kind, size, now);
                                let a = old.live[&id];
                                let b = fast.live[&id];
                                assert_eq!((a.kind as usize, a.heap, a.at, a.len),
                                    (b.kind as usize, b.heap, b.at, b.len),
                                    "{} seed {seed} allocation {id}", workload.name());
                            }
                            Event::Free(id) => {
                                old.free(id, now, tick.low_ram, tick.over_card_target);
                                fast.free(id, now, tick.low_ram, tick.over_card_target);
                            }
                        }
                    }
                    if i % 10 == 0 {
                        old.trim(now, tick.low_ram, tick.over_card_target);
                        fast.trim(now, tick.low_ram, tick.over_card_target);
                    }
                    old.sample();
                    fast.sample();
                    if i % 64 == 0 || i + 1 == trace.len() {
                        old.validate();
                        fast.validate();
                        assert_eq!(old.metrics, fast.metrics);
                        for (a, b) in old.pools.iter().zip(&fast.pools) {
                            assert_eq!(a.heaps.len(), b.heaps.len());
                            for (a, b) in a.heaps.iter().zip(&b.heaps) {
                                match (a, b) {
                                    (Some(a), Some(b)) => {
                                        assert_eq!(a.free.bytes, b.free.bytes);
                                        assert_eq!(a.free.pieces, b.free.pieces);
                                    }
                                    (None, None) => {}
                                    _ => panic!("slot lifetime changed"),
                                }
                            }
                        }
                    }
                }
                assert!(old.live.is_empty() && fast.live.is_empty());
                assert_eq!(old.metrics, fast.metrics);
            }
        }
    }

    #[test]
    fn cold_upload_trim_recreates_capacity_at_next_burst() {
        // Adversarial case suggested by the observed regrowth: two empty
        // 128 MiB spares, 60s idle, then an eight-arena burst. Not a game trace.
        let start = Instant::now();
        let mut results = Vec::new();
        for policy in [POLICIES[1], POLICIES[3], POLICIES[6]] {
            let mut m = Model::new(policy);
            for id in 0..8 { m.allocate(id, Kind::Upload, MOST, start); }
            for id in 0..8 { m.free(id, start, false, false); }
            assert_eq!(m.metrics.creates, 2);
            m.trim(start + Duration::from_secs(60), false, false);
            for id in 8..16 {
                m.allocate(id, Kind::Upload, MOST, start + Duration::from_secs(95));
            }
            m.validate();
            results.push(m.metrics);
        }
        assert_eq!(results[0], results[2]);
        assert_eq!(results[0].creates, 2);
        assert_eq!(results[1].cold_releases, 1);
        assert_eq!(results[1].regrowths, 1);
        assert_eq!(results[1].creates, 3);
    }

    #[test]
    fn fast_fullest_fit_matches_original_with_ties_and_fragmentation() {
        let mut rng = Rng(17);
        for _ in 0..10_000 {
            let heaps: Vec<Option<Free>> = (0..16).map(|_| {
                if rng.next(5) == 0 { return None; }
                let mut free = Free::first_taken(HEAP, 0);
                let mut live = Vec::new();
                for _ in 0..24 {
                    let len = (1 + rng.next(MOST / STEP)) * STEP;
                    if let Some((at, hole)) = free.fit_policy(len, true) {
                        free.take(at, hole, len);
                        live.push((at, len));
                    }
                }
                for (at, len) in live {
                    if rng.next(2) == 0 { free.give_back(at, len); }
                }
                Some(free)
            }).collect();
            for best_fit in [false, true] {
                for len in [STEP, 16 * STEP, 128 * STEP, MOST, HEAP] {
                    let original = heaps.iter().enumerate().filter_map(|(i, h)| {
                        let h = h.as_ref()?;
                        let (at, n) = h.fit_policy(len, best_fit)?;
                        Some((h.bytes, i, at, n))
                    }).min_by_key(|&(bytes, ..)| bytes);
                    let fast = fullest_fit_fast(
                        heaps.iter().enumerate().filter_map(|(i, h)| Some((i, h.as_ref()?))),
                        len, best_fit,
                    );
                    assert_eq!(original, fast);
                }
            }
        }
    }

    #[test]
    fn cold_idle_reclaims_only_empty_heaps_and_preserves_live_slots() {
        let now = Instant::now();
        let mut m = Model::new(POLICIES[2]);
        m.allocate(1, Kind::ReadBack, MOST, now);
        m.allocate(2, Kind::Upload, MOST, now);
        m.allocate(3, Kind::Shared, MOST, now);
        m.free(1, now, false, false);
        m.free(2, now, false, false);
        m.trim(now + COLD_EMPTY_AGE, false, false);
        assert_eq!(m.metrics.cold_releases, 1);
        assert!(m.pools[Kind::ReadBack as usize].heaps[0].is_none());
        assert!(m.pools[Kind::Upload as usize].heaps[0].is_some());
        assert!(m.pools[Kind::Shared as usize].heaps[0].is_some());
        m.validate();
        m.allocate(4, Kind::ReadBack, MOST, now + COLD_EMPTY_AGE + Duration::from_secs(1));
        assert_eq!(m.metrics.regrowths, 1);
        m.free(4, now + COLD_EMPTY_AGE + Duration::from_secs(2), false, false);
        m.trim(now + COLD_EMPTY_AGE * 2 + Duration::from_secs(3), false, false);
        assert_eq!(m.metrics.cold_releases, 1);
        m.validate();
    }

    #[test]
    fn repeated_real_singleflight_batches_share_capacity() {
        for workers in [2, 8, 16, 32] {
            for _ in 0..8 {
                let gate = Mutex::new(());
                let pool = Mutex::new(Vec::<Free>::new());
                let stats = GrowthStats::default();
                let barrier = std::sync::Barrier::new(workers);
                let results = std::thread::scope(|scope| {
                    let mut threads = Vec::new();
                    for _ in 0..workers {
                        threads.push(scope.spawn(|| {
                            barrier.wait();
                            match singleflight(&gate, &stats, || {
                                let mut heaps = pool.lock().unwrap();
                                for (i, free) in heaps.iter_mut().enumerate() {
                                    if let Some((at, n)) = free.fit_policy(MOST, true) {
                                        free.take(at, n, MOST);
                                        return Probe::Fit((i, at));
                                    }
                                }
                                Probe::Miss
                            }) {
                                GrowthPermit::Fit(piece) => piece,
                                GrowthPermit::Refused => panic!("unexpected refusal"),
                                GrowthPermit::Create(guard) => {
                                    let mut heaps = pool.lock().unwrap();
                                    let i = heaps.len();
                                    heaps.push(Free::first_taken(HEAP, MOST));
                                    drop(heaps);
                                    drop(guard);
                                    (i, 0)
                                }
                            }
                        }));
                    }
                    threads.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
                });
                let needed = workers.div_ceil((HEAP / MOST) as usize);
                assert_eq!(stats.creates.load(Ordering::Relaxed), needed as u64);
                assert_eq!(stats.misses.load(Ordering::Relaxed), workers as u64);
                assert_eq!(stats.recheck_hits.load(Ordering::Relaxed), (workers - needed) as u64);
                assert_eq!(results.iter().copied().collect::<std::collections::BTreeSet<_>>().len(), workers);
                assert!(gate.try_lock().is_ok());
            }
        }
    }
}
