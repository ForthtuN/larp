//! Deterministic upload-growth regression model, NOT a game/driver benchmark.
//! CI: after extract.py, with HEAP_HELPERS set as in heap-bench.yml:
//! rustc --edition=2024 -O --test tools/heap-bench/growth_regression.rs -o growth-tests
//! ./growth-tests --nocapture
//! rustc --edition=2024 -O tools/heap-bench/growth_regression.rs -o growth-model
//! ./growth-model
#![allow(dead_code)]

use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
mod perf_flags { pub fn heap_tuning() -> bool { true } }
mod stream_diag {
    pub struct Scope;
    impl Scope { pub fn new(_: &str) -> Self { Self } }
}
include!(env!("HEAP_HELPERS"));

// Each heap has four equal 32 MiB arena slots. No fragmentation, GPU fences,
// Map latency, RAM pressure, scheduling jitter, or driver release latency.
// Every arena's lifetime starts when service completes. Refill signals are
// independent inputs, not inferred from game frames. One virtual ms per tick.
// At equal timestamps: return, complete driver call, recheck queued mandatory
// requests, new arrivals, cold check, refill signal. A ready arena can serve a
// new arrival, not a mandatory caller already past the standby recheck.
// The optional worker wins its post-create retry in this model; real gate
// release and retry can race a mandatory caller. Backing metrics count only
// installed heaps, not temporary driver allocations in flight.
const SLOTS: u8 = (HEAP / MOST) as u8;
const RETRY_MS: u64 = 100; // production V2.8 NoFit cooldown
const COSTS: [u64; 3] = [85, 108, 131];

#[derive(Clone, Copy)]
struct Policy {
    name: &'static str,
    precreate: bool,
    guard: bool,
    cold: bool,
}
const V28: Policy = Policy { name: "v28_precreate", precreate: true, guard: false, cold: false };
const V29_OFF: Policy = Policy { name: "v29_no_precreate", precreate: false, guard: false, cold: true };
const V29_GUARD: Policy = Policy { name: "v29_guarded", precreate: true, guard: true, cold: true };
// Deliberately restore V2.8 semantics; no modeled claim of extra gain.
const CORRECTED: Policy = Policy { name: "restored_v28_policy", ..V28 };
const POLICIES: [Policy; 4] = [V28, V29_OFF, V29_GUARD, CORRECTED];

#[derive(Clone, Copy)]
struct Request { at: u64, hold: u64 }
struct Trace {
    name: &'static str,
    requests: Vec<Request>,
    refill: Vec<u64>,
    end: u64,
}
impl Trace {
    fn new(name: &'static str, mut requests: Vec<Request>, mut refill: Vec<u64>, end: u64) -> Self {
        requests.sort_by_key(|r| r.at);
        // Model the demand-driven refill hint as well as independent early hints.
        refill.extend(requests.iter().map(|r| r.at));
        refill.sort_unstable();
        refill.dedup();
        Self { name, requests, refill, end }
    }
}
fn traces() -> Vec<Trace> {
    let steady = (0..100).map(|i| Request { at: i * 50, hold: 250 }).collect();
    let mut burst = Vec::new();
    let mut hints = Vec::new();
    for b in 0..12 {
        let start = 200 + b * 800;
        hints.push(start - 100);
        for i in 0..8 {
            burst.push(Request { at: start + i * 10, hold: 400 });
        }
    }
    let idle = [0, 80_000, 160_000].into_iter()
        .flat_map(|at| (0..8).map(move |_| Request { at, hold: 500 }))
        .collect();
    vec![
        Trace::new("steady", steady, vec![], 7_000),
        Trace::new("bursts", burst, hints, 12_000),
        Trace::new("long_idle", idle, vec![], 230_000),
    ]
}

#[derive(Clone, Copy)]
struct ModelHeap { used: u8, empty_since: Option<u64> }
#[derive(Clone, Copy)]
enum Flight { Mandatory, Optional }
#[derive(Debug, Default, PartialEq, Eq)]
struct Metrics {
    latencies: Vec<u64>,
    standby_hits: u64,
    inline_fits: u64,
    mandatory_misses: u64,
    mandatory_creates: u64,
    mandatory_rechecks: u64,
    optional_attempts: u64,
    optional_installs: u64,
    optional_discards: u64,
    no_fit: u64,
    deferred: u64,
    busy: u64,
    cold_releases: u64,
    regrowths: u64,
    releases: u64,
    peak_heaps: u64,
    heap_ms: u64,
}
struct Model {
    policy: Policy,
    cost: u64,
    heaps: Vec<Option<ModelHeap>>,
    pending: VecDeque<Request>,
    returns: BTreeMap<u64, Vec<usize>>,
    ready: Option<usize>,
    flight: Option<(u64, Flight)>,
    retry_at: u64,
    last_mandatory: Option<u64>,
    last_growth: Option<u64>,
    last_trim: Option<u64>,
    backoff: Option<u64>,
    origin: Instant,
    m: Metrics,
}
impl Model {
    fn new(policy: Policy, cost: u64) -> Self {
        Self {
            policy, cost,
            heaps: vec![Some(ModelHeap { used: 0, empty_since: Some(0) })],
            pending: VecDeque::new(), returns: BTreeMap::new(), ready: None,
            flight: None, retry_at: 0, last_mandatory: None, last_growth: None,
            last_trim: None, backoff: None, origin: Instant::now(), m: Metrics::default(),
        }
    }
    fn fit(&self) -> Option<usize> {
        // Fullest heap first, then stable index; equivalent for equal arenas.
        self.heaps.iter().enumerate().filter_map(|(i, h)| {
            let h = h.as_ref()?;
            (h.used < SLOTS).then_some((i, h.used))
        }).max_by_key(|&(i, used)| (used, std::cmp::Reverse(i))).map(|(i, _)| i)
    }
    fn take(&mut self, i: usize) {
        let h = self.heaps[i].as_mut().unwrap();
        assert!(h.used < SLOTS);
        h.used += 1;
        h.empty_since = None;
    }
    fn install(&mut self, now: u64) -> usize {
        if self.last_trim.take().is_some_and(|t| now - t < COLD_REGROWTH_BACKOFF.as_millis() as u64) {
            self.m.regrowths += 1;
            self.backoff = Some(now + COLD_REGROWTH_BACKOFF.as_millis() as u64);
        }
        self.last_growth = Some(now);
        let h = Some(ModelHeap { used: 0, empty_since: Some(now) });
        if let Some(i) = self.heaps.iter().position(Option::is_none) {
            self.heaps[i] = h;
            i
        } else {
            self.heaps.push(h);
            self.heaps.len() - 1
        }
    }
    fn serve(&mut self, req: Request, i: usize, now: u64) {
        self.m.latencies.push(now - req.at);
        self.returns.entry(now + req.hold).or_default().push(i);
    }
    fn give_back(&mut self, i: usize, now: u64) {
        let h = self.heaps[i].as_mut().unwrap();
        assert!(h.used > 0);
        h.used -= 1;
        if h.used != 0 { return; }
        h.empty_since = Some(now);
        let reserved = matches!(self.flight, Some((_, Flight::Optional)));
        let cap = retained_empty_limit(2, reserved); // ample RAM assumed
        let empty = self.heaps.iter().flatten().filter(|h| h.used == 0).count();
        if empty > cap {
            self.heaps[i] = None;
            self.m.releases += 1;
        }
    }
    fn arrival(&mut self, req: Request, now: u64) {
        if let Some(i) = self.ready.take() {
            self.m.standby_hits += 1;
            self.serve(req, i, now);
        } else if let Some(i) = self.fit() {
            self.m.inline_fits += 1;
            self.take(i);
            self.serve(req, i, now);
        } else {
            self.m.mandatory_misses += 1;
            self.pending.push_back(req);
        }
    }
    fn recheck(&mut self, now: u64) {
        if self.flight.is_some() { return; }
        while let Some(req) = self.pending.front().copied() {
            if let Some(i) = self.fit() {
                self.pending.pop_front();
                self.m.mandatory_rechecks += 1;
                self.last_mandatory = Some(now);
                self.take(i);
                self.serve(req, i, now);
            } else {
                self.m.mandatory_creates += 1;
                self.flight = Some((now + self.cost, Flight::Mandatory));
                break;
            }
        }
    }
    fn complete(&mut self, now: u64) {
        let Some((end, kind)) = self.flight else { return };
        if end != now { return; }
        self.flight = None;
        match kind {
            Flight::Mandatory => {
                let req = self.pending.pop_front().unwrap();
                let i = self.install(now);
                self.take(i);
                self.last_mandatory = Some(now);
                self.serve(req, i, now);
            }
            Flight::Optional => {
                assert!(self.ready.is_none());
                // Real precreation rechecks fit after CreateHeap. If a piece
                // appeared in the meantime, discard backing and retry there.
                let i = if let Some(i) = self.fit() {
                    self.m.optional_discards += 1;
                    i
                } else {
                    self.m.optional_installs += 1;
                    self.install(now)
                };
                self.take(i);
                self.ready = Some(i);
            }
        }
    }
    fn refill(&mut self, now: u64) {
        if self.ready.is_some() || now < self.retry_at
            || matches!(self.flight, Some((_, Flight::Optional))) { return; }
        if let Some(i) = self.fit() {
            self.take(i);
            self.ready = Some(i);
            return;
        }
        // Exact production quiet helper uses 0 sentinel for no prior growth.
        if self.policy.precreate {
            if self.policy.guard && !precreate_quiet(
                self.pending.len() as u32, self.last_mandatory.map_or(0, |t| t + 1), now + 1,
            ) {
                self.m.deferred += 1;
            } else if self.flight.is_some() {
                self.m.busy += 1;
            } else {
                self.m.optional_attempts += 1;
                self.flight = Some((now + self.cost, Flight::Optional));
                return;
            }
        }
        self.m.no_fit += 1;
        self.retry_at = now + RETRY_MS;
    }
    fn trim(&mut self, now: u64) {
        if !self.policy.cold || !now.is_multiple_of(COLD_CHECK_INTERVAL.as_millis() as u64)
            || matches!(self.flight, Some((_, Flight::Optional))) { return; }
        if self.heaps.iter().flatten().filter(|h| h.used == 0).count() <= cold_spare_limit(Kind::Upload) {
            return;
        }
        let instant = |t| self.origin + Duration::from_millis(t);
        let candidate = self.heaps.iter().enumerate().filter_map(|(i, h)| {
            let h = h.as_ref()?;
            (h.used == 0 && cold_trim_eligible(instant(now), h.empty_since.map(instant),
                self.last_growth.map(instant), self.backoff.map(instant)))
                .then(|| (i, h.empty_since.unwrap()))
        }).min_by_key(|&(_, t)| t);
        if let Some((i, _)) = candidate {
            assert_eq!(self.heaps[i].take().unwrap().used, 0);
            self.m.releases += 1;
            self.m.cold_releases += 1;
            self.last_trim = Some(now);
        }
    }
    fn sample(&mut self) {
        let n = self.heaps.iter().flatten().count() as u64;
        self.m.peak_heaps = self.m.peak_heaps.max(n);
        self.m.heap_ms += n;
    }
}
fn run(trace: &Trace, policy: Policy, cost: u64) -> Metrics {
    assert!(cost > 0);
    let mut m = Model::new(policy, cost);
    let (mut r, mut f) = (0, 0);
    for now in 0..trace.end {
        if let Some(back) = m.returns.remove(&now) {
            for i in back { m.give_back(i, now); }
        }
        m.complete(now);
        m.recheck(now);
        while let Some(req) = trace.requests.get(r).filter(|r| r.at == now) {
            m.arrival(*req, now);
            r += 1;
        }
        m.recheck(now);
        m.trim(now);
        if trace.refill.get(f) == Some(&now) {
            m.refill(now);
            f += 1;
        }
        m.sample();
    }
    assert_eq!(r, trace.requests.len());
    assert_eq!(f, trace.refill.len());
    assert!(m.pending.is_empty() && m.flight.is_none() && m.returns.is_empty());
    assert_eq!(m.m.latencies.len(), r);
    assert_eq!(m.m.mandatory_misses, m.m.mandatory_creates + m.m.mandatory_rechecks);
    assert_eq!(m.m.optional_attempts, m.m.optional_installs + m.m.optional_discards);
    assert_eq!(m.heaps.iter().flatten().map(|h| h.used as usize).sum::<usize>(),
        usize::from(m.ready.is_some()));
    m.m
}
fn quantile(values: &[u64], pct: usize) -> u64 {
    let mut v = values.to_vec();
    v.sort_unstable();
    v[(v.len() * pct).div_ceil(100).saturating_sub(1)]
}
fn main() {
    println!("MODEL ONLY: deterministic arena service delay, not frame time or hardware RAM/VRAM");
    println!("trace,cost_ms,policy,requests,p95_delay_ms,p99_delay_ms,max_delay_ms,total_delay_ms,mandatory_creates,mandatory_rechecks,optional_attempts,optional_installs,optional_discards,nofit,deferred,busy,cold_releases,regrowths,peak_backing_mib,avg_backing_mib");
    for trace in traces() {
        for cost in COSTS {
            for policy in POLICIES {
                let m = run(&trace, policy, cost);
                println!("{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.2}",
                    trace.name, cost, policy.name, m.latencies.len(),
                    quantile(&m.latencies, 95), quantile(&m.latencies, 99),
                    m.latencies.iter().max().unwrap(), m.latencies.iter().sum::<u64>(),
                    m.mandatory_creates, m.mandatory_rechecks, m.optional_attempts,
                    m.optional_installs, m.optional_discards, m.no_fit, m.deferred, m.busy,
                    m.cold_releases, m.regrowths, m.peak_heaps * (HEAP >> 20),
                    m.heap_ms as f64 / trace.end as f64 * (HEAP >> 20) as f64);
            }
        }
    }
}

#[cfg(test)]
mod growth_regression_tests {
    use super::*;

    #[test]
    fn restored_policy_is_exactly_v28_in_model() {
        for trace in traces() {
            for cost in COSTS {
                assert_eq!(run(&trace, V28, cost), run(&trace, CORRECTED, cost));
            }
        }
    }

    #[test]
    fn mandatory_calls_recheck_under_one_serialized_growth() {
        let trace = Trace::new("same_arrival",
            (0..8).map(|_| Request { at: 0, hold: 500 }).collect(), vec![], 2_000);
        let m = run(&trace, V29_OFF, 108);
        assert_eq!(m.mandatory_creates, 1);
        assert_eq!(m.mandatory_rechecks, 3);
        assert_eq!(m.latencies.iter().filter(|&&d| d == 108).count(), 4);
        assert_eq!(m.optional_attempts, 0);
    }

    #[test]
    fn quiet_guard_defers_after_growth_but_existing_fit_still_works() {
        let mut m = Model::new(V29_GUARD, 108);
        for _ in 0..SLOTS { m.take(0); }
        m.last_mandatory = Some(100);
        m.refill(349);
        assert_eq!(m.m.deferred, 1);
        assert_eq!(m.m.no_fit, 1);
        m.refill(350); // still in NoFit cooldown
        assert!(m.flight.is_none());
        m.refill(449);
        assert!(matches!(m.flight, Some((557, Flight::Optional))));
        let mut m = Model::new(V29_GUARD, 108);
        m.last_mandatory = Some(100);
        m.refill(101);
        assert!(m.ready.is_some());
        assert_eq!(m.m.deferred, 0);
    }

    #[test]
    fn optional_can_occupy_gate_and_discard_on_return() {
        let mut m = Model::new(V28, 108);
        for _ in 0..SLOTS { m.take(0); }
        m.refill(0);
        m.arrival(Request { at: 10, hold: 500 }, 10);
        m.recheck(10);
        assert_eq!(m.m.mandatory_creates, 0);
        m.give_back(0, 50);
        m.complete(108);
        assert_eq!(m.m.optional_discards, 1);
        assert!(m.ready.is_some());
        m.recheck(108);
        assert_eq!(m.m.mandatory_creates, 1);
        m.complete(216);
        assert_eq!(m.m.latencies, vec![206]);
    }

    #[test]
    fn optional_can_hide_growth_with_enough_lead_time() {
        for policy in [V28, V29_OFF] {
            let mut m = Model::new(policy, 108);
            for _ in 0..SLOTS { m.take(0); }
            m.refill(0);
            m.complete(108);
            m.arrival(Request { at: 150, hold: 500 }, 150);
            m.recheck(150);
            m.complete(258);
            assert_eq!(m.m.latencies, vec![if policy.precreate { 0 } else { 108 }]);
        }
    }

    #[test]
    fn cold_trim_can_trade_backing_for_later_regrowth() {
        let trace = Trace::new("idle_return",
            [0, 80_000].into_iter().flat_map(|at| (0..8).map(move |_| Request { at, hold: 500 })).collect(),
            vec![], 90_000);
        let legacy = run(&trace, Policy { precreate: false, ..V28 }, 108);
        let cold = run(&trace, V29_OFF, 108);
        assert_eq!(legacy.cold_releases, 0);
        assert_eq!(cold.cold_releases, 1);
        assert_eq!(cold.regrowths, 1);
        assert!(cold.heap_ms < legacy.heap_ms);
        assert_eq!(cold.mandatory_creates, legacy.mandatory_creates + 1);
    }
}
