//! Opt-in CPUFlow experiments. Flags are latched for the process so that
//! a submission cannot observe a partially switched algorithm.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub(crate) mod sample;
pub(crate) mod locks;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Flags {
    enabled: bool,
    mips: bool,
    submit: bool,
    plan: bool,
    overlap: bool,
    diag: bool,
    v2: V2Flags,
    v3: V3Flags,
    v4: V4Flags,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct V2Flags {
    enabled: bool,
    mip_waves: bool,
    deferred_fast: bool,
    draw_fast: bool,
}

impl V2Flags {
    fn resolve(enabled: bool, mips: bool, submit: bool, values: [Option<&str>; 4]) -> Self {
        let [v2, waves, deferred, draw] = values;
        let enabled = enabled && flag(v2, false);
        Self {
            enabled,
            mip_waves: enabled && mips && flag(waves, true),
            deferred_fast: enabled && submit && flag(deferred, true),
            draw_fast: enabled && flag(draw, true),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct V3Flags {
    enabled: bool,
    buffer_copy: bool,
}

impl V3Flags {
    fn resolve(submit: bool, values: [Option<&str>; 2]) -> Self {
        let [v3, copy] = values;
        let enabled = submit && flag(v3, false);
        Self {
            enabled,
            buffer_copy: enabled && flag(copy, true),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct V4Flags {
    enabled: bool,
    feed_coalesce: bool,
    feed_adaptive: bool,
    safe_copy: bool,
    record_fast: bool,
}

impl V4Flags {
    fn resolve(master: bool, values: [Option<&str>; 5]) -> Self {
        let [v4, feed, copy, record, adaptive] = values;
        let enabled = master && flag(v4, false);
        Self { enabled, feed_coalesce: enabled && flag(feed, true),
            feed_adaptive: enabled && flag(feed, true) && flag(adaptive, true),
            safe_copy: enabled && flag(copy, true), record_fast: enabled && flag(record, true) }
    }
}

fn flag(value: Option<&str>, default: bool) -> bool {
    match value.map(str::trim) {
        Some(v) if v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true") => true,
        Some(v) if v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") => false,
        _ => default,
    }
}

// V5 is independent of the earlier experiment bundles. Each group can be
// disabled in the same binary; the WC experiment starts off by default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct V5Flags {
    enabled: bool,
    copy: bool,
    mips: bool,
    mirror: bool,
    feed: bool,
    wc_threshold: usize,
}

impl V5Flags {
    fn resolve(master: bool, values: [Option<&str>; 6]) -> Self {
        let [v5, copy, mips, mirror, feed, wc] = values;
        let enabled = master && flag(v5, false);
        let feed = enabled && flag(feed, true);
        let wc_threshold = if feed {
            wc.and_then(|s| s.trim().parse::<usize>().ok())
                .filter(|n| matches!(*n, 4 | 8 | 16 | 32)).unwrap_or(0)
        } else { 0 };
        Self { enabled, copy: enabled && flag(copy, true), mips: enabled && flag(mips, true),
            mirror: enabled && flag(mirror, true), feed, wc_threshold }
    }
}

fn v5_flags() -> &'static V5Flags {
    static V5: OnceLock<V5Flags> = OnceLock::new();
    V5.get_or_init(|| {
        let f = V5Flags::resolve(flags().enabled, [
            std::env::var("LARP_CPUFLOW_V5").ok().as_deref(),
            std::env::var("LARP_CPUFLOW_V5_COPY").ok().as_deref(),
            std::env::var("LARP_CPUFLOW_V5_MIPS").ok().as_deref(),
            std::env::var("LARP_CPUFLOW_V5_MIRROR").ok().as_deref(),
            std::env::var("LARP_CPUFLOW_V5_FEED").ok().as_deref(),
            std::env::var("LARP_CPUFLOW_V5_WC_THRESHOLD").ok().as_deref(),
        ]);
        tracing::info!(enabled = f.enabled, copy = f.copy, mips = f.mips, mirror = f.mirror, feed = f.feed,
            wc_threshold = f.wc_threshold, "CPUFlow V5 requested group flags (independent of V2-V4)");
        f
    })
}
#[inline]
pub(crate) fn v5_copy() -> bool { v5_flags().copy }
/// Experimental cross-run packing of globally disjoint destination ranges.
/// Keep separate from the pool/sort fixes for controlled A/B comparisons.
pub(crate) fn v5_copy_repack() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let enabled = v5_copy() && flag(std::env::var("LARP_CPUFLOW_V5_COPY_REPACK").ok().as_deref(), false);
        tracing::info!(enabled, "CPUFlow V5 copy repack (LARP_CPUFLOW_V5_COPY_REPACK)");
        enabled
    })
}
#[inline]
pub(crate) fn v5_mips() -> bool { v5_flags().mips }
#[inline]
pub(crate) fn v5_mirror() -> bool { v5_flags().mirror }
#[inline]
pub(crate) fn v5_feed() -> bool { v5_flags().feed }
#[inline]
pub(crate) fn v5_wc_threshold() -> usize { v5_flags().wc_threshold }

impl Flags {
    fn resolve(master: Option<&str>, mips: Option<&str>, submit: Option<&str>, diag: Option<&str>, advanced: Option<&str>, plan: Option<&str>, overlap: Option<&str>, v2: [Option<&str>; 4], v3: [Option<&str>; 2], v4: [Option<&str>; 5]) -> Self {
        let enabled = flag(master, false);
        let advanced = flag(advanced, false);
        let submit = enabled && flag(submit, true);
        let mips = enabled && flag(mips, true);
        Self {
            enabled,
            mips,
            submit,
            plan: submit && flag(plan, advanced),
            overlap: submit && flag(overlap, advanced),
            // Diagnostics also work with the master disabled for baseline measurements.
            diag: flag(diag, false),
            v2: V2Flags::resolve(enabled, mips, submit, v2),
            v3: V3Flags::resolve(submit, v3),
            v4: V4Flags::resolve(enabled, v4),
        }
    }
}

fn flags() -> &'static Flags {
    static FLAGS: OnceLock<Flags> = OnceLock::new();
    FLAGS.get_or_init(|| {
        let f = Flags::resolve(
            std::env::var("LARP_CPUFLOW").ok().as_deref(),
            std::env::var("LARP_CPUFLOW_MIPS").ok().as_deref(),
            std::env::var("LARP_CPUFLOW_SUBMIT").ok().as_deref(),
            std::env::var("LARP_CPUFLOW_DIAG").ok().as_deref(),
            std::env::var("LARP_CPUFLOW_ADVANCED").ok().as_deref(),
            std::env::var("LARP_CPUFLOW_PLAN").ok().as_deref(),
            std::env::var("LARP_CPUFLOW_OVERLAP").ok().as_deref(),
            [
                std::env::var("LARP_CPUFLOW_V2").ok().as_deref(),
                std::env::var("LARP_CPUFLOW_MIP_WAVES").ok().as_deref(),
                std::env::var("LARP_CPUFLOW_DEFERRED_FAST").ok().as_deref(),
                std::env::var("LARP_CPUFLOW_DRAW_FAST").ok().as_deref(),
            ],
            [
                std::env::var("LARP_CPUFLOW_V3").ok().as_deref(),
                std::env::var("LARP_CPUFLOW_BUFFER_COPY").ok().as_deref(),
            ],
            [
                std::env::var("LARP_CPUFLOW_V4").ok().as_deref(),
                std::env::var("LARP_CPUFLOW_FEED_COALESCE").ok().as_deref(),
                std::env::var("LARP_CPUFLOW_SAFE_COPY").ok().as_deref(),
                std::env::var("LARP_CPUFLOW_RECORD_FAST").ok().as_deref(),
                std::env::var("LARP_CPUFLOW_FEED_ADAPTIVE").ok().as_deref(),
            ],
        );
        tracing::info!(version = "v4-dev", enabled = f.enabled, mips = f.mips, submit = f.submit, plan = f.plan, overlap = f.overlap, diag = f.diag, v2 = f.v2.enabled, mip_waves = f.v2.mip_waves, deferred_fast = f.v2.deferred_fast, draw_fast = f.v2.draw_fast, v3 = f.v3.enabled, buffer_copy = f.v3.buffer_copy, v4 = f.v4.enabled, feed_coalesce = f.v4.feed_coalesce, feed_adaptive = f.v4.feed_adaptive, safe_copy = f.v4.safe_copy, record_fast = f.v4.record_fast, "CPUFlow flags");
        f
    })
}

#[inline]
pub(crate) fn mips() -> bool { flags().mips }

#[inline]
pub(crate) fn submit() -> bool { flags().submit }

#[inline]
pub(crate) fn plan() -> bool { flags().plan }

#[inline]
pub(crate) fn overlap() -> bool { flags().overlap }

#[inline]
pub(crate) fn mip_waves() -> bool { flags().v2.mip_waves }

#[inline]
pub(crate) fn deferred_fast() -> bool { flags().v2.deferred_fast }

#[inline]
pub(crate) fn draw_fast() -> bool { flags().v2.draw_fast }

#[inline]
pub(crate) fn buffer_copy_fast() -> bool { flags().v3.buffer_copy }

#[inline]
pub(crate) fn feed_coalesce() -> bool { flags().v4.feed_coalesce }

#[inline]
pub(crate) fn feed_adaptive() -> bool { flags().v4.feed_adaptive }

#[inline]
pub(crate) fn safe_copy_fast() -> bool { flags().v4.safe_copy }

#[inline]
pub(crate) fn record_fast() -> bool { flags().v4.record_fast }

#[inline]
pub(crate) fn diagnostics() -> bool { flags().diag }

/// Optional aggregate wall-time diagnostics (not exclusive CPU time).
/// The hot path does not query the clock when diagnostics are disabled.
#[derive(Clone, Copy)]
pub(crate) enum Phase {
    MipRecord, StaleSpans, JoinRanges, JoinCopyRanges, PlanCardOrder, LateBlocked,
    TextureSend, PlanIndexBuild, OverlapIndexBuild,
    SubmitLock, BeforePrepare, PrepareSetup, PrepareAsk, PrepareSteps, PreparePreludes,
    PrepareFlush, PrepareSnapshots, PrepareTextures, PrepareBuffers, PrepareCard,
    PrepareTotal, PostPrepareTouch, SubmitExecute,
    BufferOpenUses, BufferSends, BufferSignal, BufferSparse,
    CopyPlan, CopyRecord,
}

impl Phase {
    const ALL: [Self; 29] = [
        Self::MipRecord, Self::StaleSpans, Self::JoinRanges, Self::JoinCopyRanges,
        Self::PlanCardOrder, Self::LateBlocked, Self::TextureSend, Self::PlanIndexBuild,
        Self::OverlapIndexBuild, Self::SubmitLock, Self::BeforePrepare,
        Self::PrepareSetup, Self::PrepareAsk, Self::PrepareSteps, Self::PreparePreludes,
        Self::PrepareFlush, Self::PrepareSnapshots, Self::PrepareTextures,
        Self::PrepareBuffers, Self::PrepareCard, Self::PrepareTotal,
        Self::PostPrepareTouch, Self::SubmitExecute,
        Self::BufferOpenUses, Self::BufferSends, Self::BufferSignal, Self::BufferSparse,
        Self::CopyPlan, Self::CopyRecord,
    ];
    fn name(self) -> &'static str {
        match self {
            Self::MipRecord => "mip_record",
            Self::StaleSpans => "stale_spans",
            Self::JoinRanges => "join_ranges",
            Self::JoinCopyRanges => "join_copy_ranges",
            Self::PlanCardOrder => "plan_card_order",
            Self::LateBlocked => "late_blocked",
            Self::TextureSend => "texture_send",
            Self::PlanIndexBuild => "plan_index_build",
            Self::OverlapIndexBuild => "overlap_index_build",
            Self::SubmitLock => "submit_lock",
            Self::BeforePrepare => "before_prepare",
            Self::PrepareSetup => "prepare_setup",
            Self::PrepareAsk => "prepare_ask_once",
            Self::PrepareSteps => "prepare_steps",
            Self::PreparePreludes => "prepare_preludes",
            Self::PrepareFlush => "prepare_flush",
            Self::PrepareSnapshots => "prepare_snapshots",
            Self::PrepareTextures => "prepare_textures",
            Self::PrepareBuffers => "prepare_buffers",
            Self::PrepareCard => "prepare_card",
            Self::PrepareTotal => "prepare_total",
            Self::PostPrepareTouch => "post_prepare_touch",
            Self::SubmitExecute => "submit_execute",
            Self::BufferOpenUses => "buffer_open_uses",
            Self::BufferSends => "buffer_sends",
            Self::BufferSignal => "buffer_signal",
            Self::BufferSparse => "buffer_sparse",
            Self::CopyPlan => "buffer_copy_plan",
            Self::CopyRecord => "buffer_copy_record",
        }
    }
}

struct Stats {
    calls: AtomicU64,
    items: AtomicU64,
    total_us: AtomicU64,
    max_us: AtomicU64,
}

impl Stats {
    const fn new() -> Self {
        Self { calls: AtomicU64::new(0), items: AtomicU64::new(0), total_us: AtomicU64::new(0), max_us: AtomicU64::new(0) }
    }
}

static STATS: [Stats; Phase::ALL.len()] = [const { Stats::new() }; Phase::ALL.len()];

pub(crate) struct Scope {
    phase: Phase,
    started: Option<Instant>,
    items: u64,
}

impl Scope {
    #[inline]
    pub(crate) fn new(phase: Phase) -> Self {
        let f = flags();
        let fine = !(f.v3.enabled || f.v4.enabled) || !matches!(phase, Phase::StaleSpans | Phase::JoinRanges | Phase::JoinCopyRanges);
        Self { phase, started: (f.diag && fine).then(Instant::now), items: 0 }
    }

    #[inline]
    pub(crate) fn items(&mut self, items: usize) { self.items = items as u64; }
}

impl Drop for Scope {
    fn drop(&mut self) {
        let Some(started) = self.started else { return };
        let us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        record(self.phase, self.items, us);
    }
}

fn record(phase: Phase, items: u64, us: u64) {
    let s = &STATS[phase as usize];
    s.items.fetch_add(items, Ordering::Relaxed);
    s.total_us.fetch_add(us, Ordering::Relaxed);
    s.max_us.fetch_max(us, Ordering::Relaxed);
    s.calls.fetch_add(1, Ordering::Relaxed);
}

// Non-overlapping preparation stages. Accumulate durations locally, even when
// Steps/Preludes alternate; publish only once per submission. Explicit settle
// waits are subtracted in the same manner as the late submission headline.
// This measures wall time, not CPU thread time. It does not instrument draws.
#[derive(Clone, Copy)]
pub(crate) enum PrepStage { Setup, Ask, Steps, Preludes, Flush, Snapshots, Textures, BufferOpenUses, BufferSends, BufferSignal, BufferSparse, Card }

impl PrepStage {
    const PHASES: [Phase; 12] = [Phase::PrepareSetup, Phase::PrepareAsk,
        Phase::PrepareSteps, Phase::PreparePreludes, Phase::PrepareFlush,
        Phase::PrepareSnapshots, Phase::PrepareTextures, Phase::BufferOpenUses,
        Phase::BufferSends, Phase::BufferSignal, Phase::BufferSparse, Phase::PrepareCard];
}

struct PrepState {
    start: Instant,
    last: Instant,
    settled: std::time::Duration,
    stage: PrepStage,
    times: [std::time::Duration; PrepStage::PHASES.len()],
    visits: [u64; PrepStage::PHASES.len()],
}

impl PrepState {
    fn advance(&mut self, now: Instant, settled: std::time::Duration) {
        let elapsed = now.saturating_duration_since(self.last);
        self.times[self.stage as usize] += elapsed.saturating_sub(settled.saturating_sub(self.settled));
        self.visits[self.stage as usize] += 1;
        self.last = now;
        self.settled = settled;
    }
}

pub(crate) struct PrepTrace(Option<PrepState>);

impl PrepTrace {
    #[inline]
    pub(crate) fn new(start: Instant) -> Self {
        Self(flags().diag.then(|| PrepState {
            start, last: start, settled: std::time::Duration::ZERO, stage: PrepStage::Setup,
            times: [std::time::Duration::ZERO; PrepStage::PHASES.len()],
            visits: [0; PrepStage::PHASES.len()],
        }))
    }

    #[inline]
    pub(crate) fn to(&mut self, stage: PrepStage, settled: std::time::Duration) {
        if let Some(s) = &mut self.0 {
            s.advance(Instant::now(), settled);
            s.stage = stage;
        }
    }

    pub(crate) fn finish(self, end: Instant, settled: std::time::Duration) {
        let Some(mut s) = self.0 else { return };
        s.advance(end, settled);
        let us = |d: std::time::Duration| d.as_micros().min(u64::MAX as u128) as u64;
        for (i, phase) in PrepStage::PHASES.into_iter().enumerate() {
            if s.visits[i] != 0 { record(phase, s.visits[i], us(s.times[i])); }
        }
        let buffer_time = s.times[PrepStage::BufferOpenUses as usize..=PrepStage::BufferSparse as usize]
            .iter().copied().sum::<std::time::Duration>();
        record(Phase::PrepareBuffers, 0, us(buffer_time));
        record(Phase::PrepareTotal, 0, us(end.saturating_duration_since(s.start).saturating_sub(settled)));
    }
}

// Mip recording work counts, collected per batch rather than timing every
// barrier or CopyTextureRegion call. No shared atomics in the recording loop.
#[derive(Default)]
pub(crate) struct MipCounts {
    calls: std::cell::Cell<u64>,
    transitions: std::cell::Cell<u64>,
    copies: std::cell::Cell<u64>,
    waves: std::cell::Cell<u64>,
}

static MIP_COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

impl MipCounts {
    #[inline]
    pub(crate) fn barrier(&self, n: usize) {
        self.calls.set(self.calls.get() + 1);
        self.transitions.set(self.transitions.get() + n as u64);
    }
    #[inline]
    pub(crate) fn copy(&self, n: usize) { self.copies.set(self.copies.get() + n as u64); }
    #[inline]
    pub(crate) fn wave(&self) { self.waves.set(self.waves.get() + 1); }

    pub(crate) fn report(&self, batched: bool) {
        if !flags().diag { return }
        for (c, n) in MIP_COUNTS.iter().zip([self.calls.get(), self.transitions.get(), self.copies.get(), self.waves.get(), u64::from(batched)]) {
            c.fetch_add(n, Ordering::Relaxed);
        }
    }
}

/// Called once per existing FPS report. Counters are approximate when a
/// concurrent scope completes during the report, not synchronized tracing.
pub(crate) fn report(frames: f64) {
    let _ = v5_flags();
    locks::report();
    sample::report(frames);
    if !flags().diag { return }
    let [barrier_calls, transitions, copy_regions, waves, wave_batches] = MIP_COUNTS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    if barrier_calls != 0 || copy_regions != 0 || wave_batches != 0 {
        tracing::info!(frames, barrier_calls, transitions, copy_regions, waves, wave_batches, "CPUFlow mip recording work");
    }
    for phase in Phase::ALL {
        let s = &STATS[phase as usize];
        let calls = s.calls.swap(0, Ordering::Relaxed);
        let items = s.items.swap(0, Ordering::Relaxed);
        let total_us = s.total_us.swap(0, Ordering::Relaxed);
        let max_us = s.max_us.swap(0, Ordering::Relaxed);
        if calls != 0 || items != 0 || total_us != 0 || max_us != 0 {
            tracing::info!(phase = phase.name(), frames, calls, items, total_us, max_us, "CPUFlow interval wall time");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpuflow_v5_independent_groups_and_wc_bounds() {
        let all = [Some("1"), None, None, None, None, None];
        assert_eq!(V5Flags::resolve(false, all), V5Flags::default());
        assert_eq!(V5Flags::resolve(true, [None; 6]), V5Flags::default());
        let f = V5Flags::resolve(true, all);
        assert!(f.enabled && f.copy && f.mips && f.mirror && f.feed);
        assert_eq!(f.wc_threshold, 0);
        let f = V5Flags::resolve(true, [Some("1"), Some("0"), Some("0"), Some("0"), Some("1"), Some("8")]);
        assert!(f.enabled && !f.copy && !f.mips && !f.mirror && f.feed);
        assert_eq!(f.wc_threshold, 8);
        for n in ["-1", "3", "7", "64", "999999999999999999999"] {
            assert_eq!(V5Flags::resolve(true, [Some("1"), None, None, None, None, Some(n)]).wc_threshold, 0);
        }
        assert_eq!(V5Flags::resolve(true, [Some("1"), None, None, None, Some("0"), Some("16")]).wc_threshold, 0);
    }

    #[test]
    fn cpuflow_defaults_and_master_gate() {
        assert_eq!(Flags::resolve(None, None, None, None, None, None, None, [None; 4], [None; 2], [None; 5]), Flags { enabled: false, mips: false, submit: false, plan: false, overlap: false, diag: false, v2: V2Flags::default(), v3: V3Flags::default(), v4: V4Flags::default() });
        assert_eq!(Flags::resolve(Some("0"), Some("1"), Some("1"), Some("1"), Some("1"), Some("1"), Some("1"), [None; 4], [None; 2], [None; 5]), Flags { enabled: false, mips: false, submit: false, plan: false, overlap: false, diag: true, v2: V2Flags::default(), v3: V3Flags::default(), v4: V4Flags::default() });
        assert_eq!(Flags::resolve(Some(" On "), None, None, None, None, None, None, [None; 4], [None; 2], [None; 5]), Flags { enabled: true, mips: true, submit: true, plan: false, overlap: false, diag: false, v2: V2Flags::default(), v3: V3Flags::default(), v4: V4Flags::default() });
        assert_eq!(Flags::resolve(Some("1"), Some("off"), Some("TRUE"), Some("0"), None, None, None, [None; 4], [None; 2], [None; 5]), Flags { enabled: true, mips: false, submit: true, plan: false, overlap: false, diag: false, v2: V2Flags::default(), v3: V3Flags::default(), v4: V4Flags::default() });
        assert_eq!(Flags::resolve(Some("1"), None, Some("false"), None, Some("1"), Some("1"), Some("1"), [None; 4], [None; 2], [None; 5]), Flags { enabled: true, mips: true, submit: false, plan: false, overlap: false, diag: false, v2: V2Flags::default(), v3: V3Flags::default(), v4: V4Flags::default() });
        assert!(!Flags::resolve(Some("unknown"), None, None, None, None, None, None, [None; 4], [None; 2], [None; 5]).enabled);
    }

    #[test]
    fn cpuflow_v2_switches() {
        let all = [Some("1"), None, None, None];
        assert_eq!(V2Flags::resolve(true, true, true, all), V2Flags {
            enabled: true, mip_waves: true, deferred_fast: true, draw_fast: true,
        });
        assert_eq!(V2Flags::resolve(false, true, true, all), V2Flags::default());
        assert_eq!(V2Flags::resolve(true, true, true, [None, Some("1"), Some("1"), Some("1")]), V2Flags::default());
        let x = V2Flags::resolve(true, false, false, all);
        assert!(x.enabled && !x.mip_waves && !x.deferred_fast && x.draw_fast);
        let x = V2Flags::resolve(true, true, true, [Some("1"), Some("0"), Some("0"), Some("0")]);
        assert!(x.enabled && !x.mip_waves && !x.deferred_fast && !x.draw_fast);
    }

    #[test]
    fn cpuflow_v3_independent_from_v2() {
        let v3 = [Some("1"), None];
        let f = Flags::resolve(Some("1"), None, None, None, Some("1"), None, None, [None; 4], v3, [None; 5]);
        assert!(f.v3.enabled && f.v3.buffer_copy);
        assert_eq!(f.v2, V2Flags::default());
        assert_eq!(V3Flags::resolve(false, v3), V3Flags::default());
        assert_eq!(V3Flags::resolve(true, [None, Some("1")]), V3Flags::default());
        let f = V3Flags::resolve(true, [Some("1"), Some("0")]);
        assert!(f.enabled && !f.buffer_copy);
    }

    #[test]
    fn cpuflow_v4_independent_and_overrides() {
        let all = [Some("1"), None, None, None, None];
        let f = Flags::resolve(Some("1"), None, None, None, Some("1"), None, None, [None; 4], [None; 2], all);
        assert_eq!(f.v2, V2Flags::default());
        assert_eq!(f.v3, V3Flags::default());
        assert!(f.v4.enabled && f.v4.feed_coalesce && f.v4.feed_adaptive && f.v4.safe_copy && f.v4.record_fast);
        assert_eq!(V4Flags::resolve(false, all), V4Flags::default());
        assert_eq!(V4Flags::resolve(true, [None, Some("1"), Some("1"), Some("1"), Some("1")]), V4Flags::default());
        let f = V4Flags::resolve(true, [Some("1"), Some("0"), Some("0"), Some("0"), Some("1")]);
        assert!(f.enabled && !f.feed_coalesce && !f.feed_adaptive && !f.safe_copy && !f.record_fast);
        let forced = V4Flags::resolve(true, [Some("1"), Some("1"), None, None, Some("0")]);
        assert!(forced.feed_coalesce && !forced.feed_adaptive);
    }

    #[test]
    fn cpuflow_prepare_partition_and_settle() {
        use std::time::Duration;
        let start = Instant::now();
        let ms = Duration::from_millis;
        let mut s = PrepState {
            start, last: start, settled: Duration::ZERO, stage: PrepStage::Setup,
            times: [Duration::ZERO; PrepStage::PHASES.len()], visits: [0; PrepStage::PHASES.len()],
        };
        s.advance(start + ms(2), Duration::ZERO);
        s.stage = PrepStage::Steps;
        s.advance(start + ms(10), ms(3));
        s.stage = PrepStage::Preludes;
        s.advance(start + ms(11), ms(3));
        s.stage = PrepStage::Steps;
        s.advance(start + ms(15), ms(4));
        assert_eq!(s.times[PrepStage::Steps as usize], ms(8));
        assert_eq!(s.visits[PrepStage::Steps as usize], 2);
        assert_eq!(s.times.into_iter().sum::<Duration>(), ms(11));
    }

    #[test]
    fn cpuflow_advanced_gate_and_individual_overrides() {
        let both = Flags::resolve(Some("1"), None, None, None, Some("1"), None, None, [None; 4], [None; 2], [None; 5]);
        assert!(both.plan && both.overlap);
        let plan_only = Flags::resolve(Some("1"), None, None, None, Some("1"), None, Some("0"), [None; 4], [None; 2], [None; 5]);
        assert!(plan_only.plan && !plan_only.overlap);
        let overlap_only = Flags::resolve(Some("1"), None, None, None, None, None, Some("1"), [None; 4], [None; 2], [None; 5]);
        assert!(!overlap_only.plan && overlap_only.overlap);
    }
}
