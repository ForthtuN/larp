//! Opt-in CPUFlow experiments. Flags are latched for the process so that
//! a submission cannot observe a partially switched algorithm.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Flags {
    enabled: bool,
    mips: bool,
    submit: bool,
    diag: bool,
}

fn flag(value: Option<&str>, default: bool) -> bool {
    match value.map(str::trim) {
        Some(v) if v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true") => true,
        Some(v) if v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") => false,
        _ => default,
    }
}

impl Flags {
    fn resolve(master: Option<&str>, mips: Option<&str>, submit: Option<&str>, diag: Option<&str>) -> Self {
        let enabled = flag(master, false);
        Self {
            enabled,
            mips: enabled && flag(mips, true),
            submit: enabled && flag(submit, true),
            // Diagnostics also work with the master disabled for baseline measurements.
            diag: flag(diag, false),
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
        );
        tracing::info!(version = "v1-dev", enabled = f.enabled, mips = f.mips, submit = f.submit, diag = f.diag, "CPUFlow flags");
        f
    })
}

#[inline]
pub(crate) fn mips() -> bool { flags().mips }

#[inline]
pub(crate) fn submit() -> bool { flags().submit }

/// Optional aggregate wall-time diagnostics (not exclusive CPU time).
/// The hot path does not query the clock when diagnostics are disabled.
#[derive(Clone, Copy)]
pub(crate) enum Phase { MipRecord, StaleSpans, JoinRanges, JoinCopyRanges, PlanCardOrder, LateBlocked, TextureSend }

impl Phase {
    const ALL: [Self; 7] = [Self::MipRecord, Self::StaleSpans, Self::JoinRanges, Self::JoinCopyRanges, Self::PlanCardOrder, Self::LateBlocked, Self::TextureSend];
    fn name(self) -> &'static str {
        match self {
            Self::MipRecord => "mip_record",
            Self::StaleSpans => "stale_spans",
            Self::JoinRanges => "join_ranges",
            Self::JoinCopyRanges => "join_copy_ranges",
            Self::PlanCardOrder => "plan_card_order",
            Self::LateBlocked => "late_blocked",
            Self::TextureSend => "texture_send",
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
        Self { phase, started: flags().diag.then(Instant::now), items: 0 }
    }

    #[inline]
    pub(crate) fn items(&mut self, items: usize) { self.items = items as u64; }
}

impl Drop for Scope {
    fn drop(&mut self) {
        let Some(started) = self.started else { return };
        let us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        let s = &STATS[self.phase as usize];
        s.items.fetch_add(self.items, Ordering::Relaxed);
        s.total_us.fetch_add(us, Ordering::Relaxed);
        s.max_us.fetch_max(us, Ordering::Relaxed);
        s.calls.fetch_add(1, Ordering::Relaxed);
    }
}

/// Called once per existing FPS report. Counters are approximate when a
/// concurrent scope completes during the report, not synchronized tracing.
pub(crate) fn report(frames: f64) {
    if !flags().diag { return }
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
    fn cpuflow_defaults_and_master_gate() {
        assert_eq!(Flags::resolve(None, None, None, None), Flags { enabled: false, mips: false, submit: false, diag: false });
        assert_eq!(Flags::resolve(Some("0"), Some("1"), Some("1"), Some("1")), Flags { enabled: false, mips: false, submit: false, diag: true });
        assert_eq!(Flags::resolve(Some(" On "), None, None, None), Flags { enabled: true, mips: true, submit: true, diag: false });
        assert_eq!(Flags::resolve(Some("1"), Some("off"), Some("TRUE"), Some("0")), Flags { enabled: true, mips: false, submit: true, diag: false });
        assert_eq!(Flags::resolve(Some("1"), None, Some("false"), None), Flags { enabled: true, mips: true, submit: false, diag: false });
        assert!(!Flags::resolve(Some("unknown"), None, None, None).enabled);
    }
}
