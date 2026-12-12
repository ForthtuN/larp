//! Independent, opt-in sampled thread-work diagnostics. Identical in all
//! CPUFlow flag combinations. Cycles are not elapsed time; OS CPU accounting
//! may be coarse. Inclusive samples can overlap and are not additive.
use std::cell::Cell;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

const SAMPLE_MASK: u32 = 63; // pseudorandom 1 in 64, avoids periodic aliasing

#[repr(usize)]
#[derive(Clone, Copy, Debug)]
pub(crate) enum Stage {
    CopyList, CopyEmit, CopyCommand, CopyClose, CopyExecute, MipRecord, MipTexture,
    MirrorBatch, MirrorWait, MirrorWork, MirrorHold, MirrorTexture, MirrorSrv,
    MipsWait, MipsWork, FeedWait, FeedWriteWait, FeedWriteWork, FeedDrainWait, FeedDrainWork, FeedFlush,
}

impl Stage {
    const ALL: [Self; 21] = [Self::CopyList, Self::CopyEmit, Self::CopyCommand, Self::CopyClose,
        Self::CopyExecute, Self::MipRecord, Self::MipTexture, Self::MirrorBatch,
        Self::MirrorWait, Self::MirrorWork, Self::MirrorHold, Self::MirrorTexture, Self::MirrorSrv,
        Self::MipsWait, Self::MipsWork, Self::FeedWait, Self::FeedWriteWait,
        Self::FeedWriteWork, Self::FeedDrainWait, Self::FeedDrainWork, Self::FeedFlush];

    fn mask(self) -> u32 {
        // High-frequency stages must not incur an OS query on every call.
        match self {
            Self::CopyCommand | Self::FeedWriteWait | Self::FeedWriteWork => 1023,
            Self::MipTexture | Self::MirrorWait | Self::MirrorWork | Self::MirrorHold
            | Self::MirrorTexture | Self::MirrorSrv | Self::MipsWait | Self::MipsWork => 255,
            _ => SAMPLE_MASK,
        }
    }

    fn coarse_cpu(self) -> bool {
        // GetThreadTimes is coarse and its query would bias tiny scopes.
        matches!(self, Self::CopyList | Self::CopyEmit | Self::CopyClose | Self::CopyExecute
            | Self::MipRecord | Self::MirrorBatch | Self::FeedDrainWork | Self::FeedFlush)
    }

    fn unit(self) -> &'static str {
        match self {
            Self::CopyEmit | Self::CopyCommand => "emitted_copy_commands",
            Self::CopyList => "list_acquisitions",
            Self::CopyClose => "close_calls",
            Self::CopyExecute => "execute_calls",
            Self::MipRecord => "queued_mip_ops",
            Self::MipTexture | Self::MirrorTexture => "hosted_texture_lookups",
            Self::MirrorBatch | Self::MirrorWork => "mirror_slots",
            Self::MirrorHold => "hold_calls",
            Self::MirrorSrv => "srv_calls",
            Self::FeedWriteWork => "accepted_write_pieces",
            Self::FeedDrainWork => "drained_queue_entries",
            Self::FeedFlush => "flushed_blocks",
            Self::MirrorWait | Self::MipsWait | Self::MipsWork | Self::FeedWait
            | Self::FeedWriteWait | Self::FeedDrainWait => "lock_sections",
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Totals {
    samples: u64,
    units: u64,
    bytes: u64,
    wall_ns: u64,
    cycles: u64,
    cpu_us: u64,
    cpu_samples: u64,
    max_wall_ns: u64,
}

impl Totals {
    const fn new() -> Self { Self { samples: 0, units: 0, bytes: 0, wall_ns: 0, cycles: 0, cpu_us: 0, cpu_samples: 0, max_wall_ns: 0 } }
    fn add(&mut self, units: u64, bytes: u64, wall_ns: u64, cycles: u64, cpu_us: Option<u64>) {
        self.samples = self.samples.saturating_add(1);
        self.units = self.units.saturating_add(units);
        self.bytes = self.bytes.saturating_add(bytes);
        self.wall_ns = self.wall_ns.saturating_add(wall_ns);
        self.cycles = self.cycles.saturating_add(cycles);
        self.max_wall_ns = self.max_wall_ns.max(wall_ns);
        if let Some(cpu_us) = cpu_us {
            self.cpu_us = self.cpu_us.saturating_add(cpu_us);
            self.cpu_samples = self.cpu_samples.saturating_add(1);
        }
    }
}

static STATS: [Mutex<Totals>; Stage::ALL.len()] = [const { Mutex::new(Totals::new()) }; Stage::ALL.len()];
static LOST: [AtomicU64; Stage::ALL.len()] = [const { AtomicU64::new(0) }; Stage::ALL.len()];
static FAILED: [AtomicU64; Stage::ALL.len()] = [const { AtomicU64::new(0) }; Stage::ALL.len()];
// If the nonblocking report misses a busy stage, carry its frame window too.
static REPORT_FRAMES: [AtomicU64; Stage::ALL.len()] = [const { AtomicU64::new(0) }; Stage::ALL.len()];

#[inline]
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_CPUFLOW_SAMPLE_DIAG").is_some_and(|s| s == "1"))
}

thread_local! { static RNG: Cell<u32> = const { Cell::new(0) }; }

fn next(mut x: u32) -> u32 {
    x ^= x << 13;
    x ^= x >> 17;
    x ^ (x << 5)
}

#[inline]
fn selected(mask: u32) -> bool {
    RNG.with(|r| {
        let mut x = r.get();
        if x == 0 {
            // SAFETY: gets the calling thread's ID, no pointer arguments.
            x = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
                .wrapping_mul(0x9e3779b9).max(1);
        }
        x = next(x);
        r.set(x);
        x & mask == 0
    })
}

#[derive(Clone, Copy)]
struct Stamp { cycles: u64, cpu_us: Option<u64> }

fn thread_cycles() -> Option<u64> {
    use windows_sys::Win32::System::Threading::GetCurrentThread;
    use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;
    let mut cycles = 0u64;
    // SAFETY: current-thread pseudo handle and a writable cycle count.
    if unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut cycles) } == 0 { return None; }
    Some(cycles)
}

pub(crate) struct Scope {
    stage: Stage,
    start: Option<(Instant, Stamp)>,
    units: u64,
    bytes: u64,
    // A thread CPU counter must never be subtracted on a different thread.
    _thread: PhantomData<Rc<()>>,
}

impl Scope {
    #[inline]
    pub(crate) fn new(stage: Stage, units: u64) -> Self {
        Self::with_enabled(stage, units, enabled())
    }

    #[inline]
    fn with_enabled(stage: Stage, units: u64, on: bool) -> Self {
        let start = if on && selected(stage.mask()) {
            let cpu_us = stage.coarse_cpu().then(crate::stream_diag::thread_cpu_us).flatten();
            match thread_cycles() {
                Some(cycles) => Some((Instant::now(), Stamp { cycles, cpu_us })),
                None => { FAILED[stage as usize].fetch_add(1, Relaxed); None }
            }
        } else { None };
        Self { stage, start, units, bytes: 0, _thread: PhantomData }
    }

    #[inline]
    pub(crate) fn active(&self) -> bool { self.start.is_some() }

    /// Set exact completed work for this sample, not the whole interval's work.
    #[inline]
    pub(crate) fn work(&mut self, units: u64, bytes: u64) {
        self.units = units;
        self.bytes = bytes;
    }

    #[inline]
    pub(crate) fn add_work(&mut self, units: u64, bytes: u64) {
        self.units = self.units.saturating_add(units);
        self.bytes = self.bytes.saturating_add(bytes);
    }
}

impl Drop for Scope {
    #[inline]
    fn drop(&mut self) {
        let Some((began, before)) = self.start else { return };
        let wall_ns = began.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        let index = self.stage as usize;
        let Some(cycles) = thread_cycles().and_then(|after| after.checked_sub(before.cycles)) else {
            FAILED[index].fetch_add(1, Relaxed);
            return;
        };
        let cpu_us = before.cpu_us.and_then(|start| crate::stream_diag::thread_cpu_us()?.checked_sub(start));
        // Never block a game thread on a diagnostic lock. Log lost samples.
        match STATS[index].try_lock() {
            Ok(mut s) => s.add(self.units, self.bytes, wall_ns, cycles, cpu_us),
            Err(_) => { LOST[index].fetch_add(1, Relaxed); }
        }
    }
}

pub(super) fn report(frames: f64) {
    static ANNOUNCED: OnceLock<()> = OnceLock::new();
    let on = enabled();
    ANNOUNCED.get_or_init(|| { tracing::info!(on, default_sample_rate = SAMPLE_MASK + 1, "CPUFlow sampled thread diagnostics (LARP_CPUFLOW_SAMPLE_DIAG)"); });
    if !on { return; }
    for stage in Stage::ALL {
        let index = stage as usize;
        // The frame meter passes an integer count as f64.
        REPORT_FRAMES[index].fetch_add(frames as u64, Relaxed);
        let (totals, frames) = match STATS[index].try_lock() {
            Ok(mut s) => (std::mem::take(&mut *s), REPORT_FRAMES[index].swap(0, Relaxed)),
            Err(_) => continue,
        };
        let lost = LOST[index].swap(0, Relaxed);
        let failed = FAILED[index].swap(0, Relaxed);
        if totals.samples == 0 && lost == 0 && failed == 0 { continue; }
        tracing::info!(?stage, frames, sample_rate = stage.mask() + 1, samples = totals.samples, unit = stage.unit(), units = totals.units,
            bytes = totals.bytes, wall_ns = totals.wall_ns, max_wall_ns = totals.max_wall_ns,
            thread_cycles = totals.cycles, thread_cpu_us = totals.cpu_us, cpu_samples = totals.cpu_samples, lost, failed,
            "CPUFlow sampled work (inclusive, CPU time coarse, cycles not time)");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn totals_keep_paired_work_and_timing() {
        let mut t = Totals::new();
        t.add(3, 100, 8, 7, None);
        t.add(4, 200, 9, 6, Some(12));
        assert_eq!((t.samples, t.units, t.bytes, t.wall_ns, t.cycles, t.cpu_us, t.cpu_samples, t.max_wall_ns), (2, 7, 300, 17, 13, 12, 1, 9));
    }

    #[test]
    fn sampler_nonzero_and_near_expected_rate() {
        let mut x = 1;
        let mut hits = 0;
        for _ in 0..65_536 { x = next(x); assert_ne!(x, 0); hits += usize::from(x & SAMPLE_MASK == 0); }
        assert!((850..1200).contains(&hits), "{hits}");
    }

    #[test]
    fn thread_stamp_available() {
        assert!(thread_cycles().is_some());
        assert!(crate::stream_diag::thread_cpu_us().is_some());
    }

    // Advisory paired benchmark: no machine-independent timing threshold.
    #[test]
    #[ignore]
    fn sampled_diag_overhead() {
        use std::hint::black_box;
        const N: u64 = 200_000;
        fn run(stage: Stage, on: bool) -> u128 {
            let began = Instant::now();
            for i in 0..N {
                let mut scope = Scope::with_enabled(stage, 0, black_box(on));
                black_box(i.wrapping_mul(17));
                if scope.active() { scope.work(1, 16); }
                black_box(&scope);
            }
            began.elapsed().as_nanos()
        }
        for stage in [Stage::CopyEmit, Stage::CopyCommand, Stage::MipsWork, Stage::FeedWriteWait] {
            let _ = run(stage, true);
            for _ in 0..8 {
                let a = run(stage, false); let b = run(stage, true); let c = run(stage, true); let d = run(stage, false);
                println!("sampled_diag_overhead stage={stage:?} off_ns_per_scope={} on_ns_per_scope={}", (a+d) as f64 / (2*N) as f64, (b+c) as f64 / (2*N) as f64);
            }
        }
    }
}
