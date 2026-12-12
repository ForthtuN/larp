//! Independent, opt-in sampled thread-work diagnostics. Identical in all
//! CPUFlow flag combinations. Cycles are not elapsed time; OS CPU accounting
//! may be coarse. Inclusive samples can overlap and are not additive.
use std::cell::{Cell, RefCell};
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
    cycle_samples: u64,
    cpu_us: u64,
    cpu_samples: u64,
    max_wall_ns: u64,
}

impl Totals {
    const fn new() -> Self { Self { samples: 0, units: 0, bytes: 0, wall_ns: 0, cycles: 0, cycle_samples: 0, cpu_us: 0, cpu_samples: 0, max_wall_ns: 0 } }
    fn add(&mut self, units: u64, bytes: u64, wall_ns: u64, cycles: Option<u64>, cpu_us: Option<u64>) {
        self.samples = self.samples.saturating_add(1);
        self.units = self.units.saturating_add(units);
        self.bytes = self.bytes.saturating_add(bytes);
        self.wall_ns = self.wall_ns.saturating_add(wall_ns);
        if let Some(cycles) = cycles {
            self.cycles = self.cycles.saturating_add(cycles);
            self.cycle_samples = self.cycle_samples.saturating_add(1);
        }
        self.max_wall_ns = self.max_wall_ns.max(wall_ns);
        if let Some(cpu_us) = cpu_us {
            self.cpu_us = self.cpu_us.saturating_add(cpu_us);
            self.cpu_samples = self.cpu_samples.saturating_add(1);
        }
    }
    fn merge(&mut self, other: Self) {
        self.samples = self.samples.saturating_add(other.samples);
        self.units = self.units.saturating_add(other.units);
        self.bytes = self.bytes.saturating_add(other.bytes);
        self.wall_ns = self.wall_ns.saturating_add(other.wall_ns);
        self.cycles = self.cycles.saturating_add(other.cycles);
        self.cycle_samples = self.cycle_samples.saturating_add(other.cycle_samples);
        self.cpu_us = self.cpu_us.saturating_add(other.cpu_us);
        self.cpu_samples = self.cpu_samples.saturating_add(other.cpu_samples);
        self.max_wall_ns = self.max_wall_ns.max(other.max_wall_ns);
    }
}

static STATS: [Mutex<Totals>; Stage::ALL.len()] = [const { Mutex::new(Totals::new()) }; Stage::ALL.len()];
static LOST: [AtomicU64; Stage::ALL.len()] = [const { AtomicU64::new(0) }; Stage::ALL.len()];
static FAILED: [AtomicU64; Stage::ALL.len()] = [const { AtomicU64::new(0) }; Stage::ALL.len()];
// If the nonblocking report misses a busy stage, carry its frame window too.
static REPORT_FRAMES: [AtomicU64; Stage::ALL.len()] = [const { AtomicU64::new(0) }; Stage::ALL.len()];

// Keep timing samples paired with their work counts, locally. A worker
// delivers in batches outside tracked locks; a reporting interval is the
// delivery window, not necessarily the exact time every sample was taken.
const FLUSH_SAMPLES: u32 = 32;
struct Local {
    totals: [Totals; Stage::ALL.len()],
    pending: u32,
    dirty: u32,
}
impl Local {
    const fn new() -> Self {
        Self { totals: [Totals::new(); Stage::ALL.len()], pending: 0, dirty: 0 }
    }
    fn flush(&mut self) {
        let mut dirty = self.dirty;
        while dirty != 0 {
            let i = dirty.trailing_zeros() as usize;
            let bit = 1u32 << i;
            dirty &= !bit;
            if let Ok(mut total) = STATS[i].try_lock() {
                let local = std::mem::take(&mut self.totals[i]);
                self.pending = self.pending.saturating_sub(local.samples.min(u32::MAX as u64) as u32);
                total.merge(local);
                self.dirty &= !bit;
            }
        }
    }
}
impl Drop for Local {
    fn drop(&mut self) {
        self.flush();
        for i in 0..Stage::ALL.len() {
            if self.totals[i].samples != 0 { LOST[i].fetch_add(self.totals[i].samples, Relaxed); }
        }
    }
}
thread_local! { static LOCAL: RefCell<Local> = const { RefCell::new(Local::new()) }; }

pub(super) fn flush_local() {
    if super::locks::in_lock() { return; }
    let _ = LOCAL.try_with(|local| {
        let mut local = local.borrow_mut();
        if local.pending >= FLUSH_SAMPLES { local.flush(); }
    });
}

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
    start: Option<(Instant, Option<Stamp>)>,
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
            // Inside a tracked lock, take wall time only. An OS thread
            // query is unnecessary to measure a known lock's wall interval.
            let stamp = if super::locks::in_lock() { None } else {
                let cpu_us = stage.coarse_cpu().then(crate::stream_diag::thread_cpu_us).flatten();
                match thread_cycles() {
                    Some(cycles) => Some(Stamp { cycles, cpu_us }),
                    None => { FAILED[stage as usize].fetch_add(1, Relaxed); None }
                }
            };
            Some((Instant::now(), stamp))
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
        let (cycles, cpu_us) = if let Some(before) = before.filter(|_| !super::locks::in_lock()) {
            let cycles = thread_cycles().and_then(|after| after.checked_sub(before.cycles));
            if cycles.is_none() { FAILED[index].fetch_add(1, Relaxed); }
            (cycles, before.cpu_us.and_then(|start| crate::stream_diag::thread_cpu_us()?.checked_sub(start)))
        } else { (None, None) };
        let stored = LOCAL.try_with(|local| {
            let mut local = local.borrow_mut();
            local.totals[index].add(self.units, self.bytes, wall_ns, cycles, cpu_us);
            local.dirty |= 1u32 << index;
            local.pending = local.pending.saturating_add(1);
            local.pending >= FLUSH_SAMPLES
        });
        match stored {
            Ok(true) => flush_local(),
            Ok(false) => {},
            Err(_) => { LOST[index].fetch_add(1, Relaxed); }
        };
    }
}

pub(super) fn report(frames: f64) {
    static ANNOUNCED: OnceLock<()> = OnceLock::new();
    let on = enabled();
    ANNOUNCED.get_or_init(|| { tracing::info!(on, default_sample_rate = SAMPLE_MASK + 1, "CPUFlow sampled thread diagnostics (LARP_CPUFLOW_SAMPLE_DIAG)"); });
    if !on { return; }
    if !super::locks::in_lock() {
        let _ = LOCAL.try_with(|local| local.borrow_mut().flush());
    }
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
            thread_cycles = totals.cycles, cycle_samples = totals.cycle_samples,
            thread_cpu_us = totals.cpu_us, cpu_samples = totals.cpu_samples, lost, failed,
            "CPUFlow sampled work (inclusive, buffered delivery, CPU time coarse, cycles not time)");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn totals_keep_paired_work_and_timing() {
        let mut t = Totals::new();
        t.add(3, 100, 8, Some(7), None);
        t.add(4, 200, 9, Some(6), Some(12));
        let mut wall_only = Totals::new();
        wall_only.add(1, 10, 4, None, None);
        t.merge(wall_only);
        assert_eq!((t.samples, t.units, t.bytes, t.wall_ns, t.cycles, t.cycle_samples, t.cpu_us, t.cpu_samples, t.max_wall_ns), (3, 8, 310, 21, 13, 2, 12, 1, 9));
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

    // Multi-threaded ABBA benchmark; no fixed timing assertion on shared CI.
    // The test workflow enables SAMPLE_DIAG so the tracked guard suppresses
    // OS CPU queries within the measured critical section.
    #[test]
    #[ignore]
    fn sampled_diag_contention() {
        use std::{hint::black_box, sync::Barrier};
        const N: usize = 20_000;
        fn run(threads: usize, on: bool) -> f64 {
            static OWNER: super::super::locks::Owner = super::super::locks::Owner::new();
            let m = Mutex::new(0u64);
            let ready = Barrier::new(threads + 1);
            let done = Barrier::new(threads + 1);
            let elapsed = std::thread::scope(|s| {
                for _ in 0..threads {
                    let (m, ready, done) = (&m, &ready, &done);
                    s.spawn(move || {
                        ready.wait();
                        for _ in 0..N {
                            let mut g = OWNER.wait(super::super::locks::Kind::Mips).acquired(m.lock().unwrap());
                            let mut sample = Scope::with_enabled(Stage::MipsWork, 0, black_box(on));
                            *g = g.wrapping_add(1);
                            if sample.active() { sample.work(1, 0); }
                            drop(sample);
                            drop(g);
                        }
                        done.wait();
                    });
                }
                ready.wait();
                let began = Instant::now();
                done.wait();
                began.elapsed().as_nanos() as f64
            });
            assert_eq!(*m.lock().unwrap(), (N * threads) as u64);
            elapsed / (N * threads) as f64
        }
        for threads in [1, 8, 16] {
            for _ in 0..4 {
                let a = run(threads, false); let b = run(threads, true);
                let c = run(threads, true); let d = run(threads, false);
                println!("sampled_diag_contention threads={threads} off_ns_per_op={} on_ns_per_op={}", (a+d)/2.0, (b+c)/2.0);
            }
        }
    }
}
