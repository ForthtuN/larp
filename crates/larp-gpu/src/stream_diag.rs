//! Opt-in wall-clock diagnostics for streaming stalls. No heap/pacing policy.
//! Inclusive scopes may overlap; never add them as exclusive costs.
//! Only slow completed scopes are retained; no logging or blocking diagnostic
//! lock acquisition on the instrumented path.
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

const MIN_US: u64 = 5_000;
const CAPACITY: usize = 96;
static ENABLED: OnceLock<bool> = OnceLock::new();
static ANNOUNCED: OnceLock<()> = OnceLock::new();
static EPOCH: OnceLock<Instant> = OnceLock::new();

thread_local! {
    static SUBMISSION: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Only set on the submission thread; background texture workers have no
/// submission ID, but still have wall times and thread/frame identifiers.
pub(crate) struct Submission(Option<Option<u64>>);

impl Submission {
    pub(crate) fn new(number: u64) -> Self {
        Self(enabled().then(|| SUBMISSION.with(|s| s.replace(Some(number)))))
    }
}

impl Drop for Submission {
    fn drop(&mut self) {
        if let Some(previous) = self.0 {
            SUBMISSION.with(|s| s.set(previous));
        }
    }
}
static LOST: AtomicU64 = AtomicU64::new(0);
static EVENTS: Mutex<Events> = Mutex::new(Events::new());

pub(crate) fn enabled() -> bool {
    *ENABLED.get_or_init(|| std::env::var("LARP_STREAM_DIAG").ok().is_some_and(|s| s.trim() == "1"))
}

#[derive(Clone, Copy)]
struct Event {
    stage: &'static str,
    began: Instant,
    ended: Instant,
    frame: u64,
    end_frame: u64,
    thread: u32,
    submission: Option<u64>,
    cpu_us: Option<u64>,
    units: Option<u64>,
}

impl Event {
    fn us(self) -> u64 {
        micros(self.ended.saturating_duration_since(self.began))
    }
}

fn micros(d: Duration) -> u64 {
    d.as_micros().min(u128::from(u64::MAX)) as u64
}

/// Shared monotonic epoch for correlation with CPUFlow owner events.
pub(crate) fn clock_us() -> u64 {
    micros(EPOCH.get_or_init(Instant::now).elapsed())
}

struct Events {
    items: [Option<Event>; CAPACITY],
    len: usize,
}

impl Events {
    const fn new() -> Self {
        Self { items: [None; CAPACITY], len: 0 }
    }

    // Keep the longest events even in a burst. Return true for a lost event
    // (the incoming one or an evicted shorter one).
    fn push(&mut self, e: Event) -> bool {
        if self.len < CAPACITY {
            self.items[self.len] = Some(e);
            self.len += 1;
            return false;
        }
        let (i, shortest) = self.items.iter().enumerate()
            .filter_map(|(i, e)| e.map(|e| (i, e.us())))
            .min_by_key(|&(_, us)| us).expect("full buffer");
        if e.us() > shortest {
            self.items[i] = Some(e);
        }
        true
    }
}

fn record_global(e: Event) {
    if e.us() < MIN_US {
        return;
    }
    match EVENTS.try_lock() {
        Ok(mut events) => {
            if events.push(e) {
                LOST.fetch_add(1, Relaxed);
            }
        }
        Err(_) => { LOST.fetch_add(1, Relaxed); }
    }
}

// Keep the slow event buffer local while an instrumented operational lock
// is held. The longest events still win; no diagnostic mutex in that path.
struct LocalEvents(Events);
impl LocalEvents {
    fn flush(&mut self) {
        if self.0.len == 0 { return; }
        if let Ok(mut events) = EVENTS.try_lock() {
            for e in self.0.items[..self.0.len].iter_mut().filter_map(Option::take) {
                if events.push(e) { LOST.fetch_add(1, Relaxed); }
            }
            self.0.len = 0;
        }
    }
}
impl Drop for LocalEvents {
    fn drop(&mut self) {
        self.flush();
        if self.0.len != 0 { LOST.fetch_add(self.0.len as u64, Relaxed); }
    }
}
thread_local! {
    static LOCAL_EVENTS: std::cell::RefCell<LocalEvents> = const { std::cell::RefCell::new(LocalEvents(Events::new())) };
}
fn record(e: Event) {
    if e.us() < MIN_US { return; }
    if crate::cpuflow::locks::in_lock() {
        if LOCAL_EVENTS.try_with(|local| local.borrow_mut().0.push(e)).unwrap_or(true) {
            LOST.fetch_add(1, Relaxed);
        }
    } else { record_global(e); }
}
pub(crate) fn flush_local() {
    if !enabled() || crate::cpuflow::locks::in_lock() { return; }
    let _ = LOCAL_EVENTS.try_with(|local| local.borrow_mut().flush());
}

pub(crate) struct Scope {
    stage: &'static str,
    start: Option<(Instant, u64)>,
    cpu_start: Option<u64>,
    units: Option<u64>,
}

impl Scope {
    #[inline]
    pub(crate) fn new(stage: &'static str) -> Self {
        Self {
            stage,
            start: enabled().then(|| {
                EPOCH.get_or_init(Instant::now);
                (Instant::now(), crate::frame::current())
            }),
            cpu_start: None,
            units: None,
        }
    }

    /// Annotate a coarse stall with its batch size, even if not sampled.
    pub(crate) fn new_counted(stage: &'static str, units: u64, cpu: bool) -> Self {
        let mut scope = if cpu && units != 0 { Self::new_cpu(stage) } else { Self::new(stage) };
        scope.units = Some(units);
        scope
    }

    /// Only for coarse stages: the extra OS call is intentionally absent
    /// from per-resource and lock-wait timers.
    pub(crate) fn new_cpu(stage: &'static str) -> Self {
        let mut scope = Self::new(stage);
        if scope.start.is_some() && !crate::cpuflow::locks::in_lock() {
            scope.cpu_start = thread_cpu_us();
        }
        scope
    }
}

// CPU time is coarse OS accounting, not an ETW scheduler trace. A low
// CPU/wall ratio indicates off-CPU time, not its cause.
pub(crate) fn thread_cpu_us() -> Option<u64> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: current thread and four writable FILETIMEs.
    let ok = unsafe { GetThreadTimes(GetCurrentThread(), &mut created, &mut exited, &mut kernel, &mut user) };
    let ticks = |f: FILETIME| (u64::from(f.dwHighDateTime) << 32) | u64::from(f.dwLowDateTime);
    (ok != 0).then(|| ticks(kernel).saturating_add(ticks(user)) / 10)
}

impl Drop for Scope {
    #[inline]
    fn drop(&mut self) {
        let Some((began, frame)) = self.start else { return };
        let ended = Instant::now();
        if micros(ended.saturating_duration_since(began)) < MIN_US {
            return;
        }
        // SAFETY: reads the calling OS thread's identifier.
        let thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        let cpu_us = self.cpu_start.filter(|_| !crate::cpuflow::locks::in_lock())
            .and_then(|start| thread_cpu_us().map(|end| end.saturating_sub(start)));
        let submission = SUBMISSION.with(|s| s.get());
        record(Event { stage: self.stage, began, ended, frame, end_frame: crate::frame::current(), thread, submission, cpu_us, units: self.units });
    }
}

#[inline]
pub(crate) fn measure<T>(stage: &'static str, f: impl FnOnce() -> T) -> T {
    let _scope = Scope::new(stage);
    f()
}

pub(crate) fn measure_cpu<T>(stage: &'static str, f: impl FnOnce() -> T) -> T {
    let _scope = Scope::new_cpu(stage);
    f()
}

// Called at the actual title-present boundary, with the very same interval
// that the meter uses. Captures frame gaps independently of compaction.
pub(crate) fn present_gap(began: Instant, ended: Instant) {
    if !enabled() || micros(ended.saturating_duration_since(began)) < 150_000 {
        return;
    }
    let frame = crate::frame::current();
    // SAFETY: reads the calling OS thread's identifier.
    let thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    EPOCH.get_or_init(|| began);
    record(Event { stage: "present.gap", began, ended, frame, end_frame: frame, thread, submission: None, cpu_us: None, units: None });
}

#[derive(Clone, Copy)]
struct SystemSample {
    total_us: u64,
    idle_us: u64,
    process_us: u64,
    faults: u32,
    read_bytes: u64,
    write_bytes: u64,
}

fn system_sample() -> Option<SystemSample> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessIoCounters, GetProcessTimes, GetSystemTimes, IO_COUNTERS};
    let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut idle, mut kernel, mut user) = (zero, zero, zero);
    let (mut created, mut exited, mut pkernel, mut puser) = (zero, zero, zero, zero);
    let mut memory = PROCESS_MEMORY_COUNTERS::default();
    memory.cb = size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    let mut io = IO_COUNTERS::default();
    // SAFETY: local output structs and the current process pseudo-handle.
    let ok = unsafe {
        GetSystemTimes(&mut idle, &mut kernel, &mut user) != 0
            && GetProcessTimes(GetCurrentProcess(), &mut created, &mut exited, &mut pkernel, &mut puser) != 0
            && K32GetProcessMemoryInfo(GetCurrentProcess(), &mut memory, size_of::<PROCESS_MEMORY_COUNTERS>() as u32) != 0
            && GetProcessIoCounters(GetCurrentProcess(), &mut io) != 0
    };
    let us = |f: FILETIME| ((u64::from(f.dwHighDateTime) << 32) | u64::from(f.dwLowDateTime)) / 10;
    ok.then(|| SystemSample {
        total_us: us(kernel).saturating_add(us(user)),
        idle_us: us(idle),
        process_us: us(pkernel).saturating_add(us(puser)),
        faults: memory.PageFaultCount,
        read_bytes: io.ReadTransferCount,
        write_bytes: io.WriteTransferCount,
    })
}

fn report_system() {
    static PREVIOUS: Mutex<Option<SystemSample>> = Mutex::new(None);
    let Some(now) = system_sample() else { return };
    let before = match PREVIOUS.try_lock() {
        Ok(mut prev) => prev.replace(now),
        Err(_) => return,
    };
    let Some(before) = before else { return };
    let total = now.total_us.saturating_sub(before.total_us);
    if total == 0 { return; }
    let busy = total.saturating_sub(now.idle_us.saturating_sub(before.idle_us));
    let process = now.process_us.saturating_sub(before.process_us);
    // Aggregate CPU across logical processors. I/O includes non-disk I/O;
    // PageFaultCount includes soft faults. Neither establishes a hard fault.
    tracing::info!(
        system_cpu_pct = 100.0 * busy as f64 / total as f64,
        process_cpu_pct = 100.0 * process as f64 / total as f64,
        process_page_faults = now.faults.wrapping_sub(before.faults),
        process_read_bytes = now.read_bytes.saturating_sub(before.read_bytes),
        process_write_bytes = now.write_bytes.saturating_sub(before.write_bytes),
        "stream_diag: system interval (CPU all cores; faults include soft; I/O not disk-only)"
    );
}
// Called with the existing periodic frame report. Release the buffer lock
// before formatting/logging. Ages let us align overlapping events even
// across threads; wall time alone does not establish CPU work vs preemption.
pub(crate) fn report() {
    let on = enabled();
    ANNOUNCED.get_or_init(|| {
        tracing::info!(on, min_us = MIN_US, capacity = CAPACITY, "stream stall diagnostics (LARP_STREAM_DIAG)");
    });
    if !on {
        return;
    }
    flush_local();
    report_system();
    let mut batch = match EVENTS.try_lock() {
        Ok(mut events) => std::mem::replace(&mut *events, Events::new()),
        Err(_) => return,
    };
    let lost = LOST.swap(0, Relaxed);
    if batch.len == 0 && lost == 0 {
        return;
    }
    let now = Instant::now();
    let epoch = *EPOCH.get_or_init(|| now);
    batch.items[..batch.len].sort_unstable_by_key(|e| e.map(|e| e.began));
    tracing::info!(events = batch.len, lost, "stream_diag: slow events (inclusive wall time; ages relative to this report)");
    for e in batch.items[..batch.len].iter().flatten().copied() {
        tracing::info!(
            stage = e.stage, thread = e.thread, frame = e.frame, end_frame = e.end_frame,
            submission = ?e.submission, cpu_us = ?e.cpu_us,
            start_us = micros(e.began.saturating_duration_since(epoch)),
            end_us = micros(e.ended.saturating_duration_since(epoch)),
            elapsed_us = e.us(), start_age_us = micros(now.saturating_duration_since(e.began)),
            end_age_us = micros(now.saturating_duration_since(e.ended)), units = ?e.units,
            "stream_diag: event"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_buffer_retains_longest_stalls() {
        let began = Instant::now();
        let event = |us| Event { stage: "test", began, ended: began + Duration::from_micros(us),
            frame: 1, end_frame: 2, thread: 3, submission: None, cpu_us: None, units: None };
        let mut events = Events::new();
        for i in 0..CAPACITY {
            assert!(!events.push(event(5_000 + i as u64)));
        }
        assert!(events.push(event(1_000)));
        assert!(events.push(event(900_000)));
        assert_eq!(events.len, CAPACITY);
        assert_eq!(events.items.iter().flatten().map(|e| e.us()).max(), Some(900_000));
        assert_eq!(events.items.iter().flatten().map(|e| e.us()).min(), Some(5_001));
    }
}
