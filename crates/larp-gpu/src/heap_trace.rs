//! V3 trace: bounded, nonblocking producers; a single background writer.
//! A checkpoint certifies a contiguous prefix, not a complete game session.
//! Physical pool transitions are emitted at their actual linearization point.
//! Logical scopes begin before policy decisions; source IDs remain stable.
use std::cell::Cell;
use std::io::{BufWriter, Write};
use std::sync::{OnceLock, atomic::{AtomicU64, Ordering}};
use std::time::{Duration, Instant};

const CAPACITY: usize = 131_072;
const LIMIT: u64 = 4_000_000;
const BATCH: usize = 8192;

#[derive(Clone, Copy)]
#[repr(u64)]
pub(crate) enum Source {
    TextureLogical = 1, TexArena = 2, TexOwn = 3, TexAhead = 4,
    HeapfeedLogical = 5, StagingArena = 6, StagingOwn = 7,
    Physical = 8, Precreate = 9, Tiles = 10,
    HostListUpload = 11, ScratchSpill = 12, HostUpload = 13,
}

#[derive(Clone, Copy)]
pub(crate) enum Event {
    HeapInstall, HeapRemove, Alloc, Free, Probe, DriverBegin, DriverEnd,
    DemandStart, DemandEnd, Fence, ArenaInstall, ArenaCut, ArenaTaken,
    ArenaReset, ArenaRemove, Ram, Refused, SourceWait, LogicalCut, LogicalCutEnd,
    ArenaActivate, ReserveBegin, ReserveEnd, ReserveLimit,
}

impl Event {
    fn name(self) -> &'static str {
        match self {
            Self::HeapInstall => "heap_install", Self::HeapRemove => "heap_remove",
            Self::Alloc => "alloc", Self::Free => "free", Self::Probe => "probe",
            Self::DriverBegin => "driver_begin", Self::DriverEnd => "driver_end",
            Self::DemandStart => "demand_start", Self::DemandEnd => "demand_end",
            Self::Fence => "fence", Self::ArenaInstall => "arena_install",
            Self::ArenaCut => "arena_cut", Self::ArenaTaken => "arena_taken",
            Self::ArenaReset => "arena_reset", Self::ArenaRemove => "arena_remove",
            Self::Ram => "ram", Self::Refused => "refused", Self::SourceWait => "source_wait",
            Self::LogicalCut => "logical_cut", Self::LogicalCutEnd => "logical_cut_end",
            Self::ArenaActivate => "arena_activate", Self::ReserveBegin => "reserve_begin",
            Self::ReserveEnd => "reserve_end", Self::ReserveLimit => "reserve_limit",
        }
    }
}

#[derive(Clone, Copy)]
struct Record { t: u64, thread: u64, event: Event, args: [u64; 5] }

// Each sequence reserves its own slot. A writer reads only after publication.
// All data are atomics or protected by the unique producer/consumer ownership
// protocol. No producer waits on the file writer or another thread.
struct Slot {
    ready: AtomicU64,
    data: std::cell::UnsafeCell<std::mem::MaybeUninit<Record>>,
}
// SAFETY: write to a slot only after reserving a unique sequence and verifying
// it is beyond the consumer frontier by less than CAPACITY; reader observes
// ready with Acquire, then releases the frontier only after copying data.
unsafe impl Sync for Slot {}
impl Slot {
    fn new() -> Self { Self { ready: AtomicU64::new(0), data: std::cell::UnsafeCell::new(std::mem::MaybeUninit::uninit()) } }
}
struct Recorder {
    slots: Box<[Slot]>,
    head: AtomicU64,
    tail: AtomicU64,
    lost: AtomicU64,
    overflow: AtomicU64,
    producer_samples: AtomicU64,
    producer_ns: AtomicU64,
    producer_max_ns: AtomicU64,
    writer_active_ns: AtomicU64,
    start: Instant,
}
static RECORDER: OnceLock<Option<&'static Recorder>> = OnceLock::new();
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

impl Recorder {
    fn new() -> Self {
        Self {
            slots: (0..CAPACITY).map(|_| Slot::new()).collect(),
            head: AtomicU64::new(0), tail: AtomicU64::new(0),
            lost: AtomicU64::new(0), overflow: AtomicU64::new(0),
            producer_samples: AtomicU64::new(0), producer_ns: AtomicU64::new(0),
            producer_max_ns: AtomicU64::new(0), writer_active_ns: AtomicU64::new(0),
            start: Instant::now(),
        }
    }
    fn push(&self, ev: Event, args: [u64; 5]) {
        if self.lost.load(Ordering::Relaxed) != 0 { return; }
        // Reserve only within the fixed prefix. The ring cannot wrap over
        // unread data. A full ring permanently invalidates the next checkpoint.
        let seq = match self.head.fetch_update(Ordering::AcqRel, Ordering::Relaxed, |n| {
            (n < LIMIT).then_some(n + 1)
        }) { Ok(n) => n, Err(_) => return };
        if seq - self.tail.load(Ordering::Acquire) >= CAPACITY as u64 {
            self.overflow.fetch_add(1, Ordering::Relaxed);
            self.lost.fetch_add(1, Ordering::Release);
            return;
        }
        let slot = &self.slots[seq as usize % CAPACITY];
        let r = Record {
            t: ns(self.start.elapsed()),
            thread: THREAD.try_with(|t| *t).unwrap_or(0),
            event: ev, args,
        };
        // SAFETY: unique reserved seq; previous read completed before tail
        // passed the corresponding previous generation of this slot.
        unsafe { (*slot.data.get()).write(r); }
        slot.ready.store(seq + 1, Ordering::Release);
        // Partial producer overhead: timestamp, thread lookup, copy and
        // publication, sampled sparsely. Does not include queue reservation.
        if seq & 1023 == 0 {
            let elapsed=ns(self.start.elapsed()).saturating_sub(r.t);
            self.producer_samples.fetch_add(1,Ordering::Relaxed);
            self.producer_ns.fetch_add(elapsed,Ordering::Relaxed);
            self.producer_max_ns.fetch_max(elapsed,Ordering::Relaxed);
        }
    }
    fn pop(&self) -> Option<(u64, Record)> {
        let seq = self.tail.load(Ordering::Relaxed);
        if seq >= self.head.load(Ordering::Acquire) { return None; }
        let slot = &self.slots[seq as usize % CAPACITY];
        if slot.ready.load(Ordering::Acquire) != seq + 1 { return None; }
        // SAFETY: publication is acquired; Record is Copy and all fields initialized.
        let r = unsafe { (*slot.data.get()).assume_init_read() };
        self.tail.store(seq + 1, Ordering::Release);
        Some((seq, r))
    }
}

fn ns(d: Duration) -> u64 { d.as_nanos().min(u128::from(u64::MAX)) as u64 }
thread_local! {
    static THREAD: u64 = u64::from(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() });
    static CONTEXT: Cell<(u64, u64)> = const { Cell::new((0,0)) };
}

// Called at a logical request boundary BEFORE any allocator lock is taken.
// Event emission never initializes a writer or allocates memory under a lock.
pub(crate) fn init() {
    if !crate::perf_flags::heap_v30_trace() { return; }
    RECORDER.get_or_init(|| {
        let Some(path) = std::env::var_os("LARP_HEAP_TRACE_PATH") else {
            tracing::warn!("heap trace disabled: no LARP_HEAP_TRACE_PATH");
            return None;
        };
        let file = match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(f) => f,
            Err(e) => { tracing::warn!(?e, "heap trace open failed"); return None; }
        };
        let r: &'static Recorder = Box::leak(Box::new(Recorder::new()));
        match std::thread::Builder::new().name("heap-replay-writer".into()).spawn(move || {
            if let Err(e) = write_loop(r, file) { r.lost.fetch_add(1, Ordering::Release); tracing::warn!(?e, "heap trace writer failed"); }
        }) {
            Ok(_) => Some(r),
            Err(e) => { tracing::warn!(?e, "heap trace writer unavailable"); None }
        }
    });
}

fn write_loop(r: &'static Recorder, file: std::fs::File) -> std::io::Result<()> {
    let mut w = BufWriter::with_capacity(256 * 1024, file);
    // Header is sequence zero; actual ring sequence is encoded as s+1.
    let best = u64::from(crate::perf_flags::heap_tuning());
    let config = u64::from(crate::perf_flags::heap_v30_heapfeed())
        | (u64::from(crate::perf_flags::heap_v30_predict()) << 1)
        | (u64::from(crate::perf_flags::heap_v30_adaptive()) << 2)
        | (u64::from(crate::perf_flags::heap_v30_standby()) << 3);
    writeln!(w, "{{\"s\":0,\"t_ns\":0,\"thread\":0,\"event\":\"trace_start\",\"a\":1,\"b\":0,\"c\":0,\"d\":{},\"e\":{}}}",best,config)?;
    w.flush()?;
    let mut next = 1;
    let mut last_checkpoint = Instant::now();
    loop {
        let began=Instant::now();
        let mut wrote = 0;
        for _ in 0..BATCH {
            let Some((seq, record)) = r.pop() else { break; };
            let [a,b,c,d,e] = record.args;
            writeln!(w, "{{\"s\":{},\"t_ns\":{},\"thread\":{},\"event\":\"{}\",\"a\":{},\"b\":{},\"c\":{},\"d\":{},\"e\":{}}}",
                seq + 1, record.t, record.thread, record.event.name(), a,b,c,d,e)?;
            next = seq + 2;
            wrote += 1;
        }
        let lost = r.lost.load(Ordering::Acquire);
        let done = next == LIMIT + 1 || lost != 0;
        if done || last_checkpoint.elapsed() >= Duration::from_secs(2) {
            let ev = if done { "trace_end" } else { "checkpoint" };
            writeln!(w, "{{\"s\":{},\"t_ns\":{},\"thread\":0,\"event\":\"{}\",\"a\":{},\"b\":{},\"c\":1,\"d\":0,\"e\":0}}",
                next, ns(r.start.elapsed()), ev, lost, r.overflow.load(Ordering::Relaxed))?;
            w.flush()?;
            last_checkpoint = Instant::now();
        }
        r.writer_active_ns.fetch_add(ns(began.elapsed()),Ordering::Relaxed);
        if done { return Ok(()); }
        if wrote == 0 { std::thread::sleep(Duration::from_millis(10)); }
    }
}

#[inline]
pub(crate) fn event(ev: Event, a:u64,b:u64,c:u64,d:u64,e:u64) {
    if let Some(Some(r)) = RECORDER.get() { r.push(ev,[a,b,c,d,e]); }
}
#[inline]
pub(crate) fn id() -> u64 {
    if matches!(RECORDER.get(), Some(Some(_))) { NEXT_ID.fetch_add(1, Ordering::Relaxed) } else { 0 }
}
#[inline]
pub(crate) fn current_id() -> u64 {
    if matches!(RECORDER.get(), Some(Some(_))) { CONTEXT.try_with(|c| c.get().0).unwrap_or(0) } else { 0 }
}
#[inline]
pub(crate) fn source() -> u64 { CONTEXT.try_with(|c| c.get().1).unwrap_or(0) }
#[inline]
pub(super) fn heap_id(kind: usize, slot: usize) -> u64 { ((kind as u64) << 32) | slot as u64 }

const BOUNDS_US: [u64; 24] = [1,2,4,8,16,32,64,128,256,512,1000,2000,4000,8000,16000,32000,64000,100000,150000,200000,300000,500000,1000000,u64::MAX];
struct SourceStats {
    requests: AtomicU64, bytes: AtomicU64, success: AtomicU64, failed: AtomicU64,
    ns: AtomicU64, max_ns: AtomicU64, histogram: [AtomicU64; 24],
    misses: AtomicU64, growth: AtomicU64, wait_ns: AtomicU64,
    cycle_samples: AtomicU64, cycles: AtomicU64,
}
impl SourceStats {
    const fn new() -> Self { Self {
        requests: AtomicU64::new(0), bytes: AtomicU64::new(0), success: AtomicU64::new(0),
        failed: AtomicU64::new(0), ns: AtomicU64::new(0), max_ns: AtomicU64::new(0),
        histogram: [const { AtomicU64::new(0) }; 24], misses: AtomicU64::new(0),
        growth: AtomicU64::new(0), wait_ns: AtomicU64::new(0),
        cycle_samples: AtomicU64::new(0), cycles: AtomicU64::new(0),
    } }
    fn end(&self, elapsed: u64, ok: bool) {
        (if ok { &self.success } else { &self.failed }).fetch_add(1, Ordering::Relaxed);
        self.ns.fetch_add(elapsed, Ordering::Relaxed);
        self.max_ns.fetch_max(elapsed, Ordering::Relaxed);
        let us = elapsed.div_ceil(1000);
        let bucket = BOUNDS_US.partition_point(|&b| b < us).min(BOUNDS_US.len()-1);
        self.histogram[bucket].fetch_add(1, Ordering::Relaxed);
    }
}
static STATS: [SourceStats; 14] = [const { SourceStats::new() }; 14];

fn cycles() -> Option<u64> {
    use windows_sys::Win32::System::Threading::GetCurrentThread;
    use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;
    let mut count=0u64;
    // SAFETY: pseudo-handle for current thread, writable output.
    (unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut count) } != 0).then_some(count)
}

// A physical child keeps the outer logical source as attribution, but has its
// own ID, raw byte demand and latency. Each scope's total is inclusive.
pub(crate) struct Scope {
    previous: Option<(u64,u64)>, source: u64, id: u64, start: Option<Instant>, success: bool,
    cycle_start: Option<u64>,
}
impl Scope {
    #[inline]
    pub(crate) fn new(source: Source, bytes: u64) -> Self {
        Self::with_flags(source,bytes,0)
    }
    pub(crate) fn with_flags(source: Source, bytes: u64, flags: u64) -> Self {
        let diag = crate::perf_flags::heap_v30_diag();
        let trace = crate::perf_flags::heap_v30_trace();
        if !diag && !trace { return Self { previous:None,source:0,id:0,start:None,success:false,cycle_start:None }; }
        if trace { init(); }
        let source = source as u64;
        let prev = CONTEXT.try_with(|c| c.get()).unwrap_or((0,0));
        let id = id();
        // Keep specific caller attribution through the backing physical layer.
        let attribution = if source == Source::Physical as u64 && prev.1 != 0 { prev.1 } else { source };
        let previous = CONTEXT.try_with(|c| c.replace((id,attribution))).ok();
        let cycle_start = if diag {
            let n = STATS[source as usize].requests.fetch_add(1, Ordering::Relaxed);
            STATS[source as usize].bytes.fetch_add(bytes, Ordering::Relaxed);
            if n & 511 == 0 { cycles() } else { None }
        } else { None };
        event(Event::DemandStart,id,bytes,source,prev.0,flags);
        Self { previous,source,id,start:diag.then(Instant::now),success:false,cycle_start }
    }
    pub(crate) fn success(&mut self) {
        self.success = true;
        self.finish();
    }

    fn finish(&mut self) {
        if self.source == 0 { return; }
        if let Some(start) = self.start.take() { STATS[self.source as usize].end(ns(start.elapsed()),self.success); }
        if let Some(start) = self.cycle_start.take() {
            if let Some(delta) = cycles().and_then(|end| end.checked_sub(start)).filter(|n| *n != 0) {
                let stats = &STATS[self.source as usize];
                stats.cycle_samples.fetch_add(1,Ordering::Relaxed);
                stats.cycles.fetch_add(delta,Ordering::Relaxed);
            }
        }
        event(Event::DemandEnd,self.id,u64::from(self.success),self.source,0,0);
        if let Some(previous) = self.previous.take() { let _ = CONTEXT.try_with(|c| c.set(previous)); }
        self.source = 0;
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        self.finish();
    }
}

pub(super) fn miss() {
    if crate::perf_flags::heap_v30_diag() { STATS[source().min(13) as usize].misses.fetch_add(1,Ordering::Relaxed); }
}
pub(super) fn growth() {
    if crate::perf_flags::heap_v30_diag() { STATS[source().min(13) as usize].growth.fetch_add(1,Ordering::Relaxed); }
}
pub(super) fn wait(elapsed_ns:u64) {
    if crate::perf_flags::heap_v30_diag() { STATS[source().min(13) as usize].wait_ns.fetch_add(elapsed_ns,Ordering::Relaxed); }
    event(Event::SourceWait,current_id(),source(),elapsed_ns,0,0);
}
fn percentile(hist: &[u64;24], numerator:u64, denominator:u64) -> u64 {
    let n: u64 = hist.iter().sum();
    if n == 0 { return 0; }
    let threshold = n.saturating_mul(numerator).div_ceil(denominator);
    let mut sum = 0;
    for (count,bound) in hist.iter().zip(BOUNDS_US) {
        sum += count;
        if sum >= threshold { return bound; }
    }
    0
}
pub(super) fn report() {
    if crate::perf_flags::heap_v30_diag() {
        for (i,s) in STATS.iter().enumerate() {
            let requests=s.requests.load(Ordering::Relaxed);
            let growth=s.growth.load(Ordering::Relaxed);
            if requests==0 && growth==0 { continue; }
            let hist=s.histogram.each_ref().map(|n| n.load(Ordering::Relaxed));
            tracing::info!(source=i,requests,bytes=s.bytes.load(Ordering::Relaxed),
                success=s.success.load(Ordering::Relaxed),failed=s.failed.load(Ordering::Relaxed),
                inclusive_ns=s.ns.load(Ordering::Relaxed),max_ns=s.max_ns.load(Ordering::Relaxed),
                p95_us_upper=percentile(&hist,95,100),p99_us_upper=percentile(&hist,99,100),
                p999_us_upper=percentile(&hist,999,1000),
                misses=s.misses.load(Ordering::Relaxed),growth,
                growth_wait_ns=s.wait_ns.load(Ordering::Relaxed),
                cycle_samples=s.cycle_samples.load(Ordering::Relaxed), inclusive_cycles=s.cycles.load(Ordering::Relaxed),
                "heap V3 source latency cumulative");
        }
    }
    if let Some(Some(r)) = RECORDER.get() {
        tracing::info!(recorded=r.head.load(Ordering::Relaxed),written=r.tail.load(Ordering::Relaxed),
            lost=r.lost.load(Ordering::Relaxed),overflow=r.overflow.load(Ordering::Relaxed),limit=LIMIT,
            producer_samples=r.producer_samples.load(Ordering::Relaxed),
            producer_ns=r.producer_ns.load(Ordering::Relaxed),
            producer_max_ns=r.producer_max_ns.load(Ordering::Relaxed),
            writer_active_ns=r.writer_active_ns.load(Ordering::Relaxed),
            "heap V3 trace progress");
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn histogram_is_upper_bound() {
        let s=SourceStats::new();
        for _ in 0..99 { s.end(1000,true); }
        s.end(80_000_000,true);
        let h=s.histogram.each_ref().map(|n|n.load(Ordering::Relaxed));
        assert_eq!(percentile(&h,99,100),1);
        assert_eq!(percentile(&h,999,1000),100000);
        assert_eq!(s.max_ns.load(Ordering::Relaxed),80_000_000);
    }
    #[test] fn trace_slots_keep_order() {
        let r=Recorder::new();
        for i in 0..64 { r.push(Event::Ram,[i,0,0,0,0]); }
        for i in 0..64 { let (s,v)=r.pop().unwrap(); assert_eq!(s,i); assert_eq!(v.args[0],i); }
        assert!(r.pop().is_none());
    }
    #[test] fn ring_wrap_preserves_each_generation() {
        let r=Recorder::new();
        for i in 0..(CAPACITY as u64+64) {
            r.push(Event::Ram,[i,0,0,0,0]);
            let (s,v)=r.pop().unwrap();
            assert_eq!(s,i);
            assert_eq!(v.args[0],i);
        }
        assert_eq!(r.lost.load(Ordering::Relaxed),0);
    }
    #[test] fn overflow_never_overwrites_unread_record() {
        let r=Recorder::new();
        for i in 0..=CAPACITY as u64 { r.push(Event::Ram,[i,0,0,0,0]); }
        assert_eq!(r.lost.load(Ordering::Relaxed),1);
        assert_eq!(r.overflow.load(Ordering::Relaxed),1);
        for i in 0..CAPACITY as u64 {
            let (s,v)=r.pop().unwrap();
            assert_eq!(s,i);
            assert_eq!(v.args[0],i);
        }
        assert!(r.pop().is_none());
    }
}
