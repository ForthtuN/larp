//! V3 trace: bounded, nonblocking producers; a single background writer.
//! A checkpoint certifies a contiguous prefix, not a complete game session.
//! Physical pool transitions are emitted at their actual linearization point.
//! Logical scopes begin before policy decisions; source IDs remain stable.
use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{OnceLock, atomic::{AtomicU64, Ordering}};
use std::time::{Duration, Instant};

const CAPACITY: usize = 131_072;
const LIMIT: u64 = 4_000_000;
const BATCH: usize = 8192;
const SEGMENT_EVENTS: u64 = 262_144;
const SNAPSHOT_LIMIT: usize = 131_072;
const SPIKE_NS: u64 = 25_000_000;
const POST_EVENTS: u64 = 65_536;

#[derive(Clone, Copy)]
#[repr(u64)]
pub(crate) enum Source {
    TextureLogical = 1, TexArena = 2, TexOwn = 3, TexAhead = 4,
    HeapfeedLogical = 5, StagingArena = 6, StagingOwn = 7,
    Physical = 8, Precreate = 9, Tiles = 10,
    HostListUpload = 11, ScratchSpill = 12, HostUpload = 13,
}

#[derive(Clone, Copy)]
#[repr(u8)]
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
    writer_backlog_max: AtomicU64,
    segments_saved: AtomicU64,
    skipped_representative: AtomicU64,
    skipped_spike: AtomicU64,
    start: Instant,
    limit: u64,
}
static RECORDER: OnceLock<Option<&'static Recorder>> = OnceLock::new();
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

impl Recorder {
    #[cfg(test)]
    fn new() -> Self {
        Self::with_limit(LIMIT)
    }
    fn with_limit(limit: u64) -> Self {
        Self {
            slots: (0..CAPACITY).map(|_| Slot::new()).collect(),
            head: AtomicU64::new(0), tail: AtomicU64::new(0),
            lost: AtomicU64::new(0), overflow: AtomicU64::new(0),
            producer_samples: AtomicU64::new(0), producer_ns: AtomicU64::new(0),
            producer_max_ns: AtomicU64::new(0), writer_active_ns: AtomicU64::new(0),
            writer_backlog_max: AtomicU64::new(0), segments_saved: AtomicU64::new(0),
            skipped_representative: AtomicU64::new(0), skipped_spike: AtomicU64::new(0),
            start: Instant::now(),
            limit,
        }
    }
    #[inline]
    fn accepting(&self) -> bool {
        self.head.load(Ordering::Relaxed) < self.limit
            && self.lost.load(Ordering::Relaxed) == 0
    }
    fn backlog(&self) -> u64 {
        let n=self.head.load(Ordering::Acquire).saturating_sub(self.tail.load(Ordering::Acquire));
        self.writer_backlog_max.fetch_max(n,Ordering::Relaxed);
        n
    }
    fn push(&self, ev: Event, args: [u64; 5]) {
        if self.lost.load(Ordering::Relaxed) != 0 { return; }
        // Reserve only within the fixed prefix. The ring cannot wrap over
        // unread data. A full ring permanently invalidates the next checkpoint.
        let seq = match self.head.fetch_update(Ordering::AcqRel, Ordering::Relaxed, |n| {
            (n < self.limit).then_some(n + 1)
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
    let rolling = crate::perf_flags::heap_v31_trace();
    if !rolling && !crate::perf_flags::heap_v30_trace() { return; }
    RECORDER.get_or_init(|| {
        let Some(path) = std::env::var_os("LARP_HEAP_TRACE_PATH") else {
            tracing::warn!("heap trace disabled: no LARP_HEAP_TRACE_PATH");
            return None;
        };
        let file = match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(f) => f,
            Err(e) => { tracing::warn!(?e, "heap trace open failed"); return None; }
        };
        let r: &'static Recorder = Box::leak(Box::new(Recorder::with_limit(
            if rolling { u64::MAX - 1 } else { LIMIT }
        )));
        match std::thread::Builder::new().name("heap-replay-writer".into()).spawn(move || {
            let result = if rolling {
                let mut manifest=file;
                let result=rolling_loop(r,&mut manifest,Path::new(&path));
                if let Err(ref e)=result { let _=writeln!(manifest,"Recorder failed: {e}; no continuity beyond previous sealed segments."); }
                result
            } else { write_loop(r, file) };
            if let Err(e) = result { r.lost.fetch_add(1, Ordering::Release); tracing::warn!(?e, "heap trace writer failed"); }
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
        r.backlog();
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

// Fixed little-endian wire records (56 bytes), independent of Rust padding.
// Event discriminants are append-only for this format. Markers do not consume
// a producer sequence; their d field is the absolute next producer sequence.
fn binary_record(w: &mut impl Write, t: u64, thread: u64, code: u8, args: [u64;5]) -> std::io::Result<()> {
    let mut bytes = [0u8;56];
    bytes[..8].copy_from_slice(&t.to_le_bytes());
    bytes[8..12].copy_from_slice(&(thread as u32).to_le_bytes());
    bytes[12] = code;
    for (i,a) in args.into_iter().enumerate() {
        bytes[16+i*8..24+i*8].copy_from_slice(&a.to_le_bytes());
    }
    w.write_all(&bytes)
}

// Writer-only state. Snapshots deliberately cover physical ranges and refusal
// latches, not the full cross-segment logical/arena history. The reader must
// distinguish seeded ranges from new allocations and never simulate an empty
// heap at a noninitial boundary.
#[derive(Default)]
struct Snapshot {
    heaps: BTreeMap<u64, u64>,
    cuts: BTreeMap<(u64,u64), u64>,
    fits: BTreeMap<u64, [u64;5]>,
    refused: [bool;4],
    starts: HashMap<u64, (u64,u64)>,
}
impl Snapshot {
    fn update(&mut self, r: Record) -> std::io::Result<Option<(u64,u64)>> {
        let [a,b,c,_,_] = r.args;
        let mut spike = None;
        let valid = match r.event {
            Event::HeapInstall => c<4 && a>>32==c && b>0 && self.heaps.insert(a,b).is_none(),
            Event::HeapRemove => a>>32==b && self.cuts.range((a,0)..=(a,u64::MAX)).next().is_none()
                && self.heaps.remove(&a).is_some(),
            Event::Alloc => {
                let fit_ok = self.fits.remove(&r.thread).is_none_or(|fit| fit[3]==a && fit[4]==b && fit[1]==c);
                let end=b.checked_add(c);
                let in_range=c>0 && b%(64*1024)==0 && c%(64*1024)==0
                    && self.heaps.get(&a).zip(end).is_some_and(|(cap,end)|end<=*cap);
                let before=self.cuts.range((a,0)..=(a,b)).next_back()
                    .is_none_or(|(&(_,at),&len)|at.checked_add(len).is_some_and(|x|x<=b));
                let after=self.cuts.range((a,b)..=(a,u64::MAX)).next()
                    .is_none_or(|(&(_,at),_)|end.is_some_and(|end|end<=at));
                fit_ok && in_range && before && after && self.cuts.insert((a,b),c).is_none()
            }
            Event::Free => self.cuts.remove(&(a,b)) == Some(c),
            Event::Probe if c == 1 => a<4 && b>0 && self.fits.insert(r.thread,r.args).is_none(),
            Event::Refused => { if a<4 { self.refused[a as usize]=true; true } else { false } }
            Event::DemandStart | Event::DriverBegin => {
                let source=if matches!(r.event,Event::DemandStart) {c} else {b};
                self.starts.insert(a,(r.t,source)).is_none()
            }
            Event::DemandEnd | Event::DriverEnd => {
                if let Some((t,source)) = self.starts.remove(&a) {
                    let elapsed=r.t.saturating_sub(t);
                    if elapsed>=SPIKE_NS { spike=Some((elapsed,source)); }
                    true
                } else { false }
            }
            Event::SourceWait => { if c>=SPIKE_NS { spike=Some((c,b)); } true }
            _ => true,
        };
        if !valid || self.count().saturating_add(self.starts.len()) > SNAPSHOT_LIMIT {
            return Err(std::io::Error::other("heap trace snapshot inconsistent or over capacity"));
        }
        Ok(spike)
    }
    fn count(&self) -> usize {
        self.heaps.len() + self.cuts.len() + self.fits.len() + self.refused.iter().filter(|v| **v).count()
    }
    fn write(&self, w: &mut impl Write) -> std::io::Result<()> {
        for (&a,&b) in &self.heaps { binary_record(w,0,0,Event::HeapInstall as u8,[a,b,a>>32,0,0])?; }
        for (&(a,b),&c) in &self.cuts { binary_record(w,0,0,Event::Alloc as u8,[a,b,c,0,0])?; }
        for (a,&yes) in self.refused.iter().enumerate() {
            if yes { binary_record(w,0,0,Event::Refused as u8,[a as u64,0,0,0,0])?; }
        }
        for (&thread,&args) in &self.fits { binary_record(w,0,thread,Event::Probe as u8,args)?; }
        Ok(())
    }
}

fn segment_path(base: &Path, suffix: &str) -> PathBuf {
    let mut path = base.as_os_str().to_os_string();
    path.push(suffix);
    PathBuf::from(path)
}
#[derive(Clone, Copy)]
struct Spike { next: u64, when: Instant, elapsed: u64, code: u64, source: u64 }
fn save_segment(path: &Path, replace: bool, first_seq: u64, snapshot: &[u8], records: &[u8],
    next: u64, r: &Recorder, lost: u64, spike: Option<Spike>) -> std::io::Result<()> {
    // Keep an already sealed slot recoverable if process exit interrupts the
    // replacement. A stale temporary file fails closed instead of being reused.
    let temp=segment_path(path,".tmp");
    let output=if replace {temp.as_path()} else {path};
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    let mut w = BufWriter::with_capacity(256*1024, opts.open(output)?);
    let best = u64::from(crate::perf_flags::heap_tuning());
    let config = u64::from(crate::perf_flags::heap_v30_heapfeed())
        | (u64::from(crate::perf_flags::heap_v30_predict()) << 1)
        | (u64::from(crate::perf_flags::heap_v30_adaptive()) << 2)
        | (u64::from(crate::perf_flags::heap_v30_standby()) << 3);
    w.write_all(b"LARPH31\0")?;
    let trigger=spike.map_or([0;4],|s|[s.next,s.elapsed,s.code,s.source]);
    for v in [first_seq, (snapshot.len()/56) as u64, best, config].into_iter().chain(trigger) {
        w.write_all(&v.to_le_bytes())?;
    }
    w.write_all(snapshot)?;
    w.write_all(records)?;
    binary_record(&mut w,ns(r.start.elapsed()),0,255,[lost,r.overflow.load(Ordering::Relaxed),1,next,0])?;
    w.flush()?;
    drop(w);
    if replace { std::fs::rename(temp,path)?; }
    Ok(())
}

fn rolling_loop(r: &'static Recorder, manifest: &mut std::fs::File, base: &Path) -> std::io::Result<()> {
    writeln!(manifest,"Heap trace V3.1: .initial.htr, .recent-0/1.htr, .spike-0/1.htr, .loss.htr; each is a bounded segment, not a full session.")?;
    let mut state = Snapshot::default();
    let mut next = 0u64;
    let mut initial = true;
    let mut representatives = 0u64;
    let mut spikes = 0u64;
    let mut last_representative: Option<Instant> = None;
    let mut last_spike: Option<Instant> = None;
    let mut records=Vec::with_capacity(SEGMENT_EVENTS as usize*56);
    let mut snapshot=Vec::with_capacity(SNAPSHOT_LIMIT*56);
    let mut start = next;
    let mut segment_start = Instant::now();
    let mut spike: Option<Spike> = None;
    loop {
        let began = Instant::now();
        r.backlog();
        let mut wrote = 0;
        let mut invalid = false;
        for _ in 0..BATCH {
            let Some((seq,record)) = r.pop() else { break; };
            binary_record(&mut records,record.t,record.thread,record.event as u8,record.args)?;
            next=seq+1;
            wrote+=1;
            match state.update(record) {
                Ok(hit) => {
                    if let Some((elapsed,source))=hit {
                        if spike.is_none() && last_spike.is_none_or(|t|t.elapsed()>=Duration::from_secs(30)) {
                            spike=Some(Spike {next,when:Instant::now(),elapsed,code:record.event as u64,source});
                        }
                    }
                }
                Err(e) => {
                    tracing::warn!(?e,"heap trace rolling snapshot invalid");
                    r.lost.fetch_add(1,Ordering::Release);
                    invalid=true;
                    break;
                }
            }
            if next-start >= SEGMENT_EVENTS || spike.is_some_and(|s| next-s.next >= POST_EVENTS) { break; }
        }
        let lost = r.lost.load(Ordering::Acquire);
        let rotate = next!=start && (next-start >= SEGMENT_EVENTS
            || segment_start.elapsed() >= Duration::from_secs(5)
            || spike.is_some_and(|s| next-s.next >= POST_EVENTS || s.when.elapsed() >= Duration::from_secs(2)));
        let done = invalid || lost!=0 || next==r.limit;
        if done {
            writeln!(manifest,"Stopped at sequence {next}; lost={lost}")?;
            save_segment(&segment_path(base,".loss.htr"),false,start,&snapshot,&records,next,r,lost,spike)?;
            return Ok(());
        }
        if rotate {
            if initial {
                save_segment(&segment_path(base,".initial.htr"),false,start,&snapshot,&records,next,r,0,spike)?;
                r.segments_saved.fetch_add(1,Ordering::Relaxed);
                initial=false;
                if spike.is_some() { last_spike=Some(Instant::now()); }
            } else {
                if spike.is_some() && last_spike.is_none_or(|t| t.elapsed()>=Duration::from_secs(30)) {
                    if r.backlog() < CAPACITY as u64/4 {
                        let dst=segment_path(base,if spikes%2==0 {".spike-0.htr"} else {".spike-1.htr"});
                        save_segment(&dst,spikes>=2,start,&snapshot,&records,next,r,0,spike)?;
                        spikes+=1;
                        r.segments_saved.fetch_add(1,Ordering::Relaxed);
                    } else { r.skipped_spike.fetch_add(1,Ordering::Relaxed); }
                    last_spike=Some(Instant::now());
                }
                if last_representative.is_none_or(|t| t.elapsed()>=Duration::from_secs(60)) {
                    if r.backlog() < CAPACITY as u64/4 {
                        let dst=segment_path(base,if representatives%2==0 {".recent-0.htr"} else {".recent-1.htr"});
                        save_segment(&dst,representatives>=2,start,&snapshot,&records,next,r,0,spike)?;
                        representatives+=1;
                        r.segments_saved.fetch_add(1,Ordering::Relaxed);
                    } else { r.skipped_representative.fetch_add(1,Ordering::Relaxed); }
                    last_representative=Some(Instant::now());
                }
            }
            // Reconstruct every subsequent baseline from every consumed record,
            // even when a segment is not retained on disk.
            records.clear();
            snapshot.clear();
            state.write(&mut snapshot)?;
            start=next;
            segment_start=Instant::now();
            spike=None;
        }
        r.writer_active_ns.fetch_add(ns(began.elapsed()),Ordering::Relaxed);
        if wrote==0 { std::thread::sleep(Duration::from_millis(10)); }
    }
}

#[inline]
fn active_recorder() -> Option<&'static Recorder> {
    RECORDER.get().and_then(|r| *r).filter(|r| r.accepting())
}
#[inline]
pub(crate) fn event(ev: Event, a:u64,b:u64,c:u64,d:u64,e:u64) {
    if let Some(Some(r)) = RECORDER.get() { r.push(ev,[a,b,c,d,e]); }
}
#[inline]
pub(crate) fn id() -> u64 {
    if active_recorder().is_some() { NEXT_ID.fetch_add(1, Ordering::Relaxed) } else { 0 }
}
#[inline]
pub(crate) fn current_id() -> u64 {
    if active_recorder().is_some() { CONTEXT.try_with(|c| c.get().0).unwrap_or(0) } else { 0 }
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
        self.outcome(ok);
        self.timing(elapsed);
    }
    fn outcome(&self, ok: bool) {
        (if ok { &self.success } else { &self.failed }).fetch_add(1, Ordering::Relaxed);
    }
    fn timing(&self, elapsed: u64) {
        self.ns.fetch_add(elapsed, Ordering::Relaxed);
        self.max_ns.fetch_max(elapsed, Ordering::Relaxed);
        let us = elapsed.div_ceil(1000);
        let bucket = BOUNDS_US.partition_point(|&b| b < us).min(BOUNDS_US.len()-1);
        self.histogram[bucket].fetch_add(1, Ordering::Relaxed);
    }
}
static STATS: [SourceStats; 14] = [const { SourceStats::new() }; 14];
#[derive(Clone, Copy)]
struct DiagnosticMode { diag: bool, sampled: bool, trace: bool }
#[inline]
fn diagnostic_mode() -> DiagnosticMode {
    static MODE: OnceLock<DiagnosticMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let sampled=crate::perf_flags::heap_v31_diag();
        DiagnosticMode {
            diag: sampled || crate::perf_flags::heap_v30_diag(),
            sampled,
            trace: crate::perf_flags::heap_v31_trace() || crate::perf_flags::heap_v30_trace(),
        }
    })
}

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
    diag: bool,
}
impl Scope {
    #[inline]
    pub(crate) fn new(source: Source, bytes: u64) -> Self {
        Self::with_flags(source,bytes,0)
    }
    pub(crate) fn with_flags(source: Source, bytes: u64, flags: u64) -> Self {
        let mode=diagnostic_mode();
        let diag=mode.diag;
        if mode.trace && RECORDER.get().is_none() { init(); }
        let recorder=if mode.trace {active_recorder()} else {None};
        if !diag && recorder.is_none() { return Self { previous:None,source:0,id:0,start:None,success:false,cycle_start:None,diag:false }; }
        let source = source as u64;
        let prev = CONTEXT.try_with(|c| c.get()).unwrap_or((0,0));
        let id = if recorder.is_some() { NEXT_ID.fetch_add(1,Ordering::Relaxed) } else {0};
        // Keep specific caller attribution through the backing physical layer.
        let attribution = if source == Source::Physical as u64 && prev.1 != 0 { prev.1 } else { source };
        let previous = CONTEXT.try_with(|c| c.replace((id,attribution))).ok();
        let (cycle_start,time_this) = if diag {
            let n = STATS[source as usize].requests.fetch_add(1, Ordering::Relaxed);
            STATS[source as usize].bytes.fetch_add(bytes, Ordering::Relaxed);
            (if n & 511 == 0 { cycles() } else { None }, timing_stride(mode.sampled,source)==1 || n & 63 == 0)
        } else { (None,false) };
        if let Some(r)=recorder { r.push(Event::DemandStart,[id,bytes,source,prev.0,flags]); }
        Self { previous,source,id,start:time_this.then(Instant::now),success:false,cycle_start,diag }
    }
    pub(crate) fn success(&mut self) {
        self.success = true;
        self.finish();
    }

    fn finish(&mut self) {
        if self.source == 0 { return; }
        if self.diag {
            let stats=&STATS[self.source as usize];
            if let Some(start) = self.start.take() { stats.end(ns(start.elapsed()),self.success); }
            else { stats.outcome(self.success); }
        }
        if let Some(start) = self.cycle_start.take() {
            if let Some(delta) = cycles().and_then(|end| end.checked_sub(start)).filter(|n| *n != 0) {
                let stats = &STATS[self.source as usize];
                stats.cycle_samples.fetch_add(1,Ordering::Relaxed);
                stats.cycles.fetch_add(delta,Ordering::Relaxed);
            }
        }
        if self.id != 0 { event(Event::DemandEnd,self.id,u64::from(self.success),self.source,0,0); }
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
    if diagnostics_enabled() { STATS[source().min(13) as usize].misses.fetch_add(1,Ordering::Relaxed); }
}
pub(super) fn growth() {
    if diagnostics_enabled() { STATS[source().min(13) as usize].growth.fetch_add(1,Ordering::Relaxed); }
}
pub(super) fn wait(elapsed_ns:u64) {
    if diagnostics_enabled() { STATS[source().min(13) as usize].wait_ns.fetch_add(elapsed_ns,Ordering::Relaxed); }
    if active_recorder().is_some() { event(Event::SourceWait,current_id(),source(),elapsed_ns,0,0); }
}
#[inline]
fn diagnostics_enabled() -> bool { diagnostic_mode().diag }
fn timing_stride(sampled: bool, source: u64) -> u64 {
    if sampled && (source==Source::TextureLogical as u64 || source==Source::HeapfeedLogical as u64) {64} else {1}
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
    if diagnostics_enabled() {
        for (i,s) in STATS.iter().enumerate() {
            let requests=s.requests.load(Ordering::Relaxed);
            let growth=s.growth.load(Ordering::Relaxed);
            if requests==0 && growth==0 { continue; }
            let hist=s.histogram.each_ref().map(|n| n.load(Ordering::Relaxed));
            tracing::info!(source=i,requests,bytes=s.bytes.load(Ordering::Relaxed),
                success=s.success.load(Ordering::Relaxed),failed=s.failed.load(Ordering::Relaxed),
                inclusive_ns=s.ns.load(Ordering::Relaxed),max_ns=s.max_ns.load(Ordering::Relaxed),
                timing_samples=hist.iter().sum::<u64>(),timing_stride=timing_stride(diagnostic_mode().sampled,i as u64),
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
            lost=r.lost.load(Ordering::Relaxed),overflow=r.overflow.load(Ordering::Relaxed),limit=r.limit,
            producer_samples=r.producer_samples.load(Ordering::Relaxed),
            producer_ns=r.producer_ns.load(Ordering::Relaxed),
            producer_max_ns=r.producer_max_ns.load(Ordering::Relaxed),
            writer_active_ns=r.writer_active_ns.load(Ordering::Relaxed),
            writer_backlog_max_observed=r.writer_backlog_max.load(Ordering::Relaxed),
            segments_saved=r.segments_saved.load(Ordering::Relaxed),
            skipped_representative=r.skipped_representative.load(Ordering::Relaxed),
            skipped_spike=r.skipped_spike.load(Ordering::Relaxed),
            "heap V3 trace progress");
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn record(event: Event,args: [u64;5]) -> Record { Record {t:0,thread:1,event,args} }
    #[test] fn legacy_cap_stops_accepting() {
        let r=Recorder::with_limit(2);
        for i in 0..3 { r.push(Event::Ram,[i,0,0,0,0]); }
        assert!(!r.accepting());
        assert_eq!(r.head.load(Ordering::Relaxed),2);
        assert_eq!(r.lost.load(Ordering::Relaxed),0);
        assert_eq!(r.pop().unwrap().1.args[0],0);
        assert_eq!(r.pop().unwrap().1.args[0],1);
        assert!(r.pop().is_none());
    }
    #[test] fn snapshot_validates_live_ranges_and_spanning_fit() {
        let mut s=Snapshot::default();
        let h=1u64<<32;
        let n=64*1024;
        s.update(record(Event::HeapInstall,[h,128*1024*1024,1,0,0])).unwrap();
        s.update(record(Event::Alloc,[h,0,n,0,0])).unwrap();
        s.update(record(Event::Probe,[1,n,1,h,n])).unwrap();
        let mut bytes=Vec::new();
        s.write(&mut bytes).unwrap();
        assert_eq!(bytes.len(),3*56);
        s.update(record(Event::Alloc,[h,n,n,0,0])).unwrap();
        assert!(s.update(record(Event::Alloc,[h,n,n,0,0])).is_err());
        assert!(s.update(record(Event::HeapRemove,[h,1,0,0,0])).is_err());
    }
    #[test] fn spike_duration_crosses_snapshot_boundary() {
        let mut s=Snapshot::default();
        s.update(record(Event::DriverBegin,[11,1,128*1024*1024,0,0])).unwrap();
        let mut bytes=Vec::new();
        s.write(&mut bytes).unwrap();
        assert!(bytes.is_empty());
        let mut end=record(Event::DriverEnd,[11,1,128*1024*1024,0,1]);
        end.t=SPIKE_NS;
        assert_eq!(s.update(end).unwrap(),Some((SPIKE_NS,1)));
    }
    #[test] fn hot_logical_sources_only_are_sampled() {
        for source in 1..=13 {
            assert_eq!(timing_stride(false,source),1);
            assert_eq!(timing_stride(true,source),if source==1 || source==5 {64}else{1});
        }
    }
    // CI can export the exact writer format and run the Python validator on it.
    #[test]
    #[ignore = "CI fixture; requires explicit LARP_HEAP_TRACE_TEST_FIXTURE output path"]
    fn write_binary_fixture() {
        let path=PathBuf::from(std::env::var_os("LARP_HEAP_TRACE_TEST_FIXTURE").expect("fixture path"));
        let mut s=Snapshot::default();
        let h=1u64<<32;
        let n=64*1024;
        s.update(record(Event::HeapInstall,[h,128*1024*1024,1,0,0])).unwrap();
        s.update(record(Event::Alloc,[h,0,n,0,0])).unwrap();
        let mut seed=Vec::new();
        s.write(&mut seed).unwrap();
        let mut rows=Vec::new();
        binary_record(&mut rows,100,1,Event::Free as u8,[h,0,n,0,0]).unwrap();
        binary_record(&mut rows,101,1,Event::HeapRemove as u8,[h,1,0,0,0]).unwrap();
        let r=Recorder::with_limit(2);
        save_segment(&path,false,10,&seed,&rows,12,&r,0,None).unwrap();
    }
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
