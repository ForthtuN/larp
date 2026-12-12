//! Bounded, opt-in lock correlation. The observed owner is a snapshot, not
//! proof of which thread caused the whole wait (there may be handoffs).
//! No formatting, logging, allocation or diagnostic mutex in a lock scope.
use std::cell::{Cell, RefCell};
use std::ops::{Deref, DerefMut};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering::*};

const LONG_US: u64 = 1_000;
const CAPACITY: usize = 256;

#[derive(Clone, Copy, Debug)]
#[repr(u64)]
pub(crate) enum Kind {
    MirrorStripe, Held, Registry, Freed, HostedSlot, Retire, Look, Placements,
    Mips, CopyLists, Feed, VideoMemory, Texheap, MipsTrim, MipsFigures,
    CopyBarrier, CopyKeep, Present, RelayWait, CopySort,
    HostedSlotRead, MirrorFit, MirrorRetire, MirrorSrv,
    SubmitWindow, Retired, HostSubmit, HostExecute, SubmitWait,
}
impl Kind {
    const ALL: [Self; 29] = [
        Self::MirrorStripe, Self::Held, Self::Registry, Self::Freed, Self::HostedSlot,
        Self::Retire, Self::Look, Self::Placements, Self::Mips, Self::CopyLists,
        Self::Feed, Self::VideoMemory, Self::Texheap, Self::MipsTrim, Self::MipsFigures,
        Self::CopyBarrier, Self::CopyKeep, Self::Present, Self::RelayWait, Self::CopySort,
        Self::HostedSlotRead, Self::MirrorFit, Self::MirrorRetire, Self::MirrorSrv,
        Self::SubmitWindow, Self::Retired, Self::HostSubmit, Self::HostExecute, Self::SubmitWait,
    ];
}

#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub(crate) enum Counter {
    HoldNotPlaced, HoldNoHeld, HoldMissing, HoldWrongKey, HoldDue, HoldKeepFast,
    HoldKeepReleased, HoldKeepNew, HoldMake, SrvCreated, MirrorReuse,
    CopyListHit, CopyListMiss, CopyListScanned, CopyListLeases, CopySortedSkip,
    CopySorted, CopyRequested, CopyEmitted,
    V5CopyList, V5CopyRepacked, V5MipsCover, V5MipsDetached, V5FeedFlush, V5FeedWc,
}
impl Counter {
    const ALL: [Self; 25] = [
        Self::HoldNotPlaced, Self::HoldNoHeld, Self::HoldMissing, Self::HoldWrongKey,
        Self::HoldDue, Self::HoldKeepFast, Self::HoldKeepReleased, Self::HoldKeepNew,
        Self::HoldMake, Self::SrvCreated, Self::MirrorReuse, Self::CopyListHit,
        Self::CopyListMiss, Self::CopyListScanned, Self::CopyListLeases,
        Self::CopySortedSkip, Self::CopySorted, Self::CopyRequested, Self::CopyEmitted,
        Self::V5CopyList, Self::V5CopyRepacked, Self::V5MipsCover, Self::V5MipsDetached,
        Self::V5FeedFlush, Self::V5FeedWc,
    ];
}
const N: usize = Counter::ALL.len();
static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
thread_local! {
    static DEPTH: Cell<u32> = const { Cell::new(0) };
    static TID: u32 = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    static LOCAL: RefCell<LocalCounts> = const { RefCell::new(LocalCounts { counts: [0; N], pending: 0 }) };
}
struct LocalCounts { counts: [u64; N], pending: u32 }
impl LocalCounts {
    fn flush(&mut self) {
        if self.pending == 0 { return; }
        for (total, local) in COUNTS.iter().zip(self.counts.iter_mut()) {
            if *local != 0 { total.fetch_add(std::mem::take(local), Relaxed); }
        }
        self.pending = 0;
    }
}
impl Drop for LocalCounts { fn drop(&mut self) { self.flush(); } }

#[inline]
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_CPUFLOW_LOCK_DIAG").is_some_and(|s| s == "1"))
}
#[inline]
pub(crate) fn in_lock() -> bool { DEPTH.try_with(|d| d.get() != 0).unwrap_or(false) }
fn tid() -> u64 { TID.try_with(|v| u64::from(*v)).unwrap_or(0) }
fn now_us() -> u64 {
    crate::stream_diag::clock_us()
}

#[inline]
pub(crate) fn count(kind: Counter, n: u64) {
    if !enabled() { return; }
    let flush = LOCAL.try_with(|c| {
        let mut c = c.borrow_mut();
        c.counts[kind as usize] = c.counts[kind as usize].saturating_add(n);
        c.pending = c.pending.saturating_add(1);
        c.pending >= 128
    }).unwrap_or(false);
    if flush && !in_lock() { flush_counts(false); }
}
fn flush_counts(force: bool) {
    let _ = LOCAL.try_with(|c| {
        let mut c = c.borrow_mut();
        if force || c.pending >= 128 { c.flush(); }
    });
}

// Each slot has a single publisher and a single consumer. State 0=empty,
// 1=writer, 2=ready, 3=reader; fields are accessed only while owning the slot.
struct Slot { state: AtomicU8, data: [AtomicU64; 8] }
impl Slot {
    const fn new() -> Self {
        Self { state: AtomicU8::new(0), data: [const { AtomicU64::new(0) }; 8] }
    }
}
static EVENTS: [Slot; CAPACITY] = [const { Slot::new() }; CAPACITY];
static NEXT: AtomicU64 = AtomicU64::new(0);
static LONG_EVENTS: [Slot; 64] = [const { Slot::new() }; 64];
static LONG_NEXT: AtomicU64 = AtomicU64::new(0);
static LOST: AtomicU64 = AtomicU64::new(0);

fn event(kind: Kind, event: u64, lock: u64, thread: u64, token: u64, observed: u64, start: u64, end: u64) {
    if end.saturating_sub(start) < LONG_US { return; }
    // Reserve a separate channel for major stalls so 1ms events cannot
    // crowd out the 50ms+ owner/wait chain.
    let slot = if end.saturating_sub(start) >= 50_000 {
        &LONG_EVENTS[LONG_NEXT.fetch_add(1, Relaxed) as usize % LONG_EVENTS.len()]
    } else { &EVENTS[NEXT.fetch_add(1, Relaxed) as usize % CAPACITY] };
    if slot.state.compare_exchange(0, 1, Acquire, Relaxed).is_err() {
        LOST.fetch_add(1, Relaxed);
        return;
    }
    for (field, value) in slot.data.iter().zip([kind as u64, event, lock, thread, token, observed, start, end]) {
        field.store(value, Relaxed);
    }
    slot.state.store(2, Release);
}

/// One owner slot per exclusive physical lock, including one per stripe.
pub(crate) struct Owner { current: AtomicU64, sequence: AtomicU32 }
impl Owner {
    pub(crate) const fn new() -> Self {
        Self { current: AtomicU64::new(0), sequence: AtomicU32::new(0) }
    }
    #[inline]
    pub(crate) fn wait(&self, kind: Kind) -> Wait<'_> {
        let on = enabled();
        let trace = on.then(|| (now_us(), self.current.load(Acquire)));
        Wait { owner: self, kind, trace, tracked: on || super::sample::enabled() || crate::stream_diag::enabled() }
    }
}

pub(crate) struct Wait<'a> {
    owner: &'a Owner,
    kind: Kind,
    trace: Option<(u64, u64)>,
    tracked: bool,
}
impl<'a> Wait<'a> {
    /// A shared reader does not own the writer slot; report the observed
    /// writer at the start of its wait without replacing the token.
    pub(crate) fn read_acquired(self) {
        if let Some((start, observed)) = self.trace {
            event(self.kind, 0, self.owner as *const Owner as usize as u64, tid(), 0, observed, start, now_us());
        }
    }
    #[inline]
    pub(crate) fn acquired<G>(self, guard: G) -> Guard<'a, G> {
        let trace = self.trace.map(|(start, observed)| {
            let acquired = now_us();
            let seq = self.owner.sequence.fetch_add(1, Relaxed).wrapping_add(1);
            let token = (u64::from(seq) << 32) | tid();
            self.owner.current.store(token, Release);
            (start, acquired, observed, token)
        });
        if self.tracked { let _ = DEPTH.try_with(|d| d.set(d.get().saturating_add(1))); }
        Guard { guard: Some(guard), owner: self.owner, kind: self.kind, trace, tracked: self.tracked }
    }
}

/// Owns the real guard. Release the real lock before publishing diagnostics.
pub(crate) struct Guard<'a, G> {
    guard: Option<G>,
    owner: &'a Owner,
    kind: Kind,
    trace: Option<(u64, u64, u64, u64)>,
    tracked: bool,
}
impl<G: Deref> Deref for Guard<'_, G> {
    type Target = G::Target;
    fn deref(&self) -> &Self::Target { self.guard.as_ref().expect("live guard").deref() }
}
impl<G: DerefMut> DerefMut for Guard<'_, G> {
    fn deref_mut(&mut self) -> &mut Self::Target { self.guard.as_mut().expect("live guard").deref_mut() }
}
impl<G> Drop for Guard<'_, G> {
    fn drop(&mut self) {
        // Clear only our token before unlocking. Clearing after unlocking
        // could erase the next owner (and a new waiter could see stale data).
        let released = self.trace.map(|(_, _, _, token)| {
            let _ = self.owner.current.compare_exchange(token, 0, Release, Relaxed);
            now_us()
        });
        drop(self.guard.take());
        if self.tracked {
            let _ = DEPTH.try_with(|d| d.set(d.get().saturating_sub(1)));
        }
        if let (Some((start, acquired, observed, token)), Some(end)) = (self.trace, released) {
            let lock = self.owner as *const Owner as usize as u64;
            event(self.kind, 0, lock, token & 0xffff_ffff, token, observed, start, acquired);
            event(self.kind, 1, lock, token & 0xffff_ffff, token, 0, acquired, end);
        }
        if self.tracked && !in_lock() {
            if enabled() { flush_counts(false); }
            if super::sample::enabled() { super::sample::flush_local(); }
            crate::stream_diag::flush_local();
        }
    }
}

/// Long phase span to correlate the owner's work with the same thread ID.
pub(crate) struct Span { kind: Kind, start: Option<u64> }
impl Span {
    #[inline]
    pub(crate) fn new(kind: Kind) -> Self {
        Self { kind, start: enabled().then(now_us) }
    }
}
impl Drop for Span {
    fn drop(&mut self) {
        if let Some(start) = self.start {
            event(self.kind, 2, 0, tid(), 0, 0, start, now_us());
        }
    }
}

pub(super) fn report() {
    if !enabled() { return; }
    flush_counts(true);
    for kind in Counter::ALL {
        let n = COUNTS[kind as usize].swap(0, Relaxed);
        if n != 0 { tracing::info!(?kind, n, "CPUFlow V5 path count"); }
    }
    for slot in EVENTS.iter().chain(LONG_EVENTS.iter()) {
        if slot.state.compare_exchange(2, 3, Acquire, Relaxed).is_err() { continue; }
        let [kind, event, lock, thread, token, observed, start_us, end_us] = slot.data.each_ref().map(|v| v.load(Relaxed));
        slot.state.store(0, Release);
        let Some(kind) = Kind::ALL.get(kind as usize) else { continue };
        let event = match event { 0 => "wait", 1 => "hold", _ => "phase" };
        tracing::info!(?kind, event, lock, thread, token, observed, observed_thread = observed & 0xffff_ffff,
            start_us, end_us, duration_us = end_us.saturating_sub(start_us), "CPUFlow lock correlation (observed owner, not causal proof)");
    }
    let lost = LOST.swap(0, Relaxed);
    if lost != 0 { tracing::warn!(lost, "CPUFlow lock correlation buffer full"); }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn guard_releases_mutex_and_preserves_value() {
        static OWNER: Owner = Owner::new();
        let m = std::sync::Mutex::new(5);
        {
            let mut g = OWNER.wait(Kind::Mips).acquired(m.lock().unwrap());
            *g += 1;
            assert!(m.try_lock().is_err());
        }
        assert_eq!(*m.try_lock().unwrap(), 6);
        assert_eq!(OWNER.current.load(Acquire), 0);
        assert!(!in_lock());
    }
    #[test]
    fn nested_guard_depth_returns_to_zero() {
        static A: Owner = Owner::new();
        static B: Owner = Owner::new();
        let a = std::sync::Mutex::new(());
        let b = std::sync::Mutex::new(());
        let ga = A.wait(Kind::Mips).acquired(a.lock().unwrap());
        let gb = B.wait(Kind::Look).acquired(b.lock().unwrap());
        if enabled() || super::super::sample::enabled() { assert!(in_lock()); }
        drop(gb);
        if enabled() || super::super::sample::enabled() { assert!(in_lock()); }
        drop(ga);
        assert!(!in_lock());
    }
}
