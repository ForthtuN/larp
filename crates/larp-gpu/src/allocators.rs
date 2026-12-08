//! The host's command allocators, shared by the lists a thread records one
//! after another in a frame.
//!
//! D3D12's rules: an allocator backs any number of lists, but only one of
//! them may be recording at a time; it may be reset only once the card
//! runs no list recorded from it; a list may be reset onto any allocator of
//! its type once it is closed, its earlier submission still running or
//! not. Its memory grows with what is recorded and is reused, not given
//! back, at its reset.
//!
//! So an allocator is taken by a thread for the frame (`crate::queue`'s
//! presents) it is taken in, and every list that thread opens in that frame
//! records from it while no other list is recording from it (a second list
//! the thread has open at the same time takes a second allocator). Each
//! list opened on it holds a [`Lease`] until its recording is done with:
//! the list is opened again (its submission has finished by then), given
//! back once its flight has landed, or dropped. When the frame has moved on
//! and every lease is back, the allocator is reset and kept for the next
//! thread that needs one. The lists the card may still run hold their
//! leases, and only those: that is what keeps an allocator from being reset
//! under them, whichever thread recorded, submitted or landed them.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;

/// The kinds of allocator: for direct lists (both host queues run them,
/// `crate::queues::COMPUTE_TYPE`) and for the copy queue's.
pub(crate) const DIRECT: usize = 0;
pub(crate) const COPY: usize = 1;
const KINDS: [D3D12_COMMAND_LIST_TYPE; 2] = [D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COPY];

/// One allocator and what it is used for.
struct Pooled {
    allocator: ID3D12CommandAllocator,
    kind: usize,
    state: Mutex<State>,
    // Count completed lifetimes, not submissions or presents.
    completed_uses: AtomicU64,
}

// SAFETY: D3D12 allocators may be used from any thread; every use of this
// one (a list opened on it, its reset) is claimed under `state` first, so
// two threads never use it at once.
unsafe impl Send for Pooled {}
// SAFETY: as above.
unsafe impl Sync for Pooled {}

#[derive(Default)]
struct State {
    /// Leases out: lists recorded from it since its reset whose recording
    /// is not done with.
    leases: u32,
    /// One of those lists is recording.
    recording: bool,
    /// In a thread's allocators for the frame ([`Taken`]): lists may still
    /// be opened on it.
    taken: bool,
    /// The last frame a list was opened on it, for the counts.
    frame: u64,
}

impl Drop for Pooled {
    fn drop(&mut self) {
        COUNTS[ALIVE].fetch_sub(1, Relaxed);
    }
}

/// What a list holds of the allocator it was opened on, until its recording
/// is done with: dropped, it gives the allocator back.
pub(crate) struct Lease {
    pooled: Arc<Pooled>,
    /// The list is recording (opened and not closed yet).
    recording: AtomicBool,
}

impl Lease {
    /// The list was closed: the allocator may take another list.
    pub(crate) fn closed(&self) {
        if self.recording.swap(false, Relaxed) {
            lock(&self.pooled).recording = false;
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut state = lock(&self.pooled);
        if *self.recording.get_mut() {
            state.recording = false;
        }
        state.leases -= 1;
        if state.leases == 0 && !state.taken {
            drop(state);
            free(self.pooled.clone());
        }
    }
}

fn lock(pooled: &Pooled) -> std::sync::MutexGuard<'_, State> {
    pooled.state.lock().unwrap_or_else(|e| e.into_inner())
}

/// Allocators reset, with no list recorded from them, by kind.
static FREE: Mutex<[Vec<Arc<Pooled>>; 2]> = Mutex::new([Vec::new(), Vec::new()]);

/// Resets an allocator no lease and no thread holds and keeps it for reuse.
/// (Nothing else can reach it: no thread takes it, no list is on it.)
fn free(pooled: Arc<Pooled>) {
    let limit = recycle_limit();
    let pooled = if limit != 0 && should_recycle(pooled.completed_uses.fetch_add(1, Relaxed).saturating_add(1), limit) {
        match schedule_recycle(pooled) {
            Ok(()) => return,
            Err(p) => {
                RECYCLE_DEFERRED.fetch_add(1, Relaxed);
                p
            }
        }
    } else {
        pooled
    };
    // SAFETY: every list recorded from it since its reset gave its lease
    // back: none is recording, and none the card may still run.
    if let Err(e) = unsafe { pooled.allocator.Reset() } {
        crate::host::fail(format_args!("a command allocator did not reset ({e})"));
    }
    COUNTS[RESET].fetch_add(1, Relaxed);
    let kind = pooled.kind;
    FREE.lock().unwrap_or_else(|e| e.into_inner())[kind].push(pooled);
}

/// D3D12 Reset retains the allocator's high-water memory. Periodically
/// retire an idle allocator instead of putting it back in FREE.
/// Inspired by the allocator investigation in larpcity/larp#3285.
/// No extra GPU waits: both callers of free already require all leases back.
const DEFAULT_RECYCLE_LIFE: u64 = 256;
const RECYCLE_QUEUE_CAPACITY: usize = 32;
static RECYCLE_QUEUED: AtomicU64 = AtomicU64::new(0);
static RECYCLE_RETIRED: AtomicU64 = AtomicU64::new(0);
static RECYCLE_PREWARMED: AtomicU64 = AtomicU64::new(0);
static RECYCLE_DEFERRED: AtomicU64 = AtomicU64::new(0);
static RECYCLE_PREWARM_FAILED: AtomicU64 = AtomicU64::new(0);

fn parse_recycle_limit(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(DEFAULT_RECYCLE_LIFE)
}

fn recycle_limit() -> u64 {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        let limit = parse_recycle_limit(std::env::var("LARP_ALLOCATOR_LIFE").ok().as_deref());
        tracing::info!(limit, "command allocator recycling (LARP_ALLOCATOR_LIFE; 0 disables)");
        limit
    })
}

fn should_recycle(uses: u64, limit: u64) -> bool {
    limit != 0 && uses >= limit
}

fn make(kind: usize) -> windows::core::Result<Arc<Pooled>> {
    let Some(host) = crate::host::host() else {
        return Err(windows::core::Error::empty());
    };
    crate::made::at(if kind == COPY { "copy command allocator" } else { "command allocator" }, 0);
    // SAFETY: plain object creation, using the same D3D12 device as take.
    let allocator: ID3D12CommandAllocator = unsafe { host.device.CreateCommandAllocator(KINDS[kind]) }?;
    COUNTS[ALIVE].fetch_add(1, Relaxed);
    Ok(Arc::new(Pooled { allocator, kind, state: Mutex::default(), completed_uses: AtomicU64::new(0) }))
}

/// Hand the exclusively idle allocator to a bounded worker. Full or unavailable
/// queue: retain and reset as upstream does; retry on a subsequent safe return.
fn schedule_recycle(pooled: Arc<Pooled>) -> Result<(), Arc<Pooled>> {
    use std::sync::mpsc::{SyncSender, TrySendError, sync_channel};
    static WORKER: std::sync::OnceLock<Option<SyncSender<Arc<Pooled>>>> = std::sync::OnceLock::new();
    let sender = WORKER.get_or_init(|| {
        let (tx, rx) = sync_channel::<Arc<Pooled>>(RECYCLE_QUEUE_CAPACITY);
        std::thread::Builder::new().name("allocator-reclaim".into()).spawn(move || {
            while let Ok(pooled) = rx.recv() {
                let kind = pooled.kind;
                // Lease::drop can still own its Arc briefly. With no leases
                // and no Taken holder, no new consumer can acquire this object.
                // Keep the final Release off the submitting thread.
                while Arc::strong_count(&pooled) != 1 {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                drop(pooled);
                RECYCLE_RETIRED.fetch_add(1, Relaxed);

                // Prewarm at most one spare per kind, only when none is free.
                // Never hold FREE while calling the driver. If take() has
                // replenished the pool in the meantime, drop this spare here.
                let empty = FREE.lock().unwrap_or_else(|e| e.into_inner())[kind].is_empty();
                if empty {
                    match make(kind) {
                        Ok(spare) => {
                            let mut free = FREE.lock().unwrap_or_else(|e| e.into_inner());
                            if free[kind].is_empty() {
                                free[kind].push(spare);
                                RECYCLE_PREWARMED.fetch_add(1, Relaxed);
                            } else {
                                drop(free);
                                drop(spare);
                            }
                        }
                        Err(_) => { RECYCLE_PREWARM_FAILED.fetch_add(1, Relaxed); }
                    }
                }
            }
        }).ok().map(|_| tx)
    });
    let Some(sender) = sender else { return Err(pooled) };
    match sender.try_send(pooled) {
        Ok(()) => {
            RECYCLE_QUEUED.fetch_add(1, Relaxed);
            Ok(())
        }
        Err(TrySendError::Full(p) | TrySendError::Disconnected(p)) => Err(p),
    }
}

/// Cumulative counts, not inferred bytes; private driver storage is not measured.
pub(crate) fn recycle_counts() -> [u64; 7] {
    [
        recycle_limit(),
        RECYCLE_QUEUED.load(Relaxed),
        RECYCLE_RETIRED.load(Relaxed),
        RECYCLE_PREWARMED.load(Relaxed),
        RECYCLE_DEFERRED.load(Relaxed),
        RECYCLE_PREWARM_FAILED.load(Relaxed),
        COUNTS[ALIVE].load(Relaxed),
    ]
}

#[cfg(test)]
mod recycle_tests {
    use super::{parse_recycle_limit, should_recycle};
    #[test]
    fn default_and_explicit_disable() {
        assert_eq!(parse_recycle_limit(None), 256);
        assert_eq!(parse_recycle_limit(Some("0")), 0);
        assert_eq!(parse_recycle_limit(Some(" 256 ")), 256);
        assert_eq!(parse_recycle_limit(Some("invalid")), 256);
        assert!(!should_recycle(u64::MAX, 0));
    }
    #[test]
    fn exactly_at_limit_and_after_deferred_retirement() {
        assert!(!should_recycle(255, 256));
        assert!(should_recycle(256, 256));
        assert!(should_recycle(257, 256));
    }
}

/// A thread's allocators for the frame, by kind.
struct Taken {
    frame: u64,
    by_kind: [Vec<Arc<Pooled>>; 2],
}

fn drain_preserving_capacity<T>(items: &mut Vec<T>, mut consume: impl FnMut(T)) {
    for item in items.drain(..) {
        consume(item);
    }
}

#[cfg(test)]
mod tests {
    use super::drain_preserving_capacity;

    #[test]
    fn draining_allocators_keeps_the_per_kind_vector_allocation() {
        let mut allocators = Vec::with_capacity(8);
        allocators.extend([1, 2, 3]);
        let allocation = allocators.as_ptr();
        let capacity = allocators.capacity();
        let mut released = Vec::new();

        drain_preserving_capacity(&mut allocators, |allocator| released.push(allocator));

        assert_eq!(released, [1, 2, 3]);
        assert!(allocators.is_empty());
        assert_eq!(allocators.as_ptr(), allocation);
        assert_eq!(allocators.capacity(), capacity);
    }
}

impl Taken {
    /// The frame moved on (or the thread ends): its allocators take no
    /// more lists, and those with no lease out are reset.
    fn let_go(&mut self) {
        for kind in &mut self.by_kind {
            drain_preserving_capacity(kind, |pooled| {
                let mut state = lock(&pooled);
                state.taken = false;
                if state.leases == 0 {
                    drop(state);
                    free(pooled);
                }
            });
        }
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        self.let_go();
    }
}

thread_local! {
    static TAKEN: RefCell<Taken> = const { RefCell::new(Taken { frame: 0, by_kind: [Vec::new(), Vec::new()] }) };
}

/// Opens a list on an allocator of `kind` of this thread's (`with` resets a
/// list onto it, or makes one on it): the lease it holds, and what `with`
/// gave.
fn open_with<T>(
    kind: usize,
    with: impl FnOnce(&ID3D12CommandAllocator) -> windows::core::Result<T>,
) -> windows::core::Result<(Lease, T)> {
    let frame = crate::queue::presented();
    let pooled = TAKEN
        .try_with(|taken| -> windows::core::Result<Arc<Pooled>> {
            let mut taken = taken.borrow_mut();
            if taken.frame != frame {
                taken.let_go();
                taken.frame = frame;
            }
            let found = taken.by_kind[kind].iter().find(|p| claim(p, frame)).cloned();
            match found {
                Some(p) => Ok(p),
                None => {
                    let p = take(kind, true)?;
                    claim(&p, frame);
                    taken.by_kind[kind].push(p.clone());
                    Ok(p)
                }
            }
        })
        .unwrap_or_else(|_| {
            // The thread is ending: one allocator for this list alone.
            let p = take(kind, false)?;
            claim(&p, frame);
            Ok(p)
        })?;
    let lease = Lease { pooled, recording: AtomicBool::new(true) };
    COUNTS[LISTS].fetch_add(1, Relaxed);
    let made = with(&lease.pooled.allocator)?;
    Ok((lease, made))
}

/// Claims `pooled` for a list to record on, if none is recording on it.
fn claim(pooled: &Pooled, frame: u64) -> bool {
    let mut state = lock(pooled);
    if state.recording {
        return false;
    }
    state.recording = true;
    state.leases += 1;
    if state.frame != frame {
        state.frame = frame;
        COUNTS[USED].fetch_add(1, Relaxed);
    }
    true
}

/// A reset allocator of `kind`, kept or made, taken by a thread (`taken`)
/// or by one list alone.
fn take(kind: usize, taken: bool) -> windows::core::Result<Arc<Pooled>> {
    let kept = FREE.lock().unwrap_or_else(|e| e.into_inner())[kind].pop();
    let pooled = match kept {
        Some(p) => p,
        None => make(kind)?,
    };
    lock(&pooled).taken = taken;
    Ok(pooled)
}

/// Opens the closed list `list`, of `kind`, for recording on one of this
/// thread's allocators: the lease it holds until its recording is done
/// with. The list's earlier submission need not have finished.
pub(crate) fn open(kind: usize, list: &ID3D12GraphicsCommandList) -> windows::core::Result<Lease> {
    // SAFETY: a closed list of ours, onto an allocator of its type no other
    // list is recording on.
    open_with(kind, |allocator| unsafe { list.Reset(allocator, None) }).map(|(lease, ())| lease)
}

/// A new list of `kind`, open for recording on one of this thread's
/// allocators, and its lease.
pub(crate) fn create(kind: usize, device: &ID3D12Device) -> windows::core::Result<(Lease, ID3D12GraphicsCommandList)> {
    // SAFETY: plain object creation, on an allocator of its type no other
    // list is recording on.
    open_with(kind, |allocator| unsafe { device.CreateCommandList(0, KINDS[kind], allocator, None) })
}

/// A new list of `kind`, closed, on no allocator ([`open`] opens it).
pub(crate) fn closed_list(kind: usize, device: &ID3D12Device) -> windows::core::Result<ID3D12GraphicsCommandList> {
    use windows::core::Interface;
    // SAFETY: plain object creation.
    unsafe { device.cast::<ID3D12Device4>()?.CreateCommandList1(0, KINDS[kind], D3D12_COMMAND_LIST_FLAG_NONE) }
}

const USED: usize = 0;
const RESET: usize = 1;
const LISTS: usize = 2;
const SKIPPED: usize = 3;
const ALIVE: usize = 4;
/// Since the last report: allocators a list was opened on in a frame
/// (counted once a frame each), allocator resets, lists opened on them,
/// host lists a submission did not send as they held nothing
/// ([`skipped`]); and allocators alive.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// A submission did not send a host list: it was given back with nothing
/// recorded since (a title list submitted again with no reset).
pub(crate) fn skipped() {
    COUNTS[SKIPPED].fetch_add(1, Relaxed);
}

/// Since the last report (diagnostics): untouched host lists skipped without
/// submission (`crate::host::HostList::untouched`: no draw, dispatch, copy,
/// clear, texture state, barrier, or bottom-of-pipe write).
#[cfg(feature = "diagnostics")]
static UNTOUCHED: AtomicU64 = AtomicU64::new(0);

/// An untouched host list with no work was skipped without submission (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn skipped_untouched() {
    UNTOUCHED.fetch_add(1, Relaxed);
}

/// The report's line, per frame (every build, beside the host objects
/// made).
pub(crate) fn log(frames: f64) {
    let [used, reset, lists, skipped] = [USED, RESET, LISTS, SKIPPED].map(|i| COUNTS[i].swap(0, Relaxed));
    let free = FREE.lock().unwrap_or_else(|e| e.into_inner()).iter().map(Vec::len).sum::<usize>();
    #[cfg(feature = "diagnostics")]
    let untouched = format!(
        "; host lists skipped as untouched (no work or barriers) {:.1}",
        UNTOUCHED.swap(0, Relaxed) as f64 / frames
    );
    #[cfg(not(feature = "diagnostics"))]
    let untouched = "";
    tracing::debug!(
        "command allocators a frame: {:.1} recorded into, {:.1} lists opened on them ({:.1} an allocator), {:.1} reset; \
         {} alive, {free} of them reset and free; host lists not sent as they held nothing {:.1}{untouched}",
        used as f64 / frames,
        lists as f64 / frames,
        lists as f64 / used.max(1) as f64,
        reset as f64 / frames,
        COUNTS[ALIVE].load(Relaxed),
        skipped as f64 / frames,
    );
}
