//! Upload memory for bytes the CPU sends to buffers in the card's memory.
//! A user cuts a piece of `n` bytes, writes the bytes into it, and queues a
//! copy out of it; the submission that takes the copy marks the piece taken
//! by its number. Pieces are cut from arenas of [`ARENA`] bytes, and an arena
//! is cut from again once nothing waits in it and the highest submission
//! that took a piece of it has finished. A piece of more than
//! [`ARENA_PIECE_MOST`] bytes is an upload buffer of its own, which the
//! caller retires once its copy is on a queue.
//!
//! Each user keeps its own [`Staging`] behind its own lock (the buffer
//! objects' uploads, `crate::shadow`; the fed heap, `crate::heapfeed`): the
//! arenas are written only under it.
//!
//! The lock protects the arenas; the host's call that makes upload memory is
//! made with no lock held, since the submitting thread waits for the users'
//! locks. So [`Staging::cut`] never makes memory: where no arena has room
//! and none is free, or the piece is a buffer of its own, it says what is
//! wanted ([`Want`]). The user lets its lock go, has it made
//! ([`Want::make`]), takes the lock again and cuts the piece from what was
//! made ([`Staging::cut_with`]). An arena made by a thread that another
//! thread's arena overtook meanwhile is a spare. Idle spares go back
//! after the load ([`Staging::trim`]).
//!
//! What the users keep for it: a piece's bytes are read and its copy queued
//! in one section of the user's lock, the cut included, so that a later
//! copy holds later bytes whichever threads make them.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::heaps::trace;
use crate::host::host;

/// Bytes of an upload arena.
const ARENA: u64 = 16 << 20;
/// An upload of more than this gets a buffer of its own.
pub(crate) const ARENA_PIECE_MOST: u64 = 4 << 20;
const IDLE_MS: u64 = 5_000;

// Heapfeed only: cumulative allocation demand and outcomes, not backing
// CreateHeap calls. A staging arena installed as a spare is NOT wasted.
struct HeapfeedCounts {
    requests: AtomicU64,
    bytes: AtomicU64,
    made: AtomicU64,
    made_bytes: AtomicU64,
    failed: AtomicU64,
    inflight: AtomicU64,
    peak: AtomicU64,
    installed: AtomicU64,
    spare: AtomicU64,
    abandoned: AtomicU64,
    make_ns: AtomicU64,
    max_make_ns: AtomicU64,
}

impl HeapfeedCounts {
    const fn new() -> Self {
        Self {
            requests: AtomicU64::new(0), bytes: AtomicU64::new(0),
            made: AtomicU64::new(0), made_bytes: AtomicU64::new(0),
            failed: AtomicU64::new(0), inflight: AtomicU64::new(0),
            peak: AtomicU64::new(0), installed: AtomicU64::new(0),
            spare: AtomicU64::new(0), abandoned: AtomicU64::new(0),
            make_ns: AtomicU64::new(0), max_make_ns: AtomicU64::new(0),
        }
    }
}

static HEAPFEED_COUNTS: [HeapfeedCounts; 2] = [const { HeapfeedCounts::new() }; 2];
static HEAPFEED_INFLIGHT: AtomicU64 = AtomicU64::new(0);
static HEAPFEED_PEAK: AtomicU64 = AtomicU64::new(0);

fn elapsed_ns(since: Instant, now: Instant) -> u64 {
    now.saturating_duration_since(since).as_nanos().min(u128::from(u64::MAX)) as u64
}

// The lifetime of an installed-as-spare arena ends at its first cut or
// at trim without a cut. Reusing an already used arena is not a new spare.
struct SpareLife {
    live: AtomicU64,
    peak: AtomicU64,
    first_use: AtomicU64,
    first_use_ns: AtomicU64,
    max_first_use_ns: AtomicU64,
    never_used_trim: AtomicU64,
    never_used_trim_ns: AtomicU64,
    max_never_used_trim_ns: AtomicU64,
}

impl SpareLife {
    const fn new() -> Self {
        Self {
            live: AtomicU64::new(0), peak: AtomicU64::new(0),
            first_use: AtomicU64::new(0), first_use_ns: AtomicU64::new(0),
            max_first_use_ns: AtomicU64::new(0),
            never_used_trim: AtomicU64::new(0), never_used_trim_ns: AtomicU64::new(0),
            max_never_used_trim_ns: AtomicU64::new(0),
        }
    }

    fn installed(&self, now: Instant) -> Option<Instant> {
        let n = self.live.fetch_add(1, Relaxed) + 1;
        self.peak.fetch_max(n, Relaxed);
        Some(now)
    }

    fn finish(&self, since: &mut Option<Instant>, now: Instant, used: bool) {
        let Some(since) = since.take() else { return };
        let ns = elapsed_ns(since, now);
        let (count, sum, max) = if used {
            (&self.first_use, &self.first_use_ns, &self.max_first_use_ns)
        } else {
            (&self.never_used_trim, &self.never_used_trim_ns, &self.max_never_used_trim_ns)
        };
        count.fetch_add(1, Relaxed);
        sum.fetch_add(ns, Relaxed);
        max.fetch_max(ns, Relaxed);
        self.live.fetch_sub(1, Relaxed);
    }
}

static SPARES: SpareLife = SpareLife::new();
static ARENAS_LIVE: AtomicU64 = AtomicU64::new(0);
static ARENAS_PEAK: AtomicU64 = AtomicU64::new(0);
static ARENAS_TRIMMED: AtomicU64 = AtomicU64::new(0);

struct HeapfeedAttempt {
    counts: Option<&'static HeapfeedCounts>,
    bytes: u64,
    success: bool,
    start: Option<Instant>,
}

impl HeapfeedAttempt {
    fn begin(heapfeed: bool, own: bool, bytes: u64) -> Self {
        let counts = (heapfeed && crate::perf_flags::heap_arena_diag())
            .then(|| &HEAPFEED_COUNTS[usize::from(own)]);
        if let Some(c) = counts {
            c.requests.fetch_add(1, Relaxed);
            c.bytes.fetch_add(bytes, Relaxed);
            let n = c.inflight.fetch_add(1, Relaxed) + 1;
            c.peak.fetch_max(n, Relaxed);
            let n = HEAPFEED_INFLIGHT.fetch_add(1, Relaxed) + 1;
            HEAPFEED_PEAK.fetch_max(n, Relaxed);
        }
        Self { counts, bytes, success: false, start: counts.map(|_| Instant::now()) }
    }
}

impl Drop for HeapfeedAttempt {
    fn drop(&mut self) {
        if let Some(c) = self.counts {
            if let Some(start) = self.start {
                let ns = elapsed_ns(start, Instant::now());
                c.make_ns.fetch_add(ns, Relaxed);
                c.max_make_ns.fetch_max(ns, Relaxed);
            }
            if self.success {
                c.made.fetch_add(1, Relaxed);
                c.made_bytes.fetch_add(self.bytes, Relaxed);
            } else {
                c.failed.fetch_add(1, Relaxed);
            }
            HEAPFEED_INFLIGHT.fetch_sub(1, Relaxed);
            c.inflight.fetch_sub(1, Relaxed);
        }
    }
}

/// Called by heapfeed::line outside FEED. Snapshots can differ briefly
/// during concurrent allocations, so compare cumulative deltas.
pub(crate) fn report_heapfeed_allocations() {
    if !crate::perf_flags::heap_arena_diag() { return; }
    for (kind, c) in ["arena_16mib", "own"].into_iter().zip(&HEAPFEED_COUNTS) {
        tracing::info!(
            kind, requests = c.requests.load(Relaxed), requested_bytes = c.bytes.load(Relaxed),
            made = c.made.load(Relaxed), made_bytes = c.made_bytes.load(Relaxed),
            failed = c.failed.load(Relaxed), inflight = c.inflight.load(Relaxed),
            peak_inflight = c.peak.load(Relaxed), installed = c.installed.load(Relaxed),
            installed_as_spare = c.spare.load(Relaxed), abandoned = c.abandoned.load(Relaxed),
            all_inflight = HEAPFEED_INFLIGHT.load(Relaxed),
            all_peak_inflight = HEAPFEED_PEAK.load(Relaxed),
            make_ns = c.make_ns.load(Relaxed), max_make_ns = c.max_make_ns.load(Relaxed),
            "heapfeed staging allocation cumulative"
        );
    }
    let first_use_ns = SPARES.first_use_ns.load(Relaxed);
    let never_used_trim_ns = SPARES.never_used_trim_ns.load(Relaxed);
    let live = SPARES.live.load(Relaxed);
    let first_use = SPARES.first_use.load(Relaxed);
    let never_used_trim = SPARES.never_used_trim.load(Relaxed);
    tracing::info!(
        arenas_live = ARENAS_LIVE.load(Relaxed), arenas_peak = ARENAS_PEAK.load(Relaxed),
        arenas_trimmed = ARENAS_TRIMMED.load(Relaxed),
        spare_live = live, spare_live_bytes = live.saturating_mul(ARENA),
        spare_peak = SPARES.peak.load(Relaxed),
        first_use, first_use_bytes = first_use.saturating_mul(ARENA),
        first_use_ns, max_first_use_ns = SPARES.max_first_use_ns.load(Relaxed),
        never_used_trim, never_used_trim_bytes = never_used_trim.saturating_mul(ARENA),
        never_used_trim_ns, max_never_used_trim_ns = SPARES.max_never_used_trim_ns.load(Relaxed),
        // Completed spare lifetimes only; does not include currently live
        // spares. MiB-ms avoids byte-ns overflow at normal run durations.
        completed_spare_mib_ms = (first_use_ns.saturating_add(never_used_trim_ns) / 1_000_000)
            .saturating_mul(ARENA >> 20),
        "heapfeed spare lifecycle cumulative"
    );
}

/// Upload memory cut for one upload: the CPU writes the piece, and the
/// copy of the submission that takes it reads it.
pub(crate) struct Piece {
    pub(crate) buffer: ID3D12Resource,
    /// Where the piece begins in `buffer`.
    pub(crate) offset: u64,
    /// Where the CPU writes it (`buffer`'s mapping at `offset`).
    pub(crate) data: *mut u8,
    /// The arena it was cut from; none for a buffer of its own.
    pub(crate) arena: Option<usize>,
}

/// One arena of upload memory.
struct Arena {
    buffer: ID3D12Resource,
    data: *mut u8,
    /// Bytes cut since it was last (re)started.
    used: u64,
    usage: Usage,
    spare_since: Option<Instant>,
    trace_id: u64,
}

#[derive(Default)]
struct Usage {
    /// Pieces cut and not yet taken by a submission.
    waiting: u32,
    /// The highest submission that took a piece of it: it is used again
    /// once that one has finished and nothing waits in it.
    sent_in: u64,
    idle_since: Option<u64>,
}

impl Usage {
    fn reusable(&self, finished: u64) -> bool {
        self.waiting == 0 && self.sent_in <= finished
    }

    fn expired(&mut self, finished: u64, now: u64) -> bool {
        self.reusable(finished) && now.saturating_sub(*self.idle_since.get_or_insert(now)) >= IDLE_MS
    }
}

#[inline]
fn arena_has_room(used: u64, piece: u64) -> bool {
    used + piece <= ARENA
}

/// A user's arenas.
pub(crate) struct Staging {
    // Keep indices stable while queued pieces still refer to them.
    arenas: Vec<Option<Arena>>,
    /// The arena pieces are cut from now.
    current: Option<usize>,
    /// The name its arenas are given on the host.
    name: &'static str,
    /// Told of every upload buffer made: whether an arena, and its bytes.
    made: fn(bool, u64),
    heapfeed: bool,
}

// SAFETY: the arenas' mappings are written only by the holder of the
// `Staging` (each user keeps it behind its own lock); D3D12 objects are
// free-threaded.
unsafe impl Send for Staging {}

impl Staging {
    /// No arenas yet. `name`: what its arenas are called on the host;
    /// `made`: told of each upload buffer made (whether an arena, bytes).
    pub(crate) const fn new(name: &'static str, made: fn(bool, u64)) -> Staging {
        Staging { arenas: Vec::new(), current: None, name, made, heapfeed: false }
    }

    pub(crate) const fn new_heapfeed(name: &'static str, made: fn(bool, u64)) -> Staging {
        Staging { arenas: Vec::new(), current: None, name, made, heapfeed: true }
    }

    /// Upload memory for `len` bytes: from an arena, or a buffer of its own
    /// over [`ARENA_PIECE_MOST`]. Makes nothing: where that takes upload
    /// memory not yet made, what is wanted, which the caller makes with its
    /// lock let go and cuts from with [`Staging::cut_with`].
    pub(crate) fn cut(&mut self, len: u64) -> Result<Piece, Want> {
        let (name, made) = (self.name, self.made);
        let heapfeed = self.heapfeed;
        let want = |own| Want { len, own, name, made, heapfeed };
        if len > ARENA_PIECE_MOST {
            return Err(want(true));
        }
        let piece = len.max(1).next_multiple_of(16);
        if !self.has_room(piece) {
            let finished = crate::host::finished();
            let free = self
                .arenas
                .iter()
                .position(|a| a.as_ref().is_some_and(|a| a.usage.reusable(finished)));
            let Some(i) = free else {
                return Err(want(false));
            };
            let a = self.arenas[i].as_mut().unwrap();
            if a.trace_id != 0 {
                trace::event(trace::Event::Fence, 1, finished, 0, 0, 0);
                trace::event(trace::Event::ArenaReset, a.trace_id, finished, 1, 0, 0);
            }
            a.used = 0;
            self.current = Some(i);
        }
        Ok(self.cut_current(piece))
    }

    /// Upload memory for `len` bytes from `made` (a [`Want`]'s, made with
    /// no lock held): a buffer of its own is the piece; an arena is added
    /// to the arenas, becomes the current one if that has no room for the
    /// piece, and the piece is cut from the current one. `Err(made)`, with
    /// nothing changed, where `made` cannot hold the piece (an arena for a
    /// piece over [`ARENA_PIECE_MOST`], a buffer of its own shorter than
    /// `len`): never for the `len` of the [`Want`] it was made for. The
    /// caller drops it with its lock let go.
    pub(crate) fn cut_with(&mut self, len: u64, made: Made) -> Result<Piece, Made> {
        if made.own {
            if made.len < len {
                return Err(made);
            }
            if self.heapfeed && crate::perf_flags::heap_arena_diag() {
                HEAPFEED_COUNTS[1].installed.fetch_add(1, Relaxed);
            }
            return Ok(Piece { buffer: made.buffer, offset: 0, data: made.data, arena: None });
        }
        if len > ARENA_PIECE_MOST {
            return Err(made);
        }
        let trace_id = if self.heapfeed { trace::id() } else { 0 };
        let origin_demand = made.trace_origin;
        let arena = Some(Arena {
            buffer: made.buffer, data: made.data, used: 0, usage: Usage::default(),
            spare_since: None, trace_id,
        });
        let i = self.arenas.iter().position(Option::is_none).unwrap_or(self.arenas.len());
        if i == self.arenas.len() {
            self.arenas.push(arena);
        } else {
            self.arenas[i] = arena;
        }
        let piece = len.max(1).next_multiple_of(16);
        let spare = self.has_room(piece);
        if !spare {
            self.current = Some(i);
        }
        if self.heapfeed && crate::perf_flags::heap_arena_diag() {
            HEAPFEED_COUNTS[0].installed.fetch_add(1, Relaxed);
            let n = ARENAS_LIVE.fetch_add(1, Relaxed) + 1;
            ARENAS_PEAK.fetch_max(n, Relaxed);
            if spare {
                HEAPFEED_COUNTS[0].spare.fetch_add(1, Relaxed);
                self.arenas[i].as_mut().unwrap().spare_since = SPARES.installed(Instant::now());
            }
        }
        if trace_id != 0 {
            trace::event(trace::Event::ArenaInstall, trace_id, ARENA, 6, u64::from(spare), origin_demand);
        }
        Ok(self.cut_current(piece))
    }

    /// [`Staging::cut_with`] of `made` where there is some and it holds the
    /// piece, else [`Staging::cut`]. What of `made` is not used stays in it,
    /// for the caller to drop with its lock let go.
    pub(crate) fn cut_from(&mut self, len: u64, made: &mut Option<Made>) -> Result<Piece, Want> {
        match made.take().map(|m| self.cut_with(len, m)) {
            Some(Ok(piece)) => Ok(piece),
            Some(Err(m)) => {
                *made = Some(m);
                self.cut(len)
            }
            None => self.cut(len),
        }
    }

    fn has_room(&self, piece: u64) -> bool {
        self.current.is_some_and(|i| arena_has_room(self.arenas[i].as_ref().unwrap().used, piece))
    }

    /// A piece of `piece` bytes (on 16) from the current arena, which has
    /// room for it.
    fn cut_current(&mut self, piece: u64) -> Piece {
        let i = self.current.expect("an arena with room is current");
        let a = self.arenas[i].as_mut().unwrap();
        let at = a.used;
        if a.spare_since.is_some() {
            SPARES.finish(&mut a.spare_since, Instant::now(), true);
        }
        a.used += piece;
        a.usage.waiting += 1;
        a.usage.idle_since = None;
        if a.trace_id != 0 {
            trace::event(trace::Event::ArenaCut, a.trace_id, at, piece, trace::current_id(), 6);
        }
        // SAFETY: inside the arena's mapping (`ARENA` bytes).
        Piece { buffer: a.buffer.clone(), offset: at, data: unsafe { a.data.add(at as usize) }, arena: Some(i) }
    }

    /// A piece cut from arena `arena` (a [`Piece`]'s) is taken by
    /// submission `number`: the arena is used again once that one has
    /// finished. Nothing for a buffer of its own.
    pub(crate) fn taken(&mut self, arena: Option<usize>, number: u64) {
        if let Some(i) = arena {
            let a = self.arenas[i].as_mut().unwrap();
            let usage = &mut a.usage;
            usage.waiting = usage.waiting.saturating_sub(1);
            usage.sent_in = usage.sent_in.max(number);
            if a.trace_id != 0 {
                trace::event(trace::Event::ArenaTaken, a.trace_id, 1, number, 0, 0);
            }
        }
    }

    /// Takes spare arenas no upload has used for a while. Keep the current
    /// arena ready for the next cut. The caller drops the returned buffers
    /// outside its lock.
    pub(crate) fn trim(&mut self, finished: u64, now: u64) -> Vec<ID3D12Resource> {
        let mut released = Vec::new();
        let diag = self.heapfeed && crate::perf_flags::heap_arena_diag();
        for (i, slot) in self.arenas.iter_mut().enumerate() {
            if Some(i) != self.current && slot.as_mut().is_some_and(|a| a.usage.expired(finished, now)) {
                let mut a = slot.take().unwrap();
                if diag {
                    ARENAS_LIVE.fetch_sub(1, Relaxed);
                    ARENAS_TRIMMED.fetch_add(1, Relaxed);
                    if a.spare_since.is_some() {
                        SPARES.finish(&mut a.spare_since, Instant::now(), false);
                    }
                }
                if a.trace_id != 0 {
                    trace::event(trace::Event::Fence, 1, finished, 0, 0, 0);
                    trace::event(trace::Event::ArenaRemove, a.trace_id, 6, 0, 0, 0);
                }
                released.push(a.buffer);
            }
        }
        released
    }
}

/// Upload memory a [`Staging::cut`] wants made: an arena, or a buffer of
/// its own of `len` bytes.
pub(crate) struct Want {
    len: u64,
    own: bool,
    name: &'static str,
    made: fn(bool, u64),
    heapfeed: bool,
}

/// Allocates CPU-written, GPU-read staging memory.
///
/// Under Wine/Proton (`on_wine == true`) while local card memory stays within
/// the placeable budget (`within_budget() == true`, i.e. `cardmem::may_place`,
/// `<= 80%` of the active local VRAM budget), prefers a card-mapped buffer
/// (`D3D12_HEAP_TYPE_GPU_UPLOAD` / ReBAR, matching `host::scratch_buffer` and
/// `descriptor::host`) and falls back to a standard `UPLOAD` buffer when
/// unavailable or out of VRAM. In vkd3d-proton (`libs/vkd3d/memory.c`), once
/// any buffer is allocated on `GPU_UPLOAD_HEAP`, automatic `UPLOAD -> ReBAR`
/// promotion is disabled (`has_used_gpu_upload_heap = 1`) and subsequent
/// `UPLOAD` allocations lose `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT`; requesting
/// `card_mapped_buffer` directly keeps write-only staging arenas in ReBAR VRAM
/// instead of stranding upload reads across PCIe, while the `cardmem::may_place`
/// guard keeps VRAM-constrained (e.g. 8 GiB) adapters on host `UPLOAD` memory
/// once local usage nears budget.
///
/// On native Windows (`on_wine == false`), keeps the existing `UPLOAD` path
/// unchanged until native Windows ReBAR / 8 GiB VRAM behavior is separately
/// verified.
fn allocate_staging<T>(
    on_wine: bool,
    within_budget: impl FnOnce() -> bool,
    try_card: impl FnOnce() -> Option<T>,
    try_upload: impl FnOnce() -> Option<T>,
) -> Option<T> {
    if on_wine && within_budget() {
        try_card().or_else(try_upload)
    } else {
        try_upload()
    }
}

impl Want {
    pub(crate) fn is_arena(&self) -> bool { !self.own }

    /// Makes it on the host, with no lock of the user's held (the host's
    /// call may wait). `None` if the host made no upload buffer.
    pub(crate) fn make(self) -> Option<Made> {
        let bytes = if self.own { self.len } else { ARENA };
        let mut scope = self.heapfeed.then(|| trace::Scope::new(
            if self.own { trace::Source::StagingOwn } else { trace::Source::StagingArena }, bytes));
        let mut attempt = HeapfeedAttempt::begin(self.heapfeed, self.own, bytes);
        let host = host()?;
        let (buffer, data) = allocate_staging(
            crate::host::on_wine(),
            || crate::cardmem::may_place(bytes),
            || host.card_mapped_buffer(crate::hostmem::Pool::Upload, bytes),
            || host.upload_buffer(crate::hostmem::Pool::Upload, bytes),
        )?;
        if !self.own {
            let name = self.name;
            crate::host::name(&buffer, || name.into());
        }
        (self.made)(!self.own, bytes);
        attempt.success = true;
        let trace_origin = if self.heapfeed { trace::current_id() } else {0};
        if let Some(scope) = &mut scope { scope.success(); }
        Some(Made { buffer, data, own: self.own, len: bytes, trace_origin })
    }
}

/// Upload memory made for a [`Want`], for [`Staging::cut_with`].
pub(crate) struct Made {
    buffer: ID3D12Resource,
    data: *mut u8,
    own: bool,
    len: u64,
    trace_origin: u64,
}

impl Made {
    // Called only for a heapfeed Made which is discarded without installation,
    // after FEED is unlocked. No change to ownership or resource destruction.
    pub(crate) fn note_heapfeed_abandoned(&self) {
        if crate::perf_flags::heap_arena_diag() {
            HEAPFEED_COUNTS[usize::from(self.own)].abandoned.fetch_add(1, Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_arena_requires_growth_or_fence_safe_reuse() {
        let piece = ARENA_PIECE_MOST;
        assert!(arena_has_room(ARENA - piece, piece));
        assert!(!arena_has_room(ARENA - piece + 16, piece));
        assert!(!arena_has_room(ARENA, 16));
        assert!(arena_has_room(0, piece));
        let mut usage = Usage { waiting: 1, sent_in: 8, idle_since: None };
        assert!(!usage.reusable(8));
        usage.waiting = 0;
        assert!(!usage.reusable(7));
        assert!(usage.reusable(8));
    }

    #[test]
    fn spare_lifetime_counts_first_use_or_never_used_trim_once() {
        let counts = SpareLife::new();
        let start = Instant::now();
        let mut a = counts.installed(start);
        let mut b = counts.installed(start);
        assert_eq!(counts.live.load(Relaxed), 2);
        assert_eq!(counts.peak.load(Relaxed), 2);
        let after = |ms| start + std::time::Duration::from_millis(ms);
        counts.finish(&mut a, after(100), true);
        counts.finish(&mut a, after(5000), false); // later trim is not unused
        assert_eq!(counts.live.load(Relaxed), 1);
        counts.finish(&mut b, after(6000), false);
        assert_eq!(counts.live.load(Relaxed), 0);
        assert_eq!(counts.first_use.load(Relaxed), 1);
        assert_eq!(counts.first_use_ns.load(Relaxed), 100_000_000);
        assert_eq!(counts.never_used_trim.load(Relaxed), 1);
        assert_eq!(counts.never_used_trim_ns.load(Relaxed), 6_000_000_000);
    }

    #[test]
    fn a_spare_waits_for_every_piece_and_its_last_submission() {
        let mut usage = Usage { waiting: 1, sent_in: 12, idle_since: None };
        assert!(!usage.expired(12, 0));
        assert!(!usage.expired(12, IDLE_MS));
        usage.waiting = 0;
        usage.sent_in = 14;
        assert!(!usage.expired(13, 2 * IDLE_MS));
        let idle_since = 3 * IDLE_MS;
        assert!(!usage.expired(14, idle_since));
        assert!(!usage.expired(14, idle_since + IDLE_MS - 1));
        assert!(usage.expired(14, idle_since + IDLE_MS));
    }

    #[test]
    fn allocate_staging_gates_card_mapped_on_wine_budget_and_falls_back_to_upload() {
        let mut fallback_called = false;
        let got = allocate_staging(
            true,
            || true,
            || Some("card_mapped"),
            || {
                fallback_called = true;
                Some("upload")
            },
        );
        assert_eq!(got, Some("card_mapped"));
        assert!(!fallback_called, "fallback must not run when card-mapped allocation succeeds");

        let got = allocate_staging(true, || true, || None, || Some("upload"));
        assert_eq!(got, Some("upload"));

        let got: Option<&str> = allocate_staging(true, || true, || None, || None);
        assert_eq!(got, None);

        // Over local VRAM budget under Wine: must skip card-mapped and stay on host UPLOAD.
        let mut card_called = false;
        let got = allocate_staging(
            true,
            || false,
            || {
                card_called = true;
                Some("card_mapped")
            },
            || Some("upload"),
        );
        assert_eq!(got, Some("upload"));
        assert!(!card_called, "over-budget Wine path must not try card-mapped allocation");

        // Native Windows: must neither query the Wine budget gate nor try card-mapped.
        let mut budget_called = false;
        let mut card_called = false;
        let got = allocate_staging(
            false,
            || {
                budget_called = true;
                true
            },
            || {
                card_called = true;
                Some("card_mapped")
            },
            || Some("upload"),
        );
        assert_eq!(got, Some("upload"));
        assert!(!budget_called, "native Windows path must not query the Wine budget gate");
        assert!(!card_called, "native Windows path must not try card-mapped allocation");
    }

    #[test]
    #[ignore = "requires D3D12 upload buffers"]
    fn trimming_a_spare_preserves_the_indices_of_queued_uploads() {
        let mut staging = Staging::new("test upload", |_, _| {});
        let make = || Want { len: ARENA_PIECE_MOST, own: false, name: "test upload", made: |_, _| {}, heapfeed: false }.make().unwrap();
        let first = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        for _ in 1..ARENA / ARENA_PIECE_MOST {
            let piece = staging.cut(ARENA_PIECE_MOST).ok().unwrap();
            staging.taken(piece.arena, 7);
        }
        let active = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        assert_eq!(first.arena, Some(0));
        assert_eq!(active.arena, Some(1));

        assert!(staging.trim(7, IDLE_MS).is_empty());
        staging.taken(first.arena, 8);
        assert!(staging.trim(7, IDLE_MS * 2).is_empty());
        assert!(staging.trim(8, IDLE_MS * 3).is_empty());
        let released = staging.trim(8, IDLE_MS * 4);
        assert_eq!(released.as_slice(), &[first.buffer]);
        assert!(staging.arenas[0].is_none());
        staging.taken(active.arena, 9);
        let _ = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        assert_eq!(staging.arenas.len(), 2);
        assert_eq!(staging.arenas[1].as_ref().unwrap().usage.sent_in, 9);
    }
}
