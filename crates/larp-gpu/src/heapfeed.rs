//! The title's graphics heap as one buffer in the card's memory, fed from
//! title memory at the moments the title states a range of it written.
//!
//! Title memory stays what the title reads and writes. The heap's title
//! buffer (the title's resource over its transient pool, frame heaps and
//! pools) gets one buffer in the card's memory, which shaders bind and
//! which is the layer's only copy of it (`crate::shadow`, the fed heap).
//! Its whole range goes up once when it is made ([`fill`]). After that the
//! title-side hooks call [`written`] with each range the title announces:
//! the bytes are taken from title memory into upload memory at once, on the
//! caller's thread, and a copy of them into the card buffer is queued.
//! Ahead of every host submission the copies queued so far go to the copy
//! queue (`crate::host`, `Host::copy_send`), and the submission's queue
//! waits for them (`Host::behind_copies`). Nothing comes back from the card
//! and nothing is compared: the card's own writes live in the card buffer
//! alone, and the ranges the card alone writes (the title's frame heaps 4
//! and 5, [`cards_own`]) are never a copy's destination.
//!
//! The feed knows nothing of the title's structures: the hooks turn the
//! title's calls into byte ranges.
//!
//! The feed's lock protects what the feed holds; upload memory is made with
//! no lock held, since every submission takes the lock, and the range it
//! was made for is worked out again under the lock before it is cut
//! (`Feed`).
//!
//! Diagnostics builds, `LARP_HEAP_CHECK=1`: the feed keeps a model in
//! the PC's memory of every byte it queued, the first fill's included, and
//! at each flip ([`flipped`]) compares title memory with it over the heap's
//! range but the transient pool ([`transient_pool`]), whose pages of
//! contexts still recording differ rightly. A difference is a CPU write no
//! announcement carried; one in the card's own ranges is a CPU write where
//! the design has the CPU write nothing. And at each list's submission
//! ([`Reads`]) it compares title memory with the model over the ranges of
//! the heap the list's binds read, the transient pool's included: a
//! difference there is bytes a list is sent to read that had not gone up
//! as they are, announced after the list or written after their
//! announcement.
//!
//! Such a difference is one of three things, which the submission alone
//! cannot tell apart: bytes the title wrote for the list's frame and
//! announced only after the submission (the card is stale for the list);
//! bytes inside a wide view that no shader of the list reads; bytes the
//! title already wrote for a later frame, or a list submitted late (a part
//! a queue held behind a wait). So each differing range is said with the
//! list's host queue, whether it is a released part, how many frame-heap
//! flips lie between the recording of its binds and its submission, the
//! program whose bind asked and the runs of differing bytes in it (where in
//! a view they lie); and it is followed ([`Follow`]) to the announcements
//! that cover its runs afterwards: which announcement, before the list's
//! flight landed or by which flip, and whether it carried the bytes the
//! list was sent beside, or never within [`FOLLOW_FLIPS`] flips.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{CopyClass, CopyRef};
use crate::shadow::Shadow;
use crate::staging::{Made, Piece, Staging, Want};

/// What the title's announcement was (for the counts only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// A cache write-back of cached heap memory.
    WriteBack,
    /// The frame heaps' flip: what was allocated after the write-back job.
    Flip,
    /// A transient page released.
    TransientRelease,
    /// A kept transient page at a kick, up to its cursor.
    TransientKick,
    /// A transient page its context retired and still holds, at the enqueue
    /// of lists that read it.
    TransientRetired,
    /// The material constants pool.
    Material,
    /// The record pool.
    RecordPool,
    /// The instance lists a view's finish job fills (frame heap 5).
    InstanceLists,
    /// A write of the layer's own into title memory ([`layer_wrote`]).
    Layer,
}

#[cfg(feature = "diagnostics")]
impl Event {
    /// The announcement in words, for the check's lines.
    fn words(self) -> &'static str {
        match self {
            Event::WriteBack => "a cache write-back",
            Event::Flip => "the frame heaps' flip",
            Event::TransientRelease => "a transient release",
            Event::TransientKick => "a transient kick",
            Event::TransientRetired => "a retired transient page at an enqueue",
            Event::Material => "the material constants",
            Event::RecordPool => "the record pool",
            Event::InstanceLists => "a view's instance lists",
            Event::Layer => "a write of ours",
        }
    }
}

/// How many [`Event`]s there are.
const EVENTS: usize = 9;

/// Whether the title-side hooks are all in ([`hooked`]).
static HOOKED: AtomicBool = AtomicBool::new(false);

/// Whether the heap is not fed: said once, at the first ask for its title
/// buffer that finds it cannot be ([`feeding`], [`refused`]).
static NOT_FED: AtomicBool = AtomicBool::new(false);

/// The title-side hooks are all in: announcements will come. Without this
/// the heap is not fed.
pub fn hooked() {
    HOOKED.store(true, Ordering::Relaxed);
}

/// Whether the heap is fed here (or is to be, once its title buffer is
/// asked for): otherwise a hook has nothing to tell.
pub fn on() -> bool {
    HOOKED.load(Ordering::Relaxed) && !NOT_FED.load(Ordering::Acquire)
}

/// A title buffer `[start, start + len)` of the graphics heap is asked for
/// a copy (`crate::shadow`): whether the heap is fed. Says once why not.
pub(crate) fn feeding(start: u64, len: u64) -> bool {
    if NOT_FED.load(Ordering::Acquire) {
        return false;
    }
    if made() {
        return true;
    }
    if !HOOKED.load(Ordering::Relaxed) {
        refused(
            start,
            len,
            "the heap events' hooks, the title's statements that a range of the heap is written, are not all in \
             for this build (`apps/larp` `heap_events`)",
        );
        return false;
    }
    if !crate::titleviews::shown(start as usize, len as usize) {
        refused(start, len, "the runtime's views do not show all of its memory");
        return false;
    }
    true
}

/// The heap is not fed from now on, for `why`: each title buffer in it has
/// a host copy of its own, as other title memory (said once).
pub(crate) fn refused(start: u64, len: u64, why: &str) {
    if !NOT_FED.swap(true, Ordering::AcqRel) {
        tracing::warn!("the title's graphics heap {start:#x}+{len:#x} is not fed, its buffers have host copies of their own: {why}");
    }
}

/// Whether the card buffer is made ([`fill`]).
pub(crate) fn made() -> bool {
    RANGE[1].load(Ordering::Acquire) != 0
}

/// A title buffer `[start, start + len)` of the graphics heap that the fed
/// heap does not hold has a host copy of its own beside it (said once: the
/// heap has one title buffer over all of it, and that is what is fed).
pub(crate) fn beside(start: u64, len: u64) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            "the title's graphics heap: a title buffer {start:#x}+{len:#x} outside the fed heap's range has a host copy of its own (said once)"
        )
    });
}

/// A named part of the heap's title memory, `[from, to)`, for the check's
/// report ([`regions`]).
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub name: &'static str,
    pub from: usize,
    pub to: usize,
}

/// A copy queued: `len` bytes from `offset` of upload buffer `buffer` (cut
/// from arena `arena`, `crate::staging::Piece`), to offset `at` of the card
/// buffer.
pub(crate) struct Queued {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) arena: Option<usize>,
    pub(crate) at: u64,
    pub(crate) len: u64,
    /// Number of [`Staging`] arena cuts coalesced into this copy, so
    /// [`Staging::taken`] decrements `waiting` once per cut.
    pieces: u32,
}

/// The card buffer and what it is of.
struct Heap {
    /// Title memory `[start, end)`: the heap's title buffer.
    start: usize,
    end: usize,
    /// Its copy, the fed heap (`Shadow::fed`), which holds the card buffer.
    shadow: Arc<Shadow>,
}

/// Maximum announcement size buffered into cached RAM for coalescing before
/// upload staging (`heapfeed` small-write coalescer).
const SMALL_MAX: usize = 4096;
/// Upstream gap predicate regression tests only. CPUFlow never bridges gaps.
#[cfg(test)]
const COALESCE_GAP: u64 = 512;
/// Maximum cached-RAM scratch buffered before forcing a flush to upload staging.
const SCRATCH_CAP: usize = 4 << 20;
/// Maximum buffered small writes. `SCRATCH_CAP` bounds the snapshotted payload
/// bytes, but each announcement also keeps a `SmallWrite` and each flush plan a
/// `CoalescedBlock` per sparse write, so the count is capped separately: the
/// metadata peak stays below `MAX_PENDING_WRITES * (16 + 40)` B (~448 KiB on
/// x64) however small the payload writes are.
const MAX_PENDING_WRITES: usize = 8192;
/// Maximum length of a single coalesced upload span (caps both `block_buf` and
/// per-block upload staging allocation even under sparse 1-byte writes).
const MAX_SPAN_BYTES: u64 = 256 << 10;
/// Upstream gap-budget regression tests only.
#[cfg(test)]
const MAX_BRIDGED_GAP_BYTES: u64 = 512 << 10;

fn coalesce_on() -> bool {
    crate::cpuflow::feed_coalesce()
}

/// Conservative submission-local predictor. Probe 32 small successful
/// direct snapshots. Once buffering, stop after eight consecutive weak
/// overlaps and stay direct until a successful drain.
/// Adjacent/disjoint ranges cannot count as overlap, and a tiny overlap
/// must not trigger buffering of mostly independent data.
struct OverlapPredictor {
    previous: Option<(u64, u64)>,
    seen: u8,
    hits: u8,
    misses: u8,
}

impl OverlapPredictor {
    const PROBE: u8 = 32;
    const HITS: u8 = 24;
    const EXIT_MISSES: u8 = 8;

    const fn new() -> Self {
        Self { previous: None, seen: 0, hits: 0, misses: 0 }
    }

    #[inline]
    fn buffering(&self) -> bool {
        self.seen == Self::PROBE && self.hits >= Self::HITS && self.misses < Self::EXIT_MISSES
    }

    /// Call after each successful snapshot, never on a failed cut.
    #[inline]
    fn observe(&mut self, at: u64, len: usize) {
        let probing = self.seen < Self::PROBE;
        if !probing && !self.buffering() {
            return;
        }
        if len == 0 || len > SMALL_MAX {
            self.previous = None;
            if !probing {
                self.misses += 1;
            }
            return;
        }
        let end = at + len as u64;
        let substantial = self.previous.is_some_and(|(a, b)| {
            let overlap = end.min(b).saturating_sub(at.max(a));
            let threshold = ((b - a).max(len as u64) + 3) / 4;
            overlap >= threshold
        });
        self.previous = Some((at, end));
        if probing {
            self.hits += u8::from(substantial);
            self.seen += 1;
        } else if substantial {
            self.misses = 0;
        } else {
            self.misses += 1;
        }
    }

    fn finish_submission(&mut self, pending: bool) {
        // A failed drain preserves the decision (including an exit).
        // Remaining snapshots are still protected by pending_conflicts.
        if !pending {
            *self = Self::new();
        }
    }
}

/// Whether a small write of `next` bytes must flush first: the buffered
/// metadata (write count) or the snapshot scratch (payload bytes) would exceed
/// its cap. Both are bounded independently of how small the writes are.
fn pending_over_cap(pending: usize, scratch: usize, next: usize) -> bool {
    pending >= MAX_PENDING_WRITES || scratch + next > SCRATCH_CAP
}

/// Grow lazily in power-of-two increments, but never let Vec's geometric
/// growth overshoot the payload cap. No up-front reservation on activation.
fn resize_bounded_bytes(bytes: &mut Vec<u8>, len: usize, cap: usize) {
    assert!(len <= cap);
    if bytes.capacity() < len {
        let next = len.next_power_of_two().min(cap);
        bytes.reserve_exact(next - bytes.len());
    }
    bytes.resize(len, 0);
}

/// Keep the initialized backing allocation across batches. Only the prefix
/// below `used` is live snapshot data. Appending overwrites the entire returned
/// slice before publishing its SmallWrite; newly grown bytes are initialized
/// normally, so the existing fault-recovery path can still use a byte slice.
struct SnapshotScratch {
    bytes: Vec<u8>,
    used: usize,
}

impl SnapshotScratch {
    const fn new() -> Self {
        Self { bytes: Vec::new(), used: 0 }
    }

    fn len(&self) -> usize {
        self.used
    }

    fn as_slice(&self) -> &[u8] {
        &self.bytes[..self.used]
    }

    fn append(&mut self, len: usize) -> &mut [u8] {
        let start = self.used;
        let end = start + len;
        assert!(end <= SCRATCH_CAP);
        if end > self.bytes.len() {
            resize_bounded_bytes(&mut self.bytes, end, SCRATCH_CAP);
        }
        self.used = end;
        &mut self.bytes[start..end]
    }

    fn clear(&mut self) {
        self.used = 0;
        if self.bytes.capacity() > SCRATCH_CAP {
            self.bytes.clear();
            self.bytes.shrink_to(SCRATCH_CAP / 2);
        }
    }

    fn compact(&mut self, pending: &mut [SmallWrite]) {
        // The uncommon retry path retains exactly the old compaction
        // algorithm and never includes bytes outside the live prefix.
        self.bytes.truncate(self.used);
        compact_pending_writes(pending, &mut self.bytes);
        self.used = self.bytes.len();
    }
}

/// A snapshotted small fed-heap write buffered in `Feed::scratch`.
/// Every entry has `len > 0`, so `scratch_off` is strictly monotonically
/// increasing in chronological capture order across partial flush retries.
/// At most `MAX_PENDING_WRITES` entries are buffered ([`pending_over_cap`]),
/// bounding the coalescer's metadata independently of the payload bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SmallWrite {
    at: u64,
    scratch_off: u32,
    len: u32,
}

/// A coalesced `[start, end)` upload span referencing a contiguous slice
/// `writes[first..first + count]` inside the sorted `writes` buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CoalescedBlock {
    start: u64,
    end: u64,
    first: usize,
    count: usize,
    has_overlap: bool,
}

/// Returns whether `[from, to)` intersects any sorted, disjoint range in `skip`.
fn intersects_sorted(from: usize, to: usize, skip: &[(usize, usize)]) -> bool {
    let idx = skip.partition_point(|&(_, end)| end <= from);
    idx < skip.len() && skip[idx].0 < to
}

/// Groups `writes` in-place into strictly disjoint coalesced `[start, end)`
/// blocks appended to `out`.
///
/// Strictly overlapping writes (`w.at < last.end`) always merge into the active
/// block so adjacent emitted blocks never overlap (preserving chronological
/// last-writer-wins across `copy_runs`). Touching writes merge while the span
/// stays within `max_span`. Gaps up to `max_gap` merge when `max_gap > 0`, the
/// title-memory gap `[heap_start + last.end, heap_start + w.at)` does not
/// intersect `cards_own`, the resulting span stays within `max_span`, and
/// cumulative bridged gap bytes stay within `max_total_gap` (reserving 25% of
/// `max_total_gap` for narrow `<= 64` B gaps so high-address pools are not
/// starved under large `max_gap`).
fn coalesce_spans_into(
    writes: &mut [SmallWrite],
    heap_start: usize,
    cards_own: &[(usize, usize)],
    max_gap: u64,
    max_span: u64,
    max_total_gap: u64,
    out: &mut Vec<CoalescedBlock>,
) {
    out.clear();
    if writes.is_empty() {
        return;
    }
    writes.sort_unstable_by_key(|w| (w.at, w.scratch_off));
    let mut bridged_gap_total: u64 = 0;
    let large_gap_budget = (max_total_gap * 3) / 4;
    for (idx, &w) in writes.iter().enumerate() {
        let w_end = w.at + u64::from(w.len);
        let merged = if let Some(last) = out.last_mut() {
            if w.at < last.end {
                if w_end > last.end {
                    last.end = w_end;
                }
                last.count += 1;
                last.has_overlap = true;
                true
            } else if w.at == last.end {
                if w_end - last.start <= max_span {
                    last.end = w_end;
                    last.count += 1;
                    true
                } else {
                    false
                }
            } else {
                let gap = w.at - last.end;
                let gap_cap = if gap <= 64 { max_total_gap } else { large_gap_budget };
                if max_gap > 0
                    && gap <= max_gap
                    && w_end - last.start <= max_span
                    && bridged_gap_total.saturating_add(gap) <= gap_cap
                {
                    let gap_from = heap_start.saturating_add(last.end as usize);
                    let gap_to = heap_start.saturating_add(w.at as usize);
                    if !intersects_sorted(gap_from, gap_to, cards_own) {
                        bridged_gap_total += gap;
                        last.end = w_end;
                        last.count += 1;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
        } else {
            false
        };
        if !merged {
            out.push(CoalescedBlock { start: w.at, end: w_end, first: idx, count: 1, has_overlap: false });
        }
    }
    // Split any oversized overlap chain into strictly disjoint `<= max_span`
    // windows so `block_buf` and upload staging stay bounded while preserving
    // chronological last-writer-wins semantics across the shared `group`.
    let cap = max_span.max(1);
    if out.iter().any(|b| b.end - b.start > cap) {
        // Reserve the exact number of resulting windows. In production the
        // extra windows are bounded by SCRATCH_CAP / MAX_SPAN_BYTES because
        // no gap bytes contribute to their lengths.
        let windows: usize = out.iter().map(|b| ((b.end - b.start - 1) / cap + 1) as usize).sum();
        let mut split = Vec::with_capacity(windows);
        for b in out.drain(..) {
            if b.end - b.start <= cap {
                split.push(b);
            } else {
                let mut cur = b.start;
                while cur < b.end {
                    let next = cur.saturating_add(cap).min(b.end);
                    split.push(CoalescedBlock {
                        start: cur,
                        end: next,
                        first: b.first,
                        count: b.count,
                        has_overlap: b.has_overlap,
                    });
                    cur = next;
                }
            }
        }
        *out = split;
    }
}

/// Production groups only bytes that were captured by announcements.
/// Do not read title memory during flushing, even outside cards_own.
fn coalesce_exact_spans_into(writes: &mut [SmallWrite], out: &mut Vec<CoalescedBlock>) {
    coalesce_spans_into(writes, 0, &[], 0, MAX_SPAN_BYTES, 0, out);
}

/// A non-overlapping exact span can be streamed in one burst when its
/// snapshots are already contiguous in destination and scratch order.
/// Check the endpoints first to cheaply reject interleaved scratch ranges;
/// the interior check also rejects permutations with identical endpoints.
#[inline]
fn linear_snapshot<'a>(block: &CoalescedBlock, group: &[SmallWrite], scratch: &'a [u8]) -> Option<&'a [u8]> {
    let first = group.first()?;
    let last = group.last()?;
    let src = first.scratch_off as usize;
    let end = last.scratch_off as usize + last.len as usize;
    if block.has_overlap
        || first.at != block.start
        || last.at + u64::from(last.len) != block.end
        || end.checked_sub(src)? as u64 != block.end - block.start
        || !group.windows(2).all(|p| {
            p[0].at + u64::from(p[0].len) == p[1].at
                && p[0].scratch_off + p[0].len == p[1].scratch_off
        })
    {
        return None;
    }
    scratch.get(src..end)
}

/// Assembles the exact bytes for coalesced block `[span_start, span_end)` into
/// `out`: scans `group` to fill uncovered gaps via `read_gap(heap_offset, dst)`
/// (only called for gaps verified outside `cards_own`, where title memory is
/// CPU-owned), then sorts `group` by chronological `scratch_off` and replays
/// all snapshotted writes clipped to `[span_start, span_end)` so later
/// overlapping writes win byte-for-byte.
fn assemble_block(
    span_start: u64,
    span_end: u64,
    group: &mut [SmallWrite],
    scratch: &[u8],
    out: &mut Vec<u8>,
    mut read_gap: impl FnMut(u64, &mut [u8]),
) {
    let block_len = (span_end - span_start) as usize;
    resize_bounded_bytes(out, block_len, MAX_SPAN_BYTES as usize);
    if group.len() > 1 && !group.is_sorted_by_key(|w| w.at) {
        group.sort_unstable_by_key(|w| w.at);
    }
    let mut cursor = span_start;
    for w in group.iter() {
        let a = w.at.max(span_start);
        let b = (w.at + u64::from(w.len)).min(span_end);
        if a >= b {
            continue;
        }
        if a > cursor {
            let gap_len = (a - cursor) as usize;
            let dst_off = (cursor - span_start) as usize;
            read_gap(cursor, &mut out[dst_off..dst_off + gap_len]);
        }
        if b > cursor {
            cursor = b;
        }
    }
    if cursor < span_end {
        let gap_len = (span_end - cursor) as usize;
        let dst_off = (cursor - span_start) as usize;
        read_gap(cursor, &mut out[dst_off..dst_off + gap_len]);
    }
    if group.len() > 1 {
        group.sort_unstable_by_key(|w| w.scratch_off);
    }
    for w in group.iter() {
        let a = w.at.max(span_start);
        let b = (w.at + u64::from(w.len)).min(span_end);
        if a >= b {
            continue;
        }
        let dst_off = (a - span_start) as usize;
        let trim = (a - w.at) as usize;
        let len = (b - a) as usize;
        let src_off = w.scratch_off as usize + trim;
        out[dst_off..dst_off + len].copy_from_slice(&scratch[src_off..src_off + len]);
    }
}

/// Compacts `scratch` in-place to retain only the bytes referenced by `pending`,
/// preserving chronological `scratch_off` ordering.
fn compact_pending_writes(pending: &mut [SmallWrite], scratch: &mut Vec<u8>) {
    if pending.is_empty() {
        scratch.clear();
        return;
    }
    pending.sort_unstable_by_key(|w| w.scratch_off);
    let mut new_off = 0usize;
    for w in pending.iter_mut() {
        let old_off = w.scratch_off as usize;
        let len = w.len as usize;
        if old_off != new_off {
            scratch.copy_within(old_off..old_off + len, new_off);
        }
        w.scratch_off = new_off as u32;
        new_off += len;
    }
    scratch.truncate(new_off);
}

/// Returns whether a direct write `[rel_from, rel_to)` intersects any buffered
/// small write or lies within `pad` bytes of one (which could be bridged during
/// coalescing). `[min_at, max_end)` is the bounding envelope of `pending`.
fn pending_conflicts(
    pending: &[SmallWrite],
    min_at: u64,
    max_end: u64,
    rel_from: u64,
    rel_to: u64,
    pad: u64,
) -> bool {
    let lo = rel_from.saturating_sub(pad);
    let hi = rel_to.saturating_add(pad);
    if lo >= max_end || hi <= min_at {
        return false;
    }
    pending.iter().any(|w| w.at < hi && w.at + u64::from(w.len) > lo)
}

/// Keeps only the un-flushed tail of `writes` starting at `first_unflushed`.
fn retain_unflushed_writes(writes: &mut Vec<SmallWrite>, first_unflushed: usize) {
    writes.drain(..first_unflushed);
}

/// A split overlap chain may reference the same writes in several blocks.
/// Retain only bytes not yet staged, including a clipped crossing write.
/// Otherwise an OOM at a split boundary could replay an already submitted
/// prefix on a later submission. Original scratch offsets retain chronology.
fn retain_unflushed_exact_writes(writes: &mut Vec<SmallWrite>, first: usize, start: u64) {
    retain_unflushed_writes(writes, first);
    writes.retain_mut(|w| {
        let end = w.at + u64::from(w.len);
        if end <= start {
            return false;
        }
        if w.at < start {
            let trim = (start - w.at) as u32;
            w.at = start;
            w.scratch_off += trim;
            w.len -= trim;
        }
        true
    });
}

/// What the feed holds, under one lock: an announcement takes its bytes and
/// queues its copy under it, so the copies are queued in the order the
/// bytes were taken, whatever threads announce.
///
/// The lock protects what the feed holds; the host's calls that make memory
/// (upload memory, `crate::staging`) are made with no lock held, since every
/// submission takes this lock ([`send`]). Where a range needs upload memory
/// not yet made, the announcement lets the lock go, has it made, takes the
/// lock again and goes on from that range ([`written`], [`fill`]).
struct Feed {
    heap: Option<Heap>,
    queued: Vec<Queued>,
    pending_small: Vec<SmallWrite>,
    overlap_predictor: OverlapPredictor,
    pending_min_at: u64,
    pending_max_end: u64,
    coalesced_blocks: Vec<CoalescedBlock>,
    scratch: SnapshotScratch,
    block_buf: Vec<u8>,
    staging: Staging,
    /// The ranges the card alone writes, `[from, to)`, sorted and apart
    /// ([`cards_own`]).
    cards_own: Vec<(usize, usize)>,
    /// The heap's named parts ([`regions`]), for the check's report.
    #[cfg(feature = "diagnostics")]
    regions: Vec<Region>,
    /// With the check ([`check_on`]): the heap's bytes as the feed queued
    /// them, from the heap's start.
    #[cfg(feature = "diagnostics")]
    model: Option<Vec<u8>>,
    /// With the check: the differing ranges of lists' reads being followed
    /// to the announcements that cover them.
    #[cfg(feature = "diagnostics")]
    follow: Follow,
}

static FEED: Mutex<Feed> = Mutex::new(Feed {
    heap: None,
    queued: Vec::new(),
    pending_small: Vec::new(),
    overlap_predictor: OverlapPredictor::new(),
    pending_min_at: u64::MAX,
    pending_max_end: 0,
    coalesced_blocks: Vec::new(),
    scratch: SnapshotScratch::new(),
    block_buf: Vec::new(),
    staging: Staging::new("upload memory of the fed graphics heap", uploads_made),
    cards_own: Vec::new(),
    #[cfg(feature = "diagnostics")]
    regions: Vec::new(),
    #[cfg(feature = "diagnostics")]
    model: None,
    #[cfg(feature = "diagnostics")]
    follow: Follow::new(),
});

/// The transient pool's title range `[from, to)` ([`transient_pool`]).
static TRANSIENT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The title's transient pool is `[range.0, range.1)` of title memory: the
/// check leaves it out ([`flipped`]).
pub fn transient_pool(range: (usize, usize)) {
    TRANSIENT[0].store(range.0 as u64, Ordering::Relaxed);
    TRANSIENT[1].store(range.1 as u64, Ordering::Relaxed);
}

/// `LARP_HEAP_CHECK=1` (diagnostics builds): the check of what went up
/// against title memory, at each flip and at each list's submission.
#[cfg(feature = "diagnostics")]
pub(crate) fn check_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_HEAP_CHECK").is_some_and(|v| v == "1"))
}

fn feed() -> std::sync::MutexGuard<'static, Feed> {
    FEED.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn trim_uploads(finished: u64, now: u64) {
    let released = match FEED.try_lock() {
        Ok(mut feed) => feed.staging.trim(finished, now),
        Err(_) => return,
    };
    if !released.is_empty() {
        tracing::debug!(arenas = released.len(), "fed graphics heap: released idle upload arenas");
    }
}

/// The heap's title range `[start, end)` once its card buffer is made (0, 0
/// before): asked with no lock. Set once, under the feed's lock.
static RANGE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether copies are queued (asked at every submission).
static QUEUED: AtomicBool = AtomicBool::new(false);

/// Since the last frame line: per [`Event`], copies queued and their bytes;
/// then ranges refused (in the card's own memory) and their bytes; ranges
/// dropped before the card buffer was made and their bytes; reads of title
/// memory that faulted and went through the kernel; microseconds the
/// feed's lock was held by announcements.
static COUNTS: [AtomicU64; 2 * EVENTS + 6] = [const { AtomicU64::new(0) }; 2 * EVENTS + 6];
const REFUSED: usize = 2 * EVENTS;
const DROPPED: usize = 2 * EVENTS + 2;
const FAULTED: usize = 2 * EVENTS + 4;
const HELD_US: usize = 2 * EVENTS + 5;

fn count(at: usize, n: u64) {
    COUNTS[at].fetch_add(n, Ordering::Relaxed);
}

/// Upload buffers made for the feed since the start: arenas, buffers of
/// their own; and their bytes.
static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`Staging`]'s note of an upload buffer made.
fn uploads_made(arena: bool, bytes: u64) {
    let i = usize::from(!arena);
    MADE[i].fetch_add(1, Ordering::Relaxed);
    MADE[2 + i].fetch_add(bytes, Ordering::Relaxed);
}

/// Copies `len` bytes of title memory at `src` into `dst` (upload memory
/// of ours). The source lies in the heap's range, which the runtime's views
/// showed whole when the card buffer was made and which stays reserved for
/// the run, so it is read where it is; a fault all the same goes to the
/// kernel's read, and a range the kernel cannot read either is zeros.
fn take(src: usize, dst: *mut u8, len: usize) {
    if crate::safecopy::copy_known(src as *const u8, dst, len) {
        return;
    }
    count(FAULTED, 1);
    // SAFETY: `dst` is mapped upload memory of `len` bytes, written only
    // by this thread under the feed's lock.
    let into = unsafe { std::slice::from_raw_parts_mut(dst, len) };
    if !crate::host::read_title(src as *const u8, into) {
        into.fill(0);
    }
}

/// Whether a consecutive queued copy `(arena, offset, at, len)` from the same
/// staging arena buffer can be coalesced into the previous entry `(prev_arena,
/// prev_offset, prev_at, prev_len, prev_pieces)` without introducing any gap.
#[inline]
fn can_coalesce_span(
    prev_arena: Option<usize>,
    prev_offset: u64,
    prev_at: u64,
    prev_len: u64,
    prev_pieces: u32,
    arena: Option<usize>,
    offset: u64,
    at: u64,
    len: u64,
) -> Option<u64> {
    if arena.is_some()
        && prev_arena == arena
        && prev_offset.checked_add(prev_len) == Some(offset)
        && prev_at.checked_add(prev_len) == Some(at)
        && prev_pieces < u32::MAX
    {
        prev_len.checked_add(len)
    } else {
        None
    }
}

impl Feed {
    fn reset_pending_bounds(&mut self) {
        self.pending_min_at = u64::MAX;
        self.pending_max_end = 0;
    }

    fn recompute_pending_bounds(&mut self) {
        self.reset_pending_bounds();
        for w in &self.pending_small {
            self.pending_min_at = self.pending_min_at.min(w.at);
            self.pending_max_end = self.pending_max_end.max(w.at + u64::from(w.len));
        }
    }

    /// Flushes `pending_small` into `self.queued` as coalesced sequential
    /// upload-staging writes. Returns `Err(want)` if upload staging needs a new
    /// buffer; remaining blocks stay in `pending_small` to resume on retry.
    fn flush_pending(&mut self, made: &mut Option<Made>) -> Result<(), Want> {
        if self.pending_small.is_empty() {
            return Ok(());
        }
        if self.heap.is_none() {
            self.pending_small.clear();
            self.reset_pending_bounds();
            self.scratch.clear();
            return Ok(());
        }
        let mut writes = std::mem::take(&mut self.pending_small);
        let mut blocks = std::mem::take(&mut self.coalesced_blocks);
        coalesce_exact_spans_into(&mut writes, &mut blocks);
        for block in &blocks {
            let block_len = (block.end - block.start) as usize;
            let Piece { buffer, offset, data, arena } = match self.staging.cut_from(block_len as u64, made) {
                Ok(p) => p,
                Err(want) => {
                    // Keep remaining un-flushed writes in `pending_small` so
                    // retrying after `want.make()` emits them in exact order.
                    retain_unflushed_exact_writes(&mut writes, block.first, block.start);
                    self.scratch.compact(&mut writes);
                    self.pending_small = writes;
                    self.recompute_pending_bounds();
                    blocks.clear();
                    self.coalesced_blocks = blocks;
                    return Err(want);
                }
            };
            let group = &mut writes[block.first..block.first + block.count];
            if !block.has_overlap {
                if group.len() > 1 && let Some(bytes) = linear_snapshot(block, group, self.scratch.as_slice()) {
                    // SAFETY: the snapshot is exactly block_len bytes, and
                    // data is the disjoint mapped staging piece for this block.
                    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, bytes.len()) };
                } else {
                    // Non-overlapping writes are already sorted by `w.at`: stream
                    // strictly sequentially into write-combined upload memory.
                    let mut cursor = block.start;
                    for w in group.iter() {
                        assert_eq!(w.at, cursor, "CPUFlow fed-heap span contains a gap");
                        let dst_off = (w.at - block.start) as usize;
                        let len = w.len as usize;
                        // SAFETY: `data` is mapped upload memory of `block_len` bytes,
                        // written sequentially left-to-right.
                        unsafe {
                            std::ptr::copy_nonoverlapping(self.scratch.as_slice().as_ptr().add(w.scratch_off as usize), data.add(dst_off), len);
                        }
                        cursor = w.at + u64::from(w.len);
                    }
                    assert_eq!(cursor, block.end);
                }
            } else {
                assemble_block(block.start, block.end, group, self.scratch.as_slice(), &mut self.block_buf, |_, _| {
                    unreachable!("CPUFlow fed-heap span contains a gap");
                });
                // SAFETY: `data` is mapped upload memory of `block_len` bytes,
                // written sequentially in one burst.
                unsafe {
                    std::ptr::copy_nonoverlapping(self.block_buf.as_ptr(), data, block_len);
                }
            }
            self.push_queued(buffer, offset, arena, block.start, block_len as u64);
        }
        writes.clear();
        if writes.capacity() > MAX_PENDING_WRITES {
            writes.shrink_to(MAX_PENDING_WRITES);
        }
        self.pending_small = writes;
        self.reset_pending_bounds();
        blocks.clear();
        if blocks.capacity() > MAX_PENDING_WRITES {
            blocks.shrink_to(MAX_PENDING_WRITES);
        }
        self.coalesced_blocks = blocks;
        self.scratch.clear();
        if self.block_buf.capacity() > MAX_SPAN_BYTES as usize {
            self.block_buf.clear();
            self.block_buf.shrink_to(65536);
        }
        Ok(())
    }

    /// Appends a queued copy, coalescing with the previous entry when both
    /// come from the same staging arena and touch contiguously in both upload
    /// offset and card-buffer destination.
    fn push_queued(&mut self, buffer: ID3D12Resource, offset: u64, arena: Option<usize>, at: u64, len: u64) {
        if let Some(prev) = self.queued.last_mut()
            && prev.buffer == buffer
            && let Some(merged_len) =
                can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, arena, offset, at, len)
        {
            prev.len = merged_len;
            prev.pieces += 1;
            return;
        }
        let was_empty = self.queued.is_empty();
        self.queued.push(Queued { buffer, offset, arena, at, len, pieces: 1 });
        if was_empty {
            QUEUED.store(true, Ordering::Release);
        }
    }

    /// Title bytes `[from, to)` of the heap into upload memory, and their
    /// copy queued, in this one section of the feed's lock. `made`: upload
    /// memory made for this range's [`Want`] with the lock let go, taken
    /// first; what of it is not used stays there for the caller to drop
    /// with the lock let go. `Err`: the range needs upload memory not yet
    /// made, and nothing was taken or queued.
    fn queue(&mut self, start: usize, from: usize, to: usize, made: &mut Option<Made>) -> Result<(), Want> {
        let byte_len = to - from;
        debug_assert!(byte_len > 0);
        let enabled = coalesce_on();
        let adaptive = enabled && crate::cpuflow::feed_adaptive();
        if enabled && (!adaptive || self.overlap_predictor.buffering()) && byte_len <= SMALL_MAX {
            if pending_over_cap(self.pending_small.len(), self.scratch.len(), byte_len) {
                self.flush_pending(made)?;
            }
            let scratch_off = self.scratch.len();
            let snapshot = self.scratch.append(byte_len);
            take(from, snapshot.as_mut_ptr(), byte_len);
            #[cfg(feature = "diagnostics")]
            if let Some(model) = &mut self.model {
                model[from - start..to - start].copy_from_slice(snapshot);
            }
            let at = (from - start) as u64;
            self.pending_min_at = self.pending_min_at.min(at);
            self.pending_max_end = self.pending_max_end.max(at + byte_len as u64);
            self.pending_small.push(SmallWrite {
                at,
                scratch_off: scratch_off as u32,
                len: byte_len as u32,
            });
            if self.pending_small.len() == 1 {
                QUEUED.store(true, Ordering::Release);
            }
            if adaptive {
                self.overlap_predictor.observe(at, byte_len);
            }
            return Ok(());
        }
        // A direct write (large or after adaptive exit) must follow older
        // overlapping snapshots, even after a failed partial drain.
        let rel_from = (from - start) as u64;
        let rel_to = (to - start) as u64;
        if !self.pending_small.is_empty()
            && pending_conflicts(
                &self.pending_small,
                self.pending_min_at,
                self.pending_max_end,
                rel_from,
                rel_to,
                0,
            )
        {
            self.flush_pending(made)?;
        }
        let len = byte_len as u64;
        let Piece { buffer, offset, data, arena } = self.staging.cut_from(len, made)?;
        // With the check: taken into the model, and from there into the
        // upload memory (write-combined: not read back).
        #[cfg(feature = "diagnostics")]
        if let Some(model) = &mut self.model {
            let beside = &mut model[from - start..to - start];
            take(from, beside.as_mut_ptr(), byte_len);
            // SAFETY: `data` is mapped upload memory of `byte_len` bytes,
            // apart from the model.
            unsafe { std::ptr::copy_nonoverlapping(beside.as_ptr(), data, byte_len) };
            self.push_queued(buffer, offset, arena, (from - start) as u64, len);
            if adaptive {
                self.overlap_predictor.observe(rel_from, byte_len);
            }
            return Ok(());
        }
        take(from, data, byte_len);
        self.push_queued(buffer, offset, arena, (from - start) as u64, len);
        if adaptive {
            self.overlap_predictor.observe(rel_from, byte_len);
        }
        Ok(())
    }
}

/// No upload memory could be made for a range of the heap: it did not go
/// up (said once).
fn no_upload_memory() {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::warn!("the fed graphics heap: no upload memory; a range did not go up (said once)"));
}

/// The fed heap `shadow` (`Shadow::fed`) is made: it is registered, and its
/// whole range goes up from title memory, under the feed's lock (an
/// announcement is then either before it, and inside it, or after it, and
/// queued). Its upload memory is made first with no lock held
/// ([`Feed`]); the lock is then taken again, and if another fill came first
/// what was made is dropped with the lock let go. False if no upload memory
/// could be had for it (the heap is then not fed), or if another fill came
/// first.
pub(crate) fn fill(shadow: &Arc<Shadow>) -> bool {
    let (start, len) = shadow.span();
    let (start, end) = (start as usize, (start + len) as usize);
    let mut made: Option<Made> = None;
    loop {
        let mut feed = feed();
        if feed.heap.is_some() {
            drop(feed);
            drop(made);
            return false;
        }
        #[cfg(feature = "diagnostics")]
        if check_on() {
            feed.model = Some(vec![0; end - start]);
        }
        if let Err(want) = feed.queue(start, start, end, &mut made) {
            #[cfg(feature = "diagnostics")]
            {
                feed.model = None;
            }
            drop(feed);
            drop(made.take());
            match want.make() {
                Some(m) => {
                    made = Some(m);
                    continue;
                }
                None => {
                    no_upload_memory();
                    return false;
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        if check_on() {
            tracing::debug!(
                "the fed graphics heap's check (LARP_HEAP_CHECK=1): title memory against what went up, at each flip and at \
                 each list's submission over the ranges its binds read"
            );
        }
        feed.heap = Some(Heap { start, end, shadow: shadow.clone() });
        // (Before the range: a caller that finds the range finds the copy.)
        let _ = FED.set(shadow.clone());
        RANGE[0].store(start as u64, Ordering::Release);
        RANGE[1].store(end as u64, Ordering::Release);
        drop(feed);
        drop(made);
        tracing::info!(
            "the title's graphics heap {start:#x}+{len:#x}: one buffer in the card's memory, fed from title memory at the \
             title's announcements through the copy queue; nothing compared, nothing fetched back, no guards"
        );
        return true;
    }
}

/// The fed heap, if it holds title memory `[start, start + len)`: another
/// title buffer inside the heap's shares its copy. Lock-free via [`FED`] and
/// [`RANGE`] (set once in [`fill`] before [`RANGE`] is published).
pub(crate) fn holding(start: u64, len: u64) -> Option<Arc<Shadow>> {
    holds(start, len).then(|| FED.get().cloned()).flatten()
}

/// Whether title memory `[at, at + len)` lies in the fed heap (two loads).
pub(crate) fn holds(at: u64, len: u64) -> bool {
    let end = RANGE[1].load(Ordering::Acquire);
    end != 0 && at >= RANGE[0].load(Ordering::Acquire) && at.saturating_add(len) <= end
}

/// The fed heap's copy once its card buffer is made, with no lock: it is
/// made once and never let go (the feed holds it for the run), so what
/// is made on its buffer or answers with it needs no count of its own.
static FED: OnceLock<Arc<Shadow>> = OnceLock::new();

/// [`FED`], if title memory `[at, at + len)` lies in the fed heap.
pub(crate) fn copy_holding(at: u64, len: u64) -> Option<&'static Arc<Shadow>> {
    if !holds(at, len) {
        return None;
    }
    FED.get()
}

/// The card buffer, with the title range it is of (start, bytes), once it
/// is made. Lock-free: `fill` initializes [`FED`] and `RANGE[0]` before
/// releasing `RANGE[1]`.
pub(crate) fn card_buffer() -> Option<(ID3D12Resource, u64, u64)> {
    let end = RANGE[1].load(Ordering::Acquire);
    if end == 0 {
        return None;
    }
    let start = RANGE[0].load(Ordering::Acquire);
    let fed = FED.get()?;
    Some((fed.buffer.clone(), start, end - start))
}

const OUTSIDE_INLINE: usize = 4;

/// Stack-first storage for the disjoint pieces returned by [`outside`].
/// `cards_own` holds only frame heaps 4 and 5 (typically 2–4 ranges), so
/// announcements never heap-allocate under `FEED`.
struct OutsidePieces {
    inline: [(usize, usize); OUTSIDE_INLINE],
    inline_len: usize,
    spilled: Vec<(usize, usize)>,
}

impl OutsidePieces {
    #[inline]
    fn new() -> Self {
        Self { inline: [(0, 0); OUTSIDE_INLINE], inline_len: 0, spilled: Vec::new() }
    }

    #[inline]
    fn push(&mut self, piece: (usize, usize)) {
        if self.inline_len < OUTSIDE_INLINE {
            self.inline[self.inline_len] = piece;
            self.inline_len += 1;
        } else {
            self.spilled.push(piece);
        }
    }

    #[cfg(any(feature = "diagnostics", test))]
    fn iter(&self) -> impl Iterator<Item = &(usize, usize)> {
        self.inline[..self.inline_len].iter().chain(self.spilled.iter())
    }
}

struct OutsideIntoIter {
    inline: [(usize, usize); OUTSIDE_INLINE],
    inline_idx: usize,
    inline_len: usize,
    spilled: std::vec::IntoIter<(usize, usize)>,
}

impl Iterator for OutsideIntoIter {
    type Item = (usize, usize);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.inline_idx < self.inline_len {
            let item = self.inline[self.inline_idx];
            self.inline_idx += 1;
            Some(item)
        } else {
            self.spilled.next()
        }
    }
}

impl IntoIterator for OutsidePieces {
    type Item = (usize, usize);
    type IntoIter = OutsideIntoIter;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        OutsideIntoIter {
            inline: self.inline,
            inline_idx: 0,
            inline_len: self.inline_len,
            spilled: self.spilled.into_iter(),
        }
    }
}

/// `[from, to)` without the ranges in `skip` (sorted and apart), in order.
fn outside(from: usize, to: usize, skip: &[(usize, usize)]) -> OutsidePieces {
    let mut out = OutsidePieces::new();
    if from >= to {
        return out;
    }
    if skip.is_empty() || to <= skip[0].0 || from >= skip[skip.len() - 1].1 {
        out.push((from, to));
        return out;
    }
    let mut at = from;
    for &(a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
        if at >= to {
            break;
        }
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// These bytes of title memory, `[address, address + len)`, are final now
/// (`event`: what the title's announcement was). Cut to the heap's range:
/// their copy into the card buffer is queued, with the bytes as they are
/// now, ahead of the next host submission; what lies in the card's own
/// ranges ([`cards_own`]) is refused (counted). Before the card buffer is
/// made they are dropped (counted): its first fill carries them. Called
/// from any title thread.
///
/// Where a range needs upload memory not yet made, the feed's lock is let
/// go while it is made ([`Feed`]) and the announcement goes on from that
/// range with the lock taken again, the ranges worked out again with the
/// card's own ranges as they are then. Each range's bytes are taken and
/// its copy queued in one section of the lock, so a later copy of the same
/// bytes holds later bytes.
pub fn written(address: usize, len: usize, event: Event) {
    if len == 0 || !on() {
        return;
    }
    let end = address.saturating_add(len);
    // Outside the heap, once its range is known: no lock.
    let (start, stop) = (RANGE[0].load(Ordering::Acquire) as usize, RANGE[1].load(Ordering::Acquire) as usize);
    if stop != 0 && (address >= stop || end <= start) {
        return;
    }
    // Where the bytes not yet queued begin, and upload memory made for the
    // range there.
    let mut at = address;
    let mut made: Option<Made> = None;
    // Whether this announcement is counted among those refused in part.
    let mut refused = false;
    loop {
        let mut feed = feed();
        let held = std::time::Instant::now();
        let Some(heap) = &feed.heap else {
            drop(feed);
            drop(made);
            count(DROPPED, 1);
            count(DROPPED + 1, len as u64);
            return;
        };
        let (start, from, to) = (heap.start, at.max(heap.start), end.min(heap.end));
        // The range that wants upload memory, and where it begins.
        let mut wanted: Option<(Want, usize)> = None;
        if from < to {
            let pieces = outside(from, to, &feed.cards_own);
            let mut kept = 0;
            for (a, b) in pieces {
                match feed.queue(start, a, b, &mut made) {
                    Ok(()) => {
                        kept += b - a;
                        count(2 * event as usize, 1);
                        count(2 * event as usize + 1, (b - a) as u64);
                        // With the check: the differing runs this covers are stated.
                        #[cfg(feature = "diagnostics")]
                        if let Feed { follow, model: Some(model), .. } = &mut *feed {
                            follow.stated(a, b, event, model, start);
                        }
                    }
                    Err(want) => {
                        wanted = Some((want, a));
                        break;
                    }
                }
            }
            // The card's own bytes passed over in this section.
            let passed = wanted.as_ref().map_or(to, |w| w.1) - from;
            if kept < passed {
                if !refused {
                    count(REFUSED, 1);
                    refused = true;
                }
                count(REFUSED + 1, (passed - kept) as u64);
            }
        }
        drop(feed);
        count(HELD_US, held.elapsed().as_micros() as u64);
        // Made for a range that came out otherwise: dropped unlocked.
        drop(made.take());
        let Some((want, a)) = wanted else { return };
        match want.make() {
            Some(m) => made = Some(m),
            None => {
                no_upload_memory();
                return;
            }
        }
        at = a;
    }
}

/// The layer itself wrote title memory `[at, at + len)` on the CPU (a value
/// a title list writes when it has run, what a card wrote put back, a title
/// copy carried out in memory: `crate::watch::our_write`,
/// `crate::queue::Written`): what of it lies in the fed heap goes up to the
/// card buffer as an announcement does, since title memory is the truth of
/// every byte the CPU writes there.
pub(crate) fn layer_wrote(at: usize, len: usize) {
    let (start, end) = (RANGE[0].load(Ordering::Acquire) as usize, RANGE[1].load(Ordering::Acquire) as usize);
    if end != 0 && at < end && at.saturating_add(len) > start {
        written(at, len, Event::Layer);
    }
}

/// The set of title address ranges `[from, to)` the card alone writes (the
/// title's frame heaps 4 and 5) is now `ranges`: what an announcement holds
/// there is refused ([`written`]). The hooks tell it at each frame flip.
pub fn cards_own(ranges: &[(usize, usize)]) {
    let mut own: Vec<(usize, usize)> = ranges.iter().copied().filter(|&(a, b)| a < b).collect();
    own.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(own.len());
    for (a, b) in own {
        match joined.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => joined.push((a, b)),
        }
    }
    feed().cards_own = joined;
}

/// The heap's named parts are now `named` (the title's frame heaps' buffers
/// and pools, as the hooks know them): the check reports the bytes that
/// differ by them. The hooks tell it at each frame flip.
pub fn regions(named: &[Region]) {
    #[cfg(feature = "diagnostics")]
    if check_on() {
        let mut feed = feed();
        if feed.regions.len() != named.len() || feed.regions.iter().zip(named).any(|(a, b)| (a.from, a.to) != (b.from, b.to)) {
            feed.regions = named.to_vec();
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = named;
}

/// The title's frame heaps flipped (after the flip's own [`written`]
/// calls): with the check, title memory is compared with what went up, the
/// flip is counted ([`FLIPS`]), and the differing ranges of lists' reads
/// that are followed far enough are settled ([`Follow::flipped`]).
pub fn flipped() {
    #[cfg(feature = "diagnostics")]
    crate::passrec::flip();
    #[cfg(feature = "diagnostics")]
    if check_on() && on() {
        check();
        let flips = FLIPS.fetch_add(1, Ordering::Relaxed) + 1;
        let lines = feed().follow.flipped(flips);
        for line in lines {
            tracing::debug!("{line}");
        }
    }
}

/// The check's counts since the last report: flips checked, bytes that
/// differed, the 4 KiB pages they lay in, and of the bytes those in the
/// card's own ranges.
#[cfg(feature = "diagnostics")]
static CHECKED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// At a flip, with the check: title memory over the heap's range but the
/// transient pool against the model, under the feed's lock (no announcement
/// changes either meanwhile). One line when something differs: the bytes,
/// the 4 KiB pages they lie in, those in the card's own ranges, and the
/// first sixteen differing bytes with what went up and what is there now.
#[cfg(feature = "diagnostics")]
fn check() {
    const CHUNK: usize = 1 << 20;
    let feed = feed();
    let (Some(heap), Some(model)) = (&feed.heap, &feed.model) else { return };
    let transient = (TRANSIENT[0].load(Ordering::Relaxed) as usize, TRANSIENT[1].load(Ordering::Relaxed) as usize);
    // Not before the transient pool is known: its pages would be compared.
    if transient.0 >= transient.1 {
        return;
    }
    let skip = [transient];
    // The bytes that differ, by named part; the last count is of those in
    // none.
    let mut by_part = vec![0u64; feed.regions.len() + 1];
    let own = |at: usize| {
        let i = feed.cards_own.partition_point(|&(_, b)| b <= at);
        feed.cards_own.get(i).is_some_and(|&(a, _)| a <= at)
    };
    let mut now = vec![0u8; CHUNK];
    let (mut bytes, mut pages, mut in_own, mut unread) = (0u64, 0u64, 0u64, 0u64);
    let mut last_page = usize::MAX;
    // The first differing bytes: the address, what went up, what title
    // memory holds.
    let mut first: Vec<(usize, u8, u8)> = Vec::new();
    for (a, b) in outside(heap.start, heap.end, &skip) {
        let mut at = a;
        while at < b {
            let n = (b - at).min(CHUNK);
            let now = &mut now[..n];
            if !crate::safecopy::copy_known(at as *const u8, now.as_mut_ptr(), n) && !crate::host::read_title(at as *const u8, now) {
                unread += n as u64;
                at += n;
                continue;
            }
            let was = &model[at - heap.start..at - heap.start + n];
            if now != was {
                for (i, (&is, &went)) in now.iter().zip(was).enumerate().filter(|(_, (x, y))| x != y) {
                    let address = at + i;
                    bytes += 1;
                    if address >> 12 != last_page {
                        last_page = address >> 12;
                        pages += 1;
                    }
                    in_own += u64::from(own(address));
                    let part = feed.regions.iter().position(|r| (r.from..r.to).contains(&address));
                    by_part[part.unwrap_or(feed.regions.len())] += 1;
                    if first.len() < 16 {
                        first.push((address, went, is));
                    }
                }
            }
            at += n;
        }
    }
    let parts: Vec<String> = by_part
        .iter()
        .enumerate()
        .filter(|(_, n)| **n > 0)
        .map(|(i, n)| format!("{} {n}", feed.regions.get(i).map_or("elsewhere in the heap", |r| r.name)))
        .collect();
    drop(feed);
    for (c, v) in CHECKED.iter().zip([1, bytes, pages, in_own]) {
        c.fetch_add(v, Ordering::Relaxed);
    }
    if bytes > 0 || unread > 0 {
        let first: Vec<String> = first.iter().map(|(a, went, is)| format!("{a:#x} {went:02x}>{is:02x}")).collect();
        tracing::debug!(
            "the fed graphics heap at the flip: {bytes} bytes of title memory differ from what went up, in {pages} pages \
             of 4 KiB, {in_own} of them in the card's own ranges; by part: {}; the first (address, the byte that went \
             up > the byte there now) {}; {unread} bytes could not be read",
            parts.join(", "),
            first.join(", ")
        );
    }
}

/// The frame heaps' flips since the check began ([`flipped`]): the clock
/// the check measures lists and announcements by. The title records the
/// lists of frame k between the flip that begins k and the next one, and
/// states frame k's frame-heap bytes final at its write-back job (after
/// the first flip) and at the next flip's ranges.
#[cfg(feature = "diagnostics")]
static FLIPS: AtomicU64 = AtomicU64::new(0);

/// A program whose bind asked for a range: its stage and the first 8 bytes
/// of its hash, as other lines print programs.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Program {
    stage: &'static str,
    hash: u64,
}

#[cfg(feature = "diagnostics")]
fn program_words(program: Option<Program>) -> String {
    match program {
        Some(p) => format!("{} {:016x}", p.stage, p.hash),
        None => "no program (a bind outside a stage's roots and tables)".to_owned(),
    }
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// With the check: the program whose stage this thread binds
    /// ([`Binding`]).
    static PROGRAM: std::cell::Cell<Option<Program>> = const { std::cell::Cell::new(None) };
    /// With the check: the submission this thread prepares: its host
    /// queue ([`Submitting`], `usize::MAX` none), and whether its lists are
    /// a part a queue held behind a wait and released ([`Released`]).
    static SUBMITTING: std::cell::Cell<(usize, bool)> = const { std::cell::Cell::new((usize::MAX, false)) };
}

/// With the check, while a stage of a draw or dispatch is bound
/// (`crate::draw`, `State::bind`): the asks of the fed heap this thread
/// makes meanwhile are that stage's program's. Nothing without the check.
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Binding(Option<Option<Program>>);

#[cfg(feature = "diagnostics")]
impl Binding {
    /// The stage `stage` of the program whose hash is `hash` (as logged).
    pub(crate) fn stage(stage: &'static str, hash: &str) -> Binding {
        if !check_on() {
            return Binding(None);
        }
        let hash = hash.get(..16).and_then(|h| u64::from_str_radix(h, 16).ok()).unwrap_or(0);
        Binding(Some(PROGRAM.replace(Some(Program { stage, hash }))))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Binding {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            PROGRAM.set(before);
        }
    }
}

/// With the check, while `Host::submit` prepares a submission on this
/// thread: the host queue its lists go to (`crate::queues`).
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Submitting(Option<usize>);

#[cfg(feature = "diagnostics")]
impl Submitting {
    pub(crate) fn to(queue: usize) -> Submitting {
        if !check_on() {
            return Submitting(None);
        }
        let (before, held) = SUBMITTING.get();
        SUBMITTING.set((queue, held));
        Submitting(Some(before))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Submitting {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            SUBMITTING.set((before, SUBMITTING.get().1));
        }
    }
}

/// With the check, while a part a queue held behind a wait is submitted
/// (`crate::queue::release_held`): its lists are such a part.
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Released(Option<bool>);

#[cfg(feature = "diagnostics")]
impl Released {
    pub(crate) fn part() -> Released {
        if !check_on() {
            return Released(None);
        }
        let (queue, before) = SUBMITTING.get();
        SUBMITTING.set((queue, true));
        Released(Some(before))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Released {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            SUBMITTING.set((SUBMITTING.get().0, before));
        }
    }
}

/// Who asked for a range: the bind's kind (`crate::askwhy`), and the
/// program whose bind it was.
#[cfg(feature = "diagnostics")]
type Asker = (&'static str, Option<Program>);

/// With the check: the ranges of the fed heap a list's binds read (each
/// ask of the fed heap's copy, `Shadow::refresh`), each once, compared with
/// the model at the list's submission ([`Reads::check`]). Left out: asks
/// that declare no size, asks of what the card writes (unordered views, a
/// copy's destination), asks spanning a whole copy, and asks of more than
/// [`reads::WIDEST`] bytes (a view of a pool, a frame heap or the heap
/// itself that its stage reads a part of by an index: most of it is other
/// lists' memory, some still being written), each counted. A range asked
/// for twice in a list is its first asker's.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
pub(crate) struct Reads {
    /// The first address, the bytes, and who asked.
    ranges: Vec<(u64, u64, Asker)>,
    seen: std::collections::HashSet<(u64, u64)>,
    /// [`FLIPS`] when the first range was noted: the frame the list's
    /// binds were recorded in.
    recorded: u64,
}

/// The reads' counts since the last report: ranges compared and their
/// bytes; ranges that differed, their differing bytes, and of the ranges
/// those in the transient pool; asks left out for no size, for their kind;
/// ranges cut for the card's own memory; ranges that could not be read;
/// asks left out for their width.
#[cfg(feature = "diagnostics")]
static READS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
#[cfg(feature = "diagnostics")]
mod reads {
    pub(super) const RANGES: usize = 0;
    pub(super) const BYTES: usize = 1;
    pub(super) const DIFFER: usize = 2;
    pub(super) const DIFFER_BYTES: usize = 3;
    pub(super) const DIFFER_TRANSIENT: usize = 4;
    pub(super) const NO_SIZE: usize = 5;
    pub(super) const KIND: usize = 6;
    pub(super) const OWN: usize = 7;
    pub(super) const UNREAD: usize = 8;
    pub(super) const WIDE: usize = 9;
    /// The bytes of the widest ask compared.
    pub(super) const WIDEST: u64 = 1 << 20;
    /// The differing ranges said in full between two reports, at most:
    /// this many for each part of the heap, none of them said before (the
    /// ranges of a run's start do not use up the world's).
    pub(super) const SAID_MOST: u32 = 8;
    /// And in a whole run, at most: each differing range is looked for
    /// among those said.
    pub(super) const SAID_IN_ALL: usize = 1024;
    /// The readers the report names, the most differing ranges first.
    pub(super) const READERS_SAID: usize = 16;
}

/// The list being submitted, for the check ([`Reads::check`]): its host
/// queue (`usize::MAX`: not known), whether it is a part a queue held and
/// released, its submission's number (`crate::host::started`), and
/// [`FLIPS`] when its binds were recorded.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct Sent {
    queue: usize,
    held: bool,
    number: u64,
    recorded: u64,
}

/// A reader of a differing range in the tally: who asked, the heap's part,
/// the host queue, whether the list was a released part, and whether it was
/// submitted after a flip that followed the recording of its binds.
#[cfg(feature = "diagnostics")]
type ReaderKey = (Asker, &'static str, usize, bool, bool);

/// The differing ranges and their differing bytes since the last report, by
/// reader.
#[cfg(feature = "diagnostics")]
static READS_BY: Mutex<Vec<(ReaderKey, (u64, u64))>> = Mutex::new(Vec::new());

/// The differing ranges said in full so far (their first address and
/// bytes), and how many of each part of the heap since the last report
/// ([`reads::SAID_MOST`]).
#[cfg(feature = "diagnostics")]
type Said = (Vec<(usize, usize)>, Vec<(&'static str, u32)>);
#[cfg(feature = "diagnostics")]
static READS_SAID: Mutex<Said> = Mutex::new((Vec::new(), Vec::new()));

/// Whether the differing range `[a, b)` in `part` is to be said in full:
/// not said before, and its part's count not full.
#[cfg(feature = "diagnostics")]
fn say(a: usize, b: usize, part: &'static str) -> bool {
    let mut said = READS_SAID.lock().unwrap_or_else(|e| e.into_inner());
    let (ranges, parts) = &mut *said;
    if ranges.len() >= reads::SAID_IN_ALL || ranges.contains(&(a, b - a)) {
        return false;
    }
    let at = match parts.iter().position(|(p, _)| *p == part) {
        Some(at) => at,
        None => {
            parts.push((part, 0));
            parts.len() - 1
        }
    };
    if parts[at].1 >= reads::SAID_MOST {
        return false;
    }
    parts[at].1 += 1;
    ranges.push((a, b - a));
    true
}

#[cfg(feature = "diagnostics")]
impl Reads {
    /// A bind asks for `len` bytes at title address `address` of the fed
    /// heap (cut to the heap's end), by `ask`, for the program this thread
    /// binds ([`Binding`]).
    pub(crate) fn note(&mut self, address: u64, len: u64, ask: crate::askwhy::Ask) {
        use crate::askwhy::Who;
        if matches!(ask.who(), Who::RootUav | Who::TableUav | Who::CopyDest | Who::HeapViews | Who::RtWhole) {
            READS[reads::KIND].fetch_add(1, Ordering::Relaxed);
            return;
        }
        let Some(declared) = ask.declared() else {
            READS[reads::NO_SIZE].fetch_add(1, Ordering::Relaxed);
            return;
        };
        let len = len.min(declared);
        if len > reads::WIDEST {
            READS[reads::WIDE].fetch_add(1, Ordering::Relaxed);
            return;
        }
        if len != 0 && self.seen.insert((address, len)) {
            if self.ranges.is_empty() {
                self.recorded = FLIPS.load(Ordering::Relaxed);
            }
            self.ranges.push((address, len, (ask.who_words(), PROGRAM.get())));
        }
    }

    /// At the list's submission, before the copies queued are sent: each
    /// range's bytes in title memory against the model, the submission
    /// as this thread prepares it ([`Submitting`], [`Released`]).
    pub(crate) fn check(&mut self) {
        if !self.ranges.is_empty() {
            let (queue, held) = SUBMITTING.get();
            compare(&self.ranges, Sent { queue, held, number: crate::host::started(), recorded: self.recorded });
        }
        self.ranges.clear();
        self.seen.clear();
    }

    /// At the list's reset.
    pub(crate) fn reuse(&mut self) {
        use crate::host::Reuse;
        self.ranges.reuse();
        self.seen.reuse();
    }
}

/// Differing bytes less than this far apart are one run.
#[cfg(feature = "diagnostics")]
const RUN_GAP: usize = 16;
/// The runs of a differing range said and followed, at most: its first.
#[cfg(feature = "diagnostics")]
const RUNS: usize = 8;
/// The bytes of title memory kept from a run's start at the submission,
/// against which an announcement's are held ([`Stated::same`]).
#[cfg(feature = "diagnostics")]
const SAMPLE: usize = 16;
/// The flips after a submission over which its differing ranges are
/// followed: as many as a frame heap has buffers at most, so a range of a
/// frame heap is not followed into its buffer's next frame.
#[cfg(feature = "diagnostics")]
const FOLLOW_FLIPS: u64 = 3;
/// The differing ranges followed at once, at most; more are counted.
#[cfg(feature = "diagnostics")]
const FOLLOW_MOST: usize = 4096;

/// An announcement ([`written`]) that covered the first byte of a run of
/// differing bytes after the list's submission.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct Stated {
    event: Event,
    /// Whether the list's flight had landed (`crate::host::finished`).
    landed: bool,
    /// Flips between the submission and the announcement.
    flips: u64,
    /// Whether the announcement carried, from the run's start, the bytes
    /// title memory held at the submission: the bytes the list was sent
    /// beside are the ones the title stated final then.
    same: bool,
}

/// A run of differing bytes of a followed range: title memory `[from, to)`,
/// the first [`SAMPLE`] bytes from `from` at the submission (`n` of them),
/// and the first announcement that covered `from`.
#[cfg(feature = "diagnostics")]
struct Run {
    from: usize,
    to: usize,
    now: [u8; SAMPLE],
    n: u8,
    stated: Option<Stated>,
}

/// A differing range of a list's reads, followed from the list's
/// submission until each of its runs is stated or [`FOLLOW_FLIPS`] flips
/// have passed.
#[cfg(feature = "diagnostics")]
struct Followed {
    /// Its number in the lines.
    id: u64,
    /// Whether the range was said in full: its outcome is said too.
    said: bool,
    /// Title memory `[at, at + len)`, in the heap's part `part`.
    at: usize,
    len: usize,
    part: &'static str,
    asker: Asker,
    sent: Sent,
    /// [`FLIPS`] at the submission.
    flip: u64,
    runs: Vec<Run>,
    /// The range's runs beyond those followed.
    more: u32,
}

#[cfg(feature = "diagnostics")]
impl Followed {
    /// The line said when a range said in full is settled.
    fn line(&self) -> String {
        let stated = self.runs.iter().filter(|r| r.stated.is_some()).count();
        let runs: Vec<String> = self
            .runs
            .iter()
            .map(|r| {
                let place = format!("+{:#x} ({} bytes)", r.from - self.at, r.to - r.from);
                match r.stated {
                    None => format!("{place}: not stated"),
                    Some(s) => format!(
                        "{place}: {} {} {} flips after the submission, {} bytes",
                        s.event.words(),
                        if s.landed { "after its flight landed," } else { "before its flight landed," },
                        s.flips,
                        if s.same { "the same" } else { "other" },
                    ),
                }
            })
            .collect();
        format!(
            "the fed graphics heap's range {} ({:#x} bytes at {:#x} in {}, read by a {} of {}, submission {}) followed to the \
             title's statements: {stated} of its first {} runs of differing bytes (of {}) stated by the flip {FOLLOW_FLIPS} \
             after the submission: {}",
            self.id,
            self.len,
            self.at,
            self.part,
            self.asker.0,
            program_words(self.asker.1),
            self.sent.number,
            self.runs.len(),
            self.runs.len() + self.more as usize,
            runs.join(", "),
        )
    }
}

/// The outcome of a settled range, by its first run: stated before the
/// list's flight landed (the same bytes, other bytes), after it landed and
/// before the next flip (same, other), by flip [`FOLLOW_FLIPS`] (same,
/// other), or not by then.
#[cfg(feature = "diagnostics")]
const OUTCOMES: usize = 7;

#[cfg(feature = "diagnostics")]
fn outcome(stated: Option<Stated>) -> usize {
    match stated {
        Some(s) if !s.landed => usize::from(!s.same),
        Some(s) if s.flips == 0 => 2 + usize::from(!s.same),
        Some(s) => 4 + usize::from(!s.same),
        None => 6,
    }
}

/// The ranges settled since the last report, by the heap's part, whether
/// the list was submitted after a flip that followed its recording, and
/// whether it was a released part ([`outcome`]); and the differing ranges
/// not followed ([`FOLLOW_MOST`]).
#[cfg(feature = "diagnostics")]
type OutcomeKey = (&'static str, bool, bool);
#[cfg(feature = "diagnostics")]
static SETTLED: Mutex<Vec<(OutcomeKey, [u64; OUTCOMES])>> = Mutex::new(Vec::new());
#[cfg(feature = "diagnostics")]
static UNFOLLOWED: AtomicU64 = AtomicU64::new(0);

/// The differing ranges being followed, under the feed's lock: a range is
/// added at its list's submission ([`compare`]), every announcement queued
/// marks the runs whose first byte it covers ([`Follow::stated`]), and at
/// each flip the ranges whose runs are all stated, or whose
/// [`FOLLOW_FLIPS`] flips have passed, are settled ([`Follow::flipped`]).
#[cfg(feature = "diagnostics")]
struct Follow {
    ranges: Vec<Followed>,
    /// Each followed run's first byte, its range's place in `ranges` and
    /// its place in that range's runs; sorted by the first byte when
    /// `sorted`.
    index: Vec<(usize, u32, u8)>,
    sorted: bool,
    next: u64,
}

#[cfg(feature = "diagnostics")]
impl Follow {
    const fn new() -> Follow {
        Follow { ranges: Vec::new(), index: Vec::new(), sorted: true, next: 0 }
    }

    /// A differing range `[at, at + now.len())` of a list's reads at its
    /// submission: `runs` its first runs of differing bytes (offsets from
    /// `at`), `more` the others, `now` title memory over it. Its number,
    /// unless [`FOLLOW_MOST`] are followed already.
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        at: usize,
        now: &[u8],
        part: &'static str,
        asker: Asker,
        sent: Sent,
        runs: &[(usize, usize)],
        more: u32,
        said: bool,
    ) -> Option<u64> {
        if self.ranges.len() >= FOLLOW_MOST {
            UNFOLLOWED.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let id = self.next;
        self.next += 1;
        let place = self.ranges.len() as u32;
        let index = &mut self.index;
        let runs = runs
            .iter()
            .enumerate()
            .map(|(k, &(from, to))| {
                let n = SAMPLE.min(now.len() - from);
                let mut sample = [0; SAMPLE];
                sample[..n].copy_from_slice(&now[from..from + n]);
                index.push((at + from, place, k as u8));
                Run { from: at + from, to: at + to, now: sample, n: n as u8, stated: None }
            })
            .collect();
        self.sorted = false;
        self.ranges.push(Followed {
            id,
            said,
            at,
            len: now.len(),
            part,
            asker,
            sent,
            flip: FLIPS.load(Ordering::Relaxed),
            runs,
            more,
        });
        Some(id)
    }

    /// An announcement `event` of `[from, to)` was queued, its bytes now in
    /// `model` (the heap's from `start`): each followed run whose first
    /// byte it covers and that nothing stated yet is stated by it.
    fn stated(&mut self, from: usize, to: usize, event: Event, model: &[u8], start: usize) {
        if self.index.is_empty() {
            return;
        }
        if !self.sorted {
            self.index.sort_unstable_by_key(|r| r.0);
            self.sorted = true;
        }
        let Follow { ranges, index, .. } = self;
        let (flips, finished) = (FLIPS.load(Ordering::Relaxed), crate::host::finished());
        let first = index.partition_point(|r| r.0 < from);
        for &(at, place, k) in index[first..].iter().take_while(|r| r.0 < to) {
            let range = &mut ranges[place as usize];
            let run = &mut range.runs[usize::from(k)];
            if run.stated.is_some() {
                continue;
            }
            let n = usize::from(run.n).min(to - at);
            run.stated = Some(Stated {
                event,
                landed: finished >= range.sent.number,
                flips: flips.saturating_sub(range.flip),
                same: model[at - start..at - start + n] == run.now[..n],
            });
        }
    }

    /// Flip `now` ([`FLIPS`]): the ranges whose runs are all stated, or
    /// whose [`FOLLOW_FLIPS`] flips have passed, are settled and counted;
    /// the lines of those said in full come back.
    fn flipped(&mut self, now: u64) -> Vec<String> {
        let mut lines = Vec::new();
        let before = self.ranges.len();
        let mut settled = SETTLED.lock().unwrap_or_else(|e| e.into_inner());
        self.ranges.retain(|r| {
            if now < r.flip + FOLLOW_FLIPS && r.runs.iter().any(|run| run.stated.is_none()) {
                return true;
            }
            let key = (r.part, r.flip > r.sent.recorded, r.sent.held);
            let at = match settled.iter().position(|(k, _)| *k == key) {
                Some(at) => at,
                None => {
                    settled.push((key, [0; OUTCOMES]));
                    settled.len() - 1
                }
            };
            settled[at].1[outcome(r.runs.first().and_then(|run| run.stated))] += 1;
            if r.said {
                lines.push(r.line());
            }
            false
        });
        if self.ranges.len() != before {
            self.index.clear();
            for (place, r) in self.ranges.iter().enumerate() {
                for (k, run) in r.runs.iter().enumerate() {
                    self.index.push((run.from, place as u32, k as u8));
                }
            }
            self.sorted = false;
        }
        lines
    }
}

/// The ranges a list being submitted reads in the fed heap (the first
/// address, the bytes, who asked), outside the card's own: title memory now
/// against the model, under the feed's lock (every announcement so far is
/// in the model, and its copy goes ahead of the submission). A range that
/// differs is counted by its reader ([`ReaderKey`]), followed ([`Follow`]),
/// and the first [`reads::SAID_MOST`] apart ones of each part since the
/// last report are said with
/// the list's submission, the runs of differing bytes, and sixteen bytes of
/// both from the first that differs.
#[cfg(feature = "diagnostics")]
fn compare(ranges: &[(u64, u64, Asker)], sent: Sent) {
    let add = |at: usize, n: u64| {
        READS[at].fetch_add(n, Ordering::Relaxed);
    };
    let mut feed = feed();
    let Feed { heap, model, follow, cards_own, regions, .. } = &mut *feed;
    let (Some(heap), Some(model)) = (heap.as_ref(), model.as_ref()) else { return };
    let transient = (TRANSIENT[0].load(Ordering::Relaxed) as usize, TRANSIENT[1].load(Ordering::Relaxed) as usize);
    let late = FLIPS.load(Ordering::Relaxed).saturating_sub(sent.recorded);
    let mut now: Vec<u8> = Vec::new();
    for &(address, len, asker) in ranges {
        let (from, to) = ((address as usize).max(heap.start), (address.saturating_add(len) as usize).min(heap.end));
        if from >= to {
            continue;
        }
        let pieces = outside(from, to, cards_own.as_slice());
        if pieces.iter().map(|&(a, b)| b - a).sum::<usize>() < to - from {
            add(reads::OWN, 1);
        }
        for (a, b) in pieces {
            now.resize(b - a, 0);
            if !crate::safecopy::copy_known(a as *const u8, now.as_mut_ptr(), b - a) && !crate::host::read_title(a as *const u8, &mut now) {
                add(reads::UNREAD, 1);
                continue;
            }
            add(reads::RANGES, 1);
            add(reads::BYTES, (b - a) as u64);
            let went = &model[a - heap.start..b - heap.start];
            if now.as_slice() == went {
                continue;
            }
            // The differing bytes, and their runs (offsets from `a`): the
            // first [`RUNS`] kept, the others counted.
            let mut runs: Vec<(usize, usize)> = Vec::new();
            let (mut differing, mut more, mut end, mut kept) = (0u64, 0u32, None::<usize>, false);
            for (i, _) in now.iter().zip(went).enumerate().filter(|(_, (x, y))| x != y) {
                differing += 1;
                if end.is_some_and(|e| i < e + RUN_GAP) {
                    if kept && let Some(run) = runs.last_mut() {
                        run.1 = i + 1;
                    }
                } else {
                    kept = runs.len() < RUNS;
                    if kept {
                        runs.push((i, i + 1));
                    } else {
                        more += 1;
                    }
                }
                end = Some(i + 1);
            }
            let first = runs.first().map_or(0, |r| r.0);
            let in_transient = (transient.0..transient.1).contains(&a);
            let part = if in_transient {
                "the transient pool"
            } else {
                regions.iter().find(|r| (r.from..r.to).contains(&a)).map_or("elsewhere in the heap", |r| r.name)
            };
            add(reads::DIFFER, 1);
            add(reads::DIFFER_BYTES, differing);
            add(reads::DIFFER_TRANSIENT, u64::from(in_transient));
            {
                let key = (asker, part, sent.queue, sent.held, late > 0);
                let mut by = READS_BY.lock().unwrap_or_else(|e| e.into_inner());
                match by.iter_mut().find(|(k, _)| *k == key) {
                    Some((_, n)) => {
                        n.0 += 1;
                        n.1 += differing;
                    }
                    None => by.push((key, (1, differing))),
                }
            }
            let said = say(a, b, part);
            let id = follow.add(a, &now, part, asker, sent, &runs, more, said);
            if said {
                let hex = |bytes: &[u8]| bytes[first..bytes.len().min(first + 16)].iter().map(|b| format!("{b:02x}")).collect::<String>();
                let places: Vec<String> = runs.iter().map(|&(x, y)| format!("+{x:#x} ({} bytes)", y - x)).collect();
                tracing::warn!(
                    "the fed graphics heap at a list's submission (frame {}, submission {} to the {} queue{}, {late} flips after \
                     its binds were recorded): the {:#x} bytes at {a:#x} in {part} that a {} of {} reads differ from what \
                     went up in {differing} bytes, in {} runs (bytes under {RUN_GAP} apart are one run), the first {}; at \
                     +{first:#x}: went up {}, there now {}; the ask was {len:#x} bytes at {address:#x}; {}",
                    crate::frame::current(),
                    sent.number,
                    queue_words(sent.queue),
                    if sent.held { ", a part held behind a wait and released" } else { "" },
                    b - a,
                    asker.0,
                    program_words(asker.1),
                    runs.len() + more as usize,
                    places.join(", "),
                    hex(went),
                    hex(&now),
                    match id {
                        Some(id) => format!("followed as range {id}"),
                        None => format!("not followed ({FOLLOW_MOST} are)"),
                    },
                );
            }
        }
    }
}

/// A host queue's name for the check's lines.
#[cfg(feature = "diagnostics")]
fn queue_words(queue: usize) -> &'static str {
    if queue == usize::MAX { "unknown" } else { crate::queues::name(queue) }
}

/// The diagnostics report's lines of the check ([`CHECKED`], [`READS`],
/// [`SETTLED`]), per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    if !check_on() {
        return;
    }
    let [flips, bytes, pages, own] = CHECKED.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::debug!(
        "the fed graphics heap's check per frame: {flips:.2} flips checked, {bytes:.0} bytes of title memory differing \
         from what went up, in {pages:.1} pages of 4 KiB, {own:.0} of the bytes in the card's own ranges"
    );
    let r = READS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    let mut by = std::mem::take(&mut *READS_BY.lock().unwrap_or_else(|e| e.into_inner()));
    by.sort_unstable_by_key(|&(_, (ranges, _))| std::cmp::Reverse(ranges));
    let (named, rest) = by.split_at(by.len().min(reads::READERS_SAID));
    let mut readers: Vec<String> = named
        .iter()
        .map(|&(((who, program), part, queue, held, late), (ranges, bytes))| {
            format!(
                "a {who} of {} in {part}, {} queue{}{}: {ranges} ({bytes} bytes)",
                program_words(program),
                queue_words(queue),
                if held { ", released parts" } else { "" },
                if late { ", submitted after a flip since their recording" } else { "" },
            )
        })
        .collect();
    if !rest.is_empty() {
        readers.push(format!(
            "{} other readers: {} ({} bytes)",
            rest.len(),
            rest.iter().map(|(_, (n, _))| n).sum::<u64>(),
            rest.iter().map(|(_, (_, b))| b).sum::<u64>()
        ));
    }
    tracing::debug!(
        "the fed graphics heap's reads at lists' submissions per frame: {:.1} ranges ({:.2} MB) of binds compared with \
         what went up, {:.2} differing ({:.1} bytes), {:.2} of them in the transient pool; not compared: {:.1} asks with \
         no size, {:.1} of what the card writes or of a whole copy, {:.1} wider than {} bytes, {:.2} ranges cut for the \
         card's own memory, {:.2} not readable; differing since the last line, by reader (ranges, not per frame): [{}]; \
         said in full since the start {} (at most {} apart ones of each part between two lines)",
        r[reads::RANGES],
        r[reads::BYTES] / 1e6,
        r[reads::DIFFER],
        r[reads::DIFFER_BYTES],
        r[reads::DIFFER_TRANSIENT],
        r[reads::NO_SIZE],
        r[reads::KIND],
        r[reads::WIDE],
        reads::WIDEST,
        r[reads::OWN],
        r[reads::UNREAD],
        readers.join(", "),
        READS_SAID.lock().unwrap_or_else(|e| e.into_inner()).0.len(),
        reads::SAID_MOST,
    );
    READS_SAID.lock().unwrap_or_else(|e| e.into_inner()).1.clear();
    let settled = std::mem::take(&mut *SETTLED.lock().unwrap_or_else(|e| e.into_inner()));
    let settled: Vec<String> = settled
        .iter()
        .map(|&((part, late, held), n)| {
            format!(
                "{part}, lists submitted {}{}: before their flights landed {}/{}, after and before the next flip {}/{}, by \
                 flip {FOLLOW_FLIPS} {}/{}, not stated {}",
                if late { "after a flip since their recording" } else { "in the frame they were recorded in" },
                if held { ", released parts" } else { "" },
                n[0],
                n[1],
                n[2],
                n[3],
                n[4],
                n[5],
                n[6],
            )
        })
        .collect();
    tracing::debug!(
        "the fed graphics heap's differing ranges settled since the last line (ranges, not per frame), by the first \
         announcement after the submission that covered the first byte of their first run of differing bytes, the \
         same/other bytes as title memory held there at the submission: [{}]; {} differing ranges not followed",
        settled.join("; "),
        UNFOLLOWED.swap(0, Ordering::Relaxed),
    );
}

/// For the frame line, when the heap is fed: per frame, the copies queued
/// and their megabytes by [`Event`], the ranges refused and dropped, and
/// the microseconds announcements held the feed's lock. (What the copy
/// queue was sent, and the submissions put behind it: `crate::host`
/// `copy_line`.)
pub(crate) fn line(frames: f64) {
    let c: [u64; 2 * EVENTS + 6] = std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    if !made() {
        return;
    }
    let n = |v: u64| v as f64 / frames;
    let mb = |v: u64| v as f64 / 1e6 / frames;
    let e = |event: Event| (n(c[2 * event as usize]), mb(c[2 * event as usize + 1]));
    let [w, f, r, k, t, m, p, i, l] = [
        Event::WriteBack,
        Event::Flip,
        Event::TransientRelease,
        Event::TransientKick,
        Event::TransientRetired,
        Event::Material,
        Event::RecordPool,
        Event::InstanceLists,
        Event::Layer,
    ]
    .map(e);
    tracing::debug!(
        "the fed graphics heap per frame: copies queued (MB) at cache write-backs {:.1} ({:.2}), the frame heaps' flip \
         {:.1} ({:.2}), transient releases {:.1} ({:.2}), transient kicks {:.1} ({:.2}), retired transient pages still held at an \
         enqueue {:.1} ({:.2}), the material constants {:.1} \
         ({:.2}), the record pool {:.1} ({:.2}), views' instance lists {:.1} ({:.2}), writes of ours {:.1} ({:.2}); ranges refused in the card's own \
         memory {:.2} ({:.3} MB), dropped before \
         the card buffer was made {:.2} ({:.3} MB); the feed's lock held by announcements {:.0} microseconds; reads of \
         title memory that faulted {:.2}",
        w.0,
        w.1,
        f.0,
        f.1,
        r.0,
        r.1,
        k.0,
        k.1,
        t.0,
        t.1,
        m.0,
        m.1,
        p.0,
        p.1,
        i.0,
        i.1,
        l.0,
        l.1,
        n(c[REFUSED]),
        mb(c[REFUSED + 1]),
        n(c[DROPPED]),
        mb(c[DROPPED + 1]),
        n(c[HELD_US]),
        n(c[FAULTED]),
    );
    lie_line(frames);
}

/// How the copies of the sends since the last line lie in the card buffer
/// ([`lie`]): sends, their copies; of the copies, sorted by where they go
/// in their send and each held against the furthest byte those before it
/// reach, those that begin before it, at it (and of these, those whose
/// upload piece also begins where that copy's ends), within [`LIE_NEAR`]
/// bytes behind it and those bytes, within [`LIE_CLOSE`] and those bytes,
/// and further.
static LIE: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const LIE_NEAR: u64 = 64;
const LIE_CLOSE: u64 = 4096;

/// Counts how the copies of one send lie in the card buffer ([`LIE`]), for
/// what fewer and larger copies could be: copies that touch are one copy
/// if their upload pieces touch as well; copies with a gap between are one
/// only by a copy that writes the gap too.
fn lie(queued: &[Queued]) {
    let mut order: Vec<&Queued> = queued.iter().collect();
    order.sort_unstable_by_key(|q| q.at);
    let mut counts = [0u64; 10];
    (counts[0], counts[1]) = (1, order.len() as u64);
    // The copy before that reaches furthest.
    let mut reach: Option<&Queued> = None;
    for q in order {
        if let Some(r) = reach {
            let end = r.at + r.len;
            match q.at.checked_sub(end) {
                None => counts[2] += 1,
                Some(0) => {
                    counts[3] += 1;
                    counts[4] += u64::from(q.buffer == r.buffer && q.offset == r.offset + r.len);
                }
                Some(gap) if gap <= LIE_NEAR => (counts[5], counts[6]) = (counts[5] + 1, counts[6] + gap),
                Some(gap) if gap <= LIE_CLOSE => (counts[7], counts[8]) = (counts[7] + 1, counts[8] + gap),
                Some(_) => counts[9] += 1,
            }
            if q.at + q.len <= end {
                continue;
            }
        }
        reach = Some(q);
    }
    for (sum, n) in LIE.iter().zip(counts) {
        sum.fetch_add(n, Ordering::Relaxed);
    }
}

/// Behind [`line`], where sends were counted ([`lie`]).
fn lie_line(frames: f64) {
    let c = LIE.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    if c[0] == 0.0 {
        return;
    }
    tracing::info!(
        "the fed graphics heap's copies by where they lie (LARP_CARD_TIMES), per frame: {:.1} sends of {:.1} copies; sorted by where they go in their send, each against the furthest byte those before it reach: {:.1} begin          before it, {:.1} at it ({:.1} of them with their upload pieces touching too), {:.1} within {LIE_NEAR} bytes          behind it ({:.0} bytes between), {:.1} within {LIE_CLOSE} ({:.1} KB between), {:.1} further; the first of          each send and those further make {:.1} blocks",
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
        c[6],
        c[7],
        c[8] / 1e3,
        c[9],
        c[0] + c[9],
    );
}

/// Whether copies wait for a submission ([`send`]).
pub(crate) fn queued() -> bool {
    QUEUED.load(Ordering::Acquire)
}

/// Invokes `on_taken(arena)` once per original staging cut represented by
/// `queued` (accounting for coalesced [`Queued::pieces`]).
fn take_queued_pieces<T>(
    queued: &[T],
    mut arena_and_pieces: impl FnMut(&T) -> (Option<usize>, u32),
    mut on_taken: impl FnMut(Option<usize>),
) {
    for q in queued {
        let (arena, pieces) = arena_and_pieces(q);
        for _ in 0..pieces {
            on_taken(arena);
        }
    }
}

/// Drains `pending_small` into `queued` (allocating upload memory unlocked if
/// needed) and returns `(queued, card_buffer)` for submission `number`.
fn drain_for_send(number: u64) -> Option<(Vec<Queued>, ID3D12Resource)> {
    if !coalesce_on() {
        // The original path never creates scratch or attempts staging
        // allocations on the submission thread.
        let mut guard = feed();
        return take_queued_locked(&mut guard, number);
    }
    let mut made: Option<Made> = None;
    let (mut guard, held) = loop {
        let mut guard = feed();
        // No pending snapshots: use the original direct drain path. In
        // particular do not start a timer/flush for sparse probe submissions.
        if crate::cpuflow::feed_adaptive() && made.is_none() && guard.pending_small.is_empty() {
            return take_queued_locked(&mut guard, number);
        }
        let held = std::time::Instant::now();
        let Err(want) = guard.flush_pending(&mut made) else {
            break (guard, held);
        };
        drop(guard);
        count(HELD_US, held.elapsed().as_micros() as u64);
        drop(made.take());
        if let Some(m) = want.make() {
            made = Some(m);
            continue;
        }
        no_upload_memory();
        // Preserve any remaining un-flushed `pending_small` / `scratch`
        // so the next submission retries them once upload memory frees
        // up instead of silently dropping part of the batch. Compact
        // `scratch` so bytes from already-flushed blocks do not pin
        // `SCRATCH_CAP` on subsequent small writes.
        let mut guard = feed();
        let held = std::time::Instant::now();
        if !guard.pending_small.is_empty() {
            let Feed { pending_small, scratch, .. } = &mut *guard;
            scratch.compact(pending_small);
        }
        break (guard, held);
    };
    let out = take_queued_locked(&mut guard, number);
    drop(guard);
    count(HELD_US, held.elapsed().as_micros() as u64);
    drop(made);
    out
}

fn take_queued_locked(guard: &mut Feed, number: u64) -> Option<(Vec<Queued>, ID3D12Resource)> {
    if crate::cpuflow::feed_adaptive() {
        guard.overlap_predictor.finish_submission(!guard.pending_small.is_empty());
    }
    QUEUED.store(!guard.pending_small.is_empty(), Ordering::Release);
    if guard.queued.is_empty() {
        return None;
    }
    let queued = std::mem::take(&mut guard.queued);
    take_queued_pieces(&queued, |q| (q.arena, q.pieces), |arena| guard.staging.taken(arena, number));
    guard.heap.as_ref().map(|h| (queued, h.shadow.buffer.clone()))
}

/// Drains queued fed-heap copies for submission `number` so `Host::submit`
/// can batch them with disjoint `small_send` copies in one `copy_send` call.
pub(crate) fn take_for_send(number: u64) -> Option<(Vec<Queued>, ID3D12Resource)> {
    let (queued, buffer) = drain_for_send(number)?;
    if crate::cardzones::times() {
        lie(&queued);
    }
    Some((queued, buffer))
}

/// Ahead of host submission `number`'s lists: every copy queued so far goes
/// to the copy queue (`Host::copy_send`), in the order queued, the staging
/// pieces taken by `number`. The submission's queue goes behind them where
/// its lists are sent (`Host::behind_copies`).
pub(crate) fn send(host: &crate::host::Host, number: u64) {
    let Some((queued, buffer)) = drain_for_send(number) else { return };
    if crate::cardzones::times() {
        lie(&queued);
    }
    // Borrow both destination (`&buffer`) and source (`&q.buffer`) via `CopyRef`
    // so `copy_send_refs` performs zero per-copy COM AddRef/Release traffic.
    let copies: Vec<CopyRef<'_>> = queued
        .iter()
        .map(|q| CopyRef {
            class: CopyClass::Heap,
            to: &buffer,
            from: &q.buffer,
            offset: q.offset,
            at: q.at,
            len: q.len,
        })
        .collect();
    host.copy_send_refs(number, &copies);
    // A buffer of its own is kept until this submission has finished (its
    // queue ran behind the copy); an arena's piece by its arena.
    for q in queued {
        if q.arena.is_none() {
            crate::host::retire(q.buffer);
        }
    }
}

#[cfg(test)]
mod coalesce_tests {
    use super::*;

    #[test]
    fn adaptive_probe_requires_substantial_overlap_and_resets_at_drain() {
        for (stride, expected) in [(0, true), (1024, true), (1536, true), (1537, false), (2048, false), (2112, false)] {
            let mut p = OverlapPredictor::new();
            for i in 0..OverlapPredictor::PROBE {
                assert!(!p.buffering());
                p.observe(u64::from(i) * stride, 2048);
            }
            assert_eq!(p.buffering(), expected, "stride {stride}");
            // A single weak overlap cannot switch the mode.
            p.observe(1 << 30, 2048);
            assert_eq!(p.buffering(), expected);
            p.finish_submission(false);
            assert!(!p.buffering());
            assert_eq!(p.seen, 0);
        }
        let mut p = OverlapPredictor::new();
        // Exactly 23 versus 24 substantial pairs in the 32-write probe.
        for hits in [23, 24] {
            p.finish_submission(false);
            for i in 0..32 {
                let at = if i <= hits { 0 } else { i * 8192 };
                p.observe(at, 2048);
            }
            assert_eq!(p.buffering(), hits == 24);
        }
        p.finish_submission(false);
        for _ in 0..32 {
            p.observe(0, 2048);
            p.observe(0, SMALL_MAX + 1);
        }
        assert!(!p.buffering(), "large writes break probe continuity");
        p.finish_submission(true);
        assert!(!p.buffering(), "failed drain must not enable buffering");
        p.finish_submission(false);
        assert!(!p.buffering());
        assert!(std::mem::size_of::<OverlapPredictor>() <= 32);
    }

    #[test]
    fn adaptive_exit_is_sticky_and_survives_failed_drain() {
        let mut p = OverlapPredictor::new();
        for i in 0..32 {
            p.observe(i * 1024, 2048);
        }
        assert!(p.buffering());
        for i in 0..7 {
            p.observe(1_000_000 + i * 8192, 2048);
            assert!(p.buffering());
        }
        // A hit interrupts the miss streak; a failed drain does not.
        p.observe(1_000_000 + 6 * 8192 + 1024, 2048);
        assert_eq!(p.misses, 0);
        for i in 0..8 {
            p.observe(2_000_000 + i * 8192, 2048);
            if i == 6 {
                p.finish_submission(true);
                assert!(p.buffering());
                assert_eq!(p.misses, 7);
            }
        }
        assert!(!p.buffering());
        assert_eq!(p.misses, 8);
        p.finish_submission(true);
        for _ in 0..64 {
            p.observe(0, 2048);
        }
        assert!(!p.buffering(), "failed drain or late overlap must not re-enable");
        p.finish_submission(false);
        assert_eq!(p.seen, 0);
        assert_eq!(p.misses, 0);
        for _ in 0..32 {
            p.observe(0, 2048);
        }
        assert!(p.buffering());
    }

    #[test]
    fn adaptive_exit_conflicting_direct_write_after_partial_flush() {
        let mut p = OverlapPredictor::new();
        for i in 0..32 {
            p.observe(i * 1024, 2048);
        }
        let mut pending = Vec::new();
        let mut scratch = SnapshotScratch::new();
        // The first overlap block is emitted, then staging allocation
        // fails on the first of eight disjoint remaining blocks.
        for (i, at) in [31 * 1024, 32 * 1024, 100_000, 110_000, 120_000,
                       130_000, 140_000, 150_000, 160_000, 170_000].into_iter().enumerate() {
            assert!(p.buffering());
            let scratch_off = scratch.len() as u32;
            scratch.append(2048).fill(i as u8 + 1);
            pending.push(SmallWrite { at, scratch_off, len: 2048 });
            p.observe(at, 2048);
        }
        assert!(!p.buffering());
        let mut blocks = Vec::new();
        coalesce_exact_spans_into(&mut pending, &mut blocks);
        let unflushed = blocks[1];
        retain_unflushed_exact_writes(&mut pending, unflushed.first, unflushed.start);
        scratch.compact(&mut pending);
        p.finish_submission(true);
        assert!(!p.buffering());
        assert_eq!(scratch.len(), 8 * 2048);
        assert_eq!(scratch.as_slice()[0], 3);
        assert!(!pending_conflicts(&pending, 100_000, 172_048, 200_000, 202_048, 0));
        assert!(pending_conflicts(&pending, 100_000, 172_048, 110_000, 112_048, 0));
        // Existing queue() flushes these older snapshots before it can
        // capture that conflicting direct write. A successful partial
        // flush does not start a fresh predictor.
        pending.clear();
        scratch.clear();
        p.observe(110_000, 2048);
        assert!(!p.buffering());
        assert!(scratch.as_slice().is_empty());
        p.finish_submission(false);
        assert_eq!(p.seen, 0);
    }

    #[test]
    fn snapshot_scratch_reuse_preserves_live_prefix_and_retry_compaction() {
        let mut scratch = SnapshotScratch::new();
        assert_eq!(scratch.bytes.capacity(), 0);
        scratch.append(4096).fill(0xA5);
        let capacity = scratch.bytes.capacity();
        scratch.clear();
        assert!(scratch.as_slice().is_empty());
        assert_eq!(scratch.bytes.len(), 4096);
        assert_eq!(scratch.bytes.capacity(), capacity);

        // A shorter subsequent batch overwrites only the live prefix.
        // Bytes left from the previous batch cannot be read as snapshots.
        scratch.append(8).copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        scratch.append(4).fill(0xFE);
        scratch.append(4).copy_from_slice(&[9, 10, 11, 12]);
        assert_eq!(scratch.as_slice(), &[1, 2, 3, 4, 5, 6, 7, 8, 0xFE, 0xFE, 0xFE, 0xFE, 9, 10, 11, 12]);
        let mut remaining = [
            SmallWrite { at: 4, scratch_off: 12, len: 4 },
            SmallWrite { at: 0, scratch_off: 4, len: 4 },
        ];
        scratch.compact(&mut remaining);
        assert_eq!(scratch.as_slice(), &[5, 6, 7, 8, 9, 10, 11, 12]);
        assert_eq!(remaining[0].scratch_off, 0);
        assert_eq!(remaining[1].scratch_off, 4);
        scratch.append(3).fill(0xDD);
        assert_eq!(scratch.as_slice(), &[5, 6, 7, 8, 9, 10, 11, 12, 0xDD, 0xDD, 0xDD]);
        assert_eq!(scratch.bytes.capacity(), capacity);
        scratch.clear();
        scratch.append(SCRATCH_CAP).fill(0x42);
        assert_eq!(scratch.len(), SCRATCH_CAP);
        assert!(scratch.bytes.capacity() <= SCRATCH_CAP);
        assert!(pending_over_cap(1, scratch.len(), 1));
        scratch.clear();
        scratch.append(17).fill(0);
        assert_eq!(scratch.as_slice(), &[0; 17]);
        assert!(!pending_over_cap(1, scratch.len(), 1));
    }

    #[test]
    fn linear_snapshot_requires_contiguous_source_and_destination() {
        let scratch: Vec<u8> = (0..32).collect();
        let mut writes = [
            SmallWrite { at: 100, scratch_off: 4, len: 4 },
            SmallWrite { at: 104, scratch_off: 8, len: 4 },
            SmallWrite { at: 108, scratch_off: 12, len: 4 },
            SmallWrite { at: 112, scratch_off: 16, len: 4 },
        ];
        let mut blocks = Vec::new();
        coalesce_exact_spans_into(&mut writes, &mut blocks);
        assert_eq!(blocks.len(), 1);
        let b = blocks[0];
        assert_eq!(linear_snapshot(&b, &writes, &scratch), Some(&scratch[4..20]));
        // Same endpoint offsets and span length, but an interleaved interior.
        writes[1].scratch_off = 12;
        writes[2].scratch_off = 8;
        assert_eq!(linear_snapshot(&b, &writes, &scratch), None);
        writes[1].scratch_off = 8;
        writes[2].scratch_off = 12;
        writes[1].at += 1;
        assert_eq!(linear_snapshot(&b, &writes, &scratch), None);
        writes[1].at -= 1;
        let mut overlap = b;
        overlap.has_overlap = true;
        assert_eq!(linear_snapshot(&overlap, &writes, &scratch), None);
        assert_eq!(linear_snapshot(&b, &writes, &scratch[..19]), None);
        // The helper must work with a nonzero scratch offset after a split.
        coalesce_spans_into(&mut writes, 0, &[], 0, 8, 0, &mut blocks);
        assert_eq!(blocks.len(), 2);
        for b in &blocks {
            let group = &writes[b.first..b.first + b.count];
            let start = group[0].scratch_off as usize;
            assert_eq!(linear_snapshot(b, group, &scratch), Some(&scratch[start..start + 8]));
        }
    }

    #[test]
    fn cpuflow_feed_coalesce_exact_coverage_and_chronological_snapshots() {
        let mut writes = vec![
            SmallWrite { at: 4, scratch_off: 0, len: 4 },
            SmallWrite { at: 0, scratch_off: 4, len: 6 },
            SmallWrite { at: 9, scratch_off: 10, len: 2 },
            SmallWrite { at: 11, scratch_off: 12, len: 1 },
        ];
        let scratch = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
        let mut blocks = Vec::new();
        coalesce_exact_spans_into(&mut writes, &mut blocks);
        assert_eq!(blocks.iter().map(|b| (b.start, b.end)).collect::<Vec<_>>(), [(0, 8), (9, 12)]);
        let mut out = Vec::new();
        for b in &blocks {
            assemble_block(b.start, b.end, &mut writes[b.first..b.first + b.count], &scratch, &mut out, |_, _| {
                panic!("unannounced gap was read");
            });
            let expected: &[u8] = if b.start == 0 { &[5, 6, 7, 8, 9, 10, 3, 4] } else { &[11, 12, 13] };
            assert_eq!(out.as_slice(), expected);
        }
    }

    #[test]
    fn cpuflow_feed_coalesce_oom_retries_only_unflushed_bytes() {
        let cap = MAX_SPAN_BYTES;
        let mut writes = Vec::new();
        let mut scratch = Vec::new();
        // An overlapping chain crossing a production split boundary.
        for i in 0..=128u64 {
            let at = i * 2048;
            writes.push(SmallWrite { at, scratch_off: scratch.len() as u32, len: 4096 });
            scratch.extend(std::iter::repeat_n(i as u8, 4096));
        }
        let mut blocks = Vec::new();
        coalesce_exact_spans_into(&mut writes, &mut blocks);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].end, cap);
        let mut out = Vec::new();
        let second = blocks[1];
        assemble_block(second.start, second.end, &mut writes[second.first..second.first + second.count], &scratch, &mut out, |_, _| panic!("gap"));
        let expected = out.clone();
        // First block succeeded, second could not acquire staging.
        retain_unflushed_exact_writes(&mut writes, second.first, second.start);
        compact_pending_writes(&mut writes, &mut scratch);
        assert!(writes.iter().all(|w| w.at >= cap));
        coalesce_exact_spans_into(&mut writes, &mut blocks);
        assert_eq!(blocks.len(), 1);
        let b = blocks[0];
        assert_eq!(b.start, cap);
        assemble_block(b.start, b.end, &mut writes[b.first..b.first + b.count], &scratch, &mut out, |_, _| panic!("gap"));
        assert_eq!(out, expected);
    }

    #[test]
    fn cpuflow_feed_coalesce_scratch_growth_is_lazy_and_capped() {
        let mut bytes = Vec::new();
        assert_eq!(bytes.capacity(), 0);
        for len in [17, 4097, 65_537, SCRATCH_CAP - 4095, SCRATCH_CAP] {
            resize_bounded_bytes(&mut bytes, len, SCRATCH_CAP);
            assert_eq!(bytes.len(), len);
            assert!(bytes.capacity() <= SCRATCH_CAP);
        }
    }

    #[test]
    fn coalesces_overlapping_touching_and_nearby_outside_cards_own() {
        let heap_start = 0x1000_0000usize;
        let cards_own = vec![(heap_start + 500, heap_start + 600)];
        let mut writes = vec![
            SmallWrite { at: 0, scratch_off: 0, len: 64 },
            // Overlaps first write (later scratch_off wins)
            SmallWrite { at: 32, scratch_off: 64, len: 64 },
            // Gap of 128 bytes (<= 512, outside cards_own) -> merges
            SmallWrite { at: 224, scratch_off: 128, len: 64 },
            // Gap crosses cards_own [500, 600) -> MUST NOT merge
            SmallWrite { at: 620, scratch_off: 192, len: 32 },
            // Touching [620, 652) -> merges
            SmallWrite { at: 652, scratch_off: 224, len: 32 },
            // Gap > 512 -> separate block
            SmallWrite { at: 2000, scratch_off: 256, len: 16 },
        ];
        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, heap_start, &cards_own, 512, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert_eq!(blocks.len(), 3);
        assert_eq!((blocks[0].start, blocks[0].end, blocks[0].has_overlap), (0, 288, true));
        assert_eq!(
            writes[blocks[0].first..blocks[0].first + blocks[0].count]
                .iter()
                .map(|w| w.scratch_off)
                .collect::<Vec<_>>(),
            vec![0, 64, 128]
        );
        assert_eq!((blocks[1].start, blocks[1].end, blocks[1].has_overlap), (620, 684, false));
        assert_eq!(
            writes[blocks[1].first..blocks[1].first + blocks[1].count]
                .iter()
                .map(|w| w.scratch_off)
                .collect::<Vec<_>>(),
            vec![192, 224]
        );
        assert_eq!((blocks[2].start, blocks[2].end, blocks[2].has_overlap), (2000, 2016, false));
    }

    #[test]
    fn assemble_block_replays_snapshots_chronologically_and_bridges_gaps() {
        let heap_start = 0x2000_0000usize;
        // Simulated CPU title memory (mutated after snapshots to prove snapshot isolation).
        let mut title_mem = vec![0xAAu8; 64];
        // cards_own covers [40, 48): must never be bridged or read.
        let cards_own = vec![(heap_start + 40, heap_start + 48)];
        let mut scratch = Vec::new();
        let mut push_write = |at: u64, bytes: &[u8]| -> SmallWrite {
            let off = scratch.len() as u32;
            scratch.extend_from_slice(bytes);
            SmallWrite { at, scratch_off: off, len: bytes.len() as u32 }
        };
        // 0: [0..8) = 0x11
        let w0 = push_write(0, &[0x11; 8]);
        // 1: [4..12) = 0x22 (overlaps w0 on [4..8), must win)
        let w1 = push_write(4, &[0x22; 8]);
        // gap [12..20) in CPU title_mem = 0x77 (outside cards_own)
        title_mem[12..20].fill(0x77);
        // 2: [20..28) = 0x33
        let w2 = push_write(20, &[0x33; 8]);
        // 3: late write landing inside the gap [14..18) = 0x44 (must override gap read!)
        let w3 = push_write(14, &[0x44; 4]);
        // Touching write [28..32) = 0x55
        let w4 = push_write(28, &[0x55; 4]);
        // Separate write after cards_own [50..54) = 0x66
        let w5 = push_write(50, &[0x66; 4]);

        // Mutate title_mem at snapshotted offsets to prove snapshots (not live memory) win.
        title_mem[0..12].fill(0xEE);
        title_mem[14..18].fill(0xEE);
        title_mem[20..32].fill(0xEE);

        let mut writes = vec![w0, w1, w2, w3, w4, w5];
        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, heap_start, &cards_own, 64, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert_eq!(blocks.len(), 2, "cards_own must split the two blocks");
        assert_eq!((blocks[0].start, blocks[0].end), (0, 32));
        assert_eq!((blocks[1].start, blocks[1].end), (50, 54));

        let mut out = Vec::new();
        let mut gap_reads = Vec::new();
        let group = &mut writes[blocks[0].first..blocks[0].first + blocks[0].count];
        assemble_block(blocks[0].start, blocks[0].end, group, &scratch, &mut out, |at, dst| {
            gap_reads.push((at, at + dst.len() as u64));
            dst.copy_from_slice(&title_mem[at as usize..at as usize + dst.len()]);
        });
        // Only uncovered gaps [12..14) and [18..20) are read from title_mem (never [40..48)).
        assert_eq!(gap_reads, vec![(12, 14), (18, 20)]);
        let mut expected = Vec::new();
        expected.extend_from_slice(&[0x11; 4]); // [0..4)
        expected.extend_from_slice(&[0x22; 8]); // [4..12) w1 overwrote w0 on [4..8)
        expected.extend_from_slice(&[0x77; 2]); // [12..14) bridged gap from title_mem
        expected.extend_from_slice(&[0x44; 4]); // [14..18) w3 snapshot wins over title_mem
        expected.extend_from_slice(&[0x77; 2]); // [18..20) bridged gap from title_mem
        expected.extend_from_slice(&[0x33; 8]); // [20..28) w2
        expected.extend_from_slice(&[0x55; 4]); // [28..32) w4 touching
        assert_eq!(out, expected);
    }

    #[test]
    fn caps_coalesced_span_and_total_bridged_gap_budget() {
        let heap_start = 0x3000_0000usize;
        // 2,000 sparse 1-byte writes separated by COALESCE_GAP (512 B):
        // without caps this would amplify 2 KiB of scratch into a ~1 MiB single span!
        let mut writes: Vec<SmallWrite> = (0..2000u32)
            .map(|i| SmallWrite { at: u64::from(i) * (COALESCE_GAP + 1), scratch_off: i, len: 1 })
            .collect();
        let max_span = 64 << 10;
        let max_total_gap = 128 << 10;
        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, heap_start, &[], COALESCE_GAP, max_span, max_total_gap, &mut blocks);
        let mut total_gap = 0u64;
        for b in &blocks {
            assert!(b.end - b.start <= max_span, "span {} exceeded cap {}", b.end - b.start, max_span);
            let group = &writes[b.first..b.first + b.count];
            let payload: u64 = group.iter().map(|w| u64::from(w.len)).sum();
            total_gap += (b.end - b.start).saturating_sub(payload);
        }
        assert!(total_gap <= max_total_gap, "total bridged gap {total_gap} exceeded budget {max_total_gap}");
        assert!(blocks.len() > 2, "sparse writes must split once span/gap caps are hit");
    }

    #[test]
    fn pending_metadata_cap_bounds_sparse_one_byte_writes() {
        // The predicate `queue()` uses: the count cap flips exactly at
        // `MAX_PENDING_WRITES`, the scratch cap still bounds payload bytes.
        assert!(!pending_over_cap(MAX_PENDING_WRITES - 1, 0, 1));
        assert!(pending_over_cap(MAX_PENDING_WRITES, 0, 1));
        assert!(!pending_over_cap(0, SCRATCH_CAP - 1, 1));
        assert!(pending_over_cap(0, SCRATCH_CAP, 1));

        // Adversarial feed: 1-byte writes 514 B apart (gap 513 > COALESCE_GAP),
        // so none merge and each one needs its own `CoalescedBlock`. 16,384
        // writes is two full cap windows plus change.
        let step = COALESCE_GAP + 2;
        let mut pending: Vec<SmallWrite> = Vec::new();
        let mut scratch: Vec<u8> = Vec::new();
        let mut peak_writes = 0usize;
        let mut peak_metadata = 0usize;
        let mut flushes = 0usize;
        for i in 0..(MAX_PENDING_WRITES as u64 * 2) {
            if pending_over_cap(pending.len(), scratch.len(), 1) {
                // What `flush_pending` plans before handing blocks to staging.
                let mut blocks = Vec::new();
                coalesce_spans_into(
                    &mut pending,
                    0,
                    &[],
                    COALESCE_GAP,
                    MAX_SPAN_BYTES,
                    MAX_BRIDGED_GAP_BYTES,
                    &mut blocks,
                );
                assert_eq!(blocks.len(), pending.len(), "sparse writes must not merge");
                let retained = pending.len() * std::mem::size_of::<SmallWrite>()
                    + blocks.len() * std::mem::size_of::<CoalescedBlock>();
                assert!(retained <= 1 << 20, "flush metadata {retained} B over 1 MiB");
                pending.clear();
                scratch.clear();
                flushes += 1;
            }
            let off = scratch.len() as u32;
            scratch.push(0);
            pending.push(SmallWrite { at: i * step, scratch_off: off, len: 1 });
            peak_writes = peak_writes.max(pending.len());
            assert!(pending.len() <= MAX_PENDING_WRITES, "buffered {} writes over the cap", pending.len());
            // Worst-case plan for this buffered state: one block per write.
            let metadata = pending.len()
                * (std::mem::size_of::<SmallWrite>() + std::mem::size_of::<CoalescedBlock>());
            peak_metadata = peak_metadata.max(metadata);
            assert!(metadata <= 1 << 20, "buffered metadata {metadata} B over 1 MiB");
        }
        assert_eq!(peak_writes, MAX_PENDING_WRITES, "the cap must actually be reached");
        assert_eq!(flushes, 1, "two cap windows need exactly one early flush");
        assert_eq!(
            peak_metadata,
            MAX_PENDING_WRITES
                * (std::mem::size_of::<SmallWrite>() + std::mem::size_of::<CoalescedBlock>())
        );
        assert_eq!(peak_metadata, 458_752, "x64 metadata budget changed");
    }

    #[test]
    fn retry_after_partial_flush_preserves_chronological_order() {
        let heap_start = 0x4000_0000usize;
        let mut scratch = Vec::new();
        let mut pending = Vec::new();
        let push = |pending: &mut Vec<SmallWrite>, scratch: &mut Vec<u8>, at: u64, bytes: &[u8]| {
            let off = scratch.len() as u32;
            scratch.extend_from_slice(bytes);
            pending.push(SmallWrite { at, scratch_off: off, len: bytes.len() as u32 });
        };
        // 3 early blocks that will "flush" before Err(want)
        push(&mut pending, &mut scratch, 0, &[0x01; 16]);
        push(&mut pending, &mut scratch, 2000, &[0x02; 16]);
        push(&mut pending, &mut scratch, 4000, &[0x03; 16]);
        // 2 later blocks that stay pending after Err(want)
        push(&mut pending, &mut scratch, 10_000, &[0xAA; 16]);
        push(&mut pending, &mut scratch, 20_000, &[0xBB; 16]);

        let mut blocks = Vec::new();
        coalesce_spans_into(&mut pending, heap_start, &[], 0, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert_eq!(blocks.len(), 5);
        // Simulate Err(want) on block index 3: keep remaining tail [3..].
        retain_unflushed_writes(&mut pending, blocks[3].first);
        assert_eq!(pending.len(), 2);

        // While the Feed lock is dropped for want.make(), another thread writes
        // newer bytes overlapping the pending write at 10_000.
        push(&mut pending, &mut scratch, 10_000, &[0xCC; 16]);

        coalesce_spans_into(&mut pending, heap_start, &[], 0, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert_eq!(blocks.len(), 2);
        assert_eq!((blocks[0].start, blocks[0].end, blocks[0].has_overlap), (10_000, 10_016, true));

        let mut out = Vec::new();
        let group = &mut pending[blocks[0].first..blocks[0].first + blocks[0].count];
        assemble_block(blocks[0].start, blocks[0].end, group, &scratch, &mut out, |_, _| unreachable!());
        assert_eq!(out, vec![0xCCu8; 16], "newer write arriving during retry must beat older pending snapshot");
    }

    #[test]
    fn overlapping_writes_across_max_span_boundary_keep_last_writer_wins() {
        let heap_start = 0x5000_0000usize;
        let max_span = 128u64;
        let mut scratch = Vec::new();
        let mut push = |at: u64, bytes: &[u8]| -> SmallWrite {
            let off = scratch.len() as u32;
            scratch.extend_from_slice(bytes);
            SmallWrite { at, scratch_off: off, len: bytes.len() as u32 }
        };
        // Older write straddling the max_span boundary [104..144) = 0x11
        let w_old = push(104, &[0x11; 40]);
        // Leading write [0..96) = 0x22
        let w_head = push(0, &[0x22; 96]);
        // Newer write [96..120) = 0x99 (touching w_head, overlapping w_old on [104..120))
        let w_new = push(96, &[0x99; 24]);

        let mut writes = vec![w_old, w_head, w_new];
        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, heap_start, &[], 0, max_span, MAX_BRIDGED_GAP_BYTES, &mut blocks);

        // Emitted blocks must be strictly disjoint so copy_runs never reorders overlaps.
        for pair in blocks.windows(2) {
            assert!(pair[0].end <= pair[1].start, "emitted blocks overlapped: {:?} vs {:?}", pair[0], pair[1]);
        }

        // Apply all blocks sequentially to a simulated GPU buffer and verify byte-for-byte result.
        let mut gpu = vec![0u8; 160];
        let mut out = Vec::new();
        for b in &blocks {
            let group = &mut writes[b.first..b.first + b.count];
            assemble_block(b.start, b.end, group, &scratch, &mut out, |_, _| unreachable!());
            gpu[b.start as usize..b.end as usize].copy_from_slice(&out);
        }
        assert_eq!(&gpu[0..96], &[0x22; 96]);
        assert_eq!(&gpu[96..120], &[0x99; 24], "newer write must win over older write on [104..120)");
        assert_eq!(&gpu[120..144], &[0x11; 24]);
    }

    #[test]
    fn zero_max_gap_merges_only_overlapping_and_touching() {
        let heap_start = 0x6000_0000usize;
        let mut writes = vec![
            SmallWrite { at: 0, scratch_off: 0, len: 32 },
            SmallWrite { at: 16, scratch_off: 32, len: 32 },  // overlaps -> merges
            SmallWrite { at: 48, scratch_off: 64, len: 16 },  // touching -> merges
            SmallWrite { at: 65, scratch_off: 80, len: 16 },  // 1-byte gap -> MUST NOT merge when max_gap == 0
        ];
        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, heap_start, &[], 0, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert_eq!(blocks.len(), 2);
        assert_eq!((blocks[0].start, blocks[0].end, blocks[0].has_overlap), (0, 64, true));
        assert_eq!((blocks[1].start, blocks[1].end, blocks[1].has_overlap), (65, 81, false));
    }

    #[test]
    fn compact_pending_reclaims_flushed_scratch_and_preserves_order() {
        let mut scratch = Vec::new();
        scratch.extend_from_slice(&[0xFF; 100]); // dead flushed bytes [0..100)
        let off1 = scratch.len() as u32;
        scratch.extend_from_slice(&[0x11; 8]);
        scratch.extend_from_slice(&[0xEE; 50]); // dead flushed bytes
        let off2 = scratch.len() as u32;
        scratch.extend_from_slice(&[0x22; 12]);

        // Unsorted by scratch_off (e.g. after coalesce_spans_into sorted by `at`)
        let mut pending = vec![
            SmallWrite { at: 10, scratch_off: off2, len: 12 },
            SmallWrite { at: 500, scratch_off: off1, len: 8 },
        ];
        compact_pending_writes(&mut pending, &mut scratch);
        assert_eq!(scratch.len(), 20);
        assert_eq!(pending[0], SmallWrite { at: 500, scratch_off: 0, len: 8 });
        assert_eq!(pending[1], SmallWrite { at: 10, scratch_off: 8, len: 12 });
        assert_eq!(&scratch[0..8], &[0x11; 8]);
        assert_eq!(&scratch[8..20], &[0x22; 12]);
    }

    #[test]
    fn pending_conflicts_skips_disjoint_large_writes_and_catches_overlap_or_gap() {
        let pending = vec![
            SmallWrite { at: 1000, scratch_off: 0, len: 64 },
            SmallWrite { at: 5000, scratch_off: 64, len: 32 },
        ];
        // Far away in both directions -> no flush needed (O(1) envelope skip)
        assert!(!pending_conflicts(&pending, 1000, 5032, 20_000, 30_000, 512));
        assert!(!pending_conflicts(&pending, 1000, 5032, 0, 400, 512));
        // Strictly outside pad (1064 + 512 = 1576) -> no conflict
        assert!(!pending_conflicts(&pending, 1000, 5032, 1576, 4488, 512));
        // Within pad of [1000, 1064) -> conflict
        assert!(pending_conflicts(&pending, 1000, 5032, 1500, 4000, 512));
        // Direct overlap with [5000, 5032) even with pad == 0 -> conflict
        assert!(pending_conflicts(&pending, 1000, 5032, 5016, 12_000, 0));
    }

    #[test]
    fn long_overlap_chain_stays_within_max_span_and_preserves_order() {
        let heap_start = 0x7000_0000usize;
        let max_span = 128u64;
        let mut scratch = Vec::new();
        let mut writes = Vec::new();
        let mut expected = vec![0u8; 512];

        // Build an overlapping staircase [0..448) > 3 * max_span, then add an
        // older write straddling a split boundary followed by a newer override.
        for i in 0..27u64 {
            let at = i * 16;
            let val = (i as u8).wrapping_add(1);
            let bytes = [val; 32];
            let off = scratch.len() as u32;
            scratch.extend_from_slice(&bytes);
            writes.push(SmallWrite { at, scratch_off: off, len: 32 });
            expected[at as usize..at as usize + 32].fill(val);
        }
        // Newer write straddling the 128-byte and 256-byte boundaries ([120..264)).
        let override_bytes = [0xFEu8; 144];
        let off = scratch.len() as u32;
        scratch.extend_from_slice(&override_bytes);
        writes.push(SmallWrite { at: 120, scratch_off: off, len: 144 });
        expected[120..264].fill(0xFE);

        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, heap_start, &[], 0, max_span, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert!(blocks.len() >= 4, "long overlap chain must split into <= max_span windows");
        for pair in blocks.windows(2) {
            assert!(pair[0].end <= pair[1].start, "split blocks overlapped: {:?} vs {:?}", pair[0], pair[1]);
        }

        let mut gpu = vec![0u8; 512];
        let mut out = Vec::new();
        for b in &blocks {
            assert!(b.end - b.start <= max_span, "span {} exceeded cap {max_span}", b.end - b.start);
            let group = &mut writes[b.first..b.first + b.count];
            assemble_block(b.start, b.end, group, &scratch, &mut out, |_, _| unreachable!());
            gpu[b.start as usize..b.end as usize].copy_from_slice(&out);
        }
        assert_eq!(gpu, expected);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn old_outside(from: usize, to: usize, skip: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut at = from;
        for &(a, b) in skip.iter().filter(|&&(a, b)| a < to && b > from) {
            if a > at {
                out.push((at, a));
            }
            at = at.max(b);
        }
        if at < to {
            out.push((at, to));
        }
        out
    }

    #[test]
    fn outside_stack_first_matches_reference_and_avoids_heap_alloc() {
        // Common no-overlap fast path: 0 heap allocation.
        let skip = [(0x1000, 0x2000), (0x5000, 0x6000)];
        let pieces = outside(0x2000, 0x5000, &skip);
        assert_eq!(pieces.spilled.capacity(), 0);
        assert_eq!(pieces.into_iter().collect::<Vec<_>>(), vec![(0x2000, 0x5000)]);

        // Empty range or fully skipped range.
        assert!(outside(0x1200, 0x1800, &skip).into_iter().collect::<Vec<_>>().is_empty());
        assert!(outside(0x3000, 0x3000, &skip).into_iter().collect::<Vec<_>>().is_empty());

        // Spill past OUTSIDE_INLINE (7 disjoint pieces).
        let many_skip: Vec<(usize, usize)> = (0..6).map(|i| (100 + i * 20, 110 + i * 20)).collect();
        let got: Vec<_> = outside(90, 230, &many_skip).into_iter().collect();
        let expected = old_outside(90, 230, &many_skip);
        assert_eq!(got, expected);
        assert_eq!(got.len(), 7);

        // Randomized equivalence over 500 cases.
        let mut seed = 0xCAFE_BABE_1357_2468u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..500 {
            let mut skip = Vec::new();
            let mut cur = (next() % 40) as usize;
            let n = (next() % 10) as usize;
            for _ in 0..n {
                let len = 1 + (next() % 20) as usize;
                skip.push((cur, cur + len));
                cur += len + 1 + (next() % 20) as usize;
            }
            let from = (next() % 250) as usize;
            let to = from + (next() % 200) as usize;
            let pieces = outside(from, to, &skip);
            let got: Vec<_> = pieces.iter().copied().collect();
            let got_into: Vec<_> = pieces.into_iter().collect();
            let expected = old_outside(from, to, &skip);
            assert_eq!(got, expected, "from={from} to={to} skip={skip:?}");
            assert_eq!(got_into, expected);
        }
    }

    #[test]
    fn coalesce_span_merges_only_contiguous_arena_copies_and_tracks_pieces() {
        // Touching arena cuts merge cleanly.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1280, 512), Some(768));
        // Non-16-aligned previous length -> next staging cut padded, offset does not touch -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 20, 1, Some(0), 32, 1044, 16), None);
        // Destination gap -> no merge (never overwrites gap bytes).
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1280 + 64, 256), None);
        // Overlapping / out-of-order destination -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1024, 256), None);
        // Different staging arena -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(1), 256, 1280, 256), None);
        // Standalone upload buffer (`arena: None`) -> never merged (each must retire separately).
        assert_eq!(can_coalesce_span(None, 0, 1024, 256, 1, None, 256, 1280, 256), None);
        // Piece count saturation guard.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, u32::MAX, Some(0), 256, 1280, 256), None);

        // Simulate a stream of cuts and verify total `pieces` equals total cuts (preserving Staging::waiting).
        struct FakeQueued {
            arena: Option<usize>,
            offset: u64,
            at: u64,
            len: u64,
            pieces: u32,
        }
        let mut q: Vec<FakeQueued> = Vec::new();
        let mut staging_offset = 0u64;
        let mut total_cuts = 0u32;
        for i in 0..200u64 {
            let len: u64 = if i % 11 == 0 { 20 } else { 256 };
            let at = if i % 25 == 0 { i * 1024 } else { q.last().map_or(0, |p| p.at + p.len) };
            let offset = staging_offset;
            staging_offset += len.next_multiple_of(16);
            total_cuts += 1;
            if let Some(prev) = q.last_mut()
                && let Some(merged_len) =
                    can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, Some(0), offset, at, len)
            {
                prev.len = merged_len;
                prev.pieces += 1;
            } else {
                q.push(FakeQueued { arena: Some(0), offset, at, len, pieces: 1 });
            }
        }
        assert!(q.len() < 40, "expected substantial coalescing, got {} entries from 200 cuts", q.len());
        assert_eq!(q.iter().map(|e| e.pieces).sum::<u32>(), total_cuts);
    }

    #[test]
    fn staging_taken_decremented_once_per_coalesced_cut() {
        // Mirrors `Staging::cut_current` (+1 waiting per cut) and `Staging::taken`
        // (-1 waiting per call) across 2 arenas plus standalone (`arena: None`) cuts,
        // exercising the exact `take_queued_pieces` drain helper used by `take_for_send` and `send`.
        struct Entry {
            arena: Option<usize>,
            offset: u64,
            at: u64,
            len: u64,
            pieces: u32,
        }

        let mut waiting = [0u32; 2];
        let mut cuts_per_arena = [0u32; 2];
        let mut standalone_cuts = 0u32;
        let mut arena_off = [0u64; 2];
        let mut queued: Vec<Entry> = Vec::new();

        let mut push_cut = |arena: Option<usize>, at: u64, len: u64| {
            let offset = match arena {
                Some(i) => {
                    waiting[i] += 1;
                    cuts_per_arena[i] += 1;
                    let off = arena_off[i];
                    arena_off[i] += len.max(1).next_multiple_of(16);
                    off
                }
                None => {
                    standalone_cuts += 1;
                    0
                }
            };
            if let Some(prev) = queued.last_mut()
                && let Some(merged_len) =
                    can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, arena, offset, at, len)
            {
                prev.len = merged_len;
                prev.pieces += 1;
            } else {
                queued.push(Entry { arena, offset, at, len, pieces: 1 });
            }
        };

        // 5 contiguous cuts in arena 0 -> coalesced into 1 entry with pieces == 5.
        for i in 0..5u64 {
            push_cut(Some(0), 0x1000 + i * 256, 256);
        }
        // Standalone cut (`arena: None`) -> never merges.
        push_cut(None, 0x1500, 256);
        // 4 contiguous cuts in arena 1 -> coalesced into 1 entry with pieces == 4.
        for i in 0..4u64 {
            push_cut(Some(1), 0x4000 + i * 512, 512);
        }
        // Non-16-aligned tail merges into the preceding aligned run, while the cut
        // AFTER it (offset padded to 16 bytes) does NOT merge across the 12-byte pad.
        push_cut(Some(1), 0x4800, 20);
        push_cut(Some(1), 0x4814, 64);

        assert_eq!(queued.len(), 4);
        assert_eq!(queued[0].pieces, 5);
        assert_eq!(queued[1].pieces, 1);
        assert_eq!(queued[2].pieces, 5);
        assert_eq!(queued[3].pieces, 1);
        assert_eq!(waiting, [5, 6]);

        let mut taken_per_arena = [0u32; 2];
        let mut taken_none = 0u32;
        take_queued_pieces(
            &queued,
            |e| (e.arena, e.pieces),
            |arena| match arena {
                Some(i) => {
                    assert!(waiting[i] > 0, "Staging::taken underflow on arena {i}");
                    waiting[i] -= 1;
                    taken_per_arena[i] += 1;
                }
                None => taken_none += 1,
            },
        );
        assert_eq!(waiting, [0, 0]);
        assert_eq!(taken_per_arena, cuts_per_arena);
        assert_eq!(taken_none, standalone_cuts);
    }

    #[test]
    fn queued_mirror_concurrent_append_and_drain_never_hides_nonempty_queue() {
        use std::sync::atomic::AtomicUsize;

        // Mirrors the exact `FEED` + `QUEUED` protocol:
        // - Producers hold mutex, either coalesce into `last_mut()` or push and
        //   set `flag.store(true, Release)` only when transitioning empty -> non-empty.
        // - Drainers gate on `flag.load(Acquire)`, take mutex, store `flag.store(false, Release)`,
        //   and drain via `mem::take`.
        struct MockFeed {
            flag: AtomicBool,
            queue: Mutex<Vec<(u64, u64, u32)>>, // (at, len, pieces)
        }

        let feed = Arc::new(MockFeed { flag: AtomicBool::new(false), queue: Mutex::new(Vec::new()) });
        let stop = Arc::new(AtomicBool::new(false));
        let drained_pieces = Arc::new(AtomicUsize::new(0));

        const PRODUCERS: usize = 4;
        const ITEMS_PER_PRODUCER: usize = 4_000;

        let mut consumers = Vec::new();
        for _ in 0..2 {
            let f = Arc::clone(&feed);
            let stop = Arc::clone(&stop);
            let drained = Arc::clone(&drained_pieces);
            consumers.push(std::thread::spawn(move || {
                while !stop.load(Ordering::Acquire) {
                    if f.flag.load(Ordering::Acquire) {
                        let batch = {
                            let mut q = f.queue.lock().unwrap();
                            f.flag.store(false, Ordering::Release);
                            if q.is_empty() {
                                continue;
                            }
                            std::mem::take(&mut *q)
                        };
                        let pieces: usize = batch.iter().map(|&(_, _, p)| p as usize).sum();
                        drained.fetch_add(pieces, Ordering::Relaxed);
                    } else {
                        std::thread::yield_now();
                    }
                }
            }));
        }

        let mut producers = Vec::new();
        for tid in 0..PRODUCERS {
            let f = Arc::clone(&feed);
            producers.push(std::thread::spawn(move || {
                for i in 0..ITEMS_PER_PRODUCER {
                    let mut q = f.queue.lock().unwrap();
                    let at = ((tid * ITEMS_PER_PRODUCER + i) as u64) * 256;
                    // Exercise both the coalescing branch (no flag write) and the empty -> non-empty branch.
                    if let Some(prev) = q.last_mut()
                        && prev.0 + prev.1 == at
                    {
                        prev.1 += 256;
                        prev.2 += 1;
                    } else {
                        let was_empty = q.is_empty();
                        q.push((at, 256, 1));
                        if was_empty {
                            f.flag.store(true, Ordering::Release);
                        }
                    }
                }
            }));
        }

        for p in producers {
            p.join().unwrap();
        }
        stop.store(true, Ordering::Release);
        for c in consumers {
            c.join().unwrap();
        }

        // One final check using ONLY the `QUEUED` mirror: if anything remained in the queue,
        // `flag` MUST be true (never hidden behind `false`).
        if feed.flag.load(Ordering::Acquire) {
            let batch = {
                let mut q = feed.queue.lock().unwrap();
                feed.flag.store(false, Ordering::Release);
                std::mem::take(&mut *q)
            };
            let pieces: usize = batch.iter().map(|&(_, _, p)| p as usize).sum();
            drained_pieces.fetch_add(pieces, Ordering::Relaxed);
        }

        assert!(
            feed.queue.lock().unwrap().is_empty(),
            "non-empty queue was hidden behind QUEUED == false"
        );
        assert!(!feed.flag.load(Ordering::Acquire));
        assert_eq!(drained_pieces.load(Ordering::Relaxed), PRODUCERS * ITEMS_PER_PRODUCER);
    }


    // CPU-only benchmark. Mock one completed upload arena per submission;
    // production's actual coalescer, scratch growth, queue merge predicate
    // and piece retirement iterator are exercised, not D3D12/COM or a GPU.
    #[test]
    #[ignore = "manual release benchmark"]
    fn perflab_feed() {
        use std::hint::black_box;
        use std::mem::size_of;
        use std::time::Instant;

        #[derive(Clone, Copy)]
        struct MockCopy {
            at: u64,
            offset: u64,
            len: u64,
            pieces: u32,
        }

        #[derive(Debug, Default, PartialEq, Eq)]
        struct Metrics {
            copies: usize,
            bytes: usize,
            cuts: usize,
            scratch_bytes: usize,
            metadata_bytes: usize,
            staging_bytes: usize,
            flushes: usize,
        }

        struct Fixture {
            destinations: Vec<usize>,
            payload: Vec<u8>,
            len: usize,
            extent: usize,
        }

        impl Fixture {
            fn new(pattern: &str, count: usize, write_size: Option<usize>, batch: usize) -> Self {
                let len = write_size.unwrap_or(match pattern {
                    "overlap" => 96,
                    "scratch_cap" => 768,
                    _ => 64,
                });
                let overlap_stride = if write_size.is_some() { len / 2 } else { 32 };
                assert!(len <= SMALL_MAX && len.is_multiple_of(16));
                let destinations: Vec<_> = (0..count)
                    .map(|i| match pattern {
                        "adjacent" | "scratch_cap" => i * len,
                        "overlap" => i * overlap_stride,
                        "interleaved" => (i / 2) * len + (i % 2) * (count.div_ceil(2) * len + 256),
                        "sparse" => i * (len + 64),
                        "overlap_then_sparse" | "overlap_then_conflict" => {
                            let j = i % batch;
                            let base = (i - j) * (len + 64);
                            if j < 64 {
                                base + j * overlap_stride
                            } else if pattern == "overlap_then_conflict" && j == 72 {
                                // First direct write after eight misses
                                // conflicts with an older buffered snapshot.
                                base + 40 * overlap_stride
                            } else {
                                base + j * (len + 64)
                            }
                        }
                        _ => unreachable!(),
                    })
                    .collect();
                let extent = destinations.iter().copied().max().unwrap() + len + 64;
                // Largest fixture: 13,400 x 3 KiB plus 64-byte sparse gaps.
                // Keep both the payload and independent replay buffers bounded.
                assert!(count * len <= 42 << 20 && extent <= 42 << 20);
                let payload = (0..count * len)
                    .map(|i| {
                        // Different chronological snapshots even when the addresses overlap.
                        let v = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                        ((v ^ (v >> 31) ^ (v >> 47)) >> 17) as u8
                    })
                    .collect();
                Self { destinations, payload, len, extent }
            }

            fn bytes(&self, i: usize) -> &[u8] {
                &self.payload[i * self.len..(i + 1) * self.len]
            }
        }

        struct Sink {
            fast: bool,
            reuse_scratch: bool,
            adaptive: bool,
            predictor: OverlapPredictor,
            pending_min_at: u64,
            pending_max_end: u64,
            pending: Vec<SmallWrite>,
            blocks: Vec<CoalescedBlock>,
            scratch: SnapshotScratch,
            block_buf: Vec<u8>,
            staging: Vec<u8>,
            used: usize,
            queue: Vec<MockCopy>,
            metrics: Metrics,
        }

        impl Sink {
            fn new(batch: usize, len: usize, fast: bool, reuse_scratch: bool) -> Self {
                // All cases fit within one production 16 MiB arena. Coalescing
                // only decreases logical bytes; each piece in these cases is
                // 16-byte aligned, including split windows and overlap unions.
                let capacity = batch * len.next_multiple_of(16);
                assert!(capacity <= 16 << 20);
                Self {
                    fast,
                    reuse_scratch,
                    adaptive: false,
                    predictor: OverlapPredictor::new(),
                    pending_min_at: u64::MAX,
                    pending_max_end: 0,
                    pending: Vec::new(),
                    blocks: Vec::new(),
                    scratch: SnapshotScratch::new(),
                    block_buf: Vec::new(),
                    staging: vec![0; capacity],
                    used: 0,
                    queue: Vec::new(),
                    metrics: Metrics::default(),
                }
            }

            fn cut(&mut self, len: usize) -> usize {
                let offset = self.used;
                self.used += len.next_multiple_of(16);
                assert!(self.used <= self.staging.len());
                self.metrics.cuts += 1;
                offset
            }

            fn push(&mut self, at: u64, offset: usize, len: usize) {
                let (offset, len) = (offset as u64, len as u64);
                // Both arms retain the preexisting contiguous staging merge.
                if let Some(prev) = self.queue.last_mut()
                    && let Some(merged) = can_coalesce_span(
                        Some(0), prev.offset, prev.at, prev.len, prev.pieces,
                        Some(0), offset, at, len,
                    )
                {
                    prev.len = merged;
                    prev.pieces += 1;
                } else {
                    self.queue.push(MockCopy { at, offset, len, pieces: 1 });
                }
            }

            fn flush(&mut self) {
                if self.pending.is_empty() {
                    return;
                }
                self.metrics.flushes += 1;
                coalesce_exact_spans_into(&mut self.pending, &mut self.blocks);
                for i in 0..self.blocks.len() {
                    let block = self.blocks[i];
                    let len = (block.end - block.start) as usize;
                    let offset = self.cut(len);
                    let group = &mut self.pending[block.first..block.first + block.count];
                    let target = &mut self.staging[offset..offset + len];
                    if block.has_overlap {
                        assemble_block(block.start, block.end, group, self.scratch.as_slice(), &mut self.block_buf, |_, _| {
                            panic!("exact coalescer emitted an unannounced gap");
                        });
                        target.copy_from_slice(&self.block_buf);
                    } else if self.fast && group.len() > 1 && let Some(bytes) = linear_snapshot(&block, group, self.scratch.as_slice()) {
                        target.copy_from_slice(bytes);
                    } else {
                        // Same non-overlap streaming algorithm as Feed::flush_pending.
                        let mut cursor = block.start;
                        for w in group.iter() {
                            assert_eq!(w.at, cursor);
                            let dst = (w.at - block.start) as usize;
                            let src = w.scratch_off as usize;
                            let n = w.len as usize;
                            target[dst..dst + n].copy_from_slice(&self.scratch.as_slice()[src..src + n]);
                            cursor = w.at + u64::from(w.len);
                        }
                        assert_eq!(cursor, block.end);
                    }
                    self.push(block.start, offset, len);
                }
                assert!(self.scratch.len() <= SCRATCH_CAP);
                assert!(self.scratch.bytes.capacity() <= SCRATCH_CAP);
                assert!(self.pending.len() <= MAX_PENDING_WRITES);
                assert!(self.block_buf.capacity() <= MAX_SPAN_BYTES as usize);
                self.metrics.scratch_bytes = self.metrics.scratch_bytes.max(
                    self.scratch.bytes.capacity() + self.block_buf.capacity(),
                );
                self.metrics.metadata_bytes = self.metrics.metadata_bytes.max(
                    self.pending.capacity() * size_of::<SmallWrite>()
                        + self.blocks.capacity() * size_of::<CoalescedBlock>(),
                );
                self.pending.clear();
                self.pending_min_at = u64::MAX;
                self.pending_max_end = 0;
                self.blocks.clear();
                self.scratch.clear();
                if !self.reuse_scratch {
                    // Legacy path: discard initialized length but keep
                    // allocation, so every subsequent append zero-fills.
                    self.scratch.bytes.clear();
                }
                if self.pending.capacity() > MAX_PENDING_WRITES {
                    self.pending.shrink_to(MAX_PENDING_WRITES);
                }
                if self.blocks.capacity() > MAX_PENDING_WRITES {
                    self.blocks.shrink_to(MAX_PENDING_WRITES);
                }
            }

            fn announce(&mut self, at: usize, payload: &[u8], candidate: bool) {
                let len = payload.len();
                if candidate && (!self.adaptive || self.predictor.buffering()) {
                    assert!(len <= SMALL_MAX);
                    if pending_over_cap(self.pending.len(), self.scratch.len(), len) {
                        self.flush();
                    }
                    let src = self.scratch.len();
                    // Production hands the initialized destination to the
                    // fault-safe copy routine. Keep this boundary opaque so
                    // LLVM cannot erase the legacy zero fill before overwrite.
                    black_box(self.scratch.append(len)).copy_from_slice(payload);
                    self.pending.push(SmallWrite {
                        at: at as u64, scratch_off: src as u32, len: len as u32,
                    });
                    self.pending_min_at = self.pending_min_at.min(at as u64);
                    self.pending_max_end = self.pending_max_end.max((at + len) as u64);
                } else {
                    if !self.pending.is_empty() && pending_conflicts(
                        &self.pending, self.pending_min_at, self.pending_max_end,
                        at as u64, (at + len) as u64, 0,
                    ) {
                        self.flush();
                    }
                    let offset = self.cut(len);
                    self.staging[offset..offset + len].copy_from_slice(payload);
                    self.push(at as u64, offset, len);
                }
                if self.adaptive {
                    self.predictor.observe(at as u64, len);
                }
            }

            fn run(&mut self, fixture: &Fixture, batch: usize, candidate: bool, verify: bool) -> Metrics {
                self.metrics = Metrics::default();
                // Reference and mock GPU replay are outside benchmark timing
                // (verify is false for measured samples).
                let mut reference = verify.then(|| vec![0xA5; fixture.extent]);
                let mut result = verify.then(|| vec![0xA5; fixture.extent]);
                let mut touched = verify.then(|| vec![false; fixture.extent]);
                let count = fixture.destinations.len();
                for first in (0..count).step_by(batch) {
                    let end = (first + batch).min(count);
                    let cuts_before = self.metrics.cuts;
                    for i in first..end {
                        let at = fixture.destinations[i];
                        let payload = fixture.bytes(i);
                        self.announce(at, payload, candidate);
                        if let Some(reference) = reference.as_mut() {
                            reference[at..at + payload.len()].copy_from_slice(payload);
                            touched.as_mut().unwrap()[at..at + payload.len()].fill(true);
                        }
                    }
                    self.flush();
                    if self.adaptive {
                        self.predictor.finish_submission(false);
                    }
                    self.metrics.staging_bytes = self.metrics.staging_bytes.max(self.used);
                    let queue = std::mem::take(&mut self.queue);
                    self.metrics.copies += queue.len();
                    let mut taken = 0;
                    take_queued_pieces(&queue, |q| (Some(0), q.pieces), |_| {
                        // Opaque mock retirement callback (one invocation per cut).
                        black_box(());
                        taken += 1;
                    });
                    assert_eq!(taken, self.metrics.cuts - cuts_before);
                    for q in &queue {
                        let at = q.at as usize;
                        let len = q.len as usize;
                        let offset = q.offset as usize;
                        self.metrics.bytes += len;
                        if let Some(result) = result.as_mut() {
                            assert!(touched.as_ref().unwrap()[at..at + len].iter().all(|&b| b));
                            result[at..at + len].copy_from_slice(&self.staging[offset..offset + len]);
                        }
                    }
                    if let Some(reference) = reference.as_ref() {
                        // Every emitted byte was checked against the touched
                        // mask above. Outside it, previous equality holds.
                        // Checking the announced ranges therefore proves
                        // complete batch equality without rescanning the
                        // entire multi-MiB fixture on every small submission.
                        let result = result.as_ref().unwrap();
                        for i in first..end {
                            let at = fixture.destinations[i];
                            assert_eq!(
                                &result[at..at + fixture.len],
                                &reference[at..at + fixture.len],
                                "batch at {first}, write {i}",
                            );
                            touched.as_mut().unwrap()[at..at + fixture.len].fill(false);
                        }
                    }
                    black_box(&self.staging[..self.used]);
                    black_box(&queue);
                    self.used = 0;
                }
                if let Some(reference) = reference.as_ref() {
                    assert!(result.as_ref().unwrap() == reference, "final heap bytes differ");
                }
                std::mem::take(&mut self.metrics)
            }
        }

        // Realistic-size cases use up to 12 MiB of mock staging per arm,
        // with 4 MiB production scratch flushes even within one submission.
        // Keep the original small-write cases for comparison.
        for (count, write_size, batches) in [
            (6_000, None, [128, 2048, 6_000]),
            (13_400, None, [128, 2048, 13_400]),
            (13_400, Some(2048), [128, 2048, 4096]),
            (13_400, Some(3072), [128, 2048, 4096]),
        ] {
            for pattern in ["adjacent", "overlap", "interleaved", "sparse", "scratch_cap", "overlap_then_sparse", "overlap_then_conflict"] {
                let phase_shift = pattern.starts_with("overlap_then_");
                if phase_shift && write_size.is_none() {
                    continue;
                }
                if write_size.is_some() && pattern == "scratch_cap" {
                    continue; // Large realistic batches already hit the scratch cap.
                }
                let size_label = write_size.map_or_else(String::new, |n| format!("_{n}B"));
                for batch in batches {
                    if pattern == "scratch_cap" && batch != count {
                        continue; // Only the full batch exercises the payload cap.
                    }
                    let fixture = Fixture::new(pattern, count, write_size, batch);
                    for prefix in ["feed_mock", "feed_opt", "feed_scratch", "feed_adaptive"] {
                        // Keep the original isolated comparisons; feed_scratch
                        // holds the bulk-copy optimization fixed in both arms.
                        let adaptive = prefix == "feed_adaptive";
                        if phase_shift && !adaptive {
                            continue;
                        }
                        let compare_opt = prefix != "feed_mock" && !adaptive;
                        let compare_scratch = prefix == "feed_scratch";
                        let case = format!("{prefix}_{pattern}{size_label}_{count}_batch_{batch}");
                        let mut arms = [
                            Sink::new(batch, fixture.len, compare_scratch, false),
                            Sink::new(batch, fixture.len, true, compare_scratch || adaptive),
                        ];
                        arms[1].adaptive = adaptive;
                        let baseline = arms[0].run(&fixture, batch, compare_opt, true);
                        let candidate = arms[1].run(&fixture, batch, true, true);
                        if !adaptive && write_size.is_some() && batch * fixture.len > SCRATCH_CAP {
                            assert!(candidate.flushes > count.div_ceil(batch));
                            assert!(candidate.scratch_bytes >= SCRATCH_CAP);
                        }
                        if compare_opt {
                            assert_eq!(baseline, candidate);
                        } else {
                            assert_eq!(baseline.bytes, count * fixture.len);
                            assert!(candidate.bytes <= baseline.bytes);
                            assert!(candidate.copies <= baseline.copies);
                            assert_eq!(baseline.scratch_bytes, 0);
                            if pattern == "sparse" {
                                assert_eq!(candidate.copies, count);
                                assert_eq!(candidate.bytes, baseline.bytes);
                            }
                            if !adaptive && pattern == "scratch_cap" {
                                assert!(candidate.flushes >= 2);
                                assert_eq!(candidate.scratch_bytes, SCRATCH_CAP);
                            }
                            if adaptive {
                                if pattern == "overlap" || phase_shift {
                                    assert!(candidate.copies < baseline.copies);
                                    assert!(candidate.bytes < baseline.bytes);
                                    if phase_shift {
                                        // At most 40 buffered writes per
                                        // submission, never the sparse suffix.
                                        let cap = (40 * fixture.len).next_power_of_two()
                                            + MAX_SPAN_BYTES as usize;
                                        assert!(candidate.scratch_bytes <= cap);
                                        assert!(candidate.flushes <= count.div_ceil(batch));
                                    }
                                } else {
                                    assert_eq!(baseline, candidate);
                                }
                            }
                        }

                        // Warm each arm independently, retaining its reusable buffers.
                        for (i, arm) in arms.iter_mut().enumerate() {
                            black_box(arm.run(&fixture, batch, compare_opt || i != 0, false));
                        }
                        let mut samples = [0; 2];
                        for _ in 0..4 {
                            for i in [0, 1, 1, 0] {
                                let start = Instant::now();
                                let metrics = black_box(arms[i].run(black_box(&fixture), batch, compare_opt || i != 0, false));
                                let ns = start.elapsed().as_nanos();
                                let expected = if i == 0 { &baseline } else { &candidate };
                                assert_eq!(metrics.copies, expected.copies);
                                assert_eq!(metrics.bytes, expected.bytes);
                                assert_eq!(metrics.cuts, expected.cuts);
                                let arm = if i == 0 { "baseline" } else { "candidate" };
                                let sample = samples[i];
                                samples[i] += 1;
                                println!(
                                    "PERFLAB {{\"case\":\"{case}\",\"arm\":\"{arm}\",\"sample\":{sample},\"ns\":{ns},\"copies\":{},\"bytes\":{},\"scratch_bytes\":{},\"metadata_bytes\":{},\"staging_bytes\":{},\"cuts\":{},\"flushes\":{}}}",
                                    metrics.copies, metrics.bytes, metrics.scratch_bytes, metrics.metadata_bytes,
                                    metrics.staging_bytes, metrics.cuts, metrics.flushes,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "manual release benchmark"]
    fn benchmark_heapfeed_outside_and_coalesce() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1. outside() on 4 cards_own ranges x 2,000,000 announcements.
        const ANNOUNCE: usize = 2_000_000;
        let skip = [(0x10_0000, 0x20_0000), (0x40_0000, 0x50_0000), (0x80_0000, 0x90_0000), (0xC0_0000, 0xD0_0000)];
        let ranges = [(0x25_0000, 0x25_1000), (0x35_0000, 0x45_0000), (0x01_0000, 0x02_0000), (0xE0_0000, 0xE1_0000)];

        let t0 = Instant::now();
        let mut old_bytes = 0usize;
        for i in 0..ANNOUNCE {
            let (from, to) = ranges[i & 3];
            for (a, b) in old_outside(black_box(from), black_box(to), black_box(&skip)) {
                old_bytes += b - a;
            }
        }
        let old_outside_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let mut new_bytes = 0usize;
        for i in 0..ANNOUNCE {
            let (from, to) = ranges[i & 3];
            for (a, b) in outside(black_box(from), black_box(to), black_box(&skip)) {
                new_bytes += b - a;
            }
        }
        let new_outside_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(old_bytes, new_bytes);

        println!(
            "heapfeed outside() ({ANNOUNCE} announcements, 4 cards_own ranges): old={old_outside_ms:.2} ms -> new={new_outside_ms:.2} ms ({:.2}x)",
            old_outside_ms / new_outside_ms
        );
    }
}

#[cfg(test)]
mod perflab_warp;
