//! Textures driven by the title's events: placed views, and texture
//! objects the title fills. Textures the host writes hold what the host
//! wrote (`crate::texture`), but for a lock of the title's that writes one
//! ([`lock_written`]).
//!
//! A texture the title places in memory and views with device method 0x230
//! changes only at an event of the title's: the view's creation
//! (`tex_init_loaded_q`, `tex_create`), its rewrite with another first
//! level, and the release of its memory (a placed chunk's release, the
//! pager's unmap). Here:
//!
//! - At a 0x230 call with a texture view ([`placed`]) the host texture
//!   holding exactly the levels the view shows is described (a registry
//!   entry by start address), or the entry's own is to be filled again for
//!   the same description and first level, and its upload is queued in
//!   event order. After the call the texture is made by the first that
//!   needs it ([`Hosted`]), and the levels' bytes are read from the address
//!   the view names and detiled into upload memory, by the layer's texture
//!   thread or by the drain that reaches the upload first ([`Late`]): the
//!   title keeps the memory a view names as it is until it releases it.
//! - A submission puts the queued copies on the host queue ahead of its
//!   lists (`Host::texture_send`, [`take`]), then makes the slots the events
//!   wrote. A slot that shows the same texture at other levels keeps
//!   showing it until every list that can read the slot is ordered after
//!   the new texture's copy ([`hold`], on every path that makes a slot).
//! - Every host view of such a record ([`lookup`]) is the entry's texture,
//!   found by address and description; no title memory is read for it.
//! - A release takes the entries starting in the range out, and the slots
//!   showing their textures are made null at the next drain. Releases: a
//!   placed chunk's, the pager's unmap, and a mip handle's release.
//!
//! A view of memory where a texture object lies (one the title created at
//! that address, or one the host writes) is not the registry's ([`takes`]):
//! its texture is the one `crate::resource::texture_at` makes for it, filled
//! at that object's events (below), or brought from the texture the host
//! writes there (`crate::texture::alias`).
//!
//! Streamed mip levels are held under handles (`crate::mips`), not in title
//! memory. A handle's shown texture is an entry of the registry keyed by
//! the handle (no address is a handle): [`lookup`], [`hold`] and [`linger`]
//! serve its views as any entry's; a texture given to a handle
//! before any drain sent its copies waits behind the entry until one does
//! ([`handle_shows`]). Its uploads and card copies
//! are `crate::mips`' own; no title memory is read for it. One host texture
//! may be the entry of several handles at once, or leave the registry and
//! come back under another handle (`crate::mips`, the kept textures): its
//! drain state (`ready`, `sent`) is the texture's and stays true, as nothing
//! writes it once a handle has shown it; `left` is the registry's, true
//! when the last entry holding it has left.
//!
//! Texture objects the title fills (resource objects: created at an
//! address, committed or in a heap, with no target, depth or unordered
//! flag) take their contents from the title's events too
//! (`crate::resource` `evented`), and so do the textures made for views
//! the title places at the memory of its own object there. A host copy of
//! such a texture is filled whole from its memory when it is made
//! ([`object_made`]: at its first use; when it has both a statement and a
//! slot of the view heap waiting for it, whichever comes second, [`feed`]
//! and `crate::descriptor` `WAITING`; the memory holds what the texture's
//! last event left, the initial data its creation tiled in for the first),
//! and again at each event:
//! the last Unmap of the Maps open on it after a lock that may have
//! written ([`object_unmapped`], the lock's mode left by the detour on
//! `tex_unlock`), and the video write-back. Video planes are texture
//! objects the decoder writes through pointers it keeps, with no lock: at
//! the player's write-back of a decoded set ([`video_written`], a detour on
//! `tex_bink_writeback_frame_planes`) each present plane is read whole at
//! its window-B address. Every such upload goes into the host copies of
//! the textures the title fills at the address (the title's own object and
//! the textures placed views of its memory show), ahead of the next
//! submission's lists (`Host::object_send`,
//! [`take_objects`]); from it a host copy is fed ([`serves`]). Until its
//! first event a host copy holds zeros.
//!
//! A texture whose contents are the host's (a target or unordered access
//! flag, or written by a host copy or resolve) is not filled from title
//! memory, with one exception: the title's lock that writes it. The last
//! Unmap of a lock whose mode may write (as `tex_unlock` states it) says the
//! texture's memory holds its contents then, whoever wrote it before; the
//! memory goes up whole into the texture's own host copy as for a texture
//! the title fills, and a host copy made after it is filled from it
//! ([`lock_written`]). The texture stays the host's otherwise.
//!
//! The registry's host textures are made in the copy state and leave each
//! drain in their resting state ([`Hosted::rest`]: shader read; for a
//! loaded handle's, shader read and copy source). No barrier of the title's
//! is passed to them and no list moves them, but for a loaded handle's
//! texture under a resource object of the title's (`crate::resource`
//! `at_handle`): a list moves that one for a use its resting state does
//! not hold, and back before it closes (`HostList::own_use`).
//!
//! The queue's lock protects the queue: upload memory is made with no lock
//! held and installed under the lock afterwards, what was decided before
//! decided again there ([`upload_then`]).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;

use crate::descriptor::View;

const BUFFER: u32 = 1;
/// The most upload bytes that wait for a submission; past it an event's
/// bytes are read and detiled at the drain instead.
const BOUND: u64 = 256 << 20;
/// Upload memory is cut from buffers of this size; a request over
/// [`OWN_UPLOAD`] gets a buffer of its own.
const ARENA: u64 = 32 << 20;
const OWN_UPLOAD: u64 = 8 << 20;
/// `D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`.
const PLACEMENT: u64 = 512;
/// The host's shader-read state for textures.
const SHADER_READ: D3D12_RESOURCE_STATES =
    D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0);

/// The address a placed view's description names (words 10 and 11).
fn address(desc: &[u32; 16]) -> u64 {
    u64::from(desc[10]) | u64::from(desc[11]) << 32
}

/// Whether `view` is the registry's: a shader view of a texture placed in
/// memory where no texture object lies, or of a mip handle
/// (`crate::mips`).
pub(crate) fn takes(view: &View) -> bool {
    matches!(view, View::Placed(false, r, d) if r[0] != BUFFER
        && (crate::mips::is_handle(address(d)) || crate::resource::object_at(address(d)).is_none()))
}

/// How the levels of a texture of one description, from one first level,
/// go from title memory to the host.
pub(crate) struct Shape {
    /// The console layout of the full description, plane 0.
    layout: larp_formats::texture::Layout,
    /// The title level that is the host texture's level 0.
    base: u32,
    /// The first title level uploaded: the view's first level, or 0 where
    /// the layout does not put the levels from it at the start.
    held: u32,
    /// The host texture's levels.
    levels: u32,
    /// The bytes from the address that hold the uploaded levels: what the
    /// detiling is handed (the whole layout where the levels are one run
    /// per slice).
    size: usize,
    /// The pieces of those bytes read from title memory, (offset, length):
    /// one run from 0. The rest of the `size` bytes is not read.
    runs: Vec<(u64, u64)>,
    /// The bytes of the levels shown: the entry's range.
    len: u64,
    /// The host texture's description (the title's from `base` on).
    desc: [u32; 14],
    footprints: OnceLock<Option<Footprints>>,
}

/// The uploaded subresources as the host lays them out for a copy (offsets
/// from the upload memory's start), and their bytes.
struct Footprints {
    parts: Vec<crate::texture::Part>,
    subresources: Vec<u32>,
    total: u64,
}

impl Shape {
    /// The console layout of the full description.
    pub(crate) fn layout(&self) -> &larp_formats::texture::Layout {
        &self.layout
    }

    /// The title level that is the host texture's level 0, and the first
    /// title level it holds.
    pub(crate) fn levels(&self) -> (u32, u32) {
        (self.base, self.held)
    }

    /// The footprints, worked out from the description of its host
    /// textures (`host`, [`Hosted`]'s).
    fn footprints(&self, host: &D3D12_RESOURCE_DESC) -> Option<&Footprints> {
        self.footprints.get_or_init(|| footprints(host, self.held - self.base, self.base)).as_ref()
    }

    /// Whether the levels it shows, at `start`, meet `[from, to)`.
    fn meets(&self, start: u64, from: u64, to: u64) -> bool {
        if self.runs.len() > 1 {
            self.runs.iter().any(|&(at, len)| start + at < to && start + at + len > from)
        } else {
            start < to && start + self.len.max(1) > from
        }
    }
}

/// The footprints of the subresources from `first` on of a texture with
/// the host description `d`, for title levels from `base` on: of one slice
/// (or a 3D texture) every subresource from `first`; of several slices the
/// levels from `first` of each slice.
fn footprints(d: &D3D12_RESOURCE_DESC, first: u32, base: u32) -> Option<Footprints> {
    let host = crate::host::host()?;
    let mips = u32::from(d.MipLevels).max(1);
    let three_d = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let slices = if three_d { 1 } else { u32::from(d.DepthOrArraySize).max(1) };
    let subresources = mips * slices;
    // The ranges of subresources copied, each (first, count).
    let ranges: Vec<(u32, u32)> = if first == 0 || slices == 1 {
        let first = first.min(subresources - 1);
        vec![(first, subresources - first)]
    } else {
        let first = first.min(mips - 1);
        (0..slices).map(|s| (s * mips + first, mips - first)).collect()
    };
    let mut parts = Vec::with_capacity(subresources as usize);
    let mut subs = Vec::with_capacity(subresources as usize);
    let mut total = 0u64;
    for (start, count) in ranges {
        // (A next range starts on the placement alignment; the first at 0.)
        total = total.next_multiple_of(PLACEMENT);
        let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
        let mut rows = vec![0u32; count as usize];
        let mut bytes = 0;
        // SAFETY: outputs for `count` subresources.
        unsafe {
            host.device.GetCopyableFootprints(
                d,
                start,
                count,
                0,
                Some(footprints.as_mut_ptr()),
                Some(rows.as_mut_ptr()),
                None,
                Some(&mut bytes),
            );
        }
        for (i, (mut footprint, rows)) in footprints.into_iter().zip(rows).enumerate() {
            footprint.Offset += total;
            let sub = start + i as u32;
            let (mip, slice) = if three_d { (sub, 0) } else { (sub % mips, sub / mips) };
            parts.push(crate::texture::Part { mip: base + mip, slice, footprint, rows });
            subs.push(sub);
        }
        total += bytes;
    }
    Some(Footprints { parts, subresources: subs, total })
}

/// The pieces of a texture's memory laid out as `layout` that hold its
/// levels from `first` on, (offset, length), smallest level first in each
/// slice: one run from 0 for one slice (`Layout::bytes_from`), one run per
/// slice for several (slice s at s times the slice's size, its levels from
/// `first` a prefix of it: `tex_mip_commit_levels_q` 0x1443C4850 reads and
/// maps them so per slice). `None` where the layout's slices are not the
/// title's (3D, thick blocks, several samples) and `first` is not 0.
fn runs(layout: &larp_formats::texture::Layout, first: u32) -> Option<Vec<(u64, u64)>> {
    let d = &layout.desc;
    if first == 0 || first >= d.mips {
        return Some(vec![(0, layout.size)]);
    }
    if layout.slices == 1 {
        return Some(vec![(0, layout.bytes_from(first))]);
    }
    if layout.thick || d.dimension == larp_formats::texture::Dimension::Tex3d || d.samples != 1 {
        return None;
    }
    let end = layout.mips[first as usize..]
        .iter()
        .map(|m| match m.tail {
            Some(_) => layout.alignment,
            None => m.offset + u64::from(m.pitch) * u64::from(m.rows) * u64::from(d.element_bytes),
        })
        .max()
        .unwrap_or(layout.slice_size)
        .min(layout.slice_size);
    Some((0..u64::from(layout.slices)).map(|s| (s * layout.slice_size, end)).collect())
}

/// The textures the title placed in `[base, base + len)`, for the line of
/// the allocator whose arena that is (the textures of resources' chunks:
/// a mip texture is at a handle, not an address): how many, the bytes their
/// levels take there, and the bytes of the 4 KiB pages that lie wholly
/// inside them, textures that touch taken as one run.
pub(crate) fn placed_in(base: u64, len: u64) -> (u64, u64, u64) {
    fn pages((start, end): (u64, u64)) -> u64 {
        (end & !0xFFF).saturating_sub((start + 0xFFF) & !0xFFF)
    }
    with_registry(|r| {
        let (mut textures, mut bytes, mut whole) = (0u64, 0u64, 0u64);
        let mut run: Option<(u64, u64)> = None;
        for (&at, e) in r.entries.range(base..base.saturating_add(len)) {
            let end = at + e.shape.size as u64;
            textures += 1;
            bytes += e.shape.size as u64;
            run = match run {
                Some((start, reached)) if at <= reached => Some((start, reached.max(end))),
                Some(closed) => {
                    whole += pages(closed);
                    Some((at, end))
                }
                None => Some((at, end)),
            };
        }
        whole += run.map_or(0, pages);
        (textures, bytes, whole)
    })
}

/// The shape of a mip handle's texture of description `key` that holds the
/// levels from `first` on (`crate::mips`).
pub(crate) fn handle_shape(key: &[u32; 14], first: u32) -> Option<Arc<Shape>> {
    shape(key, first, true)
}

/// Several textures' runs at one address as one list: sorted, joined where
/// they meet.
fn union(mut all: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    all.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(all.len());
    for (at, len) in all {
        match out.last_mut() {
            Some((a, l)) if *a + *l >= at => *l = (*l).max(at + len - *a),
            _ => out.push((at, len)),
        }
    }
    out
}

/// The hash of the runs of `bytes`: of all of them as one when they are a
/// single run from 0.
fn hash_runs(bytes: &[u8], runs: &[(u64, u64)]) -> blake3::Hash {
    if let [(0, len)] = runs {
        return blake3::hash(&bytes[..*len as usize]);
    }
    let mut h = blake3::Hasher::new();
    for &(at, len) in runs {
        h.update(&bytes[at as usize..(at + len) as usize]);
    }
    h.finalize()
}

/// Whether the host takes block-compressed textures whose top level is no
/// multiple of the block.
fn unaligned_blocks() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let Some(host) = crate::host::host() else { return false };
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS8::default();
        // SAFETY: a plain query into a struct of its size.
        let asked = unsafe {
            host.device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS8, (&raw mut o).cast(), size_of_val(&o) as u32)
        };
        let on = asked.is_ok() && o.UnalignedBlockTexturesSupported.as_bool();
        tracing::debug!(
            unaligned_blocks = on,
            "texture events: block-compressed host textures that start at a level smaller than the block{}",
            if on { " are made with that level on top" } else { " keep the title's top level" }
        );
        on
    })
}

/// Shapes by description key, first level shown and whether the texture is
/// a mip handle's (`crate::mips`); `None`: the layout library does not know
/// the description.
static SHAPES: Mutex<BTreeMap<([u32; 14], u32, bool), Option<Arc<Shape>>>> = Mutex::new(BTreeMap::new());

fn shape(key: &[u32; 14], first: u32, handle: bool) -> Option<Arc<Shape>> {
    if let Some(s) = SHAPES.lock().unwrap_or_else(|e| e.into_inner()).get(&(*key, first, handle)) {
        return s.clone();
    }
    let made = make_shape(key, first, handle).map(Arc::new);
    SHAPES.lock().unwrap_or_else(|e| e.into_inner()).insert((*key, first, handle), made.clone());
    made
}

/// The shape of a texture of description `key` whose view shows the levels
/// from `first` on. A placed texture holds them where the layout puts them
/// at the start of its memory (else all levels); a mip handle's texture
/// (`handle`) holds them always, of every slice: its levels come from the
/// handle's reads and card copies, not from title memory.
fn make_shape(key: &[u32; 14], first: u32, handle: bool) -> Option<Shape> {
    let layout = crate::resource::placed_layout(key)?;
    let mips = layout.desc.mips;
    if layout.desc.swizzle.xor() || mips == 0 {
        return None;
    }
    let shown = first > 0 && first < mips;
    let held = if shown && (layout.bytes_from(first) < layout.size || handle) { first } else { 0 };
    let block = layout.desc.block.max(1);
    let top = |n: u32| (n >> held).max(1);
    let unaligned = block > 1 && (top(layout.desc.width) % block != 0 || top(layout.desc.height) % block != 0);
    let base = if held > 0 && unaligned && !unaligned_blocks() { 0 } else { held };
    let size = layout.bytes_from(held);
    let (size, runs) = (size as usize, vec![(0, size)]);
    let len = crate::resource::placed_bytes_from(key, first).unwrap_or(size as u64);
    Some(Shape {
        base,
        held,
        levels: mips - base,
        size,
        runs,
        len,
        desc: crate::resource::placed_desc_from(key, base, mips),
        footprints: OnceLock::new(),
        layout,
    })
}

/// How an event found the registry: no entry at its address, the same
/// description with another first level, another description, the same
/// description and first level.
const NEW: usize = 0;
const LEVELS: usize = 1;
const OTHER: usize = 2;
const AGAIN: usize = 3;
/// The kind of a host texture made for a mip handle (`crate::mips`), in
/// [`Hosted`]'s counts (no event's kind is [`AGAIN`]).
const MIP_HANDLE: usize = 3;

/// A host texture of the registry.
///
/// The event that makes it only describes it. The texture itself is made
/// by the first that needs it ([`Hosted::texture`]): the texture thread,
/// handed the event's upload at once, before it reads the bytes; or, if
/// they come first, the drain that sends the upload or a bind or copy that
/// makes a slot showing it. Nothing of the title's call needs it: the call
/// writes a record, and the levels' footprints follow from the
/// description. Placing a texture in a heap in the title's call took 3.5
/// ms of a 20 ms stretch of the title's serial thread where many views
/// were written (a kernel trace).
struct MadeTexture {
    resource: ID3D12Resource,
    bytes: u64,
    heap_id: u64,
    pool: u8,
}

pub(crate) struct Hosted {
    /// The host's description of it.
    desc: D3D12_RESOURCE_DESC,
    /// The title's description it is made from ([`Shape`]'s).
    title: [u32; 14],
    /// The texture and its placement metadata once made (`None` outside: not
    /// asked yet; `Some(None)`: host had no memory for it). Replaced in-place
    /// when `texheap` compaction finishes a copy.
    made: RwLock<Option<Option<MadeTexture>>>,
    /// Bumped whenever a drain queues an upload or copy into this texture so an
    /// in-flight compaction aborts cleanly if content changed mid-copy.
    write_gen: AtomicU64,
    /// True while a compaction copy for this texture is in flight on GPU.
    relocating: AtomicBool,
    /// The kind of event that made it (not [`AGAIN`]), or [`MIP_HANDLE`].
    kind: usize,
    /// It has had a drain: it is in the shader-read state.
    ready: AtomicBool,
    /// The submission whose lists its first drain's copy went ahead of (0:
    /// not drained yet): a list of a submission before it may run before
    /// the copy ([`hold`]).
    sent: AtomicU64,
    /// Copies into it queued and not drained yet.
    queued: std::sync::atomic::AtomicU32,
    /// Its entry left the registry (released, or replaced by a later event
    /// at its address): a slot held for it is decided again ([`due`]). A
    /// mip handle's texture may be the entry of several handles at once, and
    /// leave and enter again (`crate::mips`, the kept textures): it has left
    /// when the last entry that held it has ([`Hosted::enter`],
    /// [`Hosted::leave`], under the registry's lock).
    left: AtomicBool,
    /// The registry's entries that hold it.
    entries: std::sync::atomic::AtomicU32,
    /// The state each drain leaves it in, where every slot showing it reads
    /// it: the shader-read state ([`SHADER_READ`]); with a copy source too
    /// for a loaded handle's texture ([`Hosted::for_loaded`]).
    rest: D3D12_RESOURCE_STATES,
    /// Diagnostics: the first title level from which every level's bytes
    /// were there at its last read that went into a copy
    /// (`crate::texlevels::NEVER_READ`, `NONE_THERE`), for `crate::texlevels`.
    #[cfg(feature = "diagnostics")]
    present: std::sync::atomic::AtomicU32,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Hosted {}
// SAFETY: as above.
unsafe impl Sync for Hosted {}

// Prune the weak registry incrementally even without VRAM pressure.
struct LiveHosted {
    entries: Vec<Weak<Hosted>>,
    prune_cursor: usize,
}

impl LiveHosted {
    fn prune_some(&mut self, count: usize) {
        for _ in 0..count.min(self.entries.len()) {
            if self.entries.is_empty() {
                self.prune_cursor = 0;
                break;
            }
            self.prune_cursor %= self.entries.len();
            if self.entries[self.prune_cursor].strong_count() == 0 {
                self.entries.swap_remove(self.prune_cursor);
            } else {
                self.prune_cursor += 1;
            }
        }
    }

    // The prune cursor may swap a newer entry into a visited slot. Discovery
    // is opportunistic, so a missed slot is retried on a later pass; absence
    // from a sample never proves that an allocation or heap has disappeared.
    fn sample(&self, cursor: &mut usize, limit: usize) -> Vec<Weak<Hosted>> {
        let len = self.entries.len();
        if len == 0 {
            *cursor = 0;
            return Vec::new();
        }
        let start = *cursor % len;
        let count = limit.min(len);
        let out = (0..count)
            .map(|offset| self.entries[(start + offset) % len].clone())
            .collect();
        *cursor = (start + count) % len;
        out
    }
}

static LIVE_HOSTED: Mutex<LiveHosted> = Mutex::new(LiveHosted {
    entries: Vec::new(), prune_cursor: 0,
});

fn register_live(h: &Arc<Hosted>) -> Arc<Hosted> {
    if texheap_compact_enabled() {
        let mut live = LIVE_HOSTED.lock().unwrap_or_else(|e| e.into_inner());
        live.prune_some(4);
        live.entries.push(Arc::downgrade(h));
    }
    h.clone()
}

/// Host textures of the registry alive, and their bytes; made and retired
/// by event kind (and those of mip handles), since the start.
static ALIVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// The same by what a texture takes of its heap: up to each of
/// [`SIZES`], then more; the count and the bytes.
static ALIVE_BY: [[AtomicU64; 2]; SIZES.len() + 1] = [const { [AtomicU64::new(0), AtomicU64::new(0)] }; SIZES.len() + 1];
/// The bounds of [`ALIVE_BY`]'s classes, in bytes. A texture placed at the
/// default alignment takes 64 KiB at least (`crate::texheap`).
const SIZES: [u64; 7] = [16 << 10, 32 << 10, 64 << 10, 128 << 10, 256 << 10, 1 << 20, 4 << 20];

/// The class of [`ALIVE_BY`] a texture of `bytes` is in.
fn size_class(bytes: u64) -> usize {
    SIZES.iter().position(|&most| bytes <= most).unwrap_or(SIZES.len())
}
static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static RETIRED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Host textures of the registry made, by who needed them first
/// ([`Maker`]), and those the host had no memory for; those made with
/// another description than the one their footprints were worked out from
/// (must be 0).
static MADE_BY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static NOT_MADE: AtomicU64 = AtomicU64::new(0);
static MADE_UNLIKE: AtomicU64 = AtomicU64::new(0);

/// Who needed a registry texture first and so made it.
#[derive(Clone, Copy)]
pub(crate) enum Maker {
    /// The texture thread, before it reads the levels' bytes.
    Thread = 0,
    /// A drain: its upload, or the read the texture thread had not
    /// reached.
    Drain = 1,
    /// A bind or a copy that makes a slot showing it.
    Slot = 2,
}

impl Hosted {
    /// For the levels of `shape`: described, not made yet. `None`: the
    /// description is no texture's.
    fn make(shape: &Shape, kind: usize) -> Option<Hosted> {
        crate::host::host()?;
        let desc = crate::resource::placed_host_desc(&shape.desc)?;
        Some(Hosted {
            desc,
            title: shape.desc,
            made: RwLock::new(None),
            write_gen: AtomicU64::new(0),
            relocating: AtomicBool::new(false),
            kind,
            ready: AtomicBool::new(false),
            sent: AtomicU64::new(0),
            queued: Default::default(),
            left: AtomicBool::new(false),
            entries: Default::default(),
            rest: SHADER_READ,
            #[cfg(feature = "diagnostics")]
            present: std::sync::atomic::AtomicU32::new(crate::texlevels::NEVER_READ),
        })
    }

    /// For the levels of a mip handle's `shape` (`crate::mips`): described,
    /// not made yet. `None`: the description is no texture's.
    pub(crate) fn for_handle(shape: &Shape) -> Option<Arc<Hosted>> {
        let h = Arc::new(Hosted::make(shape, MIP_HANDLE)?);
        Some(register_live(&h))
    }

    /// For a loaded handle's texture of `shape` (`crate::mips`): as
    /// [`Hosted::for_handle`], resting in the shader-read and copy-source
    /// states together, which a view and a copy out of it both read with
    /// no move (`crate::mips::level_image`).
    pub(crate) fn for_loaded(shape: &Shape) -> Option<Arc<Hosted>> {
        let mut hosted = Hosted::make(shape, MIP_HANDLE)?;
        hosted.rest = D3D12_RESOURCE_STATES(SHADER_READ.0 | D3D12_RESOURCE_STATE_COPY_SOURCE.0);
        let h = Arc::new(hosted);
        Some(register_live(&h))
    }

    /// The state each drain leaves it in ([`Hosted::rest`]).
    pub(crate) fn rest(&self) -> D3D12_RESOURCE_STATES {
        self.rest
    }

    /// The host's description of it.
    pub(crate) fn desc(&self) -> &D3D12_RESOURCE_DESC {
        &self.desc
    }

    /// A drain moved it to the shader-read state, ahead of a submission
    /// that is not yet the one readers may rely on ([`Hosted::set_sent`]
    /// is told that one): a mip handle's texture between its first upload
    /// and the completion of its level set.
    pub(crate) fn drained(&self) {
        self.ready.store(true, Relaxed);
    }

    /// Diagnostics: a read of `shape`'s levels at `address` for a copy into
    /// it found `missing` bytes of them not there: the first level from
    /// which all were there is noted ([`complete_from`]).
    #[cfg(feature = "diagnostics")]
    fn read_for_copy(&self, address: u64, shape: &Shape, missing: u64) {
        let present = if missing == 0 { shape.held } else { complete_from(address, shape) };
        self.present.store(present, Relaxed);
    }

    /// Marks this texture as having new GPU upload/copy work queued or sent.
    pub(crate) fn note_written(&self) {
        self.write_gen.fetch_add(1, Relaxed);
    }

    /// The texture, made now if none needed it before (`by`: who asks; one
    /// that asks while another makes it waits for that one's). `None`:
    /// the host had no memory for it, and has none at any later ask.
    pub(crate) fn texture(&self, by: Maker) -> Option<ID3D12Resource> {
        {
            let _diag = matches!(by, Maker::Drain)
                .then(|| crate::stream_diag::Scope::new("texevents.hosted_read_drain"));
            let guard = self.made.read().unwrap_or_else(|e| e.into_inner());
            if let Some(opt) = guard.as_ref() {
                return opt.as_ref().map(|m| m.resource.clone());
            }
        }
        let _diag = crate::stream_diag::Scope::new("texevents.hosted_write_or_create");
        // Declare before the lock so the recording follows its release.
        let _creation;
        let mut guard = self.made.write().unwrap_or_else(|e| e.into_inner());
        if let Some(opt) = guard.as_ref() {
            return opt.as_ref().map(|m| m.resource.clone());
        }
        let _zone = larp_tracy::zone!("texture events: a host texture for the placement");
        if crate::host::host().is_none() {
            *guard = Some(None);
            return None;
        }
        _creation = crate::stream_diag::Scope::new(match by {
            Maker::Thread => "texevents.hosted_create_thread",
            Maker::Drain => "texevents.hosted_create_drain",
            Maker::Slot => "texevents.hosted_create_slot",
        });
        let Some(placed) = crate::resource::placed_host_texture(&self.title) else {
            NOT_MADE.fetch_add(1, Relaxed);
            *guard = Some(None);
            return None;
        };
        // The shim already obtained the exact allocation size. Avoid another
        // driver allocation-info query on every streamed texture creation.
        let bytes = placed.bytes;
        let texture = placed.resource;
        // SAFETY: plain query on a live resource.
        let made = unsafe { texture.GetDesc() };
        // What the footprints go by ([`footprints`]).
        let d = &self.desc;
        let unlike = (made.Dimension, made.Width, made.Height, made.DepthOrArraySize, made.MipLevels)
            != (d.Dimension, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels)
            || (made.Format, made.SampleDesc.Count) != (d.Format, d.SampleDesc.Count);
        if unlike && MADE_UNLIKE.fetch_add(1, Relaxed) == 0 {
            tracing::error!(
                ?made,
                described = ?d,
                "texture events: a host texture was made with another description than the one its levels' \
                 footprints were worked out from (said once; counted)"
            );
        }
        ALIVE[0].fetch_add(1, Relaxed);
        ALIVE[1].fetch_add(bytes, Relaxed);
        let sized = &ALIVE_BY[size_class(bytes)];
        sized[0].fetch_add(1, Relaxed);
        sized[1].fetch_add(bytes, Relaxed);
        MADE[self.kind].fetch_add(1, Relaxed);
        MADE_BY[by as usize].fetch_add(1, Relaxed);
        let res = texture.clone();
        *guard = Some(Some(MadeTexture {
            resource: texture,
            bytes,
            heap_id: placed.heap_id,
            pool: placed.pool,
        }));
        Some(res)
    }

    /// The texture if it was made.
    pub(crate) fn made(&self) -> Option<ID3D12Resource> {
        let _diag = crate::stream_diag::Scope::new("texevents.hosted_made");
        self.made
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()?
            .as_ref()
            .map(|m| m.resource.clone())
    }

    /// Its bytes on the card, if it was made.
    pub(crate) fn bytes(&self) -> Option<u64> {
        self.made
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()?
            .as_ref()
            .map(|m| m.bytes)
    }

    /// The existing allocation's block, if it is a streamed texture.
    pub(crate) fn heap_piece_stats(&self) -> Option<crate::texheap::PieceStats> {
        let texture = self.made()?;
        crate::texheap::piece_stats(&texture)
    }

    /// The host had no memory for it (it never will).
    pub(crate) fn unmade(&self) -> bool {
        matches!(self.made.read().unwrap_or_else(|e| e.into_inner()).as_ref(), Some(None))
    }

    /// An entry of the registry holds it from now on.
    fn enter(&self) {
        self.entries.fetch_add(1, Relaxed);
        self.left.store(false, Relaxed);
    }

    /// An entry that held it left the registry: it has left with the last.
    fn leave(&self) {
        if self.entries.fetch_sub(1, Relaxed) <= 1 {
            self.entries.store(0, Relaxed);
            self.left.store(true, Relaxed);
        }
    }

    /// Whether it has had a drain (it is in the shader-read state).
    pub(crate) fn ready(&self) -> bool {
        self.ready.load(Relaxed)
    }

    /// Its drain is recorded: its copy went ahead of submission `number`'s
    /// lists (the first such number is kept).
    pub(crate) fn set_sent(&self, number: u64) {
        let _ = self.sent.compare_exchange(0, number, Relaxed, Relaxed);
        self.ready.store(true, Relaxed);
    }

    /// Whether every list that runs after a write of a slot now is ordered
    /// after its first copy: the copy is on the queue, and every submission
    /// sent before it has finished (the host's one queue runs them in
    /// order).
    fn copied_before_any_reader(&self) -> bool {
        let sent = self.sent.load(Relaxed);
        sent != 0 && crate::host::finished() + 1 >= sent
    }
}

impl Drop for Hosted {
    fn drop(&mut self) {
        // (One that left before any needed it was never made.)
        let Some(Some(m)) = self.made.get_mut().unwrap_or_else(|e| e.into_inner()).take() else { return };
        ALIVE[0].fetch_sub(1, Relaxed);
        ALIVE[1].fetch_sub(m.bytes, Relaxed);
        let by = &ALIVE_BY[size_class(m.bytes)];
        by[0].fetch_sub(1, Relaxed);
        by[1].fetch_sub(m.bytes, Relaxed);
        RETIRED[self.kind].fetch_add(1, Relaxed);
        // A running submission may still read it.
        crate::host::retire(m.resource);
    }
}

/// Events numbered in their order: an entry carries its last event's
/// number, so a doubt about an entry is settled by a later event at its
/// address (a new number there), whatever texture that event made.
static SERIAL: AtomicU64 = AtomicU64::new(1);

/// A texture the title placed, by its start address.
struct Entry {
    key: [u32; 14],
    /// The first level its last event showed.
    first: u32,
    /// Its last event's number ([`SERIAL`]) and kind ([`NEW`] and the others).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    serial: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    kind: usize,
    shape: Arc<Shape>,
    hosted: Arc<Hosted>,
    /// For the check: the hash of the bytes read for its last upload, and
    /// the frame of its last event.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    hash: Option<blake3::Hash>,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    frame: u64,
    /// With the check: the title's return chain of its last event.
    #[cfg(feature = "diagnostics")]
    chain: [u64; crate::writers::DEPTH],
}

#[derive(Default)]
struct Registry {
    entries: BTreeMap<u64, Entry>,
    /// Title slots whose host slot shows a texture of the registry: by
    /// handle the view it was made from, and by address the handles and
    /// textures.
    by_handle: BTreeMap<u64, Shown>,
    /// Title slots whose record a texture event wrote (device 0x230 through
    /// [`placed`]: the title's own view slot of the texture), with that
    /// record's key (`descriptor::record_key`). A record copied into a slot
    /// is not the slot's own ([`hold`]).
    written: BTreeMap<u64, u64>,
    by_address: BTreeMap<u64, Vec<(u64, Arc<Hosted>)>>,
    /// Title slots whose host slot still shows a texture whose memory the
    /// title released ([`release`]): the view it was made from and the
    /// texture, until the slot is made again or made null ([`linger`]). The
    /// console's slot names the released memory until the title writes it.
    lingering: BTreeMap<u64, (Shown, Arc<Hosted>)>,
    /// By mip handle, in the order exchanged: the entries that wait behind
    /// the handle's entry until a drain has sent their texture's copies
    /// ([`handle_shows`], [`handle_sent`]).
    waiting: BTreeMap<u64, Vec<Entry>>,
    /// Where the check goes on.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    cursor: u64,
}

impl Registry {
    /// The title slot at `handle` is made from `view` of the texture
    /// `found` has, or (none) shows no texture of the registry.
    fn show(&mut self, handle: u64, view: &View, found: &Found) {
        self.forget_slot(handle);
        let (Ok((hosted, _)), View::Placed(_, resource, desc)) = (&found.texture, view) else { return };
        let at = address(desc);
        let mut words = [0; 10];
        words.copy_from_slice(&desc[..10]);
        self.by_handle.insert(handle, Shown { address: at, key: crate::resource::placed_desc_key(resource), view: words });
        self.by_address.entry(at).or_default().push((handle, hosted.clone()));
    }

    fn forget_slot(&mut self, handle: u64) {
        self.lingering.remove(&handle);
        let Some(Shown { address: at, .. }) = self.by_handle.remove(&handle) else { return };
        if let Some(slots) = self.by_address.get_mut(&at) {
            slots.retain(|(h, _)| *h != handle);
            if slots.is_empty() {
                self.by_address.remove(&at);
            }
        }
    }

    /// No entry at `address` after an event that makes none; the event is
    /// the address's last view write. The staged views' entries of the
    /// views written there before it end (`crate::descriptor::stage::left`).
    fn unplace(&mut self, address: u64) {
        self.remove_entry(address);
        crate::descriptor::stage::left(address, address + 1);
    }

    /// The entry at `address` leaves the registry, and those waiting
    /// behind it (a mip handle's, [`handle_shows`]).
    fn remove_entry(&mut self, address: u64) {
        if let Some(e) = self.entries.remove(&address) {
            e.hosted.leave();
        }
        if !self.waiting.is_empty()
            && let Some(waiting) = self.waiting.remove(&address)
        {
            for e in waiting {
                e.hosted.leave();
            }
        }
    }

    /// The starts of the entries whose range meets `[start, end)`.
    fn meeting(&self, start: u64, end: u64) -> Vec<u64> {
        let before = self.entries.range(..start).next_back().filter(|(a, e)| e.shape.meets(**a, start, end)).map(|(a, _)| *a);
        before.into_iter().chain(self.entries.range(start..end).map(|(a, _)| *a)).collect()
    }
}

static REGISTRY: Mutex<Option<Registry>> = Mutex::new(None);

fn with_registry<R>(f: impl FnOnce(&mut Registry) -> R) -> R {
    let mut g = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Registry::default))
}

/// An upload waiting for a drain.
struct Pending {
    late: Arc<Late>,
    /// The frame its event came in.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    frame: u64,
}

/// A queued upload's bytes. The title leaves the memory a view names as it
/// is from the view's write to the memory's release (on the console the GPU
/// reads it there at every draw), so the bytes need not be read inside the
/// title's call: the texture thread reads and detiles them ([`read_late`]),
/// or the drain that reaches the upload first. A release of the memory
/// marks the upload ([`release`], before the memory goes): a read that ends
/// after the mark is thrown away, and none starts.
struct Late {
    hosted: Arc<Hosted>,
    shape: Arc<Shape>,
    address: u64,
    state: Mutex<Bytes>,
    /// Told when a read ends or the upload is dropped (a drain waits for a
    /// read the texture thread is in).
    settled: std::sync::Condvar,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Late {}
// SAFETY: as above.
unsafe impl Sync for Late {}

enum Bytes {
    /// Not read yet.
    Waiting,
    /// One thread is reading them.
    Reading,
    /// In upload memory (the buffer and the offset in it; none: they could
    /// not be detiled, no copy), with the bytes counted against [`BOUND`].
    Read(Option<(ID3D12Resource, u64)>, u64),
    /// Their memory was released first: no copy, only the move to the
    /// shader-read state.
    Dropped,
}

impl Late {
    fn new(hosted: Arc<Hosted>, shape: Arc<Shape>, address: u64) -> Arc<Late> {
        Arc::new(Late { hosted, shape, address, state: Mutex::new(Bytes::Waiting), settled: std::sync::Condvar::new() })
    }

    fn state(&self) -> std::sync::MutexGuard<'_, Bytes> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Reads and detiles `late`'s bytes unless that is done, being done by the
/// other reader (a drain then waits for it) or of no use any more.
/// `by_drain`: a drain reads what the texture thread has not reached; the
/// texture thread leaves an upload over the upload bound to the drain.
fn read_late(late: &Late, by_drain: bool) {
    let claim = by_drain.then(|| crate::stream_diag::Scope::new("texevents.late_claim_drain"));
    let wait;
    {
        let mut state = late.state();
        wait = (by_drain && matches!(*state, Bytes::Reading))
            .then(|| crate::stream_diag::Scope::new("texevents.late_wait_worker"));
        while by_drain && matches!(*state, Bytes::Reading) {
            state = late.settled.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        if !matches!(*state, Bytes::Waiting) {
            return;
        }
        *state = Bytes::Reading;
    }
    drop(wait);
    drop(claim);
    let _zone = larp_tracy::zone!("texture events: detile");
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    // No lock is held over the read: a release marks the upload and goes on.
    let settle = |to: Bytes| {
        let mut state = late.state();
        let kept = matches!(*state, Bytes::Reading);
        if kept {
            *state = to;
        }
        drop(state);
        late.settled.notify_all();
        kept
    };
    // The host texture, if no slot needed it yet: here, on the texture
    // thread, for nearly every one. One the host has no memory for has no
    // copy, and its entry leaves: its views read null.
    if late.hosted.texture(if by_drain { Maker::Drain } else { Maker::Thread }).is_none() {
        if settle(Bytes::Read(None, 0)) {
            add(REFUSED, 1);
            let gone = with_registry(|r| {
                let its = r.entries.get(&late.address).is_some_and(|e| Arc::ptr_eq(&e.hosted, &late.hosted));
                if its {
                    r.unplace(late.address);
                }
                its
            });
            if gone {
                told(late.address);
            }
        }
        return;
    }
    let footprints = late.shape.footprints(&late.hosted.desc);
    let memory = footprints.and_then(|f| {
        upload_then(
            f.total,
            |q| by_drain || q.bytes == 0 || q.bytes + f.total <= BOUND,
            |q, cut| {
                if !by_drain {
                    q.bytes += f.total;
                }
                cut
            },
        )
    });
    let (Some(f), Some((buffer, offset, at))) = (footprints, memory) else {
        // No upload memory: the drain's turn, which goes without the copy.
        settle(if by_drain { Bytes::Read(None, 0) } else { Bytes::Waiting });
        return;
    };
    let mut hash = None;
    let reader = if by_drain { Reader::Drain } else { Reader::Thread };
    let (detiled, _missing) = {
        let _diag = crate::stream_diag::Scope::new(if by_drain {
            "texevents.late_read_detile_drain"
        } else {
            "texevents.late_read_detile_thread"
        });
        with_runs(late.address, late.shape.size, &late.shape.runs, reader, |tiled| {
            if check_on() {
                hash = Some(hash_runs(tiled, &late.shape.runs));
            }
            crate::texture::detile_into(&late.shape.layout, tiled, at, &f.parts)
        })
    };
    let counted = if by_drain { 0 } else { f.total };
    if !settle(Bytes::Read(detiled.then_some((buffer, offset)), counted)) {
        // Released while it was read: the bytes may be anything.
        add(READ_RELEASED, 1);
        return;
    }
    #[cfg(feature = "diagnostics")]
    add(if by_drain { DRAIN_READ_US } else { LATE_US }, began.elapsed().as_micros() as u64);
    if !detiled {
        add(NOT_DETILED, 1);
        return;
    }
    add(if by_drain { BYTES_AT_DRAIN } else { BYTES_AT_EVENT }, f.total);
    if by_drain {
        add(DEFERRED, 1);
    }
    #[cfg(feature = "diagnostics")]
    late.hosted.read_for_copy(late.address, &late.shape, _missing);
    // (Bytes not there are counted in diagnostics builds only.)
    if hash.is_some() || _missing > 0 {
        with_registry(|r| {
            if let Some(e) = r.entries.get_mut(&late.address)
                && Arc::ptr_eq(&e.hosted, &late.hosted)
            {
                if hash.is_some() {
                    e.hash = hash;
                }
                #[cfg(feature = "diagnostics")]
                {
                    let serial = e.serial;
                    not_there(r, (late.address, serial), &late.shape, _missing, by_drain, crate::frame::current());
                }
            }
        });
    }
}

/// Hands `late` to the texture thread, started at the first one. Without
/// the thread the drain reads it.
fn send_late(late: &Arc<Late>) {
    static THREAD: OnceLock<Option<Mutex<std::sync::mpsc::Sender<Arc<Late>>>>> = OnceLock::new();
    let thread = THREAD.get_or_init(|| {
        let (send, receive) = std::sync::mpsc::channel::<Arc<Late>>();
        let work = move || {
            crate::host::frame_thread();
            for late in receive {
                read_late(&late, false);
            }
        };
        match std::thread::Builder::new().name("larp-textures".into()).spawn(work) {
            Ok(_) => Some(Mutex::new(send)),
            Err(e) => {
                tracing::warn!("texture events: no texture thread, the drains read the textures' bytes: {e}");
                None
            }
        }
    });
    if let Some(send) = thread {
        let _ = send.lock().unwrap_or_else(|e| e.into_inner()).send(late.clone());
    }
}

struct Arena {
    buffer: ID3D12Resource,
    data: *mut u8,
    used: u64,
    trace_id: u64,
    trace_source: u64,
    origin_demand: u64,
    // Only the never-written standby interval is timed here. Actual GPU
    // ownership remains tied to the live resource and its existing users.
    ready_ms: Option<u64>,
}

impl Arena {
    fn new(buffer: ID3D12Resource, data: *mut u8, source: trace::Source) -> Self {
        Self { buffer, data, used: 0, trace_id: trace::id(), trace_source: source as u64,
            origin_demand: trace::current_id(), ready_ms: None }
    }

    fn trace_install(&self, standby: bool) {
        if self.trace_id != 0 {
            trace::event(trace::Event::ArenaInstall,self.trace_id,ARENA,self.trace_source,u64::from(standby),self.origin_demand);
        }
    }

    fn trace_remove(&self) {
        if self.trace_id != 0 {
            trace::event(trace::Event::ArenaRemove,self.trace_id,self.trace_source,0,0,0);
        }
    }
}

// SAFETY: the live, mapped D3D12 resource owns the mapping. Moving an arena
// between threads does not access its bytes; only a caller holding a cut
// writes its disjoint range, and QUEUE serializes cuts.
unsafe impl Send for Arena {}

const AHEAD_REFILL_AT: u64 = ARENA / 2;
const AHEAD_MIN_RAM: u64 = 2 << 30;
const AHEAD_RETRY: Duration = Duration::from_secs(5);
const AHEAD_NOFIT_RETRY: Duration = Duration::from_millis(100);
const AHEAD_CHECK: Duration = Duration::from_secs(1);

// One slot, including work in flight. No arena that has ever been cut is
// returned here, even if its GPU submission has finished.
enum AheadSlot<T> {
    Idle,
    Requested,
    Creating,
    Ready(T),
}

struct Ahead<T> {
    slot: AheadSlot<T>,
    retry_at: Option<Instant>,
}

impl<T> Ahead<T> {
    const fn new() -> Self {
        Self { slot: AheadSlot::Idle, retry_at: None }
    }

    fn request(&mut self, now: Instant) -> bool {
        if !matches!(self.slot, AheadSlot::Idle) || self.retry_at.is_some_and(|at| now < at) {
            return false;
        }
        self.slot = AheadSlot::Requested;
        true
    }

    fn begin(&mut self) -> bool {
        if !matches!(self.slot, AheadSlot::Requested) {
            return false;
        }
        self.slot = AheadSlot::Creating;
        true
    }

    fn complete(&mut self, made: Option<T>, now: Instant) {
        self.complete_with_retry(made, now, AHEAD_RETRY);
    }

    fn complete_with_retry(&mut self, made: Option<T>, now: Instant, retry: Duration) {
        debug_assert!(matches!(self.slot, AheadSlot::Creating));
        if let Some(made) = made {
            self.slot = AheadSlot::Ready(made);
            self.retry_at = None;
        } else {
            self.slot = AheadSlot::Idle;
            self.retry_at = Some(now + retry);
        }
    }

    fn take(&mut self) -> Option<T> {
        if !matches!(self.slot, AheadSlot::Ready(_)) {
            return None;
        }
        match std::mem::replace(&mut self.slot, AheadSlot::Idle) {
            AheadSlot::Ready(arena) => Some(arena),
            _ => unreachable!(),
        }
    }

    fn discard(&mut self, now: Instant) -> Option<T> {
        let spare = self.take()?;
        self.retry_at = Some(now + AHEAD_RETRY);
        Some(spare)
    }
}

static AHEAD: Mutex<Ahead<Arena>> = Mutex::new(Ahead::new());
use crate::heaps::{trace, reserve_v30};
// Advisory only: never replace the authoritative slot state, retry deadline
// or try_lock. Updated with AHEAD held, not on the hot producer fast path.
static AHEAD_ACTIVE: AtomicBool = AtomicBool::new(false);
static V30_AHEAD: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
// Forecast-requested, redundant lock attempts avoided, proactive prepares,
// proactive success, proactive failure/defer, ready reused, ready dropped,
// completed standby byte-ms (never counts live time twice).

fn update_ahead_hint(slot: &Ahead<Arena>) {
    if crate::perf_flags::heap_v30_standby() {
        AHEAD_ACTIVE.store(!matches!(slot.slot,AheadSlot::Idle), Relaxed);
    }
}

fn standby_tracking() -> bool {
    crate::perf_flags::heap_v30_diag() || crate::perf_flags::heap_v30_standby()
}

fn standby_ready(arena: &mut Arena) {
    arena.trace_install(true);
    if standby_tracking() { arena.ready_ms = Some(crate::heaps::reserve_now_ms()); }
}

fn standby_end(arena: &mut Arena, used: bool) {
    if let Some(born) = arena.ready_ms.take() {
        let age = crate::heaps::reserve_now_ms().saturating_sub(born);
        V30_AHEAD[if used {5} else {6}].fetch_add(1,Relaxed);
        V30_AHEAD[7].fetch_add(ARENA.saturating_mul(age),Relaxed);
    }
}

fn v30_refill(q: &Queue, legacy: bool) -> bool {
    if !crate::perf_flags::heap_v30_standby() && !crate::perf_flags::heap_v30_predict() { return legacy; }
    let remaining = q.arena.as_ref().map_or(0, |a| ARENA.saturating_sub(a.used));
    let forecast = reserve_v30::forecast(crate::heaps::reserve_now_ms(),remaining) == Some(true);
    if forecast {
        crate::heaps::note_predicted_demand();
        if !legacy && crate::perf_flags::heap_v30_standby() {
            V30_AHEAD[0].fetch_add(1,Relaxed);
        }
    }
    legacy || (forecast && crate::perf_flags::heap_v30_standby())
}

// Only the existing single worker may prepare a further backing heap. The
// mapped standby is published first, so this never delays its availability.
// The heap allocator still requires a genuine NoFit, RAM and spare cap.
fn v30_prepare_after_ready() {
    if !crate::perf_flags::heap_v30_predict() || !crate::perf_flags::heap_v28_precreate()
        || reserve_v30::forecast(crate::heaps::reserve_now_ms(),ARENA) != Some(true)
        || !ahead_ram_ok()
    { return; }
    if !AHEAD.try_lock().is_ok_and(|s| matches!(s.slot,AheadSlot::Ready(_))) { return; }
    crate::heaps::note_predicted_demand();
    let Some(host) = crate::host::host() else { return; };
    V30_AHEAD[2].fetch_add(1,Relaxed);
    let result = host.prepare_upload_heap_ahead(ARENA);
    V30_AHEAD[if result.is_ok() {3} else {4}].fetch_add(1,Relaxed);
}
static AHEAD_THREAD: OnceLock<Option<std::thread::Thread>> = OnceLock::new();
// Cumulative: standby hits, inline misses, created, failed, pressure drops.
static AHEAD_COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
// V2.8: only confirmed NoFit may recover on the next demand after a
// short cooldown. Keep this hint separate from the authoritative slot so
// ordinary cuts never need its lock while recovery is not pending.
static AHEAD_RECOVERING: AtomicBool = AtomicBool::new(false);
// NoFit failures, hard failures, recovery requests, inline allocations
// avoided by the second QUEUE/standby check.
static AHEAD_V28_COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
// Optional precreation: attempts, prepared, NoFit, hard failures, arenas recovered.
static AHEAD_PRECREATE_COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AheadFailure {
    NoFit,
    Hard,
}

fn ahead_retry(failure: AheadFailure) -> Duration {
    match failure {
        AheadFailure::NoFit => AHEAD_NOFIT_RETRY,
        AheadFailure::Hard => AHEAD_RETRY,
    }
}

fn ahead_ram_ok() -> bool {
    crate::host::available_physical_ram().is_some_and(|bytes| bytes >= AHEAD_MIN_RAM)
}

fn ahead_worker() {
    // The starter publishes AHEAD_THREAD before waking us, so a hit/refill
    // cannot race the OnceLock initialization and wait for the starter.
    while AHEAD_THREAD.get().is_none() {
        std::thread::park();
    }
    crate::host::frame_thread();
    loop {
        let (create, ready) = {
            let mut slot = AHEAD.lock().unwrap_or_else(|e| e.into_inner());
            (slot.begin(), matches!(slot.slot, AheadSlot::Ready(_)))
        };
        if create {
            arena_diag::request(arena_diag::Kind::Ahead, ARENA);
            let mut trace_scope = trace::Scope::new(trace::Source::TexAhead,ARENA);
            if crate::perf_flags::heap_v28() {
                let result = make_ahead_v28();
                let mut slot = AHEAD.lock().unwrap_or_else(|e| e.into_inner());
                match result {
                    Ok(mut arena) => {
                        standby_ready(&mut arena);
                        arena_diag::ahead_ready();
                        AHEAD_COUNTS[2].fetch_add(1, Relaxed);
                        AHEAD_RECOVERING.store(false, Relaxed);
                        slot.complete(Some(arena), Instant::now());
                        trace_scope.success();
                    }
                    Err(failure) => {
                        AHEAD_COUNTS[3].fetch_add(1, Relaxed);
                        let no_fit = failure == AheadFailure::NoFit;
                        AHEAD_V28_COUNTS[if no_fit { 0 } else { 1 }].fetch_add(1, Relaxed);
                        AHEAD_RECOVERING.store(no_fit, Relaxed);
                        slot.complete_with_retry(None, Instant::now(), ahead_retry(failure));
                    }
                }
                update_ahead_hint(&slot);
                let ready = matches!(slot.slot,AheadSlot::Ready(_));
                drop(slot);
                if ready { v30_prepare_after_ready(); }
            } else {
                // Optional work fails closed on unknown/low available RAM.
                // Driver allocation and mapping are entirely outside QUEUE/AHEAD.
                let made = if ahead_ram_ok() {
                    let _scope = crate::stream_diag::Scope::new("texevents.upload_ahead_allocate");
                    let attempt = arena_diag::begin(arena_diag::Kind::Ahead, ARENA);
                    let made = crate::host::host().and_then(|host| {
                        let (buffer, data) = host.upload_buffer_ahead(ARENA)?;
                        crate::host::name(&buffer, || "texture events' standby upload memory".into());
                        Some(Arena::new(buffer,data,trace::Source::TexAhead))
                    });
                    attempt.finish(made.is_some());
                    made
                } else {
                    None
                };
                // RAM can change during the driver call. Drop outside both locks.
                let mut made = if made.is_some() && !ahead_ram_ok() {
                    arena_diag::ahead_pressure_drop();
                    None
                } else { made };
                AHEAD_COUNTS[if made.is_some() { 2 } else { 3 }].fetch_add(1, Relaxed);
                let mut slot = AHEAD.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(arena) = &mut made { arena_diag::ahead_ready(); standby_ready(arena); trace_scope.success(); }
                slot.complete(made, Instant::now());
                update_ahead_hint(&slot);
            }
        } else if ready && !ahead_ram_ok() {
            let mut slot = AHEAD.lock().unwrap_or_else(|e| e.into_inner());
            let mut spare = slot.discard(Instant::now());
            if let Some(arena) = &mut spare { standby_end(arena,false); arena.trace_remove(); }
            update_ahead_hint(&slot);
            drop(slot);
            if spare.is_some() {
                arena_diag::ahead_pressure_drop();
                AHEAD_COUNTS[4].fetch_add(1, Relaxed);
            }
            drop(spare);
        }
        // A ready spare is checked even when the game stops streaming.
        // Otherwise the worker sleeps until requested; unpark retains a
        // wakeup that arrives between this check and parking.
        let ready = {
            let slot = AHEAD.lock().unwrap_or_else(|e| e.into_inner());
            if matches!(slot.slot, AheadSlot::Requested) {
                continue;
            }
            matches!(slot.slot, AheadSlot::Ready(_))
        };
        if ready {
            std::thread::park_timeout(AHEAD_CHECK);
        } else {
            std::thread::park();
        }
    }
}

// Only an authoritative no-fit may prepare a heap, and only once per
// request. Even after successful preparation the arena must be obtained
// through the normal existing-piece-only path, not assumed reserved.
fn ahead_with_precreate<T>(
    first: Result<T, AheadFailure>,
    enabled: bool,
    prepare: impl FnOnce() -> Result<(), AheadFailure>,
    retry: impl FnOnce() -> Result<T, AheadFailure>,
) -> Result<T, AheadFailure> {
    match first {
        Err(AheadFailure::NoFit) if enabled => {
            prepare()?;
            retry()
        }
        other => other,
    }
}

fn classify_ahead_error(error: crate::heaps::UploadAheadError) -> AheadFailure {
    match error {
        crate::heaps::UploadAheadError::NoFit => AheadFailure::NoFit,
        crate::heaps::UploadAheadError::Failed => AheadFailure::Hard,
    }
}

// Unknown RAM, driver/Map failure and pressure after creation remain hard
// failures. Called only by the single ahead worker while its slot is Creating.
// No resource is allocated or dropped under AHEAD or QUEUE.
fn make_ahead_v28() -> Result<Arena, AheadFailure> {
    if !ahead_ram_ok() {
        return Err(AheadFailure::Hard);
    }
    let _scope = crate::stream_diag::Scope::new("texevents.upload_ahead_allocate");
    let host = crate::host::host().ok_or(AheadFailure::Hard)?;
    let existing = || {
        let attempt = arena_diag::begin(arena_diag::Kind::Ahead, ARENA);
        let result = host.upload_buffer_ahead_v28(ARENA);
        attempt.finish(result.is_ok());
        // Pressure can change even during a failed driver call.
        if !ahead_ram_ok() {
            if result.is_ok() { arena_diag::ahead_pressure_drop(); }
            return Err(AheadFailure::Hard);
        }
        result.map_err(classify_ahead_error)
    };
    let first = existing();
    let (buffer, data) = ahead_with_precreate(
        first,
        crate::perf_flags::heap_v28_precreate(),
        || {
            if !ahead_ram_ok() {
                return Err(AheadFailure::Hard);
            }
            AHEAD_PRECREATE_COUNTS[0].fetch_add(1, Relaxed);
            let _scope = crate::stream_diag::Scope::new("texevents.upload_ahead_prepare_heap");
            let result = host.prepare_upload_heap_ahead(ARENA).map_err(classify_ahead_error);
            let result = if ahead_ram_ok() { result } else { Err(AheadFailure::Hard) };
            AHEAD_PRECREATE_COUNTS[match result {
                Ok(()) => 1,
                Err(AheadFailure::NoFit) => 2,
                Err(AheadFailure::Hard) => 3,
            }].fetch_add(1, Relaxed);
            result
        },
        || {
            if !ahead_ram_ok() {
                return Err(AheadFailure::Hard);
            }
            let result = existing();
            if result.is_ok() {
                AHEAD_PRECREATE_COUNTS[4].fetch_add(1, Relaxed);
            }
            result
        },
    )?;
    crate::host::name(&buffer, || "texture events' standby upload memory".into());
    Ok(Arena::new(buffer,data,trace::Source::TexAhead))
}

pub(crate) fn report_upload_ahead() {
    arena_diag::report();
    if crate::perf_flags::heap_v30_standby() || crate::perf_flags::heap_v30_predict() || crate::perf_flags::heap_v30_diag() {
        let [forecast_requests,skipped,proactive_attempts,proactive_ok,proactive_deferred,standby_used,standby_dropped,standby_byte_ms] =
            V30_AHEAD.each_ref().map(|n| n.load(Relaxed));
        tracing::info!(forecast_requests,skipped,proactive_attempts,proactive_ok,proactive_deferred,
            standby_used,standby_dropped,standby_byte_ms,"heap V3 standby cumulative");
    }
    if crate::perf_flags::heap_v27() {
        tracing::info!(
            hits = AHEAD_COUNTS[0].load(Relaxed),
            inline_misses = AHEAD_COUNTS[1].load(Relaxed),
            created = AHEAD_COUNTS[2].load(Relaxed),
            failed = AHEAD_COUNTS[3].load(Relaxed),
            pressure_drops = AHEAD_COUNTS[4].load(Relaxed),
            "texture upload-ahead cumulative"
        );
        if crate::perf_flags::heap_v28() {
            tracing::info!(
                no_fit = AHEAD_V28_COUNTS[0].load(Relaxed),
                hard_failures = AHEAD_V28_COUNTS[1].load(Relaxed),
                recovery_requests = AHEAD_V28_COUNTS[2].load(Relaxed),
                inline_rechecks_saved = AHEAD_V28_COUNTS[3].load(Relaxed),
                "texture upload-ahead V2.8 recovery cumulative"
            );
            if crate::perf_flags::heap_v28_precreate() {
                tracing::info!(
                    attempts = AHEAD_PRECREATE_COUNTS[0].load(Relaxed),
                    prepared = AHEAD_PRECREATE_COUNTS[1].load(Relaxed),
                    no_fit = AHEAD_PRECREATE_COUNTS[2].load(Relaxed),
                    hard_failures = AHEAD_PRECREATE_COUNTS[3].load(Relaxed),
                    arenas_recovered = AHEAD_PRECREATE_COUNTS[4].load(Relaxed),
                    "texture upload-ahead precreate cumulative"
                );
            }
        }
    }
}

// Called only outside QUEUE. Producers never wait for the worker or its
// slot lock. Exactly one successful request may start the worker.
fn request_ahead() {
    if AHEAD_THREAD.get().is_some_and(Option::is_none) {
        return;
    }
    if crate::perf_flags::heap_v30_standby() && AHEAD_ACTIVE.load(Relaxed) {
        // Ready/creating/requested; original authoritative slot would
        // reject this request anyway. Never suppress Idle/recovery.
        if crate::perf_flags::heap_v30_diag() { V30_AHEAD[1].fetch_add(1,Relaxed); }
        return;
    }
    let requested = AHEAD.try_lock().is_ok_and(|mut slot| {
        if !slot.request(Instant::now()) {
            return false;
        }
        update_ahead_hint(&slot);
        if crate::perf_flags::heap_v28() && AHEAD_RECOVERING.swap(false, Relaxed) {
            AHEAD_V28_COUNTS[2].fetch_add(1, Relaxed);
        }
        true
    });
    if !requested {
        return;
    }
    let worker = AHEAD_THREAD.get_or_init(|| {
        match std::thread::Builder::new().name("larp-upload-ahead".into()).spawn(ahead_worker) {
            Ok(thread) => Some(thread.thread().clone()),
            Err(e) => {
                tracing::warn!("texture upload-ahead worker unavailable: {e}");
                AHEAD_COUNTS[3].fetch_add(1, Relaxed);
                None
            }
        }
    });
    if let Some(worker) = worker {
        worker.unpark();
    }
}

#[cfg(test)]
mod upload_ahead_tests {
    use super::*;

    #[test]
    fn only_one_requested_creating_or_ready_slot() {
        let now = Instant::now();
        let mut ahead = Ahead::new();
        assert!(ahead.request(now));
        assert!(!ahead.request(now));
        assert!(ahead.take().is_none());
        assert!(ahead.begin());
        assert!(!ahead.begin());
        assert!(!ahead.request(now));
        assert!(ahead.take().is_none());
        ahead.complete(Some(7), now);
        assert!(!ahead.request(now));
        assert!(!ahead.begin());
        assert_eq!(ahead.take(), Some(7));
        assert_eq!(ahead.take(), None);
        assert!(ahead.request(now));
    }

    #[test]
    fn failed_refill_and_pressure_discard_back_off() {
        let now = Instant::now();
        let mut ahead = Ahead::new();
        assert!(ahead.request(now));
        assert!(ahead.begin());
        ahead.complete(None, now);
        assert!(!ahead.request(now));
        assert!(!ahead.request(now + AHEAD_RETRY / 2));
        let retry = now + AHEAD_RETRY;
        assert!(ahead.request(retry));
        assert!(ahead.begin());
        ahead.complete(Some(42), retry);
        assert_eq!(ahead.discard(retry), Some(42));
        assert!(ahead.take().is_none());
        assert!(!ahead.request(retry));
        assert!(ahead.request(retry + AHEAD_RETRY));
    }

    #[test]
    fn pressure_discard_cannot_cancel_an_inflight_refill() {
        let now = Instant::now();
        let mut ahead = Ahead::new();
        assert!(ahead.request(now));
        assert!(ahead.begin());
        assert_eq!(ahead.discard(now), None);
        assert!(!ahead.request(now));
        ahead.complete(Some(1), now);
        assert_eq!(ahead.take(), Some(1));
    }

    #[test]
    fn confirmed_no_fit_retries_early_but_hard_failures_do_not() {
        let now = Instant::now();
        let mut ahead = Ahead::<u32>::new();
        assert!(ahead.request(now));
        assert!(ahead.begin());
        ahead.complete_with_retry(None, now, ahead_retry(AheadFailure::NoFit));
        assert!(!ahead.request(now + AHEAD_NOFIT_RETRY / 2));
        let retry = now + AHEAD_NOFIT_RETRY;
        assert!(ahead.request(retry));
        assert!(!ahead.request(retry));
        assert!(ahead.begin());
        ahead.complete_with_retry(None, retry, ahead_retry(AheadFailure::Hard));
        assert!(!ahead.request(retry + AHEAD_NOFIT_RETRY));
        assert!(ahead.request(retry + AHEAD_RETRY));
    }

    #[test]
    fn no_fit_recovery_preserves_single_slot_and_pressure_cooldown() {
        let now = Instant::now();
        let mut ahead = Ahead::new();
        assert!(ahead.request(now));
        assert!(ahead.begin());
        ahead.complete_with_retry(None, now, ahead_retry(AheadFailure::NoFit));
        let retry = now + AHEAD_NOFIT_RETRY;
        assert!(ahead.request(retry));
        assert!(ahead.begin());
        assert!(!ahead.request(retry + AHEAD_RETRY));
        ahead.complete(Some(17), retry);
        assert!(!ahead.request(retry + AHEAD_RETRY));
        assert_eq!(ahead.discard(retry), Some(17));
        assert_eq!(ahead.take(), None);
        assert!(!ahead.request(retry + AHEAD_NOFIT_RETRY));
        assert!(ahead.request(retry + AHEAD_RETRY));
    }

    #[test]
    fn precreate_is_opt_in_and_only_for_authoritative_no_fit() {
        assert_eq!(
            ahead_with_precreate(Ok(7), true, || panic!("already fits"), || panic!("already fits")),
            Ok(7)
        );
        assert_eq!(
            ahead_with_precreate::<u32>(
                Err(AheadFailure::NoFit), false, || panic!("disabled"), || panic!("disabled"),
            ),
            Err(AheadFailure::NoFit)
        );
        assert_eq!(
            ahead_with_precreate::<u32>(
                Err(AheadFailure::Hard), true, || panic!("hard failure"), || panic!("hard failure"),
            ),
            Err(AheadFailure::Hard)
        );
    }

    #[test]
    fn successful_precreate_retries_once_and_preserves_retry_result() {
        assert_eq!(
            ahead_with_precreate(Err(AheadFailure::NoFit), true, || Ok(()), || Ok(42)),
            Ok(42)
        );
        for failure in [AheadFailure::NoFit, AheadFailure::Hard] {
            assert_eq!(
                ahead_with_precreate::<u32>(Err(AheadFailure::NoFit), true, || Ok(()), || Err(failure)),
                Err(failure)
            );
            assert_eq!(
                ahead_with_precreate::<u32>(
                    Err(AheadFailure::NoFit), true, || Err(failure), || panic!("prepare failed"),
                ),
                Err(failure)
            );
        }
    }
}

#[derive(Default)]
struct Queue {
    uploads: Vec<Pending>,
    /// Title slots the events wrote, to make at the drain.
    mirrors: Vec<u64>,
    /// Title slots to make null at the drain if their host slot still shows
    /// that texture (its memory was released).
    unbind: Vec<(u64, Arc<Hosted>)>,
    /// Upload bytes waiting.
    bytes: u64,
    arena: Option<Arena>,
    /// Uploads into title texture objects' host copies (the video planes),
    /// in event order, their bytes taken at the event ([`take_objects`]).
    objects: Vec<ObjectUpload>,
}
// SAFETY: D3D12 objects are free-threaded; the arena's mapping is written
// only by the thread that cut the piece.
unsafe impl Send for Queue {}

/// Upload memory a cut lacks ([`Queue::cut`]): a buffer of its own of
/// that many bytes, or a new arena.
enum Want {
    Own(u64),
    Arena,
}

#[path = "tex_arena_diag.rs"]
mod arena_diag;

impl Want {
    fn diag_kind(&self) -> arena_diag::Kind {
        match self {
            Want::Own(_) => arena_diag::Kind::Own,
            Want::Arena => arena_diag::Kind::Arena,
        }
    }

    fn diag_bytes(&self) -> u64 {
        match self {
            Want::Own(len) => *len,
            Want::Arena => ARENA,
        }
    }
}

/// Upload memory made for a [`Want`], with no lock held ([`make_upload`]).
enum Made {
    Own(ID3D12Resource, *mut u8),
    Arena(Arena),
}

/// A cut of upload memory: the buffer, the offset in it, where the CPU
/// writes the bytes.
type Cut = (ID3D12Resource, u64, *mut u8);

/// The upload memory `want` asks for. Called with no lock held: a creation
/// is a driver call.
fn make_upload(want: Want) -> Option<Made> {
    let mut trace_scope = trace::Scope::new(match &want {Want::Arena=>trace::Source::TexArena,Want::Own(_)=>trace::Source::TexOwn},want.diag_bytes());
    let attempt = arena_diag::begin(want.diag_kind(), want.diag_bytes());
    let _diag = crate::stream_diag::Scope::new("texevents.upload_allocate");
    let host = crate::host::host()?;
    let made = match want {
        Want::Own(len) => {
            let (buffer, data) = host.upload_buffer(crate::hostmem::Pool::Upload, len)?;
            Made::Own(buffer, data)
        }
        Want::Arena => {
            let (buffer, data) = host.upload_buffer(crate::hostmem::Pool::Upload, ARENA)?;
            crate::host::name(&buffer, || "texture events' upload memory".into());
            Made::Arena(Arena::new(buffer,data,trace::Source::TexArena))
        }
    };
    attempt.finish(true);
    trace_scope.success();
    Some(made)
}

impl Queue {
    /// `len` bytes of upload memory on [`PLACEMENT`], cut from the arena, or
    /// what must be made first. `made`, memory made for an earlier `Want` of
    /// the same `len`: a buffer of its own is taken; an arena replaces the
    /// current one only if that still lacks room. What is not used any more
    /// (the made arena, or the one it replaced) is handed back, to be let go
    /// after the lock.
    fn cut(&mut self, len: u64, made: Option<Made>) -> Result<(Cut, Option<Made>), Want> {
        if len > OWN_UPLOAD {
            return match made {
                Some(Made::Own(buffer, data)) => Ok(((buffer, 0, data), None)),
                _ => Err(Want::Own(len)),
            };
        }
        let len = len.next_multiple_of(PLACEMENT);
        let spare = if self.arena.as_ref().is_none_or(|a| a.used + len > ARENA) {
            match made {
                Some(Made::Arena(a)) => {
                    // A standby was already published under AHEAD.
                    if a.trace_source != trace::Source::TexAhead as u64 { a.trace_install(false); }
                    self.arena.replace(a).map(|old| {old.trace_remove(); Made::Arena(old)})
                }
                _ => return Err(Want::Arena),
            }
        } else {
            made
        };
        let a = self.arena.as_mut().ok_or(Want::Arena)?;
        let at = a.used;
        a.used += len;
        if a.trace_id != 0 {
            trace::event(trace::Event::ArenaCut,a.trace_id,at,len,trace::current_id(),a.trace_source);
        }
        if crate::perf_flags::heap_v30_predict() || crate::perf_flags::heap_v30_standby() {
            reserve_v30::observe_cut(crate::heaps::reserve_now_ms(),len);
        }
        // SAFETY: inside the arena's mapping (`ARENA` bytes).
        Ok(((a.buffer.clone(), at, unsafe { a.data.add(at as usize) }), spare))
    }
}

/// `len` bytes of upload memory cut under `QUEUE`, and `then` run on the
/// queue with the cut in the same lock section. `may` decides under the
/// lock whether to cut at all (`None` if not).
///
/// `QUEUE` protects the queue only: memory to be made (a new arena, or a
/// buffer of its own over [`OWN_UPLOAD`]) is made with the lock let go
/// ([`make_upload`]), so that the drains are not held up by a creation;
/// then the lock is taken again, `may` decided again, and the cut made
/// with the new memory, which replaces the arena only if it still lacks
/// room (another cut may have made one meanwhile; the spare is let go after
/// the lock).
fn upload_then<R>(len: u64, may: impl Fn(&Queue) -> bool, then: impl FnOnce(&mut Queue, Cut) -> R) -> Option<R> {
    let mut trace_scope = trace::Scope::new(trace::Source::TextureLogical,len);
    let _ = crate::perf_flags::heap_v30_predict();
    let _ = crate::perf_flags::heap_v30_standby();
    let then = |q: &mut Queue, cut: Cut| { trace_scope.success(); then(q,cut) };
    let _ = crate::perf_flags::heap_arena_diag();
    if len <= OWN_UPLOAD && crate::perf_flags::heap_v27() {
        return upload_then_ahead(len, may, then);
    }
    let kind = if len > OWN_UPLOAD { arena_diag::Kind::Own } else { arena_diag::Kind::Arena };
    let want = {
        let _diag = crate::stream_diag::Scope::new("texevents.upload_queue_cut");
        let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let q = g.get_or_insert_with(Queue::default);
        if !may(q) {
            arena_diag::may_rejected(kind, false);
            return None;
        }
        match q.cut(len, None) {
            Ok((cut, _)) => {
                arena_diag::payload(kind, len);
                return Some(then(q, cut));
            }
            Err(want) => want,
        }
    };
    arena_diag::request(want.diag_kind(), want.diag_bytes());
    let made = make_upload(want)?;
    let _diag = crate::stream_diag::Scope::new("texevents.upload_queue_install");
    let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let q = g.get_or_insert_with(Queue::default);
    if !may(q) {
        arena_diag::may_rejected(kind, true);
        drop(g);
        drop(made);
        return None;
    }
    let redundant = crate::perf_flags::heap_arena_diag() && len <= OWN_UPLOAD
        && q.arena.as_ref().is_some_and(|a| a.used + len.next_multiple_of(PLACEMENT) <= ARENA);
    let (cut, spare) = q.cut(len, Some(made)).ok()?;
    if redundant { arena_diag::redundant(kind); } else { arena_diag::installed(kind); }
    arena_diag::payload(kind, len);
    let r = then(q, cut);
    drop(g);
    drop(_diag);
    drop(spare);
    Some(r)
}

// Only small arena cuts use upload-ahead. Large dedicated allocations,
// queue accounting, and the original synchronous fallback are unchanged.
fn upload_then_ahead<R>(len: u64, may: impl Fn(&Queue) -> bool, then: impl FnOnce(&mut Queue, Cut) -> R) -> Option<R> {
    let v28 = crate::perf_flags::heap_v28();
    let coordinate = crate::perf_flags::heap_arena_singleflight();
    // On a miss, one immediate recheck lets a producer that has just
    // installed an arena or a standby satisfy this cut. No wait or spin.
    let ordinary_attempts = if v28 { 2 } else { 1 };
    let attempts = ordinary_attempts + usize::from(coordinate);
    let mut growth = None;
    for attempt in 0..attempts {
        // All previous QUEUE guards have been dropped. Never wait here
        // while holding QUEUE; the worker does not need ARENA_GROWTH.
        if coordinate && attempt == ordinary_attempts {
            arena_diag::request(arena_diag::Kind::Arena, ARENA);
            growth = Some(lock_arena_growth());
        }
        let diag = crate::stream_diag::Scope::new("texevents.upload_queue_cut");
        let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let q = g.get_or_insert_with(Queue::default);
        if !may(q) {
            arena_diag::may_rejected(arena_diag::Kind::Arena, false);
            if growth.is_some() { arena_diag::gate_denied(); }
            return None;
        }
        let cut = q.cut(len, None).ok().map(|(cut, spare)| (cut, spare, false));
        // Try the standby only when the current arena cannot fit the cut.
        // The worker never takes QUEUE; try_lock cannot stall this caller.
        let cut = cut.or_else(|| {
            let mut slot = AHEAD.try_lock().ok()?;
            let mut arena = slot.take()?;
            if arena.trace_id != 0 { trace::event(trace::Event::ArenaActivate,arena.trace_id,4,0,0,0); }
            standby_end(&mut arena,true);
            // Consuming a fresh standby guarantees the next refill request,
            // even if the worker's pressure check races with this cut.
            let requested = slot.request(Instant::now());
            update_ahead_hint(&slot);
            debug_assert!(requested);
            drop(slot);
            debug_assert_eq!(arena.used, 0);
            // len <= OWN_UPLOAD and QUEUE is unchanged since the failed cut.
            let (cut, spare) = q.cut(len, Some(Made::Arena(arena))).ok()?;
            Some((cut, spare, true))
        });
        if let Some((cut, spare, hit)) = cut {
            if hit { arena_diag::installed(arena_diag::Kind::Ahead); }
            arena_diag::payload(if hit { arena_diag::Kind::Ahead } else { arena_diag::Kind::Arena }, len);
            if growth.is_some() { arena_diag::recheck_reuse(hit); }
            let refill = v30_refill(q,q.arena.as_ref().is_some_and(|a| a.used >= AHEAD_REFILL_AT)
                || (v28 && AHEAD_RECOVERING.load(Relaxed)));
            // The piece is already reserved. Wake the next producer before
            // executing the callback; it will recheck under QUEUE.
            drop(growth.take());
            let r = then(q, cut);
            drop(g);
            drop(diag);
            drop(spare);
            if attempt != 0 && attempt < ordinary_attempts {
                AHEAD_V28_COUNTS[3].fetch_add(1, Relaxed);
            }
            if hit {
                AHEAD_COUNTS[0].fetch_add(1, Relaxed);
                if let Some(Some(worker)) = AHEAD_THREAD.get() {
                    worker.unpark();
                }
            } else if refill {
                request_ahead();
            }
            return Some(r);
        }
    }
    // The ahead worker remains independent. With singleflight enabled,
    // only one mandatory arena creator can reach this point at once.
    AHEAD_COUNTS[1].fetch_add(1, Relaxed);
    if !coordinate { arena_diag::request(arena_diag::Kind::Arena, ARENA); }
    let made = make_upload(Want::Arena)?;
    let diag = crate::stream_diag::Scope::new("texevents.upload_queue_install");
    let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let q = g.get_or_insert_with(Queue::default);
    if !may(q) {
        arena_diag::may_rejected(arena_diag::Kind::Arena, true);
        drop(g);
        drop(growth.take());
        drop(made);
        return None;
    }
    let redundant = crate::perf_flags::heap_arena_diag()
        && q.arena.as_ref().is_some_and(|a| a.used + len.next_multiple_of(PLACEMENT) <= ARENA);
    let (cut, spare) = q.cut(len, Some(made)).ok()?;
    if redundant { arena_diag::redundant(arena_diag::Kind::Arena); } else { arena_diag::installed(arena_diag::Kind::Arena); }
    arena_diag::payload(arena_diag::Kind::Arena, len);
    // A successful mandatory allocation has just demonstrated capacity.
    // Try the standby even below the usual refill threshold, without
    // bypassing either cooldown or the single-slot admission rule.
    let refill = v30_refill(q,v28 || q.arena.as_ref().is_some_and(|a| a.used >= AHEAD_REFILL_AT));
    // Publish the arena/cut before releasing the gate, but never hold it
    // while calling the callback, destroying the old arena or refilling.
    drop(growth.take());
    let r = then(q, cut);
    drop(g);
    drop(diag);
    drop(spare);
    if refill {
        request_ahead();
    }
    Some(r)
}

static QUEUE: Mutex<Option<Queue>> = Mutex::new(None);
static ARENA_GROWTH: Mutex<()> = Mutex::new(());

struct ArenaGrowthGuard {
    guard: Option<std::sync::MutexGuard<'static, ()>>,
    held: Option<Instant>,
}

impl Drop for ArenaGrowthGuard {
    fn drop(&mut self) {
        let held = self.held.map(|start| start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64);
        drop(self.guard.take());
        arena_diag::gate_hold(held);
    }
}

fn lock_arena_growth() -> ArenaGrowthGuard {
    let start = arena_diag::gate_start();
    let (guard, contended) = match ARENA_GROWTH.try_lock() {
        Ok(g) => (g, false),
        Err(std::sync::TryLockError::Poisoned(e)) => (e.into_inner(), false),
        Err(std::sync::TryLockError::WouldBlock) => {
            let _diag = crate::stream_diag::Scope::new("texevents.arena_growth_wait");
            (ARENA_GROWTH.lock().unwrap_or_else(|e| e.into_inner()), true)
        }
    };
    let held = start.map(|_| Instant::now());
    arena_diag::gate_end(start, contended);
    ArenaGrowthGuard { guard: Some(guard), held }
}

#[cfg(test)]
mod arena_singleflight_tests {
    use std::sync::{Barrier, Mutex};
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    // Deterministic two-stage miss/recheck model. Every thread observes
    // the initial miss before any creator is allowed to publish capacity.
    fn burst(coordinate: bool, demand: usize) -> u64 {
        let queue = Mutex::new(0usize);
        let growth = Mutex::new(());
        let missed = Barrier::new(demand);
        let attempts = AtomicU64::new(0);
        std::thread::scope(|s| {
            for _ in 0..demand {
                let (queue, growth, missed, attempts) = (&queue, &growth, &missed, &attempts);
                s.spawn(move || {
                    assert_eq!(*queue.lock().unwrap(), 0);
                    missed.wait();
                    let _gate = coordinate.then(|| growth.lock().unwrap());
                    if coordinate {
                        let mut q = queue.lock().unwrap();
                        if *q != 0 { *q -= 1; return; }
                    }
                    attempts.fetch_add(1, Relaxed);
                    let mut q = queue.lock().unwrap();
                    if *q == 0 { *q = 4; }
                    *q -= 1;
                });
            }
        });
        attempts.load(Relaxed)
    }

    #[test]
    fn recheck_prevents_redundant_creates_but_allows_real_demand() {
        assert_eq!(burst(false, 10), 10);
        assert_eq!(burst(true, 10), 3);
        assert_eq!(burst(true, 16), 4);
    }

    #[test]
    fn bounded_reader_can_decline_without_blocking_unbounded_reader() {
        let queue = Mutex::new((256u64 << 20, 0usize));
        let growth = Mutex::new(());
        {
            let _gate = growth.lock().unwrap();
            let q = queue.lock().unwrap();
            assert!(q.0 + (1 << 20) > (256 << 20));
            assert_eq!(q.1, 0);
            // Return without creating, dropping both guards.
        }
        let _gate = growth.try_lock().expect("a declined reader releases gate");
        let mut q = queue.lock().unwrap();
        q.1 += 1; // unbounded reader can still create an arena
        assert_eq!(q.1, 1);
    }
}

fn with_queue<R>(f: impl FnOnce(&mut Queue) -> R) -> R {
    let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Queue::default))
}

// Time acquisition separately from scanning/claiming on the drain path.
// Scope drops only record into the nonblocking diagnostic buffer.
fn with_drain_queue<R>(f: impl FnOnce(&mut Queue) -> R) -> R {
    let wait = crate::stream_diag::Scope::new("texevents.drain_queue_lock");
    let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    drop(wait);
    f(g.get_or_insert_with(Queue::default))
}

/// One event at a time: its registry decision, host texture and upload.
static EVENT: Mutex<()> = Mutex::new(());

thread_local! {
    static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Who reads title memory through [`with_runs`] (counted apart where pages
/// are not there): an entry's read by the texture thread, by a drain (one
/// it reached first, over the upload bound, or again after a write of
/// ours), a texture object's host copy at its event or making, the check's
/// hash.
#[derive(Clone, Copy)]
enum Reader {
    Thread,
    Drain,
    Object,
    #[cfg(feature = "diagnostics")]
    Check,
}

/// `f` with `size` bytes from `address` of which only the pieces `runs`
/// (offset, length) are read from title memory (pages not there read as
/// zeros; counted by `reader`); the bytes between them are whatever this
/// thread's buffer held, and nothing may look at them. Also returns, in
/// diagnostics builds, the bytes of the runs that were not there (by
/// 64 KiB block, `crate::texture::mapped_bytes`; 0 in other builds).
fn with_runs<R>(address: u64, size: usize, runs: &[(u64, u64)], reader: Reader, f: impl FnOnce(&[u8]) -> R) -> (R, u64) {
    READ.with(|read| {
        let mut read = read.borrow_mut();
        if read.len() < size {
            read.resize(size, 0);
        }
        let bytes = &mut read[..size];
        #[cfg_attr(not(feature = "diagnostics"), allow(unused_mut))]
        let mut missing = 0;
        for &(at, len) in runs {
            let (at, len) = (at as usize, len as usize);
            let Some(piece) = bytes.get_mut(at..at + len) else { continue };
            let from = address + at as u64;
            if !crate::host::read_title(from as *const u8, piece) {
                add(UNREADABLE + reader as usize, 1);
                #[cfg(feature = "diagnostics")]
                {
                    missing += (len as u64).saturating_sub(crate::texture::mapped_bytes(from as *const u8, len));
                }
                // The piecewise copy skips what is not there: zeros first,
                // not the bytes of an earlier read of this thread's.
                piece.fill(0);
                crate::host::copy_mapped(piece.as_mut_ptr(), from as *const u8, len, false);
            }
        }
        (f(bytes), missing)
    })
}

/// Diagnostics: the levels an entry shows were not all there at its read
/// (`missing` bytes of them, read as zeros): counted, and followed until a
/// later event at the address or the entry's release ([`NOT_THERE`]), so
/// the report says how long such zeros were shown. Called with the
/// registry's lock held.
#[cfg(feature = "diagnostics")]
fn not_there(r: &Registry, entry: (u64, u64), shape: &Shape, missing: u64, at_drain: bool, frame: u64) {
    if missing == 0 {
        return;
    }
    add(MISSING_READS, 1);
    add(MISSING_BYTES, missing);
    let shown: u64 = shape.runs.iter().map(|r| r.1).sum();
    let seen = format!(
        "{missing:#x} of the {shown:#x} bytes of its shown levels not there at its {} read",
        if at_drain { "drain's" } else { "event's" },
    );
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) < 16 {
        tracing::warn!(
            entry = %described(r, entry.0, frame),
            seen = %seen,
            "texture events: the levels an entry shows were not all there at its read (zeros shown until a later \
             event at its address or its release; followed)"
        );
    }
    follow(NOT_THERE, entry, None, frame, seen);
}

/// Diagnostics: the first title level of `shape` from which every level's
/// bytes at `address` are there now (by 64 KiB block,
/// `crate::texture::mapped_bytes`), the levels from `l` on being the pieces
/// [`runs`] gives for `l` (the smaller levels first in each slice). Where
/// the layout's slices are not the title's (3D, thick), all or nothing.
/// `crate::texlevels::NONE_THERE`: not even the smallest level.
#[cfg(feature = "diagnostics")]
fn complete_from(address: u64, shape: &Shape) -> u32 {
    let there = |pieces: &[(u64, u64)]| {
        pieces.iter().all(|&(at, len)| crate::texture::mapped_bytes((address + at) as *const u8, len as usize) >= len)
    };
    (shape.held..shape.layout.desc.mips.max(shape.held + 1))
        .find(|&level| match runs(&shape.layout, level) {
            Some(pieces) => there(&pieces),
            None => level == shape.held && there(&shape.runs),
        })
        .unwrap_or(crate::texlevels::NONE_THERE)
}

/// Diagnostics, `crate::draw` `readable`: a stage binds `view` (a placed
/// view of the registry's): its levels against those its host texture has
/// bytes of (`crate::texlevels`).
#[cfg(feature = "diagnostics")]
fn drawn(view: &View, e: &Entry) {
    let View::Placed(_, _, desc) = view else { return };
    let mips = e.shape.layout.desc.mips;
    let first = crate::resource::first_mip(desc);
    let end = if desc[5] == u32::MAX { mips } else { first.saturating_add(desc[5]).min(mips) };
    let held = e.shape.held;
    let shown = first.max(held);
    let present = e.hosted.present.load(Relaxed);
    let kind = if present == crate::texlevels::NEVER_READ {
        if e.hosted.ready() { crate::texlevels::NEVER } else { crate::texlevels::NOT_DRAINED }
    } else if present > shown {
        crate::texlevels::MISSING
    } else if e.hosted.ready() {
        crate::texlevels::FULL
    } else {
        crate::texlevels::NOT_DRAINED
    };
    let tex = || {
        let (width, height, slices, levels, format) = crate::resource::ResourceDesc::brief_of(&e.key);
        crate::texlevels::Tex {
            address: address(desc),
            bytes: e.shape.len,
            width,
            height,
            slices,
            mips: levels,
            format,
            registry: true,
        }
    };
    crate::texlevels::bound(kind, first < held, tex, (first, end), held, present);
}

/// Diagnostics, `crate::draw` `readable`: a stage binds a view of the
/// texture object `resource`: of a host copy the title's events feed,
/// whether pages were not there at its last fill (`crate::texlevels`). A
/// use of one no statement fed is counted by `crate::texture::used`.
#[cfg(feature = "diagnostics")]
pub(crate) fn drawn_object(resource: crate::object::This) {
    if resource.is_null() || !crate::resource::evented(resource) {
        return;
    }
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    let missing = with_objects(|o| o.seen.get(&(resource as usize)).map_or(0, |s| s.missing));
    let kind = match crate::resource::host_copy_fed(resource) {
        Some(true) if missing > 0 => crate::texlevels::OBJ_MISSING,
        Some(true) => crate::texlevels::OBJ_FED,
        _ => return,
    };
    let (width, height, slices, mips, format) = desc.brief();
    let tex = || crate::texlevels::Tex {
        address: memory as u64,
        bytes: crate::resource::texture_layout(&desc).and_then(|t| t.planes.first().map(|p| p.layout.size)).unwrap_or(0),
        width,
        height,
        slices,
        mips,
        format,
        registry: false,
    };
    crate::texlevels::bound(kind, false, tex, (0, mips), 0, 0);
}

/// Device method 0x230 wrote `view` (a texture view the registry takes,
/// [`takes`]): the levels it shows go up, into the host texture made for
/// them or into the entry's own. Called before the record is written, so a
/// copy of the record finds the entry.
pub(crate) fn placed(view: &View) {
    let View::Placed(false, resource, desc) = view else { return };
    // (Thousands a second while the title streams: the profile's long
    // frames are runs of these.)
    let _zone = larp_tracy::zone!("texture events: a view placed");
    let _one = EVENT.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    let address = address(desc);
    // A mip slot's texture object before its first levels: no memory
    // (`tex_mip_slot_texture_create_unplaced` 0x14501F1A0 views GPU
    // address 0, with 15 levels and 4095 slices, unclamped). The title
    // reads it only after the swap-in gave it a handle and wrote the view
    // again; until then its slot is null.
    if address == 0 {
        add(NO_MEMORY, 1);
        return;
    }
    // (A handle's views are `crate::mips::view`'s.)
    if crate::mips::is_handle(address) {
        return;
    }
    // A loaded texture of a resource's chunks is at a handle: a view in a
    // resource's chunk is counted (`crate::mips::arena_texture`, must be 0),
    // and served as before.
    if crate::pager::in_arena(address as usize, 1) {
        crate::mips::arena_texture(address, true, resource);
    }
    let key = crate::resource::placed_desc_key(resource);
    let first = crate::resource::first_mip(desc);
    let serial = SERIAL.fetch_add(1, Relaxed);
    let Some(shape) = shape(&key, first, false) else {
        add(NO_LAYOUT, 1);
        with_registry(|r| r.unplace(address));
        told(address);
        return;
    };
    let (kind, refill, others) = with_registry(|r| {
        let found = match r.entries.get(&address) {
            Some(e) if e.key == key && e.first == first => (AGAIN, Some(e.hosted.clone())),
            Some(e) if e.key == key => (LEVELS, None),
            Some(_) => (OTHER, None),
            None => (NEW, None),
        };
        // Other entries this event's range meets, with their events.
        let others: Vec<(u64, u64)> = r
            .meeting(address, address + shape.len.max(1))
            .into_iter()
            .filter(|&a| a != address)
            .filter_map(|a| r.entries.get(&a).map(|e| (a, e.serial)))
            .collect();
        if !others.is_empty() {
            add(OVERLAPS, 1);
        }
        (found.0, found.1, others)
    });
    add(EVENTS + kind, 1);
    let refilled = refill.is_some();
    let hosted = match refill {
        Some(h) => h,
        // (Described here; made by the first that needs it, [`Hosted`].)
        None => match Hosted::make(&shape, kind) {
            Some(h) => {
                let h = Arc::new(h);
                register_live(&h)
            }
            None => {
                add(REFUSED, 1);
                with_registry(|r| r.unplace(address));
                told(address);
                return;
            }
        },
    };
    if shape.footprints(&hosted.desc).is_none() {
        add(REFUSED, 1);
        with_registry(|r| r.unplace(address));
        told(address);
        return;
    }
    // (Its bytes are read after this call: `Late`.)
    let hash = None;
    let frame = crate::frame::current();
    #[cfg(feature = "diagnostics")]
    let chain = if check_on() { crate::writers::title_chain() } else { Default::default() };
    with_registry(|r| {
        if !refilled {
            hosted.enter();
            let replaced = r.entries.insert(
                address,
                Entry {
                    key,
                    first,
                    serial,
                    kind,
                    shape: shape.clone(),
                    hosted: hosted.clone(),
                    hash,
                    frame,
                    #[cfg(feature = "diagnostics")]
                    chain,
                },
            );
            if let Some(old) = replaced {
                old.hosted.leave();
            }
            told(address);
        } else if let Some(e) = r.entries.get_mut(&address)
            && Arc::ptr_eq(&e.hosted, &hosted)
        {
            (e.hash, e.frame, e.serial, e.kind) = (hash, frame, serial, kind);
            #[cfg(feature = "diagnostics")]
            {
                e.chain = chain;
            }
        }
        // Each overlap is followed until one of the two entries has a later
        // event or leaves; so are shown levels not there at the read.
        #[cfg(feature = "diagnostics")]
        {
            for &other in &others {
                follow(OVERLAP, other, Some((address, serial)), frame, String::new());
            }
        }
        // Under the registry's lock: the queue's order is the registry's.
        hosted.queued.fetch_add(1, Relaxed);
        let late = Late::new(hosted, shape, address);
        with_queue(|q| q.uploads.push(Pending { late: late.clone(), frame }));
        let _zone = larp_tracy::zone!("texture events: the placement handed to the reader");
        send_late(&late);
    });
    #[cfg(not(feature = "diagnostics"))]
    let _ = others;
    #[cfg(feature = "diagnostics")]
    add(EVENT_US, began.elapsed().as_micros() as u64);
}

/// The record of an event, of key `key` (as `crate::descriptor::host`
/// `HostHeap::mirror` reads it), is about to be written at `handle`: the
/// title's own slot of the texture ([`hold`]). Noted with the record
/// written under the lock every making holds over its read of the record
/// and its judgement (`crate::descriptor` `event_record`), so a making
/// that reads the record finds it noted, and one that reads the record
/// before finds the note before.
pub(crate) fn slot_writing(handle: u64, key: u64) {
    with_registry(|r| r.written.insert(handle, key));
}

/// The record of an event was written at `handle` ([`slot_writing`]): its
/// slot is made at the next drain, after the event's copy.
pub(crate) fn slot_written(handle: u64) {
    with_queue(|q| q.mirrors.push(handle));
}

/// A placed texture view the registry leaves at its 0x230 call, because a
/// texture object lies at its address (counted).
pub(crate) fn left(view: &View) {
    if let View::Placed(false, resource, desc) = view
        && resource[0] != BUFFER
    {
        match crate::resource::object_at(address(desc)) {
            Some(crate::resource::ObjectAt::HostWritten) => add(LEFT_HOST_WRITTEN, 1),
            Some(crate::resource::ObjectAt::Created) => add(LEFT_CREATED, 1),
            None => {}
        }
    }
}

/// The entry at `address` is another's, or none, from now on: a staged view
/// of it (`crate::descriptor::stage`) is made again at its next use.
fn told(address: u64) {
    crate::descriptor::stage::changed(address, address + 1);
}

/// Why [`lookup`] found no host texture for a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Miss {
    /// No entry at the view's address.
    NoEntry,
    /// An entry of another description (or a view that is not of a
    /// texture's levels).
    Other,
    /// The view names address 0: a mip slot's texture before it has memory
    /// ([`placed`]).
    NoMemory,
    /// The view is of a mip handle with no texture yet: its creation view,
    /// written before its reads (`crate::mips`).
    Creation,
}

/// Diagnostics, since the last line: copies drained by the frames from
/// their event (0, 1, 2, 3-4, 5-8, more), of an entry's first copy and of
/// a later one; the most frames; stage binds' picks of a registry texture
/// with a copy queued and not drained (its first, a later one), and picks
/// in all.
#[cfg(feature = "diagnostics")]
static WAITS: [[AtomicU64; 6]; 2] = [const { [const { AtomicU64::new(0) }; 6] }; 2];
#[cfg(feature = "diagnostics")]
static WAIT_MOST: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static PICKS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Diagnostics: a copy drained `frames` after its event; `later`: the
/// entry had had a drain before (a refill).
#[cfg(feature = "diagnostics")]
fn waited(frames: u64, later: bool) {
    let bucket = match frames {
        0..=2 => frames as usize,
        3..=4 => 3,
        5..=8 => 4,
        _ => 5,
    };
    WAITS[usize::from(later)][bucket].fetch_add(1, Relaxed);
    WAIT_MOST.fetch_max(frames, Relaxed);
}

/// Diagnostics: a stage bind reads `view` (`crate::draw` `readable`): if
/// it is a registry texture with a copy queued and not drained, counted
/// (the copy goes ahead of the submission the bind's list is in, so the
/// draw reads it; what the count shows is how often a draw is recorded
/// between an event and its drain).
#[cfg(feature = "diagnostics")]
pub(crate) fn picked(view: &View) {
    let View::Placed(false, resource, desc) = view else { return };
    if resource[0] == BUFFER {
        return;
    }
    let key = crate::resource::placed_desc_key(resource);
    let Some((ready, queued)) = with_registry(|r| {
        r.entries.get(&address(desc)).filter(|e| e.key == key).map(|e| {
            drawn(view, e);
            (e.hosted.ready(), e.hosted.queued.load(Relaxed))
        })
    }) else {
        return;
    };
    PICKS[2].fetch_add(1, Relaxed);
    if queued > 0 {
        PICKS[usize::from(ready)].fetch_add(1, Relaxed);
    }
}

#[cfg(feature = "diagnostics")]
fn waits_report(frames: f64) {
    let w = WAITS.each_ref().map(|k| k.each_ref().map(|n| n.swap(0, Relaxed) as f64 / frames));
    let most = WAIT_MOST.swap(0, Relaxed);
    let picks = PICKS.each_ref().map(|n| n.swap(0, Relaxed) as f64 / frames);
    let row = |k: &[f64; 6]| format!("{:.1}/{:.1}/{:.1}/{:.1}/{:.1}/{:.1}", k[0], k[1], k[2], k[3], k[4], k[5]);
    tracing::debug!(
        "  texture events' copies per frame by frames from the event to the drain (0/1/2/3-4/5-8/more): an entry's \
         first {}, a later one {}; the most {most} frames; stage binds' picks of a registry texture {:.1}, of them \
         with a copy queued and not drained: its first {:.1}, a later one {:.1}",
        row(&w[0]),
        row(&w[1]),
        picks[2],
        picks[0],
        picks[1],
    );
}

/// Diagnostics: whether the registry's entry for `view` (at its address,
/// of its description) has had its first copy drained; `None`: no such
/// entry. Counts nothing, unlike [`lookup`].
#[cfg(feature = "diagnostics")]
pub(crate) fn peek_ready(view: &View) -> Option<bool> {
    let View::Placed(false, resource, desc) = view else { return None };
    let key = crate::resource::placed_desc_key(resource);
    with_registry(|r| r.entries.get(&address(desc)).filter(|e| e.key == key).map(|e| e.hosted.ready()))
}

/// The host texture and view description for a record of the registry's
/// (`View::Placed`): the entry's at the view's address if it has the
/// view's description, with the view's levels moved to the host texture's
/// and clamped to the levels it holds. Else why not (counted): no entry, one
/// of another description, no memory (address 0, not counted here), a mip
/// handle with no texture yet.
pub(crate) fn lookup(view: &View) -> Result<(Arc<Hosted>, [u32; 10]), Miss> {
    with_registry(|r| find(r, view)).take()
}

/// What the registry has for a record ([`find`]): the texture and the view
/// words, or why none; counted when a slot or a view is made from it
/// ([`Found::take`]), not when it is only judged ([`hold`]).
pub(crate) struct Found {
    texture: Result<(Arc<Hosted>, [u32; 10]), Miss>,
    /// The count a miss adds to.
    miss: Option<usize>,
    /// The view's first level is not the entry's.
    clamped: bool,
}

impl Found {
    fn none(miss: Miss, count: Option<usize>) -> Found {
        Found { texture: Err(miss), miss: count, clamped: false }
    }

    /// The texture and the view words, counted.
    pub(crate) fn take(self) -> Result<(Arc<Hosted>, [u32; 10]), Miss> {
        if self.clamped {
            add(CLAMPED, 1);
        }
        if let Some(count) = self.miss {
            add(count, 1);
        }
        self.texture
    }
}

/// [`lookup`], in the registry as it stands under its lock.
fn find(r: &Registry, view: &View) -> Found {
    let View::Placed(false, resource, desc) = view else { return Found::none(Miss::Other, None) };
    let address = address(desc);
    if address == 0 {
        return Found::none(Miss::NoMemory, None);
    }
    let key = crate::resource::placed_desc_key(resource);
    let e = match r.entries.get(&address) {
        Some(e) if e.key == key => e,
        Some(_) => return Found::none(Miss::Other, Some(NO_TEXTURE_OTHER)),
        None if crate::mips::is_handle(address) => return Found::none(Miss::Creation, Some(CREATION_NULL)),
        None => return Found::none(Miss::NoEntry, Some(NO_TEXTURE_NONE)),
    };
    let clamped = e.first != crate::resource::first_mip(desc);
    let Ok(mut words) = <[u32; 10]>::try_from(&desc[..10]) else {
        return Found { texture: Err(Miss::Other), miss: None, clamped };
    };
    if e.shape.held > 0 && !from_level(&mut words, e.shape.base, e.shape.held, e.shape.levels) {
        return Found { texture: Err(Miss::Other), miss: Some(NO_TEXTURE_OTHER), clamped };
    }
    Found { texture: Ok((e.hosted.clone(), words)), miss: None, clamped }
}

/// Moves a texture view's levels (description words) to a host texture
/// whose level 0 is the title's level `base`, which has `levels` levels and
/// was filled from title level `held` on: the most detailed level and the
/// level count, clamped to the levels filled, and the minimum level clamp.
/// False for a view that is not of a texture.
fn from_level(w: &mut [u32; 10], base: u32, held: u32, levels: u32) -> bool {
    // Where the minimum level clamp is, by view dimension (1D, 1D array,
    // 2D, 2D array, 3D, cube, cube array); the most detailed level and the
    // level count are words 4 and 5 in all of them.
    let clamp_at = match w[1] {
        2 | 8 | 9 => 6,
        3 | 10 => 8,
        4 => 7,
        5 => 9,
        _ => return false,
    };
    let levels = levels.max(1);
    let (first, count) = (w[4], w[5]);
    let host_first = first.max(held).saturating_sub(base).min(levels - 1);
    w[5] = if count == u32::MAX {
        u32::MAX
    } else {
        first.saturating_add(count).saturating_sub(base).saturating_sub(host_first).clamp(1, levels - host_first)
    };
    w[4] = host_first;
    let clamp = f32::from_bits(w[clamp_at]);
    w[clamp_at] = (clamp - base as f32).max(0.0).to_bits();
    true
}

/// The title slot at `handle`, noted by [`hold`] as showing the texture it
/// judged, was not made of it (the host had no memory for it, or the view
/// does not fit it): it reads null and shows no texture of the registry.
pub(crate) fn unshown(handle: u64) {
    with_registry(|r| r.forget_slot(handle));
}

/// The title slot at `handle` shows no texture of the registry any more.
pub(crate) fn not_shown(handle: u64) {
    with_registry(|r| r.forget_slot(handle));
    not_held(handle);
}

/// The record at `handle` names a view that is not the registry's, or none:
/// a hold of the slot for a registry texture is over.
pub(crate) fn not_held(handle: u64) {
    if HOLDING.load(Relaxed) > 0
        && let Some(h) = held().remove(&handle)
    {
        HOLDING.fetch_sub(1, Relaxed);
        h.given_up(GAVE_UP_OTHER_VIEW);
    }
}

/// The view a title slot's host slot was made from, when it shows a
/// texture of the registry: the view's address, its resource description
/// key and its view description words.
struct Shown {
    address: u64,
    key: [u32; 14],
    view: [u32; 10],
}

/// What a slot showed when its host slot is to be made from a record of the
/// registry ([`hold`]): the texture it is to show (a refill, or a copy of a
/// record of the same entry); nothing of the registry (never made, made
/// null, a creation view's null, a view that is not the registry's); a
/// texture of the registry, but the record is not the slot's own (copied
/// into it) and does not name the mip handle the slot shows; another texture (another dimension, format, slices or
/// description); the same texture at the same address (at other levels: an
/// in-place swap or drop; at the same levels: dropped and loaded again, or
/// released and placed again, since the slot was made), at another address
/// (a fresh range).
const SHOWED_SAME: usize = 0;
const SHOWED_NOTHING: usize = 1;
const SHOWED_COPIED: usize = 2;
const SHOWED_OTHER: usize = 3;
const SHOWED_IN_PLACE: usize = 4;
const SHOWED_MOVED: usize = 5;
#[cfg(feature = "diagnostics")]
const SHOWED: usize = 6;

/// Why a hold ended without its flip: the slot shows nothing of the
/// registry now (made null since; made from its record at once); its record is copied or of
/// another texture now; its record names a view that is not the registry's,
/// or none; the texture it waited for left the registry; its record names
/// again the view the slot shows (written back); the drain's making of a due
/// slot found it still held (no shader-visible heap at the handle: none of
/// the others, so 0).
const GAVE_UP_NOTHING: usize = 0;
const GAVE_UP_OTHER: usize = 1;
const GAVE_UP_OTHER_VIEW: usize = 2;
const GAVE_UP_NO_TEXTURE: usize = 3;
const GAVE_UP_REVERTED: usize = 4;
const GAVE_UP_NOT_MADE: usize = 5;

/// A title slot whose host slot keeps showing the texture it showed
/// ([`hold`]).
struct Held {
    /// The record it is held from (the key `crate::descriptor::host`'s
    /// `made` has for it) and the texture that record shows.
    key: u64,
    hosted: Arc<Hosted>,
    /// Submissions started and the frame when the hold began.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    started: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    frame: u64,
    /// The drain is making it now ([`due`]).
    due: bool,
    /// It showed nothing when the hold began: its making once the copy
    /// runs first is its flip, as the others' is.
    nothing: bool,
}

impl Held {
    /// Counted as a flip.
    fn flipped(&self) {
        add(FLIPS, 1);
        #[cfg(feature = "diagnostics")]
        {
            let subs = crate::host::started().saturating_sub(self.started);
            let frames = crate::frame::current().saturating_sub(self.frame);
            add(HELD_SUBMISSIONS, subs);
            add(HELD_FRAMES, frames);
            HELD_MOST[0].fetch_max(subs, Relaxed);
            HELD_MOST[1].fetch_max(frames, Relaxed);
        }
    }

    fn given_up(&self, why: usize) {
        add(GIVEN_UP + why, 1);
    }
}

static HELD: Mutex<BTreeMap<u64, Held>> = Mutex::new(BTreeMap::new());
/// How many [`HELD`] has: with none, a making does not take its lock.
static HOLDING: AtomicU64 = AtomicU64::new(0);
/// Diagnostics, since the last line: the most submissions and frames a
/// slot was held for.
#[cfg(feature = "diagnostics")]
static HELD_MOST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn held() -> std::sync::MutexGuard<'static, BTreeMap<u64, Held>> {
    HELD.lock().unwrap_or_else(|e| e.into_inner())
}

/// What [`hold`] decided for a making of a registry record.
pub(crate) enum Hold {
    /// The slot keeps showing what it shows.
    Keep,
    /// The slot is made from the record now, of what the registry had for
    /// it when that was decided ([`Found`]); with a texture of the registry
    /// to show, counted once it is made ([`slot_made`]).
    Make(Option<Making>, Found),
}

/// A making [`hold`] let through: what the slot showed (`SHOWED_SAME` and
/// the others), and whether a list that may run before the new texture's
/// copy was unfinished then (`early`; `Some(true)`: the copy was not sent
/// and nothing was running on the card, so no list could read the slot
/// before it).
#[derive(Clone, Copy)]
pub(crate) struct Making {
    class: usize,
    early: Option<bool>,
    /// Diagnostics (`crate::texlevels::exposed`): the slot's handle; the
    /// first submission whose lists the new texture's copy goes ahead of;
    /// for "another texture", whether the slot's old view is the new one
    /// but for its address, and its old texture still in the registry; for
    /// "nothing", what the slot was made from before; the new view's
    /// address, first level and description, and the address the slot
    /// showed.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    diag: MakingSeen,
}

#[cfg(not(feature = "diagnostics"))]
type MakingSeen = ();
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct MakingSeen {
    handle: u64,
    before_sub: u64,
    moved: Option<bool>,
    before: u8,
    address: u64,
    first: u32,
    key: [u32; 14],
    old_address: Option<u64>,
}

/// Whether a write that shows `new` in a slot now comes before every list
/// that can read the slot is ordered after its copy: `None` if not; else
/// whether nothing runs on the card (the copy not sent yet, every
/// submission started has finished).
fn exposure(new: &Hosted) -> Option<bool> {
    (!new.copied_before_any_reader()).then(|| crate::host::finished() >= crate::host::started())
}

/// Counts a write that came while a list could run before the copy (a
/// making or a hold begun), apart when nothing ran.
fn exposed(class: usize, early: Option<bool>) {
    match early {
        Some(false) => add(EXPOSED + class, 1),
        Some(true) => add(IDLE + class, 1),
        None => {}
    }
}

/// A making [`hold`] let through made the slot from a texture of the
/// registry (`crate::descriptor::host` `HostHeap::mirror`): counted, once.
pub(crate) fn slot_made(m: Making) {
    add(SLOT_MADE + m.class, 1);
    exposed(m.class, m.early);
    #[cfg(feature = "diagnostics")]
    if m.early == Some(false) && m.class != SHOWED_SAME {
        let d = m.diag;
        let in_flight = crate::texlevels::in_flight(d.handle, d.before_sub);
        let name = || {
            let (width, height, slices, mips, format) = crate::resource::ResourceDesc::brief_of(&d.key);
            format!(
                "{:#x} first level {} of {width}x{height}x{slices} format {format} levels {mips}; the slot showed {}",
                d.address,
                d.first,
                d.old_address.map_or("nothing of the registry".to_owned(), |a| format!("a texture at {a:#x}")),
            )
        };
        crate::texlevels::exposed(m.class, false, d.moved, d.before, in_flight, name);
    }
}

/// Diagnostics: the first submission whose lists `new`'s copy goes ahead
/// of: its drain's, or the next one if it has not been drained.
#[cfg(feature = "diagnostics")]
fn copy_before(new: &Hosted) -> u64 {
    match new.sent.load(Relaxed) {
        0 => crate::host::started() + 1,
        sent => sent,
    }
}

/// Whether a slot's view `old` (its resource description key and view
/// words) is `new` but for its address: the same description and view
/// (dimension, format, slices, first level). A fresh range's swap-in names
/// the texture so: a fresh -> fresh load's swap-in view the previous level
/// count over the new range, a fresh -> in-place load's at the new base, a
/// drop to fresh's the submit view's levels over the new range; the old
/// memory stays mapped until the release view two frames on.
/// At the same address it is the view the slot shows, written again
/// for a host texture made since: a drop and a load back to the levels
/// shown, both before the slot was made from the drop's record (the title
/// swaps one texture twice in a frame), or before the drop's
/// hold ended.
fn same_but_place(old_key: &[u32; 14], old: &[u32; 10], new_key: &[u32; 14], new: &[u32; 16]) -> bool {
    // The dimensions [`same_texture`] takes: 2D, 2D array, 3D, cube, cube
    // array.
    old_key == new_key
        && old[0] == new[0]
        && old[1] == new[1]
        && matches!(new[1], 4 | 5 | 8 | 9 | 10)
        && (!matches!(new[1], 5 | 10) || (old[6], old[7]) == (new[6], new[7]))
        && crate::resource::first_mip(old) == crate::resource::first_mip(new)
}

/// Whether the host slot of the title slot at `handle`, about to be made
/// from the record `key` naming `view` (a record of the registry's,
/// [`takes`]), keeps showing what it shows instead (`crate::descriptor::
/// host` `HostHeap::mirror`, every path that makes a slot: the drain's,
/// a bind's (`for_draw`), a copy's).
///
/// The host writes a slot from the CPU, and the root signatures declare
/// their tables' descriptors volatile: a list reads the slot when it runs.
/// A list of a submission sent before the copy into the new texture can run
/// after the write and before the copy: it would read the new texture
/// unfilled and in the copy state. Such a write waits while the slot shows
/// the same texture at other levels, or at the same levels at another
/// address or in a host texture made since (the title's own slot rewritten
/// by a mip swap-in or drop, a fresh range's swap-in, a drop and a load
/// back, [`same_but_place`]), which every list can read:
/// the slot is held on it
/// until the new texture's copy is on the queue and every submission sent
/// before it has finished ([`Hosted`]'s `sent`); then the drain makes it
/// ([`due`]). A slot that showed nothing is held as it is in the same way:
/// the title's lists sent before the write do not bind it, but a program
/// that picks its textures by index reads whatever slot its data names, and
/// no list's binds show which. The new texture is a piece of a heap that
/// stays (`crate::texheap`) and holds what the texture before it held, so
/// read before its copy it shows that texture's texels: seen by the user as
/// textures flashing garbage where they load in, in a driven run with
/// nothing kept and the heaps not growing (`crate::cardmem`), 1.8 such
/// makings a frame, and not with them held. A slot that showed another
/// texture, or a record copied into it, is made at once, as the console's
/// write is: a slot of another texture is the title's to reuse once no list
/// reads it, and every list sent after the write is ordered after the copy.
///
/// A record at the mip handle the slot shows (`crate::mips`) is not such a
/// write, whoever wrote it: a handle names one texture, so the slot shows
/// that texture at another residency, and it is held as the title's own
/// slot is. The layer makes every slot showing a handle again when the
/// handle's texture is exchanged (`Host::mips_send`), the copied entries of
/// the title's tables among them (`crate::descriptor` `copy_simple`), from
/// records the title did not write then: lists sent before read those slots,
/// and made at once they read the new texture before the copy of the levels
/// it keeps.
///
/// What a slot shows includes a texture whose memory the title released
/// since ([`linger`]): the console's slot names that memory until this
/// write. A record with no texture yet (a creation view's) leaves such a
/// slot as it is. A slot the title freed since shows nothing
/// ([`slot_freed`]): the record written there next is another view's, and
/// is made as from nothing. (Until the title's pool has the slot back its
/// host slot keeps what it showed at the free: [`freed_held`], asked before
/// this.)
///
/// The slot is made of the texture judged here ([`Hold::Make`]'s
/// [`Found`]), read under the same lock: a mip handle's texture is
/// exchanged by a storage worker (`crate::mips` `complete`) or made the
/// entry by a drain ([`handle_sent`]), and a second reading after the
/// decision could find the next one with no hold. A mip handle's texture
/// that no drain has sent waits behind its entry and is not found here
/// ([`handle_shows`]).
///
/// A slot made is noted under that texture in the same step (by handle and
/// by address, [`Registry`]'s `by_handle`), or as showing nothing of the
/// registry when there is none. So a change of the registry comes either
/// before the judgement, which sees it, or after the note, and finds the
/// slot: an exchange of a mip handle's texture ([`handle_shows`],
/// [`handle_sent`]) makes it again ([`slots_showing_batch`]), and a release lets
/// it linger on the texture ([`release`]), both under the lock over the
/// made keys (`crate::descriptor::host` `HostHeap::remake`,
/// `HostHeap::unmake_shown`), which the making holds until the slot is
/// written. A making that finds the texture cannot be shown takes the note
/// back ([`unshown`]).
pub(crate) fn hold(handle: u64, key: u64, view: &View, for_draw: bool) -> Hold {
    let View::Placed(false, resource, desc) = view else { return Hold::Make(None, Found::none(Miss::Other, None)) };
    if HOLDING.load(Relaxed) > 0
        && let Some(h) = held().get(&handle)
        && h.key == key
        && !h.due
    {
        if for_draw {
            add(HELD_BINDS, 1);
        }
        return Hold::Keep;
    }
    let address = address(desc);
    let new_key = crate::resource::placed_desc_key(resource);
    let (texture, found) = with_registry(|r| {
        // What the slot is made of if it is made: read under the lock the
        // decision is taken under.
        let texture = find(r, view);
        // What the slot shows: a texture of the registry, or one whose
        // memory the title released since (`released`), which the slot
        // shows until it is made again or its lists have finished.
        let (showing, released) = match r.by_handle.get(&handle) {
            Some(s) => (r.by_address.get(&s.address).and_then(|v| v.iter().find(|(h, _)| *h == handle)).map(|(_, old)| (s, old)), false),
            None => (r.lingering.get(&handle).map(|(s, old)| (s, old)), true),
        };
        let Some(new) = r.entries.get(&address).filter(|e| e.key == new_key).map(|e| e.hosted.clone()) else {
            let released = released && showing.is_some();
            // (Kept on the released texture; else made null.)
            if !released {
                r.show(handle, view, &texture);
            }
            return (texture, Err(released));
        };
        let own = r.written.get(&handle) == Some(&key);
        // The record names the mip handle the slot shows: the same texture
        // by its name, the slot's own record or not.
        let same_mip_handle = |s: &Shown| s.address == address && crate::mips::is_handle(address);
        let class = match showing {
            None => SHOWED_NOTHING,
            Some((_, old)) if Arc::ptr_eq(old, &new) => SHOWED_SAME,
            Some((s, _)) if !own && !same_mip_handle(s) => SHOWED_COPIED,
            Some((s, _)) if same_texture(&s.key, &s.view, &new_key, desc) => {
                if s.address == address { SHOWED_IN_PLACE } else { SHOWED_MOVED }
            }
            // (At the same address too: the texture's levels dropped and
            // loaded again, or its memory released and given out again for
            // the same view, since the slot was made. The record names the
            // view the slot shows, of a host texture made since and not
            // filled yet.)
            Some((s, _)) if same_but_place(&s.key, &s.view, &new_key, desc) => {
                if s.address == address { SHOWED_IN_PLACE } else { SHOWED_MOVED }
            }
            Some(_) => SHOWED_OTHER,
        };
        if released && showing.is_some() {
            add(LINGER_MADE + usize::from(matches!(class, SHOWED_IN_PLACE | SHOWED_MOVED)), 1);
        }
        // Judged on the entry's texture while a newer one of the handle
        // waits for the drain that sends it ([`handle_shows`]).
        #[cfg(feature = "diagnostics")]
        if !r.waiting.is_empty() && r.waiting.contains_key(&address) {
            add(HANDLE_MADE_WAITING, 1);
        }
        // The same texture at two residencies, a volume's ([`same_texture`]).
        if desc[1] == 8 && matches!(class, SHOWED_IN_PLACE | SHOWED_MOVED) {
            add(VOLUME_SAME, 1);
        }
        #[cfg(feature = "diagnostics")]
        let diag = {
            let shown = showing.map(|(s, _)| s);
            let moved = matches!(class, SHOWED_OTHER | SHOWED_MOVED).then_some(shown).flatten().and_then(|s| {
                (s.address != address && same_but_place(&s.key, &s.view, &new_key, desc)).then(|| {
                    r.entries.get(&s.address).is_some_and(|e| showing.is_some_and(|(_, o)| Arc::ptr_eq(o, &e.hosted)))
                })
            });
            MakingSeen {
                handle,
                before_sub: copy_before(&new),
                moved,
                before: if own { crate::texlevels::BEFORE_OWN } else { crate::texlevels::BEFORE_COPIED },
                address,
                first: crate::resource::first_mip(desc),
                key: new_key,
                old_address: shown.map(|s| s.address),
            }
        };
        #[cfg(not(feature = "diagnostics"))]
        let diag = ();
        // Held on what it shows (below), or made of `texture` and noted so.
        let early = if class == SHOWED_SAME { None } else { exposure(&new) };
        let keep = early.is_some() && matches!(class, SHOWED_IN_PLACE | SHOWED_MOVED | SHOWED_NOTHING);
        if !keep {
            r.show(handle, view, &texture);
        }
        (texture, Ok((new, class, early, keep, diag)))
    });
    let mut held = if HOLDING.load(Relaxed) > 0 { Some(held()) } else { None };
    let (new, class, early, keep, diag) = match found {
        Ok(found) => found,
        Err(released) => {
            // No texture to show: the making reads null (and counts why),
            // unless the slot shows a released texture: then it keeps it,
            // as the console's slot names memory with nothing loaded yet,
            // until its lists have finished ([`linger`]) or a record with
            // a texture comes.
            if let Some(h) = held.as_mut().and_then(|h| h.remove(&handle)) {
                HOLDING.fetch_sub(1, Relaxed);
                h.given_up(GAVE_UP_NO_TEXTURE);
            }
            if released {
                add(LINGER_KEPT, 1);
                return Hold::Keep;
            }
            return Hold::Make(None, texture);
        }
    };
    if keep {
        let held = held.get_or_insert_with(self::held);
        match held.get_mut(&handle) {
            Some(h) => {
                if !Arc::ptr_eq(&h.hosted, &new) {
                    add(HELD_NEWER, 1);
                }
                (h.key, h.hosted, h.due) = (key, new, false);
                h.nothing &= class == SHOWED_NOTHING;
            }
            None => {
                held.insert(
                    handle,
                    Held {
                        key,
                        hosted: new,
                        started: crate::host::started(),
                        frame: crate::frame::current(),
                        due: false,
                        nothing: class == SHOWED_NOTHING,
                    },
                );
                HOLDING.fetch_add(1, Relaxed);
                exposed(class, early);
                #[cfg(feature = "diagnostics")]
                if early == Some(false) {
                    let in_flight = crate::texlevels::in_flight(handle, diag.before_sub);
                    crate::texlevels::exposed(class, true, diag.moved, 0, in_flight, String::new);
                }
            }
        }
        if for_draw {
            add(HELD_BINDS, 1);
        }
        return Hold::Keep;
    }
    if let Some(h) = held.as_mut().and_then(|h| h.remove(&handle)) {
        HOLDING.fetch_sub(1, Relaxed);
        match class {
            SHOWED_IN_PLACE | SHOWED_MOVED => h.flipped(),
            SHOWED_NOTHING if h.nothing => h.flipped(),
            SHOWED_NOTHING => h.given_up(GAVE_UP_NOTHING),
            // (The same texture: a later record names what it waited for.)
            SHOWED_SAME => h.flipped(),
            _ => h.given_up(GAVE_UP_OTHER),
        }
    }
    Hold::Make(Some(Making { class, early, diag }), texture)
}

/// Whether a slot's view `old` (its resource description key and view
/// words) and the view `new` written there are one texture at two
/// residencies: the same view dimension (2D, 2D array, 3D, cube, cube
/// array), format and slices; the same resource description, or one with
/// its levels shifted (a cube's rewrite passes the description shifted right
/// by the first level); other levels shown. Of
/// the title's own slot, such a pair is a mip swap-in or drop: a slot the
/// title frees and gives to another texture of the same description shows
/// nothing from the free on ([`slot_freed`]), and is not compared.
///
/// The dimensions are those the title's level rewrite writes
/// (`desc_rewrite_texture_srv_mip_range`, and the layer's `rewrite_view`
/// in its place: 2D, 2D array, 3D, cube), with the cube array. A volume's
/// depth is in the slices' half-word of the description, which a shifted
/// description halves: a volume is the same texture only with its
/// description unshifted. No rewrite writes a 1D view, and the level a 1D
/// view shows is not read (`crate::resource::first_mip`): 1D views are not
/// compared.
fn same_texture(old_key: &[u32; 14], old: &[u32; 10], new_key: &[u32; 14], new: &[u32; 16]) -> bool {
    let dimension = new[1];
    if old[0] != new[0] || old[1] != dimension || !matches!(dimension, 4 | 5 | 8 | 9 | 10) {
        return false;
    }
    // Arrays: the first slice (face) and the count.
    if matches!(dimension, 5 | 10) && (old[6], old[7]) != (new[6], new[7]) {
        return false;
    }
    // The description's words but size and levels: dimension, alignment,
    // format, samples, layout, flags; slices (the low half of word 7).
    if [0, 2, 3, 8, 9, 10, 11, 12].iter().any(|&i| old_key[i] != new_key[i]) || old_key[7] & 0xFFFF != new_key[7] & 0xFFFF {
        return false;
    }
    if old_key == new_key {
        return crate::resource::first_mip(old) != crate::resource::first_mip(new);
    }
    let (old_levels, new_levels) = (old_key[7] >> 16, new_key[7] >> 16);
    let (big, small, shift) = if old_levels > new_levels {
        (old_key, new_key, old_levels - new_levels)
    } else {
        (new_key, old_key, new_levels.saturating_sub(old_levels))
    };
    // Width (word 4; word 5 its high half) and height (word 6).
    (1..16).contains(&shift)
        && big[5] == 0
        && small[5] == 0
        && (big[4] >> shift).max(1) == small[4]
        && (big[6] >> shift).max(1) == small[6]
}

/// The held slots whose texture's copy now runs before every list that can
/// read them, or whose texture left the registry, marked due: the drain
/// makes each again (`Host::texture_send`, at every submission), and
/// [`hold`] decides it from its record.
pub(crate) fn due() -> Vec<u64> {
    let mut due = Vec::new();
    if HOLDING.load(Relaxed) > 0 {
        let _diag = crate::stream_diag::Scope::new("texevents.descriptor_due");
        let mut held = held();
        due.extend(held.iter_mut().filter(|(_, h)| h.hosted.left.load(Relaxed) || h.hosted.copied_before_any_reader()).map(
            |(&handle, h)| {
                h.due = true;
                handle
            },
        ));
    }
    due
}

/// Slots that show a texture whose memory the title released: the
/// submission whose lists were the last sent when the drain heard of it,
/// the frame then, the slot and the texture.
static LINGER: Mutex<Vec<(u64, u64, u64, Arc<Hosted>)>> = Mutex::new(Vec::new());
static LINGERING: AtomicU64 = AtomicU64::new(0);

/// Frames a slot keeps a released texture: the title's own wait between a
/// range's last view and its free (`g_frame_render_counter + 2`).
const LINGER_FRAMES: u64 = 2;

/// The slot at `handle` shows `hosted`, whose memory the title released
/// (the drain ahead of submission `number`, `Host::texture_drain`). The
/// console's slot goes on naming that memory until the title writes the
/// slot again, and a list that picks the slot by index reads the old
/// texture till then. So the host slot keeps the texture (the layer's own
/// copy): until it is made from a record ([`hold`] takes the released
/// texture for what the slot shows, and a record of the same texture is
/// held on it until its copy runs before every reader), or else until
/// submission `number` and every one before it have finished and
/// [`LINGER_FRAMES`] frames have gone by ([`lingered`]).
pub(crate) fn linger(handle: u64, hosted: Arc<Hosted>, number: u64) {
    add(LINGER_BEGUN, 1);
    LINGER.lock().unwrap_or_else(|e| e.into_inner()).push((number, crate::frame::current(), handle, hosted));
    LINGERING.fetch_add(1, Relaxed);
}

/// The slots of [`linger`] whose time is over (`finished`: the last
/// submission finished), with the texture each showed: the drain makes
/// each null if it still shows it and its linger is still over then
/// ([`linger_over`]). One held on its released texture stays
/// until its hold ends (the flip makes it), and so does one the title freed
/// until `crate::slotfree` gives it back ([`slot_returning`] makes it); one
/// made from a record since is not among them.
pub(crate) fn lingered(finished: u64) -> Vec<(u64, Arc<Hosted>)> {
    if LINGERING.load(Relaxed) == 0 {
        return Vec::new();
    }
    let _diag = crate::stream_diag::Scope::new("texevents.descriptor_lingered");
    let frame = crate::frame::current();
    let holding = (HOLDING.load(Relaxed) > 0).then(held);
    let mut over = Vec::new();
    {
        let mut all = LINGER.lock().unwrap_or_else(|e| e.into_inner());
        // A freed slot held on it stays until its hold ends ([`freed_held`]).
        let freed_holding = (FREED_COUNT.load(Relaxed) > 0).then(freed);
        let freed_held = |handle: &u64| freed_holding.as_ref().is_some_and(|f| f.contains_key(handle));
        let mut i = 0;
        while i < all.len() {
            let (number, since, handle, _) = &all[i];
            if *number <= finished
                && since + LINGER_FRAMES <= frame
                && !holding.as_ref().is_some_and(|h| h.contains_key(handle))
                && !freed_held(handle)
            {
                let (_, _, handle, hosted) = all.swap_remove(i);
                over.push((handle, hosted));
            } else {
                i += 1;
            }
        }
    }
    drop(holding);
    if over.is_empty() {
        return over;
    }
    LINGERING.fetch_sub(over.len() as u64, Relaxed);
    with_registry(|r| {
        over.retain(|(handle, hosted)| {
            if r.lingering.get(handle).is_some_and(|(_, h)| Arc::ptr_eq(h, hosted)) {
                r.lingering.remove(handle);
            }
            // One made again since shows what the registry records for it:
            // another texture, or this one again (a slot freed and given to
            // another view of a texture still loaded, [`slot_freed`]).
            !r.by_handle.contains_key(handle)
        });
    });
    over
}

/// Whether the linger of the slot at `handle`, over by [`lingered`], is
/// still over: the slot is not held ([`hold`]), not held as freed
/// ([`freed_held`]), and shows no texture of the registry. [`lingered`]
/// decides with no making kept out, and the drain makes the slot null
/// later; asked again by that null under the lock every making holds over
/// its judgement (`crate::descriptor::host` `HostHeap::unmake_shown`), so a
/// hold begun or a making of a registry texture between the two keeps the
/// slot. Lock order: the registry's, then [`HELD`]'s, then [`FREED`]'s.
pub(crate) fn linger_over(handle: u64) -> bool {
    with_registry(|r| {
        !r.by_handle.contains_key(&handle)
            && !(HOLDING.load(Relaxed) > 0 && held().contains_key(&handle))
            && !(FREED_COUNT.load(Relaxed) > 0 && freed().contains_key(&handle))
    })
}

/// A making of the slot at `handle` off a bind found its record as the slot
/// was made (`crate::descriptor::host` `HostHeap::mirror`): the title wrote
/// back the view the slot shows, and a hold of the slot for another record
/// is over.
pub(crate) fn record_as_made(handle: u64) {
    if HOLDING.load(Relaxed) > 0
        && let Some(h) = held().remove(&handle)
    {
        HOLDING.fetch_sub(1, Relaxed);
        h.given_up(GAVE_UP_REVERTED);
    }
}

/// After the drain made the due slot at `handle` again: one still due was
/// not made (no shader-visible heap has the handle: every other making
/// ends the hold), and the hold is given up.
pub(crate) fn tried(handle: u64) {
    let mut held = held();
    if held.get(&handle).is_some_and(|h| h.due)
        && let Some(h) = held.remove(&handle)
    {
        HOLDING.fetch_sub(1, Relaxed);
        h.given_up(GAVE_UP_NOT_MADE);
    }
}

/// Diagnostics: the drain's makings of due slots took `us`.
pub(crate) fn flips_took(_us: u64) {
    add(FLIP_US, _us);
}

/// The title gave the placed chunk `[start, start + len)` (window-B
/// address) back to the pager (`crate::streamed::released`).
pub(crate) fn released(start: usize, len: usize) {
    let _ = release(start as u64, len as u64, RELEASES);
}

/// GPU memory `[at, at + len)` of the streaming allocator's arena went
/// back (`crate::pager`: a release of GPU chunks, or the mip code's unmap).
/// Called with the allocator's lock held: this takes the lock of the
/// staged views' entries, then two locks of its own, and calls nothing
/// else.
pub fn unmapped(at: usize, len: usize) {
    let _ = release(at as u64, len as u64, UNMAPS);
}

/// The title is giving the view slot at `handle` back to its pool of
/// single views (`crate::descriptor` `view_slot_freeing`, before the free):
/// it is no texture's slot from here on. The pool gives out the slot freed
/// last, with no frame count, so
/// the record written there next is as a rule another texture's, and while
/// the title streams often one of the same description: compared with what
/// the slot showed ([`same_texture`], [`same_but_place`]) it would pass for
/// that texture at another residency. So the slot shows nothing of the
/// registry from here on, its record is no longer its own, and a hold of it
/// ([`hold`]) is over.
///
/// The title waits for no GPU work at the free itself: a streamed
/// resource's slots go once the streamer's keep-alive has run out, the
/// frames that drew it finished; a material's parameter change and the mip
/// record3 release free one with frames in flight, whose lists pick the
/// slot by an index in their data, some of them recorded after the free.
/// The console's slot names the old memory
/// for them until it is written again. So a slot that showed a texture of
/// the registry, or a released one, keeps showing it ([`freed_held`]) while
/// `crate::slotfree` keeps the slot from the title's pool, which it does
/// until those lists have run; it ends the hold just before it gives the
/// slot back ([`slot_returning`]). Where `desc_view_pool_free` is not
/// detoured this is never called.
pub(crate) fn slot_freed(handle: u64) {
    let began = crate::host::started();
    let frame = crate::frame::current();
    let showed = with_registry(|r| {
        r.written.remove(&handle);
        let lingering = r.lingering.get(&handle).map(|(_, hosted)| hosted.clone());
        let shows = r.by_handle.get(&handle).and_then(|s| {
            let slots = r.by_address.get(&s.address)?;
            slots.iter().find(|(h, _)| *h == handle).map(|(_, hosted)| hosted.clone())
        });
        r.forget_slot(handle);
        // (One released before is with the drain or lingers already.)
        if let Some(hosted) = &shows {
            with_queue(|q| q.unbind.push((handle, hosted.clone())));
        }
        let showed = shows.or(lingering);
        // Under the registry's lock: a making judges the slot under it too.
        let mut freed = freed();
        if freed.contains_key(&handle) {
            // Freed again while held back from the pool: the title freed
            // it twice (must be 0).
            add(FREED_RENEWED, 1);
        } else if let Some(hosted) = &showed {
            freed.insert(handle, Freed { began, frame, showed: hosted.clone() });
            FREED_COUNT.fetch_add(1, Relaxed);
            add(FREED_BEGUN, 1);
        }
        showed.is_some()
    });
    if showed {
        add(FREED_SHOWING, 1);
    }
    if HOLDING.load(Relaxed) > 0
        && let Some(h) = held().remove(&handle)
    {
        HOLDING.fetch_sub(1, Relaxed);
        h.given_up(GAVE_UP_OTHER_VIEW);
        add(FREED_HELD, 1);
    }
}

/// `crate::slotfree` is about to give the slot at `handle` back to the
/// title's pool: the lists that may pick it by an index from before the
/// free have run. A hold of it ([`slot_freed`]) ends, and its host slot is
/// made from its record, which names no view (null), before the texture it
/// showed is let go. After the push the pool may give the slot to a view on
/// any thread, whose making finds no hold and is made as from nothing.
pub(crate) fn slot_returning(handle: u64) {
    if FREED_COUNT.load(Relaxed) == 0 {
        return;
    }
    let Some(f) = freed().remove(&handle) else { return };
    FREED_COUNT.fetch_sub(1, Relaxed);
    add(FREED_ENDED, 1);
    #[cfg(feature = "diagnostics")]
    {
        let subs = crate::host::started().saturating_sub(f.began);
        let frames = crate::frame::current().saturating_sub(f.frame);
        add(FREED_SUBMISSIONS, subs);
        add(FREED_FRAMES, frames);
        FREED_MOST[0].fetch_max(subs, Relaxed);
        FREED_MOST[1].fetch_max(frames, Relaxed);
    }
    crate::descriptor::mirror_now(handle);
    drop(f);
}

/// A title slot the title freed ([`slot_freed`]) while it showed a texture
/// of the registry or a released one: its host slot keeps showing that
/// texture ([`freed_held`]) until `crate::slotfree` gives the slot back to
/// the title's pool ([`slot_returning`]).
struct Freed {
    /// Submissions started and the frame at the free.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    began: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    frame: u64,
    /// The texture the slot shows, kept alive while it does.
    #[allow(dead_code)]
    showed: Arc<Hosted>,
}

/// By title slot. Lock order: the registry's lock, and [`HELD`]'s and
/// [`LINGER`]'s, before this one; none of the layer's is taken under it.
static FREED: Mutex<BTreeMap<u64, Freed>> = Mutex::new(BTreeMap::new());
/// How many [`FREED`] has: with none, a making does not take its lock.
static FREED_COUNT: AtomicU64 = AtomicU64::new(0);
/// Diagnostics, since the last line: the most submissions and frames a
/// freed slot was held for.
#[cfg(feature = "diagnostics")]
static FREED_MOST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn freed() -> std::sync::MutexGuard<'static, BTreeMap<u64, Freed>> {
    FREED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether the host slot of the title slot at `handle` keeps showing what
/// it showed when the title freed the slot ([`slot_freed`]), instead of
/// being made from the record there now, naming `view` (none: no view, as
/// after the free). Asked by every making that would change the slot,
/// before anything else is judged.
///
/// While the hold stands `crate::slotfree` keeps the slot from the title's
/// pool, so the record names no view and the slot is kept: lists that pick
/// it by an index from before the free may still run, and the console's
/// slot names the old memory for them. A view there would be the title's
/// write into a slot it freed (counted, must be 0): the hold ends and the
/// slot is made from it, as the console's slot shows it from the write on.
pub(crate) fn freed_held(handle: u64, view: Option<&View>, for_draw: bool) -> bool {
    if FREED_COUNT.load(Relaxed) == 0 {
        return false;
    }
    let mut all = freed();
    if !all.contains_key(&handle) {
        return false;
    }
    if view.is_some() {
        all.remove(&handle);
        FREED_COUNT.fetch_sub(1, Relaxed);
        add(FREED_WRITTEN, 1);
        return false;
    }
    if for_draw {
        add(FREED_BINDS, 1);
    }
    true
}

/// The mip handle `handle` was released (`crate::mips::release`): its
/// entry leaves, and the slots showing its texture show a released texture
/// from here on ([`linger`]).
pub(crate) fn handle_released(handle: u64) {
    let _ = release(handle, 1, HANDLE_RELEASES);
}

/// The mip handle `handle` (`crate::mips`) shows `hosted`, of `shape`, of
/// description `key` from title level `first` on, from now on (its
/// exchange, queued behind the texture's copies under the ops queue's
/// lock). `hosted` may be the entry of other handles already, or one that
/// left the registry and is kept (`crate::mips`, the kept textures): it is
/// in the registry again.
///
/// What a making finds at the handle ([`find`], [`hold`]) is the entry's
/// texture. A storage worker exchanges at any time, a drain's among them:
/// after the drain took the queued ops (`Host::mips_send`) the new
/// texture's copies go ahead of the next submission's lists, not this one's,
/// and a slot this drain made of it (a record the events wrote, a slot made
/// again, a due flip) would be read by this submission's lists unfilled and
/// in the copy state, with no hold if it showed nothing or another texture.
/// So a texture no drain has sent ([`Hosted::set_sent`]) does not replace
/// the entry: it waits behind it ([`Registry`]'s `waiting`), and makings go
/// on showing the entry's texture, whose copies are ahead of every list
/// sent from here on, until the drain that sends the new texture's copies
/// makes it the entry ([`handle_sent`]) and then the slots that show the
/// handle again ([`slots_showing_batch`]) under [`hold`], which keeps each on the
/// old texture until the new one's copy runs before every list that can
/// read it. A making on a bind or a copy shows the older texture too: the
/// slot it writes is read by every list that names it, those of a
/// submission in its drain among them.
///
/// A texture already sent (a kept one drained before) replaces the entry
/// at once, and those waiting before it are passed over; so does any
/// texture at a handle with no entry yet (its first: no older texture to
/// show; the records written before it are its creation view, null).
/// Either way a staged view of the handle is made again at its next use.
pub(crate) fn handle_shows(handle: u64, key: [u32; 14], first: u32, shape: Arc<Shape>, hosted: Arc<Hosted>) {
    let serial = SERIAL.fetch_add(1, Relaxed);
    let frame = crate::frame::current();
    let replaced = with_registry(|r| {
        let waits = hosted.sent.load(Relaxed) == 0 && r.entries.contains_key(&handle);
        hosted.enter();
        let entry = Entry {
            key,
            first,
            serial,
            kind: LEVELS,
            shape,
            hosted,
            hash: None,
            frame,
            #[cfg(feature = "diagnostics")]
            chain: Default::default(),
        };
        if waits {
            r.waiting.entry(handle).or_default().push(entry);
            add(HANDLE_WAITED, 1);
            return false;
        }
        if let Some(old) = r.entries.insert(handle, entry) {
            old.hosted.leave();
        }
        if let Some(passed) = r.waiting.remove(&handle) {
            add(HANDLE_PASSED, passed.len() as u64);
            for e in passed {
                e.hosted.leave();
            }
        }
        true
    });
    if replaced {
        told(handle);
    }
}

/// A drain sent `hosted`'s copies ahead of its submission's lists
/// (`Host::mips_send`, after [`Hosted::set_sent`] and before it makes the
/// slots showing `handle` again): if it waits behind the handle's entry
/// ([`handle_shows`]), it is the entry from now on, and those that waited
/// before it, exchanged earlier and never shown, are passed over. One
/// that waits behind it stays, for the drain that sends it.
pub(crate) fn handle_sent(handle: u64, hosted: &Arc<Hosted>) {
    let _diag = crate::stream_diag::Scope::new("texevents.handle_sent");
    let made = with_registry(|r| {
        let Some(waiting) = r.waiting.get_mut(&handle) else { return false };
        let Some(at) = waiting.iter().position(|e| Arc::ptr_eq(&e.hosted, hosted)) else { return false };
        let mut ahead: Vec<Entry> = waiting.drain(..=at).collect();
        if waiting.is_empty() {
            r.waiting.remove(&handle);
        }
        let Some(entry) = ahead.pop() else { return false };
        add(HANDLE_PASSED, ahead.len() as u64);
        for e in ahead {
            e.hosted.leave();
        }
        // (The handle's entry leaves only at its release, which takes
        // those waiting with it.)
        let Some(shown) = r.entries.get_mut(&handle) else {
            entry.hosted.leave();
            return false;
        };
        std::mem::replace(shown, entry).hosted.leave();
        add(HANDLE_SENT, 1);
        true
    });
    if made {
        told(handle);
    }
}

/// Collects every distinct title slot showing a texture at any of `addresses`,
/// preserving first-seen order without repeating duplicate addresses or slots.
fn collect_slots_showing<T>(
    addresses: &[u64],
    by_address: &BTreeMap<u64, Vec<(u64, T)>>,
) -> Vec<u64> {
    let mut seen_addrs = crate::host::FastSet::default();
    let mut seen_slots = crate::host::FastSet::default();
    let mut out = Vec::new();
    for &address in addresses {
        if !seen_addrs.insert(address) {
            continue;
        }
        if let Some(entries) = by_address.get(&address) {
            for &(slot, _) in entries {
                if seen_slots.insert(slot) {
                    out.push(slot);
                }
            }
        }
    }
    out
}

/// All distinct title slots whose host slot shows a texture at any of
/// `addresses`, gathered under one registry lock.
pub(crate) fn slots_showing_batch(addresses: &[u64]) -> Vec<u64> {
    if addresses.is_empty() {
        return Vec::new();
    }
    let _diag = crate::stream_diag::Scope::new("texevents.slots_showing");
    with_registry(|r| collect_slots_showing(addresses, &r.by_address))
}

/// `len` bytes of the upload memory the registry's copies are cut from: the
/// buffer, the offset in it, where the CPU writes them (`crate::mips`).
pub(crate) fn upload_memory(len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
    upload_then(len, |_| true, |_, cut| cut)
}

/// The memory `[start, start + len)` holds no texture any more: the entries
/// starting there leave the registry, their queued uploads are dropped,
/// and the slots showing textures of the range show released textures from
/// here on ([`linger`], from the next drain). The entries removed.
fn release(start: u64, len: u64, why: usize) -> u64 {
    if len == 0 {
        return 0;
    }
    add(why, 1);
    let end = start.saturating_add(len);
    // The staged views' entries of every view written of the range end,
    // whether or not the registry has an entry there.
    crate::descriptor::stage::left(start, end);
    with_registry(|r| {
        let gone: Vec<u64> = r.entries.range(start..end).map(|(a, _)| *a).collect();
        for a in &gone {
            r.remove_entry(*a);
            told(*a);
        }
        add(REMOVED, gone.len() as u64);
        if r.entries.range(..start).next_back().is_some_and(|(a, e)| e.shape.meets(*a, start, end)) {
            add(OVERLAP_LEFT, 1);
        }
        let addresses: Vec<u64> = r.by_address.range(start..end).map(|(a, _)| *a).collect();
        let mut unbind = Vec::new();
        for a in addresses {
            for (handle, hosted) in r.by_address.remove(&a).unwrap_or_default() {
                if let Some(shown) = r.by_handle.remove(&handle) {
                    r.lingering.insert(handle, (shown, hosted.clone()));
                }
                unbind.push((handle, hosted));
            }
        }
        with_queue(|q| {
            // Before the memory goes: a read of it that has not ended is
            // thrown away (`read_late`), and none starts.
            let mut freed = 0;
            for p in q.uploads.iter().filter(|p| (start..end).contains(&p.late.address)) {
                let mut state = p.late.state();
                match std::mem::replace(&mut *state, Bytes::Dropped) {
                    Bytes::Dropped => continue,
                    Bytes::Read(_, bytes) => freed += bytes,
                    Bytes::Waiting | Bytes::Reading => {}
                }
                drop(state);
                p.late.settled.notify_all();
                add(DROPPED, 1);
            }
            q.bytes = q.bytes.saturating_sub(freed);
            q.unbind.extend(unbind);
        });
        gone.len() as u64
    })
}

/// A write of the layer's own into title memory `[at, at + len)`
/// (`crate::watch::writing`): an entry whose range it meets is counted and
/// uploaded again at the next drain. `at` may be the pager's CPU window.
pub(crate) fn ours(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    for from in [Some(at), crate::streamed::alias(at)].into_iter().flatten() {
        let (start, end) = (from as u64, (from as u64).saturating_add(len as u64));
        with_registry(|r| {
            let hit = r.meeting(start, end);
            if hit.is_empty() {
                return;
            }
            with_queue(|q| {
                for a in hit {
                    let Some(e) = r.entries.get(&a) else { continue };
                    add(OWN_WRITES, 1);
                    // Followed until the entry has a later event or leaves.
                    #[cfg(feature = "diagnostics")]
                    follow(
                        OWN_WRITE,
                        (a, e.serial),
                        None,
                        crate::frame::current(),
                        format!("write {start:#x}+{:#x}", end - start),
                    );
                    e.hosted.queued.fetch_add(1, Relaxed);
                    // (Read at the drain, after the write.)
                    q.uploads.push(Pending {
                        late: Late::new(e.hosted.clone(), e.shape.clone(), a),
                        frame: crate::frame::current(),
                    });
                }
            });
        });
    }
}

/// Why the video write-back did nothing (`tex_bink_writeback_frame_planes`,
/// read by the front end's detour after the function ran).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoSkip {
    /// The player has no plane textures of its own (byte player+408 is not
    /// 0): it decodes nothing and no texture is drawn.
    NoTextures,
    /// The player is not playing (byte player+452 is not 9): no frame is
    /// decoded.
    NotPlaying,
    /// The set index (player+108) is past the sets a player has.
    SetIndex,
}

/// The write-back did nothing, and why (counted).
pub fn video_skipped(why: VideoSkip) {
    add(
        match why {
            VideoSkip::NoTextures => VIDEO_SKIP_NO_TEXTURES,
            VideoSkip::NotPlaying => VIDEO_SKIP_NOT_PLAYING,
            VideoSkip::SetIndex => VIDEO_SKIP_SET,
        },
        1,
    );
}

/// An upload into a title texture object's host copy, which the lists'
/// state tracking moves ([`take_objects`]).
pub(crate) struct ObjectUpload {
    pub(crate) host: Arc<crate::resource::HostTexture>,
    /// The upload memory, and per subresource the footprint of its bytes
    /// in it.
    pub(crate) buffer: ID3D12Resource,
    pub(crate) copies: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for ObjectUpload {}

/// What last filled the host copies of the textures at an address.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
enum Fill {
    /// A host copy was made, filled from what the memory holds (what the
    /// texture's last event left there).
    #[default]
    Made,
    /// The last Unmap closing locks of which one may have written.
    Unmap,
    /// The video write-back of plane `plane` (Y, cR, cB, A, H) of set `set`.
    Video { plane: u32, set: u32 },
}

/// The texture memory at an address, by its window-B address: what its last
/// event read.
#[derive(Default)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
struct Filled {
    fill: Fill,
    /// Whether an event of the title's (an Unmap after a write, a video
    /// write-back) has filled the memory: only then does a host copy made
    /// later take its contents from it and count as fed.
    told: bool,
    /// The first title level the last event showed (0: all), and the pieces
    /// of the memory that hold its levels ([`runs`]; none: all `size`).
    from: u32,
    runs: Vec<(u64, u64)>,
    /// Events at the address so far.
    events: u64,
    /// The bytes the last event's textures take (the runs lie in them),
    /// the hash of the runs read (with the check), its frame, and the frame
    /// of the last check at a use.
    size: usize,
    hash: Option<blake3::Hash>,
    frame: u64,
    checked: u64,
}

/// How a title texture is detiled into its host copy: for the host copy it
/// was worked out for.
struct Fed {
    host: std::sync::Weak<crate::resource::HostTexture>,
    layout: larp_formats::texture::Layout,
    /// By the first level uploaded (0: all).
    footprints: Vec<(u32, Arc<Footprints>)>,
}

/// A title texture's lock pairing: the frames of the Maps open (oldest
/// first; an Unmap closes the newest), and whether a lock among them may
/// have written.
#[derive(Default)]
struct Open {
    maps: Vec<u64>,
    written: bool,
    /// A lock among them stated a mode that may write (an Unmap with no
    /// mode is taken as a write for a texture the title fills only).
    stated: bool,
}

impl Open {
    /// Whether a Map open now is recent: not one kept by its title.
    fn recent(&self, frame: u64) -> bool {
        self.maps.last().is_some_and(|&f| f + KEPT_OPEN >= frame)
    }
}

/// Frames after which a Map still open is taken for one its title keeps
/// (a pointer kept for reading; not read in the title): an Unmap after a
/// write whose remaining open Maps are all older is then the event
/// although they stay open (counted).
const KEPT_OPEN: u64 = 2;

#[derive(Default)]
struct Objects {
    filled: BTreeMap<u64, Filled>,
    /// By resource.
    fed: crate::host::FastMap<usize, Fed>,
    /// By resource: Maps not yet closed by an Unmap.
    open: crate::host::FastMap<usize, Open>,
    /// Each video player's set at its last write-back.
    last_set: crate::host::FastMap<usize, u32>,
    /// With diagnostics: what is known of each title texture, by resource.
    #[cfg(feature = "diagnostics")]
    seen: crate::host::FastMap<usize, Seen>,
}

static OBJECTS: Mutex<Option<Objects>> = Mutex::new(None);

fn with_objects<R>(f: impl FnOnce(&mut Objects) -> R) -> R {
    let mut g = OBJECTS.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Objects::default))
}

/// Whether a host copy has ever been fed by an event: until then
/// [`serves`] answers without a lock.
static ANY_FED: AtomicBool = AtomicBool::new(false);

/// The lock mode `rage_tex_lock` +60 calls read (`tex_lock` never passes it
/// to Map).
const READ_LOCK: u8 = 1;

thread_local! {
    /// The mode of the lock `tex_unlock` is closing on this thread (0:
    /// none): the detour in `apps/larp` `hooks.rs` leaves it for the
    /// Unmap the function makes.
    static UNLOCKING: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// The calling thread enters `tex_unlock` 0x144E8ABE0 with a lock of
/// `mode` (`rage_tex_lock` +60: 1 read, 2 write, 3 read-write, 4 discard,
/// 5 no-overwrite), or (`None`) has left it. The Unmap it makes takes the
/// mode ([`object_unmapped`]).
pub fn unlocking(mode: Option<u8>) {
    UNLOCKING.set(mode.unwrap_or(0));
}

/// What is known of a title texture (diagnostics: `crate::resource::describe_at`,
/// the check's names).
#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct Seen {
    creation: Option<crate::resource::Creation>,
    /// The title's return chain at its creation.
    chain: [u64; crate::writers::DEPTH],
    maps: u64,
    /// Unmaps of a read lock, of a lock that may write, with no mode.
    unmaps: [u64; 3],
    /// Uploads at its events (its making included), and the frame of the
    /// last.
    fills: u64,
    filled: u64,
    /// The bytes of its last fill's read that were not there.
    missing: u64,
}

/// Diagnostics: a title texture as [`Seen`] has it.
#[cfg(feature = "diagnostics")]
pub(crate) fn seen(resource: crate::object::This) -> String {
    let frame = crate::frame::current();
    with_objects(|o| match o.seen.get(&(resource as usize)) {
        None => "nothing seen of it".into(),
        Some(s) => format!(
            "created {} (the title's return chain {}), maps {} ({} open), unmaps of a read lock {}, of a lock that \
             may write {}, with no lock mode {}, uploads at its events {} (the last {} frames ago)",
            s.creation.map_or("before the texture events", |c| c.name()),
            crate::writers::chain_text(&s.chain),
            s.maps,
            o.open.get(&(resource as usize)).map_or(0, |e| e.maps.len()),
            s.unmaps[0],
            s.unmaps[1],
            s.unmaps[2],
            s.fills,
            if s.fills > 0 { frame.saturating_sub(s.filled) } else { 0 },
        ),
    })
}

/// A title texture was created (`kind`); counted if the title fills it.
pub(crate) fn object_created(resource: crate::object::This, kind: crate::resource::Creation) {
    if crate::resource::title_fills(resource) {
        add(OBJECT_CREATED + kind.index(), 1);
    }
    // A new object of the title's at this memory: what an earlier object's
    // events said of the bytes there says nothing of this one's (seen in a run:
    // streamed textures created where another object had been filled by an
    // event were taken as filled at their making).
    if kind != crate::resource::Creation::PlacedView {
        if let Some((memory, _)) = crate::resource::texture_memory(resource) {
            with_objects(|o| {
                o.filled.remove(&(memory as u64));
            });
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        let chain = crate::writers::title_chain();
        with_objects(|o| {
            o.seen.insert(resource as usize, Seen { creation: Some(kind), chain, ..Seen::default() });
        });
    }
}

/// The title released texture `resource`: what was kept for it goes.
pub(crate) fn object_released(resource: crate::object::This) {
    with_objects(|o| {
        let key = resource as usize;
        o.fed.remove(&key);
        o.open.remove(&key);
        #[cfg(feature = "diagnostics")]
        o.seen.remove(&key);
    });
}

/// A Map of texture `resource` gave the title its memory.
pub(crate) fn object_mapped(resource: crate::object::This) {
    let frame = crate::frame::current();
    with_objects(|o| {
        o.open.entry(resource as usize).or_default().maps.push(frame);
        #[cfg(feature = "diagnostics")]
        if let Some(s) = o.seen.get_mut(&(resource as usize)) {
            s.maps += 1;
        }
    });
}

/// The title unmapped texture `resource`. The last Unmap of the Maps open
/// on it, if one of their locks may have written (any mode but read; an
/// Unmap with no mode, one not made by `tex_unlock`, counts as a write for a
/// texture the title fills), is the event: the texture's memory goes up
/// whole into every host copy of a texture the title fills there (its own,
/// and for the title's object at an address those of the textures views
/// placed at its memory show), ahead of the next submission's lists. Neither
/// Map nor Unmap names what was written (the Scaleform path maps every level
/// as subresource 0), so the whole texture goes, never less than was
/// written. One the host writes or wrote goes into its own host copy if a
/// lock among them stated a mode that may write ([`lock_written`]); with no
/// mode stated it is not uploaded (counted).
pub(crate) fn object_unmapped(resource: crate::object::This) {
    let mode = UNLOCKING.get();
    let flagged = !crate::resource::title_fills(resource);
    let wrote = crate::texture::host_wrote(resource as usize);
    let host_side = flagged || wrote;
    add(UNMAPS_SEEN, 1);
    match mode {
        0 => add(UNMAP_NO_MODE + usize::from(host_side), 1),
        READ_LOCK => add(UNMAP_READ, 1),
        _ => {}
    }
    let written = mode != READ_LOCK;
    let stated = mode != 0 && mode != READ_LOCK;
    let frame = crate::frame::current();
    let last = with_objects(|o| {
        #[cfg(feature = "diagnostics")]
        if let Some(s) = o.seen.get_mut(&(resource as usize)) {
            s.unmaps[match mode {
                READ_LOCK => 0,
                0 => 2,
                _ => 1,
            }] += 1;
        }
        let key = resource as usize;
        match o.open.get_mut(&key) {
            // An Unmap with no Map seen: the last.
            None => Some((written, stated)),
            Some(e) => {
                e.maps.pop();
                e.written |= written;
                e.stated |= stated;
                let w = (e.written, e.stated);
                if e.maps.is_empty() {
                    o.open.remove(&key);
                    Some(w)
                } else if w.0 && !e.recent(frame) {
                    // The Maps left open are older than this one's: kept
                    // by their title (counted), not part of this write.
                    add(UNMAP_KEPT_OPEN, 1);
                    e.written = false;
                    e.stated = false;
                    Some(w)
                } else {
                    None
                }
            }
        }
    });
    let Some((written, stated)) = last else {
        add(UNMAP_NOT_LAST, 1);
        return;
    };
    if !written {
        return;
    }
    if host_side {
        add(UNMAP_HOST, 1);
        if stated {
            lock_written(resource, mode, flagged, wrote);
        }
        return;
    }
    if !crate::resource::evented(resource) {
        add(UNMAP_NOT_EVENTED, 1);
        return;
    }
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    add(UNMAPS_WRITTEN, 1);
    let address = memory as u64;
    let found = if crate::resource::addressed(resource) {
        crate::resource::textures_at(address)
    } else {
        vec![crate::resource::AtAddress {
            resource,
            placed: false,
            desc,
            host: crate::resource::host_copy_made(resource),
        }]
    };
    if feed(address, found, Fill::Unmap, &UNMAP_COUNTS, 0) == 0 {
        add(UNMAP_NO_HOST, 1);
    }
}

/// The last Unmap of texture `resource` after a lock whose mode may write
/// (`mode`, the closing one's), of a texture whose contents are the host's
/// by its flags (`flagged`: target or unordered access) or because a host
/// copy or resolve wrote it (`wrote`). The lock is the title's statement
/// that the texture's memory holds its contents now, whoever wrote it
/// before: the memory goes up whole into the texture's own host copy, ahead
/// of the next submission's lists (`Host::object_send` moves the copy from
/// the state the queue leaves it in to the copy state and back), and from
/// now on a host copy made after such an event is filled from the memory
/// at its making (`crate::resource::follow_locks`). The texture stays the
/// host's otherwise: the host wrote it stays said (a copy into it recorded
/// before this Unmap and submitted after it lands after this upload, as on
/// the console).
///
/// What the layer cannot know: which bytes the lock wrote. Where a GPU
/// writer (a draw, dispatch or host copy) wrote bytes the CPU did not write
/// again, title memory does not hold them and the upload replaces them with
/// what the memory held. Counted with diagnostics as a list that recorded
/// the texture in a write state since its last such upload (a barrier into
/// a write state with no writer behind it counts too), the first named.
/// Depth and multisampled textures are left out
/// ([`crate::resource::lock_excluded`]).
fn lock_written(resource: crate::object::This, mode: u8, flagged: bool, wrote: bool) {
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    if let Some(why) = crate::resource::lock_excluded(resource) {
        add(LOCK_EXCLUDED, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            tracing::debug!(
                resource = ?resource,
                shape = %crate::resource::shape(resource),
                mode,
                "texture events: a lock wrote a {why} texture the host writes; not uploaded (left out by design)"
            );
        }
        return;
    }
    let first = crate::resource::follow_locks(resource);
    let address = memory as u64;
    // Recorded before the host copy is looked for: one made from here on is
    // filled from this memory at its making (`object_made`).
    with_objects(|o| {
        let p = o.filled.entry(address).or_default();
        p.fill = Fill::Unmap;
        p.told = true;
    });
    let host = crate::resource::host_copy_made(resource);
    if wrote {
        add(LOCK_OF_HOST_WROTE, 1);
    }
    #[cfg(feature = "diagnostics")]
    let list_wrote = host.as_ref().is_some_and(|h| h.take_list_write());
    #[cfg(not(feature = "diagnostics"))]
    let list_wrote = false;
    if first {
        static NAMED: AtomicU64 = AtomicU64::new(0);
        if NAMED.fetch_add(1, Relaxed) < 64 {
            #[cfg(feature = "diagnostics")]
            let seen = seen(resource);
            #[cfg(not(feature = "diagnostics"))]
            let seen = "(its creation chain: diagnostics builds)";
            tracing::debug!(
                resource = ?resource,
                at = format_args!("{address:#x}"),
                shape = %crate::resource::shape(resource),
                condition = match (flagged, wrote) {
                    (true, true) => "its flags (target or unordered access) and a host copy or resolve into it",
                    (true, false) => "its flags (target or unordered access)",
                    _ => "a host copy or resolve into it (host_wrote)",
                },
                mode,
                host_copy = %host.as_ref().map_or_else(
                    || "none yet (its making fills it)".to_string(),
                    |h| format!("made, in host layouts {:?}", h.layouts())
                ),
                seen = %seen,
                "texture events: the first lock that writes a texture the host writes or wrote: its lock writes go into \
                 its host copy from now on"
            );
        }
    }
    if list_wrote {
        add(LOCK_GPU_WROTE, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            tracing::warn!(
                resource = ?resource,
                shape = %crate::resource::shape(resource),
                host_wrote = wrote,
                mode,
                "texture events: a lock wrote a texture a list recorded in a write state since its last upload at a \
                 lock (or since its host copy was made): what a GPU writer left where the lock did not write is \
                 replaced by title memory's bytes"
            );
        }
    }
    let Some(host) = host else {
        add(LOCK_NO_HOST, 1);
        return;
    };
    let t = crate::resource::AtAddress { resource, placed: false, desc, host: Some(host) };
    feed(address, vec![t], Fill::Unmap, &LOCK_COUNTS, 0);
}

/// The host copy `host` of texture `resource`, whose contents come from the
/// title's events, was just made (`crate::resource` `hosted`, under its
/// lock): it is filled whole from the texture's memory, which holds what
/// its last event left there, ahead of the next submission's lists, and is
/// fed from then on. One the host wrote is left to the host.
pub(crate) fn object_made(resource: crate::object::This, host: &Arc<crate::resource::HostTexture>) {
    if crate::texture::host_wrote(resource as usize) {
        add(MADE_HOST_WROTE, 1);
        return;
    }
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    // Until an event of the title's has filled this memory, its making says
    // nothing of when the bytes are complete (seen in a run: streamed textures
    // made for placed views were filled at making and changed some 70 frames
    // later with no event): the copy holds zeros until the first event.
    let Some(from) = with_objects(|o| o.filled.get(&(memory as u64)).filter(|p| p.told).map(|p| p.from)) else {
        return;
    };
    let kind = crate::resource::creation(resource);
    add(OBJECT_MADE + kind.index(), 1);
    let t = crate::resource::AtAddress {
        resource,
        placed: kind == crate::resource::Creation::PlacedView,
        desc,
        host: Some(host.clone()),
    };
    feed(memory as u64, vec![t], Fill::Made, &MADE_COUNTS, from);
}

/// Where one class of event counts its uploads: textures uploaded, their
/// bytes, and textures not uploaded, each two (by kind: a texture placed
/// views show, the title's own object).
/// `host_wrote`: whether a texture the host wrote is uploaded too (a
/// lock's write, [`lock_written`]) rather than left to the host.
struct Counts {
    textures: usize,
    bytes: usize,
    left: usize,
    host_wrote: bool,
}

const VIDEO_COUNTS: Counts =
    Counts { textures: VIDEO_TEXTURES, bytes: VIDEO_BYTES, left: VIDEO_LEFT, host_wrote: false };
const UNMAP_COUNTS: Counts =
    Counts { textures: UNMAP_TEXTURES, bytes: UNMAP_BYTES, left: UNMAP_LEFT, host_wrote: false };
const MADE_COUNTS: Counts = Counts { textures: MADE_TEXTURES, bytes: MADE_BYTES, left: MADE_LEFT, host_wrote: false };
const LOCK_COUNTS: Counts = Counts { textures: LOCK_TEXTURES, bytes: LOCK_BYTES, left: LOCK_LEFT, host_wrote: true };

/// The texture memory at `address` (window B) goes up whole, read once,
/// into the host copy of every texture of `found` (textures the title fills
/// whose memory starts there, each detiled in its own layout), ahead of the
/// next submission's lists ([`take_objects`]):
/// at the event, never deferred. Each host copy uploaded is fed from then
/// on ([`serves`]). Not uploaded (counted by kind): a texture with
/// no host copy (its making fills it), one the host wrote (unless `counts`
/// takes those: a lock's write), one with no
/// console layout, a texture made for placed views that does not take its
/// contents from this memory's events. No event is skipped as a repeat.
/// With `from` above 0 only the levels from `from` of each slice go, and
/// only their runs of the memory are read ([`runs`]; a texture whose slices
/// are not the title's goes whole). The textures uploaded.
///
/// A texture of `found` with no host copy and slots waiting for one
/// (`crate::descriptor` `WAITING`) gets its copy here, once the statement is
/// recorded and with no lock of the objects' held: its making fills it from
/// the statement ([`object_made`]) and notes it made, so the next submission
/// makes those slots and then sends the fill, both ahead of its lists.
fn feed(address: u64, found: Vec<crate::resource::AtAddress>, fill: Fill, counts: &Counts, from: u32) -> usize {
    let mut unmade = Vec::new();
    let uploaded = feed_made(address, found, fill, counts, from, &mut unmade);
    for resource in unmade {
        if crate::resource::host_copy_stated(resource) {
            #[cfg(feature = "diagnostics")]
            crate::descriptor::MAKINGS[crate::descriptor::COPY_AT_STATEMENT].fetch_add(1, Relaxed);
        }
    }
    uploaded
}

/// [`feed`] of the textures that have a host copy; `unmade` takes those that
/// have none.
fn feed_made(
    address: u64,
    found: Vec<crate::resource::AtAddress>,
    fill: Fill,
    counts: &Counts,
    from: u32,
    unmade: &mut Vec<crate::object::This>,
) -> usize {
    let mut jobs = Vec::with_capacity(found.len());
    for t in found {
        let kind = usize::from(!t.placed);
        let Some(host) = t.host else {
            add(counts.left + kind, 1);
            unmade.push(t.resource);
            continue;
        };
        if !counts.host_wrote && crate::texture::host_wrote(t.resource as usize)
            || t.placed && !crate::resource::evented(t.resource)
        {
            add(counts.left + kind, 1);
            continue;
        }
        let key = t.resource as usize;
        let known = with_objects(|o| {
            o.fed.get(&key).filter(|f| std::ptr::eq(f.host.as_ptr(), Arc::as_ptr(&host))).map(|f| f.layout.clone())
        });
        let layout = known.or_else(|| {
            let layout = crate::resource::texture_layout(&t.desc)?.planes.first()?.layout.clone();
            if layout.desc.swizzle.xor() {
                return None;
            }
            with_objects(|o| {
                o.fed.insert(key, Fed { host: Arc::downgrade(&host), layout: layout.clone(), footprints: Vec::new() })
            });
            Some(layout)
        });
        let Some(layout) = layout else {
            add(counts.left + kind, 1);
            continue;
        };
        if from >= layout.desc.mips {
            add(counts.left + kind, 1);
            continue;
        }
        // The levels from `from` of each slice, where its slices are the
        // title's; else all of it.
        let (first, runs) = match runs(&layout, from) {
            Some(r) => (from, r),
            None => (0, vec![(0, layout.size)]),
        };
        let cached = with_objects(|o| {
            o.fed.get(&key).and_then(|f| f.footprints.iter().find(|(at, _)| *at == first).map(|(_, f)| f.clone()))
        });
        let footprints = cached.or_else(|| {
            // SAFETY: a live resource.
            let f = Arc::new(footprints(&unsafe { host.texture.GetDesc() }, first, 0)?);
            with_objects(|o| {
                if let Some(fed) = o.fed.get_mut(&key) {
                    fed.footprints.push((first, f.clone()));
                }
            });
            Some(f)
        });
        let Some(footprints) = footprints else {
            add(counts.left + kind, 1);
            continue;
        };
        jobs.push((t.resource, kind, host, layout, footprints, runs));
    }
    if jobs.is_empty() {
        stated(address, fill, from);
        return 0;
    }
    let size = jobs.iter().map(|(_, _, _, layout, _, _)| layout.size as usize).max().unwrap_or(0);
    let runs = union(jobs.iter().flat_map(|(.., runs)| runs.iter().copied()).collect());
    let mut hash = None;
    let mut fed = Vec::with_capacity(jobs.len());
    let ((), _missing) = with_runs(address, size, &runs, Reader::Object, |tiled| {
        if check_on() {
            hash = Some(hash_runs(tiled, &runs));
        }
        for (resource, kind, host, layout, f, _) in jobs {
            // A host copy fed already that misses an event keeps the last
            // one's contents: counted apart.
            let Some((buffer, offset, data)) = upload_then(f.total, |_| true, |_, cut| cut) else {
                add(if host.fed() { EVENT_LOST } else { counts.left + kind }, 1);
                continue;
            };
            if !crate::texture::detile_into(&layout, &tiled[..layout.size as usize], data, &f.parts) {
                add(NOT_DETILED, 1);
                if host.fed() {
                    add(EVENT_LOST, 1);
                }
                continue;
            }
            let copies = f
                .parts
                .iter()
                .zip(&f.subresources)
                .map(|(p, &sub)| {
                    let mut footprint = p.footprint;
                    footprint.Offset += offset;
                    (sub, footprint)
                })
                .collect();
            add(counts.textures + kind, 1);
            add(counts.bytes + kind, f.total);
            // Queued before the host copy is said fed: a list that finds it
            // fed is submitted after this upload's drain.
            with_queue(|q| q.objects.push(ObjectUpload { host: host.clone(), buffer, copies }));
            fed.push((resource, host));
        }
    });
    let uploaded = fed.len();
    if uploaded == 0 {
        stated(address, fill, from);
        return 0;
    }
    for (_resource, host) in fed {
        if !host.feed() {
            ANY_FED.store(true, Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        {
            let frame = crate::frame::current();
            with_objects(|o| {
                if let Some(s) = o.seen.get_mut(&(_resource as usize)) {
                    s.fills += 1;
                    s.filled = frame;
                    s.missing = _missing;
                }
            });
        }
    }
    let frame = crate::frame::current();
    with_objects(|o| {
        let p = o.filled.entry(address).or_default();
        p.fill = fill;
        p.told |= !matches!(fill, Fill::Made);
        p.from = from;
        p.runs = runs;
        p.events += 1;
        p.size = size;
        p.hash = hash;
        p.frame = frame;
        p.checked = 0;
    });
    uploaded
}

/// Whether an event of the title's has said the memory of texture object
/// `resource` written ([`Filled`] `told`): a host copy made from here on is
/// filled from it ([`object_made`]).
pub(crate) fn object_told(resource: crate::object::This) -> bool {
    crate::resource::texture_memory(resource)
        .is_some_and(|(memory, _)| with_objects(|o| o.filled.get(&(memory as u64)).is_some_and(|p| p.told)))
}

/// An event of the title's (`fill`, from level `from`) said the memory at
/// `address` written and no texture there was uploaded (none has a host
/// copy yet, or none could take it). The statement stands whoever heard it:
/// a host copy made from here on is filled from this memory at its making
/// ([`object_made`]), as after an event that uploaded. A texture the title
/// makes, locks, fills and unlocks before its first use is such a one.
/// Nothing is read, so the check has no hash of this event.
fn stated(address: u64, fill: Fill, from: u32) {
    if matches!(fill, Fill::Made) {
        return;
    }
    let frame = crate::frame::current();
    with_objects(|o| {
        let p = o.filled.entry(address).or_default();
        p.fill = fill;
        p.told = true;
        p.from = from;
        p.runs.clear();
        p.events += 1;
        p.size = 0;
        p.hash = None;
        p.frame = frame;
        p.checked = 0;
    });
}

/// The video player wrote back the set `set` of `player`
/// (`tex_bink_writeback_frame_planes` 0x14532F140, at the end of
/// `tex_bink_decode_frame` after the decode was waited for): `planes` are
/// its present planes, (index in the set, pointer in window A). Each plane
/// is read whole at its window-B address, where the title created its
/// texture, and detiled into upload memory for every title texture there
/// that has a host copy (the title's own object, and the textures placed
/// views of its memory show); the copies go ahead of the next submission's
/// lists ([`take_objects`]). No event is skipped as a repeat.
pub fn video_written(windows: crate::streamed::Windows, player: usize, set: u32, planes: &[(u32, usize)]) {
    let _zone = larp_tracy::zone!("texture events: video planes written back");
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    add(VIDEO_WRITEBACKS, 1);
    if with_objects(|o| o.last_set.insert(player, set)) == Some(set) {
        add(VIDEO_SAME_SET, 1);
    }
    for &(plane, at) in planes {
        let address = windows.bound(at) as u64;
        video_plane(address, at, plane, set);
    }
    #[cfg(feature = "diagnostics")]
    add(VIDEO_US, began.elapsed().as_micros() as u64);
}

/// One plane of [`video_written`], at window-B `address` (window-A `at`).
fn video_plane(address: u64, at: usize, plane: u32, set: u32) {
    let found = crate::resource::textures_at(address);
    if found.is_empty() {
        add(VIDEO_NO_TEXTURE, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            tracing::warn!(
                window_b = format_args!("{address:#x}"),
                window_a = format_args!("{at:#x}"),
                plane,
                set,
                object_at_window_a = !crate::resource::textures_at(at as u64).is_empty(),
                "texture events: a video plane written back with no texture the title fills at its address"
            );
        }
        return;
    }
    if feed(address, found, Fill::Video { plane, set }, &VIDEO_COUNTS, 0) > 0 {
        add(VIDEO_PLANES, 1);
    }
}

/// Whether `resource`'s host copy gets its contents at the title's events
/// (it is fed: [`feed`]), asked at a use (`crate::texture::used`).
/// Counted, and with the check its memory is compared, once a frame, with
/// its hash at the address's last event.
#[cfg(feature = "diagnostics")]
pub(crate) fn serves(resource: crate::object::This) -> bool {
    if !ANY_FED.load(Relaxed) || !crate::resource::host_copy_made(resource).is_some_and(|h| h.fed()) {
        return false;
    }
    add(SERVED, 1);
    if check_on() {
        fed_check(resource);
    }
    true
}

/// Fed textures found changed after their event at a use, since the start:
/// video planes, other texture objects.
#[cfg(feature = "diagnostics")]
static CHANGED_ALL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The check at a use of a fed texture: its memory now against its hash at
/// the address's last event, at most once a frame per address. A
/// difference is a write after the event with no event after it, as seen
/// by a list recorded now: counted once per change, the first 16 of each
/// kind named. A texture with a Map open is not looked at (counted): its
/// event, the Unmap, is still to come. Of textures other than video planes
/// at most `OBJECT_BYTES` are hashed a frame (the rest counted).
#[cfg(feature = "diagnostics")]
fn fed_check(resource: crate::object::This) {
    const OBJECT_BYTES: u64 = 64 << 20;
    static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    static SPENT: AtomicU64 = AtomicU64::new(0);
    let Some((memory, _)) = crate::resource::texture_memory(resource) else { return };
    let address = memory as u64;
    let frame = crate::frame::current();
    if FRAME.swap(frame, Relaxed) != frame {
        SPENT.store(0, Relaxed);
    }
    let Some((size, runs, hash, events, fill)) = with_objects(|o| {
        if o.open.get(&(resource as usize)).is_some_and(|e| e.recent(frame)) {
            add(CHECK_MAPPED, 1);
            return None;
        }
        let p = o.filled.get_mut(&address)?;
        if p.checked == frame {
            return None;
        }
        let video = matches!(p.fill, Fill::Video { .. });
        if !video && SPENT.load(Relaxed) + p.size as u64 > OBJECT_BYTES {
            add(CHECK_OVER, 1);
            return None;
        }
        p.checked = frame;
        let runs = if p.runs.is_empty() { vec![(0, p.size as u64)] } else { p.runs.clone() };
        Some((p.size, runs, p.hash?, p.events, p.fill))
    }) else {
        return;
    };
    let video = matches!(fill, Fill::Video { .. });
    if !video {
        SPENT.fetch_add(size as u64, Relaxed);
    }
    let began = std::time::Instant::now();
    let (now, _) = with_runs(address, size, &runs, Reader::Check, |b| hash_runs(b, &runs));
    add(CHECK_BYTES, runs.iter().map(|r| r.1).sum());
    add(if video { VIDEO_CHECKED } else { OBJECT_CHECKED }, 1);
    if now != hash {
        // Counted once per change: the hash now stands for the event's.
        let since = with_objects(|o| {
            let p = o.filled.get_mut(&address)?;
            (p.events == events).then(|| {
                p.hash = Some(now);
                frame.saturating_sub(p.frame)
            })
        });
        if let Some(since) = since {
            add(if video { VIDEO_CHANGED } else { OBJECT_CHANGED }, 1);
            CHANGED_ALL[usize::from(!video)].fetch_add(1, Relaxed);
            static SAID: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
            if SAID[usize::from(!video)].fetch_add(1, Relaxed) < 16 {
                match fill {
                    Fill::Video { plane, set } => tracing::warn!(
                        address = format_args!("{address:#x}"),
                        size,
                        plane,
                        set,
                        frames_since_event = since,
                        "texture events: a video plane changed after its event (its bytes at a use differ from those \
                         its last write-back uploaded, and no write-back came since)"
                    ),
                    _ => tracing::warn!(
                        address = format_args!("{address:#x}"),
                        size,
                        event = ?fill,
                        frames_since_event = since,
                        texture = %crate::resource::describe_at(address, Some(resource)),
                        "texture events: a texture object changed after its event (its bytes at a use differ from \
                         those its last event uploaded, and no event came since: a writer with no event)"
                    ),
                }
            }
        }
    }
    add(CHECK_US, began.elapsed().as_micros() as u64);
}

/// The uploads into title texture objects' host copies that wait (`Host::
/// object_send`, ahead of the submission's lists: their copy takes each
/// texture from the layouts the lists submitted so far left it in and
/// back).
pub(crate) fn take_objects() -> Vec<ObjectUpload> {
    let _diag = crate::stream_diag::Scope::new("texevents.take_objects_queue");
    with_drain_queue(|q| std::mem::take(&mut q.objects))
}

/// An upload a drain records.
pub(crate) struct Upload {
    pub(crate) hosted: Arc<Hosted>,
    /// The upload memory and the offset of its bytes, with the shape that
    /// lays them out; none: no copy.
    from: Option<(ID3D12Resource, u64, Arc<Shape>)>,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Upload {}

impl Upload {
    /// The upload memory it copies from, to hold until its submission
    /// finished.
    pub(crate) fn buffer(&self) -> Option<ID3D12Resource> {
        self.from.as_ref().map(|(buffer, _, _)| buffer.clone())
    }

    /// The upload buffer, and per subresource of the host texture the
    /// footprint of its bytes in it.
    pub(crate) fn copies(&self) -> Option<(&ID3D12Resource, Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>)> {
        let (buffer, offset, shape) = self.from.as_ref()?;
        let f = shape.footprints.get()?.as_ref()?;
        let copies = f
            .parts
            .iter()
            .zip(&f.subresources)
            .map(|(p, &sub)| {
                let mut footprint = p.footprint;
                footprint.Offset += offset;
                (sub, footprint)
            })
            .collect();
        Some((buffer, copies))
    }
}

/// What a submission puts ahead of its lists ([`take`]).
pub(crate) struct Drained {
    /// Slots showing that texture, whose memory the title released: made
    /// null, if they still show it, once the lists sent by then have
    /// finished ([`linger`]).
    pub(crate) unbind: Vec<(u64, Arc<Hosted>)>,
    pub(crate) uploads: Vec<Upload>,
    pub(crate) mirrors: Vec<u64>,
}

/// What waits for the submission about to start (`Host::texture_send`):
/// the uploads in event order, those that waited without bytes read and
/// detiled now. None if nothing waits.
pub(crate) fn take() -> Option<Drained> {
    let _zone = larp_tracy::zone!("texture events: take for a submission");
    #[cfg(feature = "diagnostics")]
    {
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Relaxed) != frame {
            settle(frame);
            check(frame);
            mips::frame();
        }
    }
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    // Every upload that waits has its bytes before it leaves the queue,
    // where a release of its memory still finds it: the drain reads those
    // the texture thread has not reached, and waits for the one it is in.
    let (pending, mirrors, unbind) = loop {
        let unread: Vec<Arc<Late>> = {
            let _diag = crate::stream_diag::Scope::new("texevents.take_queue_scan");
            with_drain_queue(|q| {
                let unread = |p: &&Pending| matches!(*p.late.state(), Bytes::Waiting | Bytes::Reading);
                q.uploads.iter().filter(unread).map(|p| p.late.clone()).collect()
            })
        };
        for late in &unread {
            read_late(late, true);
        }
        let taken = {
            let _diag = crate::stream_diag::Scope::new("texevents.take_queue_claim");
            with_drain_queue(|q| {
                if q.uploads.iter().any(|p| matches!(*p.late.state(), Bytes::Waiting | Bytes::Reading)) {
                    return None;
                }
                if q.uploads.is_empty() && q.mirrors.is_empty() && q.unbind.is_empty() {
                    return Some(None);
                }
                q.bytes = 0;
                Some(Some((std::mem::take(&mut q.uploads), std::mem::take(&mut q.mirrors), std::mem::take(&mut q.unbind))))
            })
        };
        match taken {
            Some(taken) => break taken?,
            None => continue,
        }
    };
    let _diag = crate::stream_diag::Scope::new("texevents.take_finalize");
    add(DRAINS, 1);
    let mut uploads = Vec::with_capacity(pending.len());
    #[cfg(feature = "diagnostics")]
    let now = crate::frame::current();
    for p in pending {
        let late = p.late;
        late.hosted.queued.fetch_sub(1, Relaxed);
        #[cfg(feature = "diagnostics")]
        waited(now.saturating_sub(p.frame), late.hosted.ready());
        let from = match std::mem::replace(&mut *late.state(), Bytes::Dropped) {
            Bytes::Read(Some((buffer, offset)), _) => Some((buffer, offset, late.shape.clone())),
            _ => None,
        };
        if let Some((_, _, shape)) = &from
            && let Some(Some(f)) = shape.footprints.get()
        {
            add(COPIES, f.parts.len() as u64);
        }
        uploads.push(Upload { hosted: late.hosted.clone(), from });
    }
    #[cfg(feature = "diagnostics")]
    add(DRAIN_US, began.elapsed().as_micros() as u64);
    Some(Drained { unbind, uploads, mirrors })
}

/// The host state of the registry's textures after a drain.
pub(crate) fn shader_read() -> D3D12_RESOURCE_STATES {
    SHADER_READ
}

/// Diagnostics builds check: the bytes of every entry are hashed at its
/// upload and again, round robin, at the first drain of each frame.
const fn check_on() -> bool {
    cfg!(feature = "diagnostics")
}

/// The check's part of a frame: up to `CHECK_BYTES_A_FRAME` of entries'
/// bytes hashed again, each compared with its hash at its upload. A change
/// is followed ([`follow`]): a later event at the entry's address settles
/// it (a creation view written before its bytes, which the swap-in's view
/// supersedes); one with none is a class with no event.
#[cfg(feature = "diagnostics")]
fn check(frame: u64) {
    let _zone = larp_tracy::zone!("texture events: check");
    const CHECK_BYTES_A_FRAME: usize = 64 << 20;
    if !check_on() {
        return;
    }
    let batch: Vec<(u64, Arc<Shape>, blake3::Hash, u64)> = with_registry(|r| {
        let mut batch = Vec::new();
        let mut sum = 0;
        let cursor = r.cursor;
        let mut last = None;
        for (&a, e) in r.entries.range(cursor..).chain(r.entries.range(..cursor)) {
            if sum >= CHECK_BYTES_A_FRAME {
                break;
            }
            last = Some(a);
            if let Some(hash) = e.hash {
                sum += e.shape.size;
                batch.push((a, e.shape.clone(), hash, e.serial));
            }
        }
        r.cursor = last.map_or(0, |a| a + 1);
        batch
    });
    let began = std::time::Instant::now();
    for (address, shape, hash, serial) in batch {
        let (now, _) = with_runs(address, shape.size, &shape.runs, Reader::Check, |b| hash_runs(b, &shape.runs));
        add(CHECK_BYTES, shape.runs.iter().map(|r| r.1).sum());
        if now == hash {
            continue;
        }
        with_registry(|r| {
            if let Some(e) = r.entries.get_mut(&address)
                && e.serial == serial
            {
                e.hash = Some(now);
                let seen = format!("changed {} frames after its event", frame.saturating_sub(e.frame));
                follow(CHANGED, (address, serial), None, frame, seen);
            }
        });
    }
    add(CHECK_US, began.elapsed().as_micros() as u64);
}

/// What an entry is doubted for: its bytes changed after its event (the
/// check), an event named memory it holds, a write of ours landed in it,
/// the levels it shows were not all there at its read.
#[cfg(feature = "diagnostics")]
const CHANGED: usize = 0;
#[cfg(feature = "diagnostics")]
const OVERLAP: usize = 1;
#[cfg(feature = "diagnostics")]
const OWN_WRITE: usize = 2;
#[cfg(feature = "diagnostics")]
const NOT_THERE: usize = 3;
#[cfg(feature = "diagnostics")]
const DOUBTS: usize = 4;

/// Frames a doubt is followed before it is said to stand: no later event
/// came at the entry's address (or, for an overlap, at either entry's).
#[cfg(feature = "diagnostics")]
const WAIT: u64 = 120;

/// A doubt about an entry (address, the number of its event), and for an
/// overlap the other entry; the frame it was found in and what was seen.
#[cfg(feature = "diagnostics")]
struct Doubt {
    kind: usize,
    entry: (u64, u64),
    other: Option<(u64, u64)>,
    found: u64,
    seen: String,
}

#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct Doubts {
    open: Vec<Doubt>,
    /// The open ones and those found standing: a doubt is followed once.
    known: std::collections::HashSet<(usize, (u64, u64), Option<(u64, u64)>)>,
}

#[cfg(feature = "diagnostics")]
static DOUBTED: Mutex<Option<Doubts>> = Mutex::new(None);

/// Since the start, per kind of doubt: found, settled by a later event at
/// the address, settled by the entry leaving (a release), standing after
/// [`WAIT`] frames, not followed (over the bound); the most frames a
/// settled one took.
#[cfg(feature = "diagnostics")]
static FOLLOWED: [[AtomicU64; 7]; DOUBTS] = [const { [const { AtomicU64::new(0) }; 7] }; DOUBTS];
#[cfg(feature = "diagnostics")]
const FOUND: usize = 0;
#[cfg(feature = "diagnostics")]
const SUPERSEDED: usize = 1;
#[cfg(feature = "diagnostics")]
const LEFT: usize = 2;
#[cfg(feature = "diagnostics")]
const STANDING: usize = 3;
#[cfg(feature = "diagnostics")]
const UNFOLLOWED: usize = 4;
#[cfg(feature = "diagnostics")]
const LONGEST: usize = 5;
/// The frames the settled ones took, summed.
#[cfg(feature = "diagnostics")]
const TOOK: usize = 6;

/// Doubts followed at once, at most.
#[cfg(feature = "diagnostics")]
const OPEN_BOUND: usize = 1 << 16;

/// Follows a doubt about `entry` (and `other`) found in `frame`. Called
/// with the registry's lock held.
#[cfg(feature = "diagnostics")]
fn follow(kind: usize, entry: (u64, u64), other: Option<(u64, u64)>, found: u64, seen: String) {
    let mut d = DOUBTED.lock().unwrap_or_else(|e| e.into_inner());
    let d = d.get_or_insert_with(Doubts::default);
    if !d.known.insert((kind, entry, other)) {
        return;
    }
    FOLLOWED[kind][FOUND].fetch_add(1, Relaxed);
    if d.open.len() >= OPEN_BOUND {
        d.known.remove(&(kind, entry, other));
        FOLLOWED[kind][UNFOLLOWED].fetch_add(1, Relaxed);
        return;
    }
    d.open.push(Doubt { kind, entry, other, found, seen });
}

/// How an entry stands against a doubt about its event `serial`: still
/// that event's (`None`), or settled: by a later event at its address
/// (true), by leaving the registry (false).
#[cfg(feature = "diagnostics")]
fn settled(r: &Registry, (address, serial): (u64, u64)) -> Option<bool> {
    match r.entries.get(&address) {
        Some(e) if e.serial == serial => None,
        Some(_) => Some(true),
        None => Some(false),
    }
}

/// An entry as a log line says it.
#[cfg(feature = "diagnostics")]
fn described(r: &Registry, address: u64, frame: u64) -> String {
    const KINDS: [&str; 4] = ["new address", "same address other levels", "same address another texture", "same texture again"];
    match r.entries.get(&address) {
        Some(e) => format!(
            "{address:#x}+{:#x} (read {:#x}) first level {} of {}, by a {} event {} frames ago (the title's return \
             chain {}), description {:x?}",
            e.shape.len,
            e.shape.size,
            e.first,
            e.shape.layout.desc.mips,
            KINDS[e.kind],
            frame.saturating_sub(e.frame),
            crate::writers::chain_text(&e.chain),
            e.key,
        ),
        None => format!("{address:#x} (no entry)"),
    }
}

/// Settles the doubts a later event or a release answered, and says the
/// first that stood for [`WAIT`] frames.
#[cfg(feature = "diagnostics")]
fn settle(frame: u64) {
    let _zone = larp_tracy::zone!("texture events: settle");
    const SAID_BOUND: u64 = 32;
    static SAID: [AtomicU64; DOUBTS] = [const { AtomicU64::new(0) }; DOUBTS];
    let open = {
        let mut d = DOUBTED.lock().unwrap_or_else(|e| e.into_inner());
        match d.as_mut() {
            Some(d) if !d.open.is_empty() => std::mem::take(&mut d.open),
            _ => return,
        }
    };
    with_registry(|r| {
        let mut kept = Vec::with_capacity(open.len());
        let mut done = Vec::new();
        for doubt in open {
            let answer = match doubt.other {
                // An overlap stands while both entries are there and their
                // ranges meet, whatever events came at their addresses (the
                // same view written again leaves it as it was).
                Some(other) if doubt.kind == OVERLAP => {
                    let range = |a: u64| r.entries.get(&a).map(|e| (a, a + e.shape.len.max(1)));
                    match (range(doubt.entry.0), range(other.0)) {
                        (Some(a), Some(b)) => (a.1 <= b.0 || b.1 <= a.0).then_some(true),
                        _ => Some(false),
                    }
                }
                _ => settled(r, doubt.entry),
            };
            let took = frame.saturating_sub(doubt.found);
            let count = &FOLLOWED[doubt.kind];
            match answer {
                Some(superseded) => {
                    count[if superseded { SUPERSEDED } else { LEFT }].fetch_add(1, Relaxed);
                    count[LONGEST].fetch_max(took, Relaxed);
                    count[TOOK].fetch_add(took, Relaxed);
                    done.push((doubt.kind, doubt.entry, doubt.other));
                }
                None if took >= WAIT => {
                    count[STANDING].fetch_add(1, Relaxed);
                    if SAID[doubt.kind].fetch_add(1, Relaxed) < SAID_BOUND {
                        let what = [
                            "an entry's bytes changed after its event and no later event came at its address (a class \
                             with no event)",
                            "an event named memory an entry of another start holds and neither has had a later event \
                             or left (a release with no event, or shown ranges that overlap)",
                            "a write of ours landed in an entry's range and it has had no later event (a level shown \
                             before its bytes, or a release with no event)",
                            "the levels an entry shows were not all there at its read and it has had no later event \
                             or release (zeros shown where the bytes were missing)",
                        ][doubt.kind];
                        tracing::warn!(
                            entry = %described(r, doubt.entry.0, frame),
                            other = %doubt.other.map_or(String::new(), |(a, _)| described(r, a, frame)),
                            seen = %doubt.seen,
                            frames_since_found = took,
                            "texture events: {what}, {WAIT} frames on"
                        );
                    }
                }
                None => kept.push(doubt),
            }
        }
        let mut d = DOUBTED.lock().unwrap_or_else(|e| e.into_inner());
        let d = d.get_or_insert_with(Doubts::default);
        for key in done {
            d.known.remove(&key);
        }
        // (Found during the settling: after the ones kept.)
        kept.append(&mut d.open);
        d.open = kept;
    });
}

// Per-frame counts (diagnostics builds).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
mod at {
    /// Four, by [`super::NEW`] and the others.
    pub(super) const EVENTS: usize = 0;
    pub(super) const LEFT_HOST_WRITTEN: usize = 4;
    pub(super) const LEFT_CREATED: usize = 5;
    pub(super) const NO_LAYOUT: usize = 6;
    pub(super) const REFUSED: usize = 7;
    pub(super) const BYTES_AT_EVENT: usize = 8;
    pub(super) const BYTES_AT_DRAIN: usize = 9;
    pub(super) const DEFERRED: usize = 10;
    /// Reads of an entry (at its event or the drain) with bytes of its
    /// shown levels not there, and those bytes.
    pub(super) const MISSING_READS: usize = 11;
    pub(super) const NOT_DETILED: usize = 12;
    pub(super) const DRAINS: usize = 13;
    pub(super) const COPIES: usize = 14;
    pub(super) const NO_TEXTURE_OTHER: usize = 15;
    pub(super) const NO_TEXTURE_NONE: usize = 16;
    pub(super) const CLAMPED: usize = 17;
    pub(super) const OVERLAPS: usize = 18;
    pub(super) const OWN_WRITES: usize = 19;
    pub(super) const RELEASES: usize = 20;
    pub(super) const UNMAPS: usize = 21;
    pub(super) const REMOVED: usize = 22;
    pub(super) const OVERLAP_LEFT: usize = 23;
    pub(super) const DROPPED: usize = 24;
    pub(super) const NULLED: usize = 25;
    pub(super) const CHECK_BYTES: usize = 26;
    pub(super) const EVENT_US: usize = 27;
    pub(super) const DRAIN_US: usize = 28;
    pub(super) const CHECK_US: usize = 29;
    pub(super) const NO_MEMORY: usize = 30;
    /// Records of a mip handle with no texture yet (made null); releases of
    /// mip handles.
    pub(super) const CREATION_NULL: usize = 34;
    pub(super) const HANDLE_RELEASES: usize = 35;
    pub(super) const VIDEO_WRITEBACKS: usize = 39;
    pub(super) const VIDEO_SAME_SET: usize = 40;
    pub(super) const VIDEO_PLANES: usize = 41;
    /// Two each: textures placed views show, the title's own objects.
    pub(super) const VIDEO_TEXTURES: usize = 42;
    pub(super) const VIDEO_BYTES: usize = 44;
    pub(super) const VIDEO_LEFT: usize = 46;
    pub(super) const VIDEO_NO_TEXTURE: usize = 48;
    pub(super) const VIDEO_SKIP_NO_TEXTURES: usize = 49;
    pub(super) const VIDEO_SKIP_NOT_PLAYING: usize = 50;
    pub(super) const VIDEO_SKIP_SET: usize = 51;
    /// Uses of any fed host copy.
    pub(super) const SERVED: usize = 52;
    pub(super) const VIDEO_US: usize = 53;
    pub(super) const VIDEO_CHECKED: usize = 54;
    pub(super) const VIDEO_CHANGED: usize = 55;
    /// Four each, by `crate::resource::Creation`: texture objects the title
    /// fills created, host copies made with an upload.
    pub(super) const OBJECT_CREATED: usize = 56;
    pub(super) const OBJECT_MADE: usize = 60;
    /// Two each, as the video ones.
    pub(super) const MADE_TEXTURES: usize = 64;
    pub(super) const MADE_BYTES: usize = 66;
    pub(super) const MADE_LEFT: usize = 68;
    pub(super) const MADE_HOST_WROTE: usize = 70;
    pub(super) const UNMAPS_SEEN: usize = 71;
    pub(super) const UNMAP_READ: usize = 72;
    /// Two: of title-filled textures, of textures the host writes or wrote.
    pub(super) const UNMAP_NO_MODE: usize = 73;
    pub(super) const UNMAP_NOT_LAST: usize = 75;
    pub(super) const UNMAP_HOST: usize = 76;
    pub(super) const UNMAP_NOT_EVENTED: usize = 77;
    pub(super) const UNMAPS_WRITTEN: usize = 78;
    pub(super) const UNMAP_NO_HOST: usize = 79;
    /// Two each, as the video ones.
    pub(super) const UNMAP_TEXTURES: usize = 80;
    pub(super) const UNMAP_BYTES: usize = 82;
    pub(super) const UNMAP_LEFT: usize = 84;
    pub(super) const OBJECT_CHECKED: usize = 86;
    pub(super) const OBJECT_CHANGED: usize = 87;
    pub(super) const CHECK_MAPPED: usize = 88;
    pub(super) const CHECK_OVER: usize = 89;
    pub(super) const UNMAP_KEPT_OPEN: usize = 90;
    /// Events a fed host copy missed (no upload memory, not detiled).
    pub(super) const EVENT_LOST: usize = 91;
    /// Mip handles' textures (`super::handle_shows`): exchanged while no
    /// drain had sent them, so waiting behind the handle's entry; made the
    /// entry by the drain that sent them (`super::handle_sent`); passed
    /// over, never the entry (a later one made it first); makings judged on
    /// the entry's texture while one waited.
    pub(super) const HANDLE_WAITED: usize = 92;
    pub(super) const HANDLE_SENT: usize = 93;
    pub(super) const HANDLE_PASSED: usize = 94;
    pub(super) const HANDLE_MADE_WAITING: usize = 95;
    /// Makings of a volume's view judged the same texture at another
    /// residency (`super::same_texture`, `super::same_but_place`).
    pub(super) const VOLUME_SAME: usize = 96;
    /// Two each, as the video ones (of them only the title's objects): a
    /// lock's write of a texture the host writes or wrote, uploaded into its
    /// own host copy ([`super::lock_written`]).
    pub(super) const LOCK_TEXTURES: usize = 107;
    pub(super) const LOCK_BYTES: usize = 109;
    pub(super) const LOCK_LEFT: usize = 111;
    /// Of those Unmaps: with no host copy yet (its making fills it); of a
    /// depth or multisampled texture (left out); of a texture the host
    /// wrote by a copy or resolve; of a texture a GPU writer also wrote.
    pub(super) const LOCK_NO_HOST: usize = 113;
    pub(super) const LOCK_EXCLUDED: usize = 114;
    pub(super) const LOCK_OF_HOST_WROTE: usize = 115;
    pub(super) const LOCK_GPU_WROTE: usize = 116;
    /// Six each, by what the slot showed (`super::SHOWED_SAME` and the
    /// others): host slots made from a record of the registry (once each);
    /// writes (makings, and holds begun) that came while a list that may run
    /// before the new texture's copy was unfinished; of the same, those that
    /// came with the copy not sent and nothing running on the card.
    pub(super) const SLOT_MADE: usize = 117;
    pub(super) const EXPOSED: usize = 123;
    pub(super) const IDLE: usize = 129;
    /// Holds: renewed for a later texture; flips; their submissions and
    /// frames held, summed; six ways given up (`super::GAVE_UP_NOTHING`
    /// and the others); binds that found their slot held (the old texture
    /// shown, the record naming the new); microseconds of the drain's
    /// makings of due slots.
    pub(super) const HELD_NEWER: usize = 135;
    pub(super) const FLIPS: usize = 136;
    pub(super) const HELD_SUBMISSIONS: usize = 137;
    pub(super) const HELD_FRAMES: usize = 138;
    pub(super) const GIVEN_UP: usize = 139;
    pub(super) const HELD_BINDS: usize = 145;
    pub(super) const FLIP_US: usize = 146;
    /// Slots showing a texture whose memory the title released
    /// (`super::linger`): kept on it at the drain; made from a record with
    /// a texture while they showed it, at once and (the next) held on it;
    /// left on it by a record with no texture yet.
    pub(super) const LINGER_BEGUN: usize = 155;
    pub(super) const LINGER_MADE: usize = 156;
    pub(super) const LINGER_KEPT: usize = 158;
    /// Four, by `super::Reader`: pieces of title memory [`super::with_runs`]
    /// found not all there.
    pub(super) const UNREADABLE: usize = 147;
    pub(super) const MISSING_BYTES: usize = 151;
    /// Reads of an upload's bytes thrown away: their memory was released
    /// while they were read.
    pub(super) const READ_RELEASED: usize = 152;
    /// Microseconds the texture thread, and the drains, read and detiled.
    pub(super) const LATE_US: usize = 153;
    pub(super) const DRAIN_READ_US: usize = 154;
    /// Slots the title freed (`super::slot_freed`) while they showed a
    /// texture of the registry or a released one; of slots freed, those
    /// held then.
    pub(super) const FREED_SHOWING: usize = 159;
    pub(super) const FREED_HELD: usize = 160;
    /// Freed slots held on what they showed (`super::freed_held`): holds
    /// begun; freed again while held (must be 0); ended with the slot made
    /// from its record (null) as `crate::slotfree` gave it back, and their
    /// submissions and frames from the free, summed; ended by a view
    /// written there while the pool did not have the slot (must be 0);
    /// binds that found their slot so held.
    pub(super) const FREED_BEGUN: usize = 161;
    pub(super) const FREED_RENEWED: usize = 162;
    pub(super) const FREED_ENDED: usize = 163;
    pub(super) const FREED_SUBMISSIONS: usize = 164;
    pub(super) const FREED_FRAMES: usize = 165;
    pub(super) const FREED_WRITTEN: usize = 166;
    pub(super) const FREED_BINDS: usize = 168;
    /// Of the slots made null at the end of a linger, those whose record
    /// names a mip handle the registry has a texture for (`super::nulled_naming`).
    pub(super) const NULLED_NAMING: usize = 169;
    pub(super) const COUNTS: usize = 170;
}
use at::*;

static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

#[inline]
fn add(i: usize, n: u64) {
    #[cfg(feature = "diagnostics")]
    FRAME[i].fetch_add(n, Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (i, n, &FRAME);
}

/// A slot showing a released texture was made null (`Host::texture_send`).
pub(crate) fn nulled() {
    add(NULLED, 1);
}

/// Diagnostics: a slot showing a released texture is made null at the end
/// of its linger, its record naming `view` (`crate::descriptor::host`
/// `HostHeap::unmake_shown`); counted if that is a view of a mip handle the
/// registry has a texture of its description for. Must be none: a making
/// notes the slot under the handle's texture as it judges it ([`hold`]), so
/// the slot lingers only after the handle's release, and a released
/// handle's index comes back under another generation (`crate::mips`).
#[cfg(feature = "diagnostics")]
pub(crate) fn nulled_naming(view: Option<&View>) {
    if let Some(view) = view
        && let View::Placed(false, _, desc) = view
        && crate::mips::is_handle(address(desc))
        && peek_ready(view).is_some()
    {
        add(NULLED_NAMING, 1);
    }
}

/// The frame lines.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    mips::report(frames);
    waits_report(frames);
    crate::texlevels::report(frames);
    let c: [u64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed));
    let per = |i: usize| c[i] as f64 / frames;
    let mb = |i: usize| c[i] as f64 / 1e6 / frames;
    let (entries, slots) = with_registry(|r| (r.entries.len(), r.by_handle.len()));
    let (waiting, mb_waiting) = with_queue(|q| (q.uploads.len(), q.bytes as f64 / 1e6));
    tracing::debug!(
        "  texture events per frame, placed views: new address {:.1}, same address other \
         levels {:.1}, same address another texture {:.1}, same texture again {:.1}; read and detiled {:.2} MB by the \
         texture thread in {:.2} ms, {:.2} MB by a drain in {:.2} ms ({:.1} uploads a drain reached first or over \
         the upload bound), {:.2} reads thrown away (their memory released meanwhile); {:.2} ms in events; left to \
         the texture object at their address: {:.1} of a texture the host writes, {:.1} of a resource object's memory; no \
         console layout {:.2}, host texture refused {:.2}, not detiled {:.2}; reads of pieces not all there: an entry's \
         by the texture thread {:.2}, by a drain {:.2}, a texture object's host copy's {:.2}, the check's {:.2}; entries read \
         with bytes of their shown levels not there {:.2}, {:.3} MB of them (zeros shown until a later event: \
         followed, the line \"texture events followed\"); views of no \
         memory (address 0: a mip slot's texture before its first levels), no entry, their slots null {:.2}",
        per(EVENTS + NEW),
        per(EVENTS + LEVELS),
        per(EVENTS + OTHER),
        per(EVENTS + AGAIN),
        mb(BYTES_AT_EVENT),
        c[LATE_US] as f64 / 1e3 / frames,
        mb(BYTES_AT_DRAIN),
        c[DRAIN_READ_US] as f64 / 1e3 / frames,
        per(DEFERRED),
        per(READ_RELEASED),
        c[EVENT_US] as f64 / 1e3 / frames,
        per(LEFT_HOST_WRITTEN),
        per(LEFT_CREATED),
        per(NO_LAYOUT),
        per(REFUSED),
        per(NOT_DETILED),
        per(UNREADABLE),
        per(UNREADABLE + 1),
        per(UNREADABLE + 2),
        per(UNREADABLE + 3),
        per(MISSING_READS),
        mb(MISSING_BYTES),
        per(NO_MEMORY),
    );
    tracing::debug!(
        "  texture events per frame: drains {:.2} ({:.1} subresource copies, {:.2} ms); records made with no host \
         texture: another description {:.1}, no entry {:.1} (expected 0 in a settled frame), a mip handle with no \
         texture yet (its creation view) {:.1} (null by design, not counted with them); views of another first level, clamped to the levels held \
         {:.1}; events naming memory an entry of another start holds {:.2}, writes of ours into an entry's range \
         {:.2} (each followed: the line \"texture events followed\")",
        per(DRAINS),
        per(COPIES),
        c[DRAIN_US] as f64 / 1e3 / frames,
        per(NO_TEXTURE_OTHER),
        per(NO_TEXTURE_NONE),
        per(CREATION_NULL),
        per(CLAMPED),
        per(OVERLAPS),
        per(OWN_WRITES),
    );
    let by = |at: usize, n: usize| (0..n).map(|i| format!("{:.1}", per(at + i))).collect::<Vec<_>>().join("/");
    let flips = c[FLIPS].max(1) as f64;
    let most = HELD_MOST.each_ref().map(|n| n.swap(0, Relaxed));
    tracing::debug!(
        "  texture events per frame, host slots made from a record of the registry (by what the slot showed: the \
         same texture/nothing/a texture, the record copied into the slot/another texture/the same texture in place, \
         at other levels or the same (dropped and loaded again)/at another address, at other levels or the same (a \
         fresh range's swap-in)): {}; of them and of the holds begun, written while a list that may run \
         before the new texture's copy was unfinished (the copy not sent, or sent behind a submission not finished: \
         a list could read the texture unfilled; the exposure without holds; the last two are held): {}; written \
         with the copy not sent and nothing running on the card (no list could read it early; the last two held all \
         the same): {}; holds begun again for a later texture {:.2}; \
         flips {:.1}, held for {:.1} submissions (the most {}) and {:.2} frames (the most {}) on average; binds that \
         found their slot held (the old texture shown, the record naming the new) {:.1}; given up: the slot made \
         null (its old texture released; made from its record then) {:.2}, its record copied or of another texture \
         now {:.2}, of a view not the registry's {:.2}, the texture left the registry {:.2}, its record written back \
         to the view shown {:.2}, nothing made at the drain {:.2} (expected 0); held now {}; {:.3} ms of the drain's \
         makings of due slots",
        by(SLOT_MADE, SHOWED),
        by(EXPOSED, SHOWED),
        by(IDLE, SHOWED),
        per(HELD_NEWER),
        per(FLIPS),
        c[HELD_SUBMISSIONS] as f64 / flips,
        most[0],
        c[HELD_FRAMES] as f64 / flips,
        most[1],
        per(HELD_BINDS),
        per(GIVEN_UP + GAVE_UP_NOTHING),
        per(GIVEN_UP + GAVE_UP_OTHER),
        per(GIVEN_UP + GAVE_UP_OTHER_VIEW),
        per(GIVEN_UP + GAVE_UP_NO_TEXTURE),
        per(GIVEN_UP + GAVE_UP_REVERTED),
        per(GIVEN_UP + GAVE_UP_NOT_MADE),
        HOLDING.load(Relaxed),
        c[FLIP_US] as f64 / 1e3 / frames,
    );
    let handles_waiting = with_registry(|r| r.waiting.values().map(Vec::len).sum::<usize>());
    tracing::debug!(
        "  texture events per frame, mip handles' textures exchanged before any drain sent them (waiting behind the \
         handle's entry, which makings show until the drain that sends them) {:.2}: made the entry by that drain \
         {:.2}, passed over for a later one {:.2}; makings judged on the entry while one waited {:.2}; waiting now \
         {handles_waiting}; makings of a volume's view judged the same texture at another residency {:.2}",
        per(HANDLE_WAITED),
        per(HANDLE_SENT),
        per(HANDLE_PASSED),
        per(HANDLE_MADE_WAITING),
        per(VOLUME_SAME),
    );
    tracing::debug!(
        "  texture events per frame, slots showing a texture whose memory the title released (the console's slot \
         names it until the title writes the slot): kept on it at the drain {:.2}; made from a record with a texture \
         while they showed it: at once (another texture) {:.2}, held on it until the new copy runs first (the same \
         texture) {:.2}; left on it by a record with no texture yet {:.2}; made null once the lists sent by then \
         had finished and two frames gone by {:.2}, of them with a record naming a mip handle the registry has a \
         texture for {:.2} (expected 0); showing one now {}",
        per(LINGER_BEGUN),
        per(LINGER_MADE),
        per(LINGER_MADE + 1),
        per(LINGER_KEPT),
        per(NULLED),
        per(NULLED_NAMING),
        LINGERING.load(Relaxed),
    );
    let ended = c[FREED_ENDED].max(1) as f64;
    let freed_most = FREED_MOST.each_ref().map(|n| n.swap(0, Relaxed));
    let freed_held_now = freed().len();
    tracing::debug!(
        "  texture events per frame, view slots the title freed while they showed a texture of the registry or a \
         released one (shown nothing of it from there on: the next record there is another view's) {:.2}; slots \
         freed while held on their old texture for a record (among the holds given up for a view not the \
         registry's) {:.2}; freed slots kept on what they showed until the title's pool has them back: begun \
         {:.2}, freed again while held {:.2} (expected 0), ended made null as the slot went back to the pool {:.2}, \
         held for {:.1} submissions (the most {}) and {:.2} frames (the most {}) on average; ended by a view \
         written there while held {:.2} (expected 0); binds that found their slot so held (the old texture shown) \
         {:.2}; held now {freed_held_now}",
        per(FREED_SHOWING),
        per(FREED_HELD),
        per(FREED_BEGUN),
        per(FREED_RENEWED),
        per(FREED_ENDED),
        c[FREED_SUBMISSIONS] as f64 / ended,
        freed_most[0],
        c[FREED_FRAMES] as f64 / ended,
        freed_most[1],
        per(FREED_WRITTEN),
        per(FREED_BINDS),
    );
    let three = |a: &[AtomicU64; 3]| format!("{}/{}/{}", a[0].load(Relaxed), a[1].load(Relaxed), a[2].load(Relaxed));
    let kinds = |a: &[AtomicU64; 4]| a.iter().map(|n| n.load(Relaxed).to_string()).collect::<Vec<_>>().join("/");
    let by_size = ALIVE_BY
        .iter()
        .map(|by| format!("{} ({:.0} MB)", by[0].load(Relaxed), by[1].load(Relaxed) as f64 / 1e6))
        .collect::<Vec<_>>()
        .join(", ");
    tracing::debug!(
        "  texture events per frame, releases: chunk releases {:.1}, pager unmaps {:.1}, mip handles released {:.1}; \
         entries removed by all {:.2}, entries meeting a released range from before it left {:.2}, queued uploads \
         dropped {:.2}, slots made null {:.2}; now {entries} entries (mip handles' among them), {slots} slots \
         showing entries, {} host textures alive ({:.1} MB; by what each takes of its heap, up to 16/32/64/128/256 \
         KiB/1/4 MiB/more: {by_size}), {waiting} uploads waiting ({mb_waiting:.1} MB); since \
         the start host textures made by new address/other levels/another texture/a mip handle {}, retired {}; made \
         by who needed them \
         first, the texture thread/a drain/a bind or copy making a slot {}, the host had no memory for {}, made with \
         another description than their footprints' {} (expected 0)",
        per(RELEASES),
        per(UNMAPS),
        per(HANDLE_RELEASES),
        per(REMOVED),
        per(OVERLAP_LEFT),
        per(DROPPED),
        per(NULLED),
        ALIVE[0].load(Relaxed),
        ALIVE[1].load(Relaxed) as f64 / 1e6,
        kinds(&MADE),
        kinds(&RETIRED),
        three(&MADE_BY),
        NOT_MADE.load(Relaxed),
        MADE_UNLIKE.load(Relaxed),
    );
    tracing::debug!(
        "  texture events per frame, video planes (tex_bink_writeback_frame_planes): write-backs {:.2}, of them of the \
         same set as the player's last {:.2}; planes uploaded {:.2}, into the textures placed views show {:.2} \
         ({:.2} MB) and into the title's own objects {:.2} ({:.2} MB), {:.2} ms in the write-backs; planes with no \
         texture at their address {:.2} (expected 0); textures at a plane not uploaded (no host copy yet, \
         no console layout, or written by the host): placed views' {:.2}, the title's objects' {:.2}; write-backs \
         that did nothing: no plane textures of its own (player+408) {:.2}, not playing (player+452) {:.2}, set \
         index past the sets {:.2}",
        per(VIDEO_WRITEBACKS),
        per(VIDEO_SAME_SET),
        per(VIDEO_PLANES),
        per(VIDEO_TEXTURES),
        mb(VIDEO_BYTES),
        per(VIDEO_TEXTURES + 1),
        mb(VIDEO_BYTES + 1),
        c[VIDEO_US] as f64 / 1e3 / frames,
        per(VIDEO_NO_TEXTURE),
        per(VIDEO_LEFT),
        per(VIDEO_LEFT + 1),
        per(VIDEO_SKIP_NO_TEXTURES),
        per(VIDEO_SKIP_NOT_PLAYING),
        per(VIDEO_SKIP_SET),
    );
    let four = |i: usize| format!("{:.2}/{:.2}/{:.2}/{:.2}", per(i), per(i + 1), per(i + 2), per(i + 3));
    tracing::debug!(
        "  texture events per frame, texture objects the title fills (created at an address/committed/in a \
         heap/for placed views at an object's memory): created {}; host copies made, filled from memory {} \
         ({:.2} into the title's objects, {:.2} MB; {:.2} for placed views, {:.2} MB; not filled: \
         the title's {:.2}, placed views' {:.2}; written by the host {:.2}); unmaps of textures {:.2}: of read \
         locks {:.2}, with no lock mode (not through tex_unlock) of title-filled textures {:.2} (taken as writes) \
         and of textures the host writes or wrote {:.2} (expected 0), not the last open map {:.2}; the last after \
         a lock that may write {:.2} (of them with older maps kept open {:.2}): of a texture the host writes or \
         wrote {:.2} (uploaded into its own host copy at the lock {:.2}, {:.2} MB; no host copy yet, its making \
         fills it {:.2}; not uploaded: no console layout or upload memory {:.2}, depth or multisampled {:.2}, no \
         lock mode stated: the count above; of them of a texture the host wrote by a copy {:.2}, of a texture a \
         list recorded in a write state since its last such upload {:.2}: a GPU writer's bytes the lock did not \
         write again are replaced), of one not \
         following events {:.2}, uploaded {:.2} into the title's objects ({:.2} MB) and {:.2} into the \
         textures placed views show ({:.2} MB), with no host copy (its making fills it) {:.2}; textures at its \
         memory not uploaded (no host copy yet: its making fills it; no console layout, written by the host, or \
         a texture for placed views that does not follow the object's events): the title's {:.2}, placed views' \
         {:.2}; uses of a texture served by its \
         events, video planes included {:.1}; events a fed texture missed \
         (no upload memory, not detiled) {:.2} (expected 0)",
        four(OBJECT_CREATED),
        four(OBJECT_MADE),
        per(MADE_TEXTURES + 1),
        mb(MADE_BYTES + 1),
        per(MADE_TEXTURES),
        mb(MADE_BYTES),
        per(MADE_LEFT + 1),
        per(MADE_LEFT),
        per(MADE_HOST_WROTE),
        per(UNMAPS_SEEN),
        per(UNMAP_READ),
        per(UNMAP_NO_MODE),
        per(UNMAP_NO_MODE + 1),
        per(UNMAP_NOT_LAST),
        per(UNMAPS_WRITTEN) + per(UNMAP_HOST) + per(UNMAP_NOT_EVENTED),
        per(UNMAP_KEPT_OPEN),
        per(UNMAP_HOST),
        per(LOCK_TEXTURES + 1),
        mb(LOCK_BYTES + 1),
        per(LOCK_NO_HOST),
        per(LOCK_LEFT + 1),
        per(LOCK_EXCLUDED),
        per(LOCK_OF_HOST_WROTE),
        per(LOCK_GPU_WROTE),
        per(UNMAP_NOT_EVENTED),
        per(UNMAP_TEXTURES + 1),
        mb(UNMAP_BYTES + 1),
        per(UNMAP_TEXTURES),
        mb(UNMAP_BYTES),
        per(UNMAP_NO_HOST),
        per(UNMAP_LEFT + 1),
        per(UNMAP_LEFT),
        per(SERVED),
        per(EVENT_LOST),
    );
    if check_on() {
        tracing::debug!(
            "  texture events checked per frame: {:.1} MB hashed again in {:.2} ms on the \
             submitting thread and at uses of fed textures (the check's own cost); video planes checked at a use \
             {:.2}, changed after their event {:.2} (expected 0; {} since the start, the first 16 named); other \
             texture objects checked at a use {:.2}, changed after their event {:.2} (expected 0: a writer with no \
             event; {} since the start, the first 16 named), not looked at with a map open {:.2}, over the bytes a \
             frame {:.2}",
            mb(CHECK_BYTES),
            c[CHECK_US] as f64 / 1e3 / frames,
            per(VIDEO_CHECKED),
            per(VIDEO_CHANGED),
            CHANGED_ALL[0].load(Relaxed),
            per(OBJECT_CHECKED),
            per(OBJECT_CHANGED),
            CHANGED_ALL[1].load(Relaxed),
            per(CHECK_MAPPED),
            per(CHECK_OVER),
        );
    }
    let f = |k: usize| {
        let n = |i: usize| FOLLOWED[k][i].load(Relaxed);
        let settled = n(SUPERSEDED) + n(LEFT);
        format!(
            "found {}, settled by a later event at the address {} or by a release {} (the longest after {} frames, \
             {:.1} on average), standing {} (expected 0), not followed {}",
            n(FOUND),
            n(SUPERSEDED),
            n(LEFT),
            n(LONGEST),
            if settled > 0 { n(TOOK) as f64 / settled as f64 } else { 0.0 },
            n(STANDING),
            n(UNFOLLOWED)
        )
    };
    let open = DOUBTED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |d| d.open.len());
    tracing::debug!(
        "  texture events followed since the start (an entry doubted is settled by a later event at its address or \
         by its release, or stands after {WAIT} frames; the first 32 standing of each kind are logged): bytes changed \
         after the event (the check) {}; events naming memory another entry holds (settled when the two ranges no \
         longer meet, or one entry left) {}; writes of ours into an entry \
         {}; shown levels not there at the entry's read (zeros shown until it is settled) {}; {open} followed now",
        f(CHANGED),
        f(OVERLAP),
        f(OWN_WRITE),
        f(NOT_THERE),
    );
}

/// Diagnostics: mip streaming followed per mip slot, and the title's
/// stream-memory state, from the detours in `apps/larp` `hooks.rs`
/// (`mip_counts`). A mip slot is named by the title's index (the u16 at
/// texinfo+6, an index into `g_tex_mip_slots`). Read in the title's code.
/// A level here is a
/// level count, as the title keeps them (more is finer; 0 none).
#[cfg(feature = "diagnostics")]
pub mod mips {
    use std::collections::{HashMap, VecDeque};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// A load then a drop of a slot, or the reverse, this many frames apart
    /// or fewer, is a reversal.
    const REVERSAL: u64 = 120;
    /// Events of a slot kept for its history.
    const HISTORY: usize = 12;

    /// The title's addresses (absolute) the counts read.
    #[derive(Clone, Copy, Debug)]
    pub struct Globals {
        /// `g_tex_mip_slots`: a pointer to the 16-byte slots.
        pub slots: usize,
        /// `g_tex_mip_class_table`: 56-byte classes.
        pub classes: usize,
        /// The three job limits (u32, 4 apart).
        pub limits: usize,
        /// `g_mem_stream_starved` (u8), `g_mem_stream_pressure` (u8),
        /// `g_mem_stream_pressure_reserve` (u64 bytes),
        /// `g_mem_stream_pool_used` (u64 bytes), `g_mem_stream_pool_budget`
        /// (u64 bytes), `g_frame_step_ms_q` (u32).
        pub starved: usize,
        pub pressure: usize,
        pub reserve: usize,
        pub used: usize,
        pub budget: usize,
        pub step: usize,
        /// The streaming tick's viewport (f32 field of view, f32 aspect,
        /// u32 width); four f32 (the projected scale at 3840x2160, the
        /// current viewport's, exp2(-mip bias) and its square); the
        /// samplers' global mip bias (f32).
        pub view: usize,
        pub scales: usize,
        pub mip_bias: usize,
        /// The streaming motion state (`tex_stream_motion_state_update_q`):
        /// +0x10 the speed (f32), +0x1D the byte that lets a rising band
        /// be lowered at speed, +0x30 the speed it is lowered from (f32).
        pub motion: usize,
    }

    static AT: std::sync::OnceLock<Globals> = std::sync::OnceLock::new();

    /// The detours are placed; `at` the title's addresses.
    pub fn hooked(at: Globals) {
        let _ = AT.set(at);
    }

    /// # Safety
    /// `at` is a title address of a live `T`.
    unsafe fn read<T: Copy>(at: usize) -> T {
        // SAFETY: as the caller says.
        unsafe { std::ptr::read_volatile(at as *const T) }
    }

    /// A slot's (texture, requested +12, last queued +13, resident +14).
    fn slot(at: &Globals, index: u16) -> Option<(usize, u8, u8, u8)> {
        // SAFETY: the title's slot array pointer and, when set, its slots
        // (the index is the title's own).
        unsafe {
            let base = read::<usize>(at.slots);
            if base == 0 {
                return None;
            }
            let s = base + 16 * usize::from(index);
            Some((read::<usize>(s), read::<u8>(s + 12), read::<u8>(s + 13), read::<u8>(s + 14)))
        }
    }

    #[derive(Default)]
    struct Slot {
        /// (frame, event): `+n` / `-n` a swap-in to n levels (a load, a
        /// drop), `=n` one with no change, `?n` asked for n.
        history: VecDeque<(u64, char, u8)>,
        /// The last swap-in's level, its direction (1 load, -1 drop) and
        /// frame.
        level: Option<u8>,
        direction: i8,
        changed: u64,
        /// Since the last line: swap-ins, reversals; since the start:
        /// reversals.
        swaps: u32,
        reversals: u32,
        reversals_all: u64,
        /// The texture's width, height, format (the title's code) and
        /// levels, from its `rage_tex_desc` at the last swap-in.
        shape: (u16, u16, u8, u8),
    }

    impl Slot {
        fn note(&mut self, frame: u64, what: char, level: u8) {
            if self.history.len() == HISTORY {
                self.history.pop_front();
            }
            self.history.push_back((frame, what, level));
        }
    }

    static SLOTS: Mutex<Option<HashMap<u16, Slot>>> = Mutex::new(None);

    fn with_slot<R>(index: u16, f: impl FnOnce(&mut Slot) -> R) -> R {
        let mut g = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        f(g.get_or_insert_with(HashMap::new).entry(index).or_default())
    }

    /// Counts since the last line.
    #[derive(Clone, Copy)]
    #[repr(usize)]
    enum N {
        /// `tex_mip_job_add_entry_q`: asked; added, refused for the job's
        /// pages, refused for its ring; asks for more levels than the
        /// slot's last queued, for fewer.
        Asked,
        Added,
        AskPages,
        AskRing,
        AskMore,
        AskFewer,
        /// `tex_mip_request_eligible_q`: calls; refusals unforced by the
        /// fresh-load limit, the entry limit, the page limit, one job per
        /// texture; refusals with force (one job per texture).
        Eligible,
        RefusedFresh,
        RefusedEntries,
        RefusedPages,
        RefusedOneJob,
        RefusedForced,
        /// Swap-ins: loads, drops, no change.
        Loads,
        Drops,
        Same,
        /// Reversals of a slot.
        Reversals,
        /// `tex_stream_budget_lower_caps`: calls with a shortfall, the
        /// shortfall's bytes, the bytes the lowered caps save.
        LowerCalls,
        LowerShortfall,
        LowerSaved,
        /// `tex_stream_handle_release` of a live handle inside
        /// `tex_stream_records_expire_q` (a record timed out); elsewhere;
        /// `tex_stream_record_init_q` calls (records made).
        Expired,
        ReleasedElsewhere,
        RecordsMade,
        /// `tex_stream_owner_set_band` changes: to a finer band, to a
        /// coarser one (band 4, none, the coarsest).
        BandFiner,
        BandCoarser,
        /// Frames sampled; of them with the starved byte set, with
        /// pressure.
        Frames,
        StarvedFrames,
        PressureFrames,
        Count,
    }

    static C: [AtomicU64; N::Count as usize] = [const { AtomicU64::new(0) }; N::Count as usize];
    /// The frame step's least and most over the frames sampled.
    static STEP: [AtomicU64; 2] = [AtomicU64::new(u64::MAX), AtomicU64::new(0)];
    /// Frames sampled in which the title's speed was at or over the one
    /// it lowers rising bands from, with the byte that lets it set; and
    /// the greatest speed sampled, in thousandths.
    static AT_SPEED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

    fn add(n: N, v: u64) {
        C[n as usize].fetch_add(v, Relaxed);
    }

    /// `tex_mip_job_add_entry_q(job, texinfo, target, prio)` returned
    /// `outcome`; `queued` is the slot's +13 byte before the call.
    pub fn asked(texinfo: usize, target: u8, queued: u8, outcome: u32) {
        add(N::Asked, 1);
        add(
            match outcome {
                0 => N::Added,
                1 => N::AskPages,
                _ => N::AskRing,
            },
            1,
        );
        if target > queued {
            add(N::AskMore, 1);
        } else if target < queued {
            add(N::AskFewer, 1);
        }
        // SAFETY: the title's texinfo, alive through its own call.
        let index = unsafe { read::<u16>(texinfo + 6) };
        let frame = crate::frame::current();
        with_slot(index, |s| s.note(frame, '?', target));
    }

    /// The slot's +13 byte (last queued), before `tex_mip_job_add_entry_q`.
    pub fn queued(texinfo: usize) -> u8 {
        let Some(at) = AT.get() else { return 0 };
        // SAFETY: the title's texinfo, alive through its own call.
        let index = unsafe { read::<u16>(texinfo + 6) };
        slot(at, index).map_or(0, |s| s.2)
    }

    /// `tex_mip_request_eligible_q(class, slot, job, target, force)`
    /// returned `passed`.
    pub fn eligible(class: u32, index: u16, job: usize, target: u8, force: bool, passed: bool) {
        add(N::Eligible, 1);
        if passed {
            return;
        }
        if force {
            add(N::RefusedForced, 1);
            return;
        }
        let Some(at) = AT.get() else { return };
        // SAFETY: the title's job, classes and limits, as the function
        // read them (`MipCounts::eligible`).
        let (fresh_n, entries, pages, limits, n) = unsafe {
            let job = |o: usize| read::<u32>(job + o);
            let limits = [read::<u32>(at.limits), read::<u32>(at.limits + 4), read::<u32>(at.limits + 8)];
            let n = (read::<u32>(at.classes + 56 * (class as usize & 0xFFF) + 4) >> 24) & 7;
            (job(0x90), job(0x70), job(0x74), limits, n)
        };
        let requested = slot(at, index).map_or(0, |s| s.1);
        let why = if (requested == 0 || n >= u32::from(target)) && fresh_n >= limits[0] {
            N::RefusedFresh
        } else if entries >= limits[1] {
            N::RefusedEntries
        } else if pages > limits[2] {
            N::RefusedPages
        } else {
            N::RefusedOneJob
        };
        add(why, 1);
    }

    /// `tex_mip_swap_in_levels(texinfo, entry)` returned: the slot's
    /// texture took `wanted` levels.
    pub fn swapped(texinfo: usize, wanted: u8) {
        let Some(at) = AT.get() else { return };
        // SAFETY: the title's texinfo, alive through its own call.
        let index = unsafe { read::<u16>(texinfo + 6) };
        let Some((texture, _, _, _)) = slot(at, index) else { return };
        // SAFETY: the slot's texture object (checked non-null), whose
        // `rage_tex_desc` is at +0x38.
        let shape = (texture != 0).then(|| unsafe {
            let d = texture + 0x38;
            (read::<u16>(d), read::<u16>(d + 2), read::<u8>(d + 7), read::<u8>(d + 10))
        });
        let frame = crate::frame::current();
        let reversed = with_slot(index, |s| {
            if let Some(shape) = shape {
                s.shape = shape;
            }
            s.swaps += 1;
            let direction: i8 = match s.level {
                Some(was) if wanted > was => 1,
                Some(was) if wanted < was => -1,
                _ => 0,
            };
            s.note(frame, ['-', '=', '+'][(direction + 1) as usize], wanted);
            s.level = Some(wanted);
            if direction == 0 {
                add(N::Same, 1);
                return false;
            }
            add(if direction > 0 { N::Loads } else { N::Drops }, 1);
            let reversed = s.direction == -direction && frame.saturating_sub(s.changed) <= REVERSAL;
            if reversed {
                s.reversals += 1;
                s.reversals_all += 1;
            }
            (s.direction, s.changed) = (direction, frame);
            reversed
        });
        if reversed {
            add(N::Reversals, 1);
        }
    }

    /// `tex_stream_budget_lower_caps(&saved, shortfall, lo, hi)`: `saved`
    /// moved by `delta` bytes.
    pub fn lowered(shortfall: i64, delta: i64) {
        if shortfall == 0 {
            return;
        }
        add(N::LowerCalls, 1);
        add(N::LowerShortfall, shortfall.unsigned_abs());
        add(N::LowerSaved, delta.unsigned_abs());
    }

    thread_local! {
        static EXPIRING: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }

    /// The calling thread enters (true) or leaves `tex_stream_records_expire_q`.
    pub fn expiring(entering: bool) {
        EXPIRING.set(if entering { EXPIRING.get() + 1 } else { EXPIRING.get().saturating_sub(1) });
    }

    /// `tex_stream_handle_release(handle)` of a live handle.
    pub fn released() {
        add(if EXPIRING.get() > 0 { N::Expired } else { N::ReleasedElsewhere }, 1);
    }

    /// `tex_stream_record_init_q` was called.
    pub fn record_made() {
        add(N::RecordsMade, 1);
    }

    /// `tex_stream_owner_set_band(owner, band)` from band `old` (bands
    /// 0..3, 3 the finest; 4 none).
    pub fn band_set(old: u8, new: u8) {
        let rank = |b: u8| if b >= 4 { -1 } else { i32::from(b) };
        match rank(new).cmp(&rank(old)) {
            std::cmp::Ordering::Greater => add(N::BandFiner, 1),
            std::cmp::Ordering::Less => add(N::BandCoarser, 1),
            std::cmp::Ordering::Equal => {}
        }
    }

    /// Once a frame (the frame's first drain of the texture events): the
    /// starved and pressure bytes and the frame step, sampled.
    pub(crate) fn frame() {
        let Some(at) = AT.get() else { return };
        // SAFETY: the title's globals.
        let (starved, pressure, step) = unsafe { (read::<u8>(at.starved), read::<u8>(at.pressure), read::<u32>(at.step)) };
        add(N::Frames, 1);
        add(N::StarvedFrames, u64::from(starved != 0));
        add(N::PressureFrames, u64::from(pressure != 0));
        STEP[0].fetch_min(u64::from(step), Relaxed);
        STEP[1].fetch_max(u64::from(step), Relaxed);
        // SAFETY: the title's globals.
        let (speed, lets, from) =
            unsafe { (read::<f32>(at.motion + 0x10), read::<u8>(at.motion + 0x1D), read::<f32>(at.motion + 0x30)) };
        AT_SPEED[0].fetch_add(u64::from(lets == 1 && speed >= from), Relaxed);
        AT_SPEED[1].fetch_max((speed.max(0.0) * 1000.0) as u64, Relaxed);
    }

    /// The lines, at each report.
    pub(crate) fn report(frames: f64) {
        let Some(at) = AT.get() else { return };
        let c: [u64; N::Count as usize] = std::array::from_fn(|i| C[i].swap(0, Relaxed));
        let per = |n: N| c[n as usize] as f64 / frames;
        let step = [STEP[0].swap(u64::MAX, Relaxed), STEP[1].swap(0, Relaxed)];
        // SAFETY: the title's globals.
        let (starved, pressure, reserve, used, budget, step_now) = unsafe {
            (
                read::<u8>(at.starved),
                read::<u8>(at.pressure),
                read::<u64>(at.reserve),
                read::<u64>(at.used),
                read::<u64>(at.budget),
                read::<u32>(at.step),
            )
        };
        let mb = |b: u64| b as f64 / (1 << 20) as f64;
        let (changed, reversing, reversals, mut top) = {
            let mut g = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
            let slots = g.get_or_insert_with(HashMap::new);
            let changed = slots.values().filter(|s| s.swaps > 0).count();
            let reversing = slots.values().filter(|s| s.reversals > 0).count();
            let reversals: u64 = slots.values().map(|s| u64::from(s.reversals)).sum();
            let mut top: Vec<(u16, u32, u64, (u16, u16, u8, u8), String)> = slots
                .iter()
                .filter(|(_, s)| s.reversals > 0)
                .map(|(&i, s)| {
                    let history: Vec<String> = s.history.iter().map(|&(f, w, l)| format!("{w}{l}@{f}")).collect();
                    (i, s.reversals, s.reversals_all, s.shape, history.join(" "))
                })
                .collect();
            for s in slots.values_mut() {
                s.swaps = 0;
                s.reversals = 0;
            }
            (changed, reversing, reversals, std::mem::take(&mut top))
        };
        top.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(b.2.cmp(&a.2)).then(a.0.cmp(&b.0)));
        tracing::debug!(
            "  mip slots: changed {changed} (swap-ins per frame: loads {:.1}, drops {:.1}, no change {:.1}); reversed \
             within {REVERSAL} frames {reversing} slots, {reversals} times; asks per frame {:.1} (added {:.1}, refused \
             for the job's pages {:.2}, its ring {:.2}; for more levels than last queued {:.1}, fewer {:.1}); \
             eligibility per frame {:.1}, refused unforced by the fresh-load limit {:.2}, the entry limit {:.2}, the \
             page limit {:.2}, one job per texture {:.2}, forced {:.2}",
            per(N::Loads),
            per(N::Drops),
            per(N::Same),
            per(N::Asked),
            per(N::Added),
            per(N::AskPages),
            per(N::AskRing),
            per(N::AskMore),
            per(N::AskFewer),
            per(N::Eligible),
            per(N::RefusedFresh),
            per(N::RefusedEntries),
            per(N::RefusedPages),
            per(N::RefusedOneJob),
            per(N::RefusedForced),
        );
        // SAFETY: the title's globals.
        let (view, scales, bias) = unsafe {
            (read::<[f32; 2]>(at.view), read::<[f32; 4]>(at.scales), read::<f32>(at.mip_bias))
        };
        // SAFETY: the same.
        let width = unsafe { read::<u32>(at.view + 8) };
        tracing::debug!(
            "  mip stream scales, as the title holds them now: viewport {width} wide, aspect {:.3}, field of view \
             {:.2}; projected scale {:.4} against {:.4} at 3840x2160 (the scan's distance scale {:.3}); the \
             samplers' global mip bias {bias:.3}, so the bands' scale {:.3}; the title's speed at or over the \
             one it lowers rising bands from ({:.2}) in {} of {} frames, the greatest {:.2}",
            view[1],
            view[0],
            scales[1],
            scales[0],
            if scales[0] != 0.0 { scales[1] / scales[0] } else { 0.0 },
            scales[3],
            // SAFETY: the title's global.
            unsafe { read::<f32>(at.motion + 0x30) },
            AT_SPEED[0].swap(0, Relaxed),
            c[N::Frames as usize],
            AT_SPEED[1].swap(0, Relaxed) as f64 / 1000.0,
        );
        tracing::debug!(
            "  mip stream memory: starved now {starved}, in {} of {} frames; pressure now {pressure}, in {} frames; \
             reserve {:.1} MB; pool used {:.1} MB of a budget of {:.1} MB; frame step {step_now} ms (least {}, most \
             {}); budget lowering per frame {:.2} calls, shortfall {:.2} MB, saved {:.2} MB; records timed out per \
             frame {:.1}, other handle releases {:.1}, records made {:.1}; owner band changes per frame finer {:.1}, \
             coarser {:.1}",
            c[N::StarvedFrames as usize],
            c[N::Frames as usize],
            c[N::PressureFrames as usize],
            mb(reserve),
            mb(used),
            mb(budget),
            if step[0] == u64::MAX { 0 } else { step[0] },
            step[1],
            per(N::LowerCalls),
            mb(c[N::LowerShortfall as usize]) / frames,
            mb(c[N::LowerSaved as usize]) / frames,
            per(N::Expired),
            per(N::ReleasedElsewhere),
            per(N::RecordsMade),
            per(N::BandFiner),
            per(N::BandCoarser),
        );
        for (index, reversals, all, (w, h, format, levels), history) in top.iter().take(16) {
            tracing::debug!(
                "  mip slot {index} reversed {reversals} times ({all} since the start): {w}x{h} format {format} {levels} \
                 levels; last events (+n load to n levels, -n drop, =n no change, ?n asked, @frame) {history}"
            );
        }
    }
}

#[cfg(test)]
mod slots_showing_batch_tests {
    use std::collections::BTreeMap;

    use super::collect_slots_showing;

    #[test]
    fn collects_distinct_slots_across_addresses_and_skips_duplicates() {
        let mut by_address: BTreeMap<u64, Vec<(u64, ())>> = BTreeMap::new();
        by_address.insert(0x1000, vec![(11, ()), (12, ())]);
        by_address.insert(0x2000, vec![(12, ()), (13, ())]);
        by_address.insert(0x3000, vec![(14, ())]);

        // Duplicate address 0x1000 and shared slot 12 are each emitted once,
        // preserving first-seen order; missing address 0x9999 is ignored.
        let slots = collect_slots_showing(&[0x1000, 0x9999, 0x2000, 0x1000], &by_address);
        assert_eq!(slots, vec![11, 12, 13]);
        assert!(collect_slots_showing(&[], &by_address).is_empty());
    }
}

// ============================================================================
// Incremental texheap compaction (`LARP_TEXHEAP_COMPACT`, default 0)
// ============================================================================

const COMPACT_MIN_FREE_BYTES: u64 = 192 << 20;
const COMPACT_POOL_MIN_FREE_BYTES: u64 = 96 << 20;
const COMPACT_POOL_HIGH_FREE_BYTES: u64 = 160 << 20;
const COMPACT_VICTIM_MAX_LIVE_BYTES: u64 = 24 << 20;
const COMPACT_VICTIM_MAX_LIVE_HIGH_SLACK: u64 = 32 << 20;
const COMPACT_BATCH_MAX_BYTES: u64 = 4 << 20;
const COMPACT_BATCH_MAX_COUNT: usize = 8;
const COMPACT_BATCH_MAX_COUNT_SMALL: usize = 12;
// Discovery and destination creation both run on the submission path. Bound
// their work independently of the size of the live registry.
const COMPACT_DISCOVERY_CHUNK: usize = 128;
const COMPACT_VICTIM_MAX_MEMBERS: usize = 128;
const COMPACT_DISCOVERY_MAX_PROBES: usize = 4;
const COMPACT_DISCOVERY_MAX_STEPS: u32 = 64;
const COMPACT_MAX_RELOCATE_ATTEMPTS: usize = 4;
const COMPACT_SUBMISSION_STRIDE: u64 = 4;
// Real-time gate, before querying DXGI/D3D12MA or walking the live registry.
const COMPACT_MIN_PLAN_MS: u64 = 250;
const COMPACT_EMPTY_PLAN_MS: u64 = 2000;
const COMPACT_PLAN_BUSY: u64 = u64::MAX;
const COMPACT_COST_MULTIPLIER: u64 = 50;
const COMPACT_PUBLISH_TIMEOUT_MS: u64 = 2000;
static COMPACT_NEXT_PLAN_MS: AtomicU64 = AtomicU64::new(0);
static COMPACT_PENDING_COUNT: AtomicU64 = AtomicU64::new(0);

fn compact_claim_slot(next_plan: &AtomicU64, now: u64) -> bool {
    let next = next_plan.load(Relaxed);
    next != COMPACT_PLAN_BUSY && now >= next
        && next_plan.compare_exchange(next, COMPACT_PLAN_BUSY, Relaxed, Relaxed).is_ok()
}

fn compact_can_plan(number: u64, last_plan_sub: u64, pending_count: usize) -> bool {
    pending_count == 0 && number >= last_plan_sub.saturating_add(COMPACT_SUBMISSION_STRIDE)
}

fn compact_under_pressure(used: u64, target: u64) -> bool {
    target != 0 && used >= target
}

// Copy completion alone does not permit rewriting shader-visible slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CompactPublication { Defer, Publish, Discard }

fn compact_publication(copy_sub: u64, finished: u64, last_started: u64, age_ms: u64) -> CompactPublication {
    if finished < copy_sub {
        CompactPublication::Defer
    } else if finished >= last_started {
        CompactPublication::Publish
    } else if age_ms >= COMPACT_PUBLISH_TIMEOUT_MS {
        CompactPublication::Discard
    } else {
        CompactPublication::Defer
    }
}

// Only called after a copy has finished. A contended CPU registry must not
// block the render thread or retain a second resource indefinitely.
fn compact_registry_retry(age_ms: u64) -> CompactPublication {
    if age_ms >= COMPACT_PUBLISH_TIMEOUT_MS {
        CompactPublication::Discard
    } else {
        CompactPublication::Defer
    }
}

fn compact_plan_delay_ms(elapsed_ms: u64, empty_under_pressure: bool) -> u64 {
    let minimum = if empty_under_pressure { COMPACT_EMPTY_PLAN_MS } else { COMPACT_MIN_PLAN_MS };
    minimum.max(elapsed_ms.saturating_mul(COMPACT_COST_MULTIPLIER))
}

// The submission path must never wait for another planner. The sentinel also
// prevents overlapping attempts when a single scan takes longer than its period.
struct PlanPermit {
    began: Instant,
    pressure: bool,
    empty_under_pressure: bool,
}
impl PlanPermit {
    fn claim(now: u64) -> Option<Self> {
        if !compact_claim_slot(&COMPACT_NEXT_PLAN_MS, now) {
            return None;
        }
        Some(Self { began: Instant::now(), pressure: false, empty_under_pressure: false })
    }
}
impl Drop for PlanPermit {
    fn drop(&mut self) {
        let elapsed = self.began.elapsed();
        let ms = elapsed.as_micros().div_ceil(1000).min(u64::MAX as u128) as u64;
        COMPACT_NEXT_PLAN_MS.store(
            crate::host::now_ms().saturating_add(compact_plan_delay_ms(ms, self.empty_under_pressure)).min(COMPACT_PLAN_BUSY - 1),
            Relaxed,
        );
        record_compact_time(0, elapsed, self.pressure);
    }
}
const COMPACT_BACKOFF_SECS: u64 = 30;
const COMPACT_LOG_INTERVAL_SECS: u64 = 10;

/// Controls whether incremental `texheap` compaction is active (`LARP_TEXHEAP_COMPACT`, default `0`).
pub(crate) fn texheap_compact_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let enabled = !crate::texheap::heap_fix_enabled() && matches!(
            std::env::var("LARP_TEXHEAP_COMPACT")
                .ok()
                .as_deref()
                .map(str::trim)
                .map(str::to_ascii_lowercase)
                .as_deref(),
            Some("1" | "true" | "on")
        );
        tracing::info!(
            enabled,
            "placed textures: incremental sparse-heap compaction (LARP_TEXHEAP_COMPACT)"
        );
        enabled
    })
}

/// One GPU `CopyResource` queued by [`Host::texheap_compact`] for a relocation candidate.
pub(crate) struct RelocationCopy {
    pub(crate) hosted: Arc<Hosted>,
    pub(crate) old_tex: ID3D12Resource,
    pub(crate) new_tex: ID3D12Resource,
    new_bytes: u64,
    new_heap_id: u64,
    new_pool: u8,
    write_gen: u64,
}

struct PendingRelocation {
    hosted: Arc<Hosted>,
    old_tex: ID3D12Resource,
    new_tex: ID3D12Resource,
    new_bytes: u64,
    new_heap_id: u64,
    new_pool: u8,
    copy_sub: u64,
    queued_at_ms: u64,
    write_gen: u64,
}

#[derive(Default)]
struct CompactState {
    discovery: CompactDiscovery,
    backoff: HashMap<u64, Instant>,
    pending: VecDeque<PendingRelocation>,
    last_plan_sub: u64,
    last_log: Option<Instant>,
    last_logged_moved: u64,
    total_moved: u64,
    total_moved_bytes: u64,
    total_aborted: u64,
    publication_timeouts: u64,
    publication_deferrals: u64,
    placement_rejections: u64,
    victims_exhausted: u64,
    timing: [CompactTiming; 5],
}

#[derive(Default)]
struct CompactDiscovery {
    cursor: usize,
    scan_remaining: usize,
    probe_offset: usize,
    victim: Option<CachedVictim>,
}

struct CachedVictim {
    pool: u8,
    heap: u64,
    // Keep only weak references across plans. A retired texture must not
    // remain alive merely because discovery once inspected it.
    members: HashMap<usize, Weak<Hosted>>,
    complete: bool,
    steps: u32,
}

impl CachedVictim {
    fn new(pool: u8, heap: u64) -> Self {
        Self { pool, heap, members: HashMap::new(), complete: false, steps: 0 }
    }

    fn add(&mut self, weak: &Weak<Hosted>) -> bool {
        let key = weak.as_ptr() as usize;
        if self.members.contains_key(&key) {
            return true;
        }
        if self.members.len() >= COMPACT_VICTIM_MAX_MEMBERS {
            return false;
        }
        self.members.insert(key, weak.clone());
        true
    }
}

struct CompactLiveEntry {
    hosted: Arc<Hosted>,
    bytes: u64,
    heap_id: u64,
    pool: u8,
}

impl CompactLiveEntry {
    fn pinned(&self) -> bool {
        self.hosted.rest != SHADER_READ || self.bytes > COMPACT_BATCH_MAX_BYTES
    }

    fn ready(&self) -> bool {
        self.hosted.ready() && self.hosted.queued.load(Relaxed) == 0
            && !self.hosted.relocating.load(Relaxed)
    }

    fn current_texture(&self) -> Option<ID3D12Resource> {
        let guard = match self.hosted.made.try_read() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        };
        guard.as_ref().and_then(|o| o.as_ref())
            .filter(|m| m.heap_id == self.heap_id && m.pool == self.pool && m.bytes == self.bytes)
            .map(|m| m.resource.clone())
    }
}

// Err means the streaming worker held the metadata lock. Keep cached weak
// members in that case, and never count their bytes as validated.
fn compact_live_entry(weak: &Weak<Hosted>) -> Result<Option<CompactLiveEntry>, ()> {
    let Some(hosted) = weak.upgrade() else { return Ok(None) };
    let meta = {
        let guard = match hosted.made.try_read() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return Err(()),
        };
        guard.as_ref().and_then(|o| o.as_ref()).map(|m| (m.bytes, m.heap_id, m.pool))
    };
    Ok(meta.filter(|&(bytes, heap, pool)| bytes != 0 && heap != 0 && (pool == 0 || pool == 2))
        .map(|(bytes, heap_id, pool)| CompactLiveEntry { hosted, bytes, heap_id, pool }))
}

fn compact_occupancy_matches(expected_live: u64, expected_count: usize, actual_live: u64, actual_count: u64) -> bool {
    expected_count != 0 && expected_live == actual_live && expected_count as u64 == actual_count
}

fn compact_probe(entry: &CompactLiveEntry) -> Option<crate::texheap::PieceStats> {
    let texture = entry.current_texture()?;
    let stats = crate::texheap::piece_stats(&texture)?;
    (stats.heap == entry.heap_id && stats.bytes == entry.bytes && stats.capacity == crate::texheap::BLOCK)
        .then_some(stats)
}

fn compact_sparse(stats: &crate::texheap::PieceStats, max_live: u64) -> bool {
    stats.allocated <= max_live && stats.count <= COMPACT_VICTIM_MAX_MEMBERS as u64
}

// The scan can discover a heap from a single member, but cannot authorize a
// relocation until *all* its live allocations are accounted for. A native
// occupancy check, repeated by the allocator at placement, closes the gap
// between an opportunistic weak scan and real allocator state.
fn compact_discover(
    discovery: &mut CompactDiscovery,
    backoff: &HashSet<u64>,
    max_live_by_pool: [u64; 3],
    skipped_busy: &mut u64,
) -> (Option<Vec<CompactLiveEntry>>, bool) {
    if discovery.victim.as_ref().is_some_and(|v| {
        v.steps >= COMPACT_DISCOVERY_MAX_STEPS || backoff.contains(&v.heap)
            || max_live_by_pool[usize::from(v.pool)] == 0
    }) {
        discovery.victim = None;
    }

    if discovery.victim.as_ref().is_none_or(|v| !v.complete) {
        let (sample, len) = {
            let mut live = match LIVE_HOSTED.try_lock() {
                Ok(g) => g,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    discovery.scan_remaining = discovery.scan_remaining.max(1);
                    return (None, false);
                }
            };
            live.prune_some(4);
            let len = live.entries.len();
            (live.sample(&mut discovery.cursor, COMPACT_DISCOVERY_CHUNK), len)
        };
        // This is a scheduling hint only: swap-removal and concurrent
        // streaming mean a revolution is not a complete snapshot.
        if discovery.scan_remaining == 0 {
            discovery.scan_remaining = len;
            discovery.probe_offset = discovery.probe_offset.wrapping_add(1);
        }
        discovery.scan_remaining = discovery.scan_remaining.min(len).saturating_sub(sample.len());
        let mut scanned = Vec::new();
        for (i, weak) in sample.iter().enumerate() {
            match compact_live_entry(weak) {
                Ok(Some(entry)) => scanned.push((i, entry)),
                Ok(None) => {}
                Err(()) => *skipped_busy += 1,
            }
        }

        if discovery.victim.is_none() {
            let mut probed = HashSet::new();
            // Shift the first probe on subsequent passes, while advancing a
            // whole chunk each time. No expensive dense-heap probe can make
            // the cursor crawl by only a few registry entries.
            let first = discovery.probe_offset % scanned.len().max(1);
            for offset in 0..scanned.len() {
                let (_, entry) = &scanned[(first + offset) % scanned.len()];
                let max_live = max_live_by_pool[usize::from(entry.pool)];
                if max_live == 0 || entry.pinned() || !entry.ready() || backoff.contains(&entry.heap_id)
                    || probed.contains(&entry.heap_id)
                {
                    continue;
                }
                if probed.len() == COMPACT_DISCOVERY_MAX_PROBES {
                    break;
                }
                probed.insert(entry.heap_id);
                if compact_probe(entry).is_some_and(|stats| compact_sparse(&stats, max_live)) {
                    discovery.victim = Some(CachedVictim::new(entry.pool, entry.heap_id));
                    break;
                }
            }
        }

        if let Some(victim) = discovery.victim.as_mut() {
            for (i, entry) in &scanned {
                if (entry.pool, entry.heap_id) == (victim.pool, victim.heap)
                    && (entry.pinned() || !victim.add(&sample[*i]))
                {
                    discovery.victim = None;
                    return (None, false);
                }
            }
        }
    }

    let Some(victim) = discovery.victim.as_mut() else { return (None, false) };
    victim.steps += 1;
    let mut entries = Vec::with_capacity(victim.members.len());
    let mut busy = false;
    let (pool, heap) = (victim.pool, victim.heap);
    victim.members.retain(|_, weak| match compact_live_entry(weak) {
        Ok(Some(entry)) if (entry.pool, entry.heap_id) == (pool, heap) => {
            entries.push(entry);
            true
        }
        Err(()) => {
            busy = true;
            *skipped_busy += 1;
            true
        }
        _ => false,
    });
    if victim.members.is_empty() {
        discovery.victim = None;
        // All cached members departed; that does not prove the heap was
        // destroyed (the allocator may now contain other allocations).
        return (None, true);
    }
    let expected_live = entries.iter().map(|e| e.bytes).sum::<u64>();
    let max_live = max_live_by_pool[usize::from(pool)];
    if expected_live > max_live || entries.iter().any(CompactLiveEntry::pinned) {
        discovery.victim = None;
        return (None, false);
    }
    if busy {
        victim.complete = false;
        return (None, false);
    }

    let Some(stats) = entries.first().and_then(compact_probe) else {
        victim.complete = false;
        return (None, false);
    };
    if !compact_sparse(&stats, max_live) {
        discovery.victim = None;
        return (None, false);
    }
    victim.complete = compact_occupancy_matches(expected_live, entries.len(), stats.allocated, stats.count);
    if !victim.complete || !entries.iter().any(CompactLiveEntry::ready) {
        return (None, false);
    }
    (Some(entries), false)
}

#[derive(Default)]
struct CompactTiming {
    since: Option<Instant>,
    calls: u64,
    pressure_checks: u64,
    sum_us: u64,
    max_us: u64,
}

// Wall time spent in the CPU-side stages, including lock waits. Not GPU time.
fn record_compact_time(stage: usize, elapsed: Duration, pressure: bool) {
    let us = elapsed.as_micros().min(u64::MAX as u128) as u64;
    with_compact(|c| {
        let t = &mut c.timing[stage];
        let now = Instant::now();
        let since = *t.since.get_or_insert(now);
        t.calls += 1;
        t.pressure_checks += u64::from(pressure);
        t.sum_us = t.sum_us.saturating_add(us);
        t.max_us = t.max_us.max(us);
        if now.duration_since(since) >= Duration::from_secs(COMPACT_LOG_INTERVAL_SECS) {
            tracing::info!(
                stage = ["plan", "finish", "submit", "finish_registry", "finish_descriptors"][stage],
                calls = t.calls,
                pressure_checks = t.pressure_checks,
                avg_us = t.sum_us / t.calls.max(1),
                max_us = t.max_us,
                total_us = t.sum_us,
                interval_ms = now.duration_since(since).as_millis() as u64,
                "texheap compact: CPU wall time"
            );
            *t = CompactTiming { since: Some(now), ..Default::default() };
        }
    });
}

pub(crate) struct CompactSubmitTimer(Instant);
impl CompactSubmitTimer {
    pub(crate) fn start() -> Self { Self(Instant::now()) }
}
fn compact_extend_cooldown(elapsed: Duration, empty: bool) {
    let ms = elapsed.as_micros().div_ceil(1000).min(u64::MAX as u128) as u64;
    let until = crate::host::now_ms().saturating_add(compact_plan_delay_ms(ms, empty)).min(COMPACT_PLAN_BUSY - 1);
    COMPACT_NEXT_PLAN_MS.fetch_max(until, Relaxed);
}
impl Drop for CompactSubmitTimer {
    fn drop(&mut self) {
        let elapsed = self.0.elapsed();
        compact_extend_cooldown(elapsed, false);
        record_compact_time(2, elapsed, false);
    }
}

static COMPACT: Mutex<Option<CompactState>> = Mutex::new(None);

fn with_compact<R>(f: impl FnOnce(&mut CompactState) -> R) -> R {
    let mut g = COMPACT.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(CompactState::default))
}

/// Maximum live occupancy allowed in a victim heap for the given pool free slack.
fn pool_victim_max_live(pool_free_bytes: u64) -> u64 {
    if pool_free_bytes >= COMPACT_POOL_HIGH_FREE_BYTES {
        COMPACT_VICTIM_MAX_LIVE_HIGH_SLACK
    } else if pool_free_bytes >= COMPACT_POOL_MIN_FREE_BYTES {
        COMPACT_VICTIM_MAX_LIVE_BYTES
    } else {
        0
    }
}

fn desc_compatible(a: &D3D12_RESOURCE_DESC, b: &D3D12_RESOURCE_DESC) -> bool {
    (a.Dimension, a.Width, a.Height, a.DepthOrArraySize, a.MipLevels, a.Format, a.SampleDesc.Count, a.SampleDesc.Quality, a.Alignment, a.Layout, a.Flags)
        == (b.Dimension, b.Width, b.Height, b.DepthOrArraySize, b.MipLevels, b.Format, b.SampleDesc.Count, b.SampleDesc.Quality, b.Alignment, b.Layout, b.Flags)
}

#[derive(Default)]
struct CompactBindings {
    lingering: bool,
    addrs: Vec<u64>,
    slots: HashSet<u64>,
}

// Called with REGISTRY held. All refusal paths precede mutation; no rollback
// can publish a replacement which has already been rejected.
fn try_finish_relocation(item: &PendingRelocation) -> Option<u64> {
    let mut guard = match item.hosted.made.try_write() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return None,
    };
    let cur = guard.as_mut()?.as_mut()?;
    if item.hosted.write_gen.load(Relaxed) != item.write_gen
        || item.hosted.queued.load(Relaxed) != 0
        || !item.hosted.relocating.load(Relaxed)
        || windows::core::Interface::as_raw(&cur.resource) != windows::core::Interface::as_raw(&item.old_tex)
    {
        return None;
    }
    let old_bytes = cur.bytes;
    cur.resource = item.new_tex.clone();
    cur.bytes = item.new_bytes;
    cur.heap_id = item.new_heap_id;
    cur.pool = item.new_pool;
    Some(old_bytes)
}

/// Stage 2: only publish at a naturally quiescent submission boundary.
/// Caller holds the submission mutex, before preparing the next lists.
pub(crate) fn finish_compaction() {
    if COMPACT_PENDING_COUNT.load(Relaxed) == 0 {
        return;
    }
    let finished_sub = crate::host::finished();
    let last_started = crate::host::started();
    let now = crate::host::now_ms();
    let (ready, discarded) = with_compact(|c| {
        let mut out = Vec::new();
        let mut discarded = Vec::new();
        let mut i = 0;
        while i < c.pending.len() {
            let item = &c.pending[i];
            match compact_publication(item.copy_sub, finished_sub, last_started, now.saturating_sub(item.queued_at_ms)) {
                CompactPublication::Defer => i += 1,
                CompactPublication::Publish => {
                    if let Some(item) = c.pending.swap_remove_front(i) { out.push(item); }
                }
                CompactPublication::Discard => {
                    if let Some(item) = c.pending.swap_remove_front(i) { discarded.push(item); }
                }
            }
        }
        COMPACT_PENDING_COUNT.store(c.pending.len() as u64, Relaxed);
        (out, discarded)
    });
    if !discarded.is_empty() {
        let count = discarded.len() as u64;
        for item in discarded {
            item.hosted.relocating.store(false, Relaxed);
            crate::host::retire(item.new_tex);
        }
        let total = with_compact(|c| {
            c.total_aborted += count;
            c.publication_timeouts += count;
            c.publication_timeouts
        });
        compact_extend_cooldown(Duration::ZERO, true);
        tracing::info!(count, total, "texheap compact: discarded completed copies; no safe publication window");
    }
    if ready.is_empty() {
        return;
    }

    let began = Instant::now();
    // The copy is complete and all older GPU readers are done, but the
    // registry may be busy with streaming. Never wait for its mutex on this
    // optional path. Requeue unchanged copies or discard after the deadline.
    let mut registry = match REGISTRY.try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let expired = with_compact(|c| {
                let mut expired = Vec::new();
                for item in ready {
                    if compact_registry_retry(now.saturating_sub(item.queued_at_ms)) == CompactPublication::Discard {
                        expired.push(item);
                    } else {
                        c.pending.push_back(item);
                    }
                }
                c.publication_deferrals += 1;
                c.total_aborted += expired.len() as u64;
                c.publication_timeouts += expired.len() as u64;
                COMPACT_PENDING_COUNT.store(c.pending.len() as u64, Relaxed);
                expired
            });
            if !expired.is_empty() {
                let count = expired.len();
                for item in expired {
                    item.hosted.relocating.store(false, Relaxed);
                    crate::host::retire(item.new_tex);
                }
                compact_extend_cooldown(Duration::ZERO, true);
                tracing::info!(count, "texheap compact: discarded completed copies; registry busy");
            }
            record_compact_time(1, began.elapsed(), false);
            return;
        }
    };
    let registry_began = Instant::now();
    let mut moved = 0u64;
    let mut moved_bytes = 0u64;
    let mut aborted = 0u64;

    // The host serializes texture_send, including this finish stage and all
    // planning/submission/commit work, with its submitted mutex.
    // Registry readers decide which resource a descriptor names under this lock.
    // Build the reverse lookup once, and never publish a resource which we
    // already know has a lingering slot. Never wait for a made write lock
    // while holding the registry; a busy texture can simply be retried later.
    let mut lookups: HashMap<usize, CompactBindings> = ready.iter()
        .map(|item| (Arc::as_ptr(&item.hosted) as usize, CompactBindings::default()))
        .collect();
    let mut old_sizes = Vec::with_capacity(ready.len());
    {
        let r = registry.get_or_insert_with(Registry::default);
        for (_, h) in r.lingering.values() {
            if let Some(b) = lookups.get_mut(&(Arc::as_ptr(h) as usize)) {
                b.lingering = true;
            }
        }
        for (&addr, entry) in &r.entries {
            if let Some(b) = lookups.get_mut(&(Arc::as_ptr(&entry.hosted) as usize)) {
                b.addrs.push(addr);
                if let Some(bound) = r.by_address.get(&addr) {
                    for (slot, h) in bound {
                        if Arc::ptr_eq(h, &entry.hosted) {
                            b.slots.insert(*slot);
                        }
                    }
                }
            }
        }
        for item in &ready {
            let key = Arc::as_ptr(&item.hosted) as usize;
            let old_bytes = if lookups.get(&key).is_some_and(|b| !b.lingering) {
                try_finish_relocation(item)
            } else {
                None
            };
            old_sizes.push(old_bytes);
        }
    }
    drop(registry);
    let registry_elapsed = registry_began.elapsed();
    let descriptors_began = Instant::now();

    for (item, old_bytes) in ready.into_iter().zip(old_sizes) {
        let Some(old_bytes) = old_bytes else {
            item.hosted.relocating.store(false, Relaxed);
            crate::host::retire(item.new_tex);
            aborted += 1;
            continue;
        };
        let key = Arc::as_ptr(&item.hosted) as usize;
        let bindings = lookups.remove(&key).unwrap_or_default();

        if old_bytes != item.new_bytes {
            if item.new_bytes > old_bytes {
                ALIVE[1].fetch_add(item.new_bytes - old_bytes, Relaxed);
            } else {
                ALIVE[1].fetch_sub(old_bytes - item.new_bytes, Relaxed);
            }
            let old_cls = &ALIVE_BY[size_class(old_bytes)];
            old_cls[0].fetch_sub(1, Relaxed);
            old_cls[1].fetch_sub(old_bytes, Relaxed);
            let new_cls = &ALIVE_BY[size_class(item.new_bytes)];
            new_cls[0].fetch_add(1, Relaxed);
            new_cls[1].fetch_add(item.new_bytes, Relaxed);
        }

        for addr in bindings.addrs {
            crate::descriptor::stage::changed(addr, addr + 1);
        }
        for slot in bindings.slots {
            crate::descriptor::remake(slot, crate::descriptor::host::By::Drain);
        }
        crate::host::retire(item.old_tex);
        item.hosted.relocating.store(false, Relaxed);
        moved += 1;
        moved_bytes += item.new_bytes;
    }

    with_compact(|c| {
        c.total_moved += moved;
        c.total_moved_bytes += moved_bytes;
        c.total_aborted += aborted;
    });
    let elapsed = began.elapsed();
    compact_extend_cooldown(elapsed, false);
    record_compact_time(1, elapsed, false);
    record_compact_time(3, registry_elapsed, false);
    record_compact_time(4, descriptors_began.elapsed(), false);
}

/// Stage 1: inspects sparse non-RT `texheap` heaps and allocates up to [`COMPACT_BATCH_MAX_COUNT`] /
/// [`COMPACT_BATCH_MAX_BYTES`] destination textures inside denser existing heaps.
pub(crate) fn plan_compaction(number: u64) -> Vec<RelocationCopy> {
    if !texheap_compact_enabled() || COMPACT_PENDING_COUNT.load(Relaxed) != 0 {
        return Vec::new();
    }
    let Some(mut permit) = PlanPermit::claim(crate::host::now_ms()) else { return Vec::new() };
    let Some(f) = crate::cardmem::figures() else { return Vec::new() };
    if !compact_under_pressure(f.used, f.target()) {
        return Vec::new();
    }
    permit.pressure = true;
    // Do not add relocation work while earlier submissions are backed up.
    if crate::host::finished() < number.saturating_sub(1) {
        return Vec::new();
    }
    let batch = plan_compaction_under_pressure(number);
    permit.empty_under_pressure = batch.is_empty()
        && !with_compact(|c| c.discovery.victim.is_some() || c.discovery.scan_remaining != 0);
    batch
}

fn plan_compaction_under_pressure(number: u64) -> Vec<RelocationCopy> {
    let Some([all, taken]) = crate::texheap::bytes() else { return Vec::new() };
    if all.saturating_sub(taken) < COMPACT_MIN_FREE_BYTES {
        return Vec::new();
    }
    let Some(pool_stats) = crate::texheap::pool_stats() else { return Vec::new() };
    let max_live_by_pool: [u64; 3] = std::array::from_fn(|i| {
        if i == 1 || pool_stats[i].blocks < 2 {
            return 0;
        }
        pool_victim_max_live(pool_stats[i].block_bytes.saturating_sub(pool_stats[i].alloc_bytes))
    });
    if !max_live_by_pool.iter().any(|&m| m > 0) {
        return Vec::new();
    }

    let planning = with_compact(|c| {
        // One batch at a time; don't refill the heap we are still evacuating.
        if !compact_can_plan(number, c.last_plan_sub, c.pending.len()) {
            return None;
        }
        c.last_plan_sub = number;
        let now = Instant::now();
        c.backoff.retain(|_, &mut until| until > now);
        Some((std::mem::take(&mut c.discovery), c.backoff.keys().copied().collect::<HashSet<u64>>()))
    });
    let Some((mut discovery, backoff_heaps)) = planning else {
        return Vec::new();
    };
    let mut skipped_busy = 0u64;
    let (entries, exhausted) = compact_discover(&mut discovery, &backoff_heaps, max_live_by_pool, &mut skipped_busy);
    let victim = discovery.victim.as_ref().map(|v| (v.pool, v.heap));
    with_compact(|c| {
        c.discovery = discovery;
        c.victims_exhausted += u64::from(exhausted);
    });
    let (Some((victim_pool, victim_heap)), Some(entries)) = (victim, entries) else { return Vec::new() };
    // Keep the existing lingering-slot restriction. Only check this registry
    // when discovery has proved a victim eligible, not for each weak sample.
    let lingering_ptrs: HashSet<usize> = {
        let registry = match REGISTRY.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return Vec::new(),
        };
        registry.as_ref().map(|r| {
            r.lingering.values().map(|(_, h)| Arc::as_ptr(h) as usize).collect()
        }).unwrap_or_default()
    };
    let Some(host) = crate::host::host() else { return Vec::new() };
    let max_batch_count = if victim_pool == 2 {
        COMPACT_BATCH_MAX_COUNT_SMALL
    } else {
        COMPACT_BATCH_MAX_COUNT
    };
    let expected_live = entries.iter().map(|e| e.bytes).sum::<u64>();
    let expected_count = entries.len() as u64;
    let mut batch = Vec::new();
    let mut batch_bytes = 0u64;
    let mut hit_backoff = false;
    let mut attempts = 0usize;

    for entry in &entries {
        if !entry.ready() || lingering_ptrs.contains(&(Arc::as_ptr(&entry.hosted) as usize)) {
            continue;
        }
        if batch.len() >= max_batch_count || attempts >= COMPACT_MAX_RELOCATE_ATTEMPTS {
            break;
        }
        if batch_bytes.saturating_add(entry.bytes) > COMPACT_BATCH_MAX_BYTES {
            continue;
        }
        // Only clone a COM resource for a selected, still matching victim entry.
        // Revalidate the snapshot before allocating its destination.
        let write_gen = entry.hosted.write_gen.load(Relaxed);
        if !entry.hosted.ready() || entry.hosted.queued.load(Relaxed) != 0 {
            continue;
        }
        let Some(old_tex) = entry.current_texture() else { continue };
        attempts += 1;
        let Some(placed) = crate::texheap::relocate(
            host, &old_tex, victim_heap, victim_pool, entry.bytes, expected_live, expected_count,
        ) else {
            hit_backoff = true;
            break;
        };
        // The shim checks real occupancy before creating a resource and
        // preserves the actual allocation size, alignment and pool.
        let new_bytes = placed.bytes;
        // SAFETY: plain queries on live resources.
        let (old_desc, new_desc) = unsafe { (old_tex.GetDesc(), placed.resource.GetDesc()) };
        if placed.pool != victim_pool || new_bytes != entry.bytes || !desc_compatible(&old_desc, &new_desc) {
            crate::host::retire(placed.resource);
            hit_backoff = true;
            break;
        }
        if entry.hosted.write_gen.load(Relaxed) != write_gen
            || entry.hosted.queued.load(Relaxed) != 0
            || entry.hosted.relocating.swap(true, Relaxed)
        {
            crate::host::retire(placed.resource);
            continue;
        }
        batch_bytes += entry.bytes;
        batch.push(RelocationCopy {
            hosted: entry.hosted.clone(),
            old_tex,
            new_tex: placed.resource,
            new_bytes,
            new_heap_id: placed.heap_id,
            new_pool: placed.pool,
            write_gen,
        });
    }

    if hit_backoff {
        with_compact(|c| {
            c.placement_rejections += 1;
            c.backoff.insert(victim_heap, Instant::now() + Duration::from_secs(COMPACT_BACKOFF_SECS));
            if c.discovery.victim.as_ref().is_some_and(|v| (v.pool, v.heap) == (victim_pool, victim_heap)) {
                c.discovery.victim = None;
            }
        });
    } else if !batch.is_empty() {
        with_compact(|c| {
            if let Some(v) = c.discovery.victim.as_mut() {
                v.steps = 0;
            }
        });
    }

    with_compact(|c| {
        let should_log = (c.total_moved > c.last_logged_moved || hit_backoff)
            && c.last_log.is_none_or(|t| t.elapsed() >= Duration::from_secs(COMPACT_LOG_INTERVAL_SECS));
        if should_log {
            c.last_log = Some(Instant::now());
            c.last_logged_moved = c.total_moved;
            let mb = |b: u64| b >> 20;
            tracing::info!(
                moved = c.total_moved,
                moved_mb = mb(c.total_moved_bytes),
                aborted = c.total_aborted,
                publication_timeouts = c.publication_timeouts,
                publication_deferrals = c.publication_deferrals,
                placement_rejections = c.placement_rejections,
                skipped_busy_metadata = skipped_busy,
                victims_exhausted = c.victims_exhausted,
                pool0_blocks = pool_stats[0].blocks,
                pool0_block_mb = mb(pool_stats[0].block_bytes),
                pool0_free_mb = mb(pool_stats[0].block_bytes.saturating_sub(pool_stats[0].alloc_bytes)),
                pool2_blocks = pool_stats[2].blocks,
                pool2_block_mb = mb(pool_stats[2].block_bytes),
                pool2_free_mb = mb(pool_stats[2].block_bytes.saturating_sub(pool_stats[2].alloc_bytes)),
                texheap_all_mb = mb(all),
                texheap_free_mb = mb(all.saturating_sub(taken)),
                "texheap compact: incremental sparse-heap evacuation"
            );
        }
    });

    batch
}

pub(crate) fn commit_compaction(number: u64, copies: Vec<RelocationCopy>) {
    with_compact(|c| {
        for item in copies {
            c.pending.push_back(PendingRelocation {
                hosted: item.hosted,
                old_tex: item.old_tex,
                new_tex: item.new_tex,
                new_bytes: item.new_bytes,
                new_heap_id: item.new_heap_id,
                new_pool: item.new_pool,
                copy_sub: number,
                queued_at_ms: crate::host::now_ms(),
                write_gen: item.write_gen,
            });
        }
        COMPACT_PENDING_COUNT.store(c.pending.len() as u64, Relaxed);
    });
}

pub(crate) fn abort_compaction(copies: Vec<RelocationCopy>) {
    for item in copies {
        item.hosted.relocating.store(false, Relaxed);
        crate::host::retire(item.new_tex);
    }
}

#[cfg(test)]
mod compact_tests {
    use super::{
        COMPACT_POOL_HIGH_FREE_BYTES, COMPACT_POOL_MIN_FREE_BYTES, COMPACT_VICTIM_MAX_LIVE_BYTES,
        COMPACT_VICTIM_MAX_LIVE_HIGH_SLACK, pool_victim_max_live,
        compact_under_pressure, compact_plan_delay_ms, COMPACT_MIN_PLAN_MS,
        compact_claim_slot, compact_can_plan, COMPACT_PLAN_BUSY, LiveHosted,
        compact_occupancy_matches, compact_sparse, CachedVictim, COMPACT_VICTIM_MAX_MEMBERS,
    };
    use std::sync::{Weak, atomic::{AtomicU64, Ordering::Relaxed}};

    #[test]
    fn relocation_publication_waits_for_all_earlier_readers_without_blocking() {
        use super::{compact_publication, CompactPublication::*, COMPACT_PUBLISH_TIMEOUT_MS};
        assert_eq!(compact_publication(100, 99, 102, 3000), Defer);
        assert_eq!(compact_publication(100, 100, 102, 100), Defer);
        assert_eq!(compact_publication(100, 101, 102, 100), Defer);
        assert_eq!(compact_publication(100, 102, 102, 100), Publish);
        assert_eq!(compact_publication(100, 100, 102, COMPACT_PUBLISH_TIMEOUT_MS), Discard);
        assert_eq!(compact_publication(100, 102, 102, COMPACT_PUBLISH_TIMEOUT_MS), Publish);
    }

    #[test]
    fn busy_registry_defers_completed_copies_without_unbounded_retention() {
        use super::{compact_registry_retry, CompactPublication::*, COMPACT_PUBLISH_TIMEOUT_MS};
        assert_eq!(compact_registry_retry(0), Defer);
        assert_eq!(compact_registry_retry(COMPACT_PUBLISH_TIMEOUT_MS - 1), Defer);
        assert_eq!(compact_registry_retry(COMPACT_PUBLISH_TIMEOUT_MS), Discard);
    }

    #[test]
    fn planning_waits_until_previous_batch_is_finished() {
        assert!(!compact_can_plan(200, 100, 1));
        assert!(!compact_can_plan(103, 100, 0));
        assert!(compact_can_plan(104, 100, 0));
        assert!(compact_can_plan(200, 100, 0));
    }

    #[test]
    fn planner_slot_is_exclusive_and_respects_cooldown() {
        let next = AtomicU64::new(100);
        assert!(!compact_claim_slot(&next, 99));
        assert!(compact_claim_slot(&next, 100));
        assert_eq!(next.load(Relaxed), COMPACT_PLAN_BUSY);
        assert!(!compact_claim_slot(&next, 10000));
        next.store(350, Relaxed);
        assert!(!compact_claim_slot(&next, 349));
        assert!(compact_claim_slot(&next, 350));
    }

    #[test]
    fn weak_registry_prunes_a_bounded_batch_and_wraps() {
        let mut live = LiveHosted {
            entries: (0..8).map(|_| Weak::new()).collect(),
            prune_cursor: 7,
        };
        live.prune_some(4);
        assert_eq!(live.entries.len(), 4);
        live.prune_some(8);
        assert!(live.entries.is_empty());
        live.prune_some(4);
        live.entries.push(Weak::new());
        live.prune_some(4);
        assert!(live.entries.is_empty());
    }

    #[test]
    fn weak_discovery_samples_only_a_bounded_chunk_and_wraps() {
        let mut live = LiveHosted {
            entries: (0..8).map(|_| Weak::new()).collect(),
            prune_cursor: 0,
        };
        let mut cursor = 7;
        assert_eq!(live.sample(&mut cursor, 3).len(), 3);
        assert_eq!(cursor, 2);
        assert_eq!(live.entries.len(), 8);
        assert_eq!(live.sample(&mut cursor, 100).len(), 8);
        assert_eq!(cursor, 2);
        live.prune_some(8);
        assert!(live.sample(&mut cursor, 3).is_empty());
        assert_eq!(cursor, 0);
    }

    #[test]
    fn cached_victim_deduplicates_and_bounds_weak_members() {
        let mut victim = CachedVictim::new(0, 123);
        let weak = Weak::new();
        assert!(victim.add(&weak));
        assert!(victim.add(&weak));
        assert_eq!(victim.members.len(), 1);
        // Distinct synthetic keys avoid needing a live D3D12 device just to
        // exercise the capacity guard. Production keys are weak Arc pointers.
        victim.members.clear();
        for key in 0..COMPACT_VICTIM_MAX_MEMBERS {
            victim.members.insert(key, Weak::new());
        }
        assert!(!victim.add(&weak));
        assert_eq!(victim.members.len(), COMPACT_VICTIM_MAX_MEMBERS);
    }

    #[test]
    fn compaction_requires_real_pressure_and_backs_off_when_expensive() {
        assert!(!compact_under_pressure(100, 0));
        assert!(!compact_under_pressure(999, 1000));
        assert!(compact_under_pressure(1000, 1000));
        assert!(compact_under_pressure(1001, 1000));
        assert_eq!(compact_plan_delay_ms(0, false), COMPACT_MIN_PLAN_MS);
        assert_eq!(compact_plan_delay_ms(5, false), COMPACT_MIN_PLAN_MS);
        assert_eq!(compact_plan_delay_ms(20, false), 1000);
        assert_eq!(compact_plan_delay_ms(80, false), 4000);
        assert_eq!(compact_plan_delay_ms(1, true), 2000);
        assert_eq!(compact_plan_delay_ms(20, true), 2000);
        assert_eq!(compact_plan_delay_ms(80, true), 4000);
    }

    #[test]
    fn pool_victim_max_live_scales_up_under_high_pool_slack() {
        assert_eq!(pool_victim_max_live(0), 0);
        assert_eq!(pool_victim_max_live(COMPACT_POOL_MIN_FREE_BYTES - 1), 0);
        assert_eq!(pool_victim_max_live(COMPACT_POOL_MIN_FREE_BYTES), COMPACT_VICTIM_MAX_LIVE_BYTES);
        assert_eq!(
            pool_victim_max_live(COMPACT_POOL_HIGH_FREE_BYTES - 1),
            COMPACT_VICTIM_MAX_LIVE_BYTES
        );
        assert_eq!(
            pool_victim_max_live(COMPACT_POOL_HIGH_FREE_BYTES),
            COMPACT_VICTIM_MAX_LIVE_HIGH_SLACK
        );
    }

    #[test]
    fn partial_or_stale_discovery_cannot_authorize_relocation() {
        assert!(compact_occupancy_matches(4096, 1, 4096, 1));
        assert!(!compact_occupancy_matches(0, 0, 0, 0));
        assert!(!compact_occupancy_matches(4096, 1, 8192, 2));
        assert!(!compact_occupancy_matches(8192, 2, 8192, 1));
        assert!(!compact_occupancy_matches(8192, 1, 4096, 1));
        let mut stats = crate::texheap::PieceStats {
            heap: 1, bytes: 4096, capacity: 64 << 20, allocated: 8 << 20, count: 32,
        };
        assert!(compact_sparse(&stats, 24 << 20));
        assert!(!compact_sparse(&stats, 0));
        stats.allocated = 25 << 20;
        assert!(!compact_sparse(&stats, 24 << 20));
        stats.allocated = 8 << 20;
        stats.count = COMPACT_VICTIM_MAX_MEMBERS as u64 + 1;
        assert!(!compact_sparse(&stats, 24 << 20));
    }
}
