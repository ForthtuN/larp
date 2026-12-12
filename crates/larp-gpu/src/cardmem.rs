//! The card's memory as one budget for the whole layer: what the system
//! allows, what the layer aims to stay under, and what each pool may be
//! asked to give up for it.
//!
//! The system accounts a budget of the card's own memory to the process and
//! does not refuse what goes past it: it moves the excess to the PC's
//! memory, the card then reads it from there, and frames take seconds until
//! the device is removed (two release runs on a card with a budget of
//! 7.1 GB, as a Series S: 11.8 and 13.6 GB in use at the removal). Nothing
//! of the title's sizes itself by the host's card (its budgets are constants
//! by console), so the bound is the layer's to keep. `crate::hostmem` is
//! the account of what each pool holds; this module is what is done with it.
//!
//! **The figures.** The system's budget and use ([`figures`]) are asked once
//! a frame and held: every reader in a frame goes by the same figures, and
//! a copy made on a title thread costs no call into the system. The launch
//! may name a lower budget (`larp run --card-budget`, [`ask`]): for a
//! card other programs share, and for a run on a large card that is to
//! behave as a small one.
//!
//! **The target** is the budget less a margin ([`Figures::target`]): the
//! system's budget moves by hundreds of MB while a title runs, and what no
//! pool names (the runtime's and the driver's own) grows with it. The layer
//! aims to keep the use at or under the target.
//!
//! **The classes.** A pool is of one class ([`Class`]), which says what is
//! done with it when the use nears the target, in this order:
//! - a cache is dropped (the kept mip textures, `crate::mips` `Store::trim`;
//!   free space of the layer's heaps);
//! - what can be placed in the PC's memory instead is placed there
//!   ([`may_place`], asked when a copy is made);
//! - the title's own demand is left to the title, which bounds it by its
//!   stream budget: that budget stepped down while the world ran had the
//!   title retry refused loads tens of thousands of times a frame and shed
//!   slowly, so nothing here moves it; the player can ask for coarser
//!   streamed textures (the texture detail, [`ask_texture_drop`]), which the
//!   title then streams by its own level choice;
//! - the rest is required and is never refused.
//!
//! What was given up is counted in every build and said with the account's
//! line ([`line`]).

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::hostmem::Pool;

/// What may be done with a pool's memory when the use nears the target
/// (module comment), in the order it is done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    /// Held to save work, made again from what the title or the layer still
    /// has: dropped first.
    Cache = 0,
    /// On the card for speed, with a variant in the PC's memory.
    Placeable,
    /// What the title streams, bounded by its own stream budget.
    TitleDemand,
    /// What the title's frame cannot do without.
    Required,
}

/// Every class, in [`Class`]'s order, with its name in the line.
pub(crate) const CLASSES: [(Class, &str); 4] = [
    (Class::Cache, "cache"),
    (Class::Placeable, "placeable"),
    (Class::TitleDemand, "the title's streaming"),
    (Class::Required, "required"),
];

/// The class of `pool`'s memory on the card. The streamed textures are two
/// classes in one pool: the kept ones are a cache, counted apart by the
/// caller (`crate::mips::kept_bytes`).
pub(crate) fn class(pool: Pool) -> Class {
    match pool {
        Pool::Streamed | Pool::Geometry => Class::TitleDemand,
        Pool::Copies | Pool::Bind => Class::Placeable,
        Pool::Textures
        | Pool::FedHeap
        | Pool::RayTracing
        | Pool::FrameGen
        | Pool::Sharpen
        | Pool::Upload
        | Pool::ReadBack
        | Pool::Diagnostics
        | Pool::AliasPool => Class::Required,
    }
}

/// The budget the launch asked for, in bytes; 0: the system's.
static ASKED: AtomicU64 = AtomicU64::new(0);

/// The launch names a budget of the card's memory (`larp run
/// --card-budget`), in bytes: it takes the place of the system's where it
/// is lower. Call before the title runs.
pub fn ask(budget: Option<u64>) {
    ASKED.store(budget.unwrap_or(0), Relaxed);
    if let Some(b) = budget {
        tracing::info!("card memory: budget {} MB (--card-budget); the lower of it and the system's holds", b >> 20);
    }
}

/// The card's memory as the layer goes by it, in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Figures {
    /// The budget: the system's, or the launch's where that is lower.
    pub(crate) budget: u64,
    /// The system's own budget.
    pub(crate) system: u64,
    /// The card's own memory in use, by the system's count.
    pub(crate) used: u64,
}

impl Figures {
    /// What the layer aims to stay under: the budget less a sixteenth of
    /// it, at least [`MARGIN_LEAST`].
    pub(crate) fn target(&self) -> u64 {
        self.budget.saturating_sub((self.budget / 16).max(MARGIN_LEAST))
    }

    /// The free space the streamed textures' heaps are held at while the
    /// use is near the target (`crate::mips` `Store::trim`): what the
    /// textures of the next frames take with no heap made. A sixteenth of
    /// the budget, between [`RESERVE_LEAST`] and [`RESERVE_MOST`].
    pub(crate) fn reserve(&self) -> u64 {
        (self.budget / 16).clamp(RESERVE_LEAST, RESERVE_MOST)
    }
}

/// The least margin between the budget and the target.
const MARGIN_LEAST: u64 = 256 << 20;
/// The bounds of [`Figures::reserve`].
const RESERVE_LEAST: u64 = 256 << 20;
const RESERVE_MOST: u64 = 1 << 30;

/// How long figures are held when no frame begins (a load).
const HELD: Duration = Duration::from_millis(50);

/// The last look at the system: the frame and the time of it, what it
/// gave, and the bytes of the streamed textures' heaps then.
struct Look {
    frame: u64,
    at: Option<Instant>,
    figures: Option<Figures>,
    heaps: u64,
}

static LOOK: Mutex<Look> = Mutex::new(Look { frame: 0, at: None, figures: None, heaps: 0 });
static LOOK_OWNER: crate::cpuflow::locks::Owner = crate::cpuflow::locks::Owner::new();
static PLACEMENTS_OWNER: crate::cpuflow::locks::Owner = crate::cpuflow::locks::Owner::new();

/// Opt in to the entire #5496 scratch VRAM budget experiment.
pub(crate) fn perf_5496_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let enabled = std::env::var("LARP_PERF_5496").is_ok_and(|v| v.trim() == "1");
        tracing::info!(enabled, "scratch VRAM budget experiment (LARP_PERF_5496)");
        enabled
    })
}

/// The figures of this frame and the streamed textures' heaps' bytes at the
/// look that gave them; the system is asked at the first call of a frame
/// (and after [`HELD`] where none begins). `None`: the system reports none,
/// or no host is made yet (the frame line's telemetry asks too, and must
/// not make one).
fn look() -> (Option<Figures>, u64) {
    with_look(|figures, heaps| (figures, heaps))
}

/// Keep the snapshot stable while admitting a placement. A reservation must
/// not use old figures with the counters of a newer snapshot.
fn with_look<R>(read: impl FnOnce(Option<Figures>, u64) -> R) -> R {
    // Before the look is kept: a later caller with a host gets its own.
    let Some(host) = crate::host::host_if_initialized() else {
        return read(None, 0);
    };
    let experiment = perf_5496_enabled();
    let frame = crate::frame::current();
    let mut l = LOOK_OWNER.wait(crate::cpuflow::locks::Kind::Look)
        .acquired(LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
    if l.at.is_some_and(|at| l.frame == frame && at.elapsed() < HELD) {
        return read(l.figures, l.heaps);
    }
    if experiment {
        // Reset committed bytes before querying DXGI. In-flight allocations
        // survive the reset; one committing during the query is charged to
        // the new interval (conservatively, if DXGI already saw it).
        PLACEMENTS_OWNER.wait(crate::cpuflow::locks::Kind::Placements)
            .acquired(PLACEMENTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner)).refresh();
    }
    let asked = ASKED.load(Relaxed);
    l.figures = {
        let _span = crate::cpuflow::locks::Span::new(crate::cpuflow::locks::Kind::VideoMemory);
        host.video_memory().map(|[system, used, ..]| Figures {
            budget: if asked == 0 { system } else { system.min(asked) },
            system,
            used,
        })
    };
    l.heaps = {
        let _span = crate::cpuflow::locks::Span::new(crate::cpuflow::locks::Kind::Texheap);
        crate::texheap::bytes().map_or(0, |[heaps, _]| heaps)
    };
    PLACED_SINCE.store(0, Relaxed);
    (l.frame, l.at) = (frame, Some(Instant::now()));
    add(LOOKS, 1);
    if l.figures.is_some_and(|f| f.used > f.target()) {
        add(LOOKS_OVER, 1);
    }
    read(l.figures, l.heaps)
}

/// The card's memory as the layer goes by it this frame; `None`: the
/// system reports no figures.
pub(crate) fn figures() -> Option<Figures> {
    look().0
}

/// Last available sample for logging. Calling look here could refresh the
/// budget and reset the allocation counters just to produce a report.
pub(crate) fn last_figures() -> Option<Figures> {
    let wait = LOOK_OWNER.wait(crate::cpuflow::locks::Kind::Look);
    let value = wait.acquired(LOOK.try_lock().ok()?).figures;
    value
}

/// The texture detail the player asked for (`larp_game` `settings.rs`
/// `Target::TextureDetail`): how many levels below the title's choice every
/// streamed texture is asked for, 0 to 2. The title's own band choice is
/// replaced whole by one that takes this many bands off its answer
/// (`apps/larp` `hooks.rs` `stream_band`); the title then drops the
/// levels through its own jobs and sets its own views. Textures loaded
/// whole with their resource have no bands and keep every level.
static TEXTURE_DROP: AtomicU64 = AtomicU64::new(0);

/// Whether the title's band choice is the layer's (`stream_band` placed).
static TEXTURE_DROP_PLACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The player's texture detail: `levels` below the title's choice.
pub fn ask_texture_drop(levels: u32) {
    let levels = levels.min(MOST_TEXTURE_DROP);
    if TEXTURE_DROP.swap(u64::from(levels), Relaxed) != u64::from(levels) {
        tracing::info!("card memory: streamed textures {levels} levels below the title's choice");
    }
}

/// The most levels [`ask_texture_drop`] takes: the bands are four, and the
/// coarsest stays.
const MOST_TEXTURE_DROP: u32 = 2;

/// The levels below the title's choice; read at every band the title
/// chooses.
pub fn texture_drop() -> u32 {
    TEXTURE_DROP.load(Relaxed) as u32
}

/// The title's band choice is the layer's: [`ask_texture_drop`] reaches it.
pub fn texture_drop_placed() {
    TEXTURE_DROP_PLACED.store(true, Relaxed);
}

/// The texture detail's line for the menu: empty when it takes effect.
pub fn texture_drop_status() -> String {
    if TEXTURE_DROP_PLACED.load(Relaxed) {
        String::new()
    } else {
        larp_core::i18n::text("status.texture_drop_inactive").to_owned()
    }
}

/// Whether the streamed textures' heaps may grow by `bytes`: the use, with
/// what those heaps grew by since the frame's look, stays at or under the
/// target. With no figures, they may.
pub(crate) fn may_grow(bytes: u64) -> bool {
    let (Some(f), at_look) = look() else { return true };
    let grown = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps.saturating_sub(at_look));
    f.used + grown + bytes <= f.target()
}

/// Whether a copy of title memory of `bytes` may be made in the card's
/// memory instead of the PC's (`crate::shadow`): with it the use stays
/// under four fifths of the budget. Copies are made as the world loads,
/// before its textures and targets are on the card: the fifth is theirs.
/// With no figures, it may. What was allowed since the frame's look is
/// counted with the use: a load makes many copies between two looks.
pub(crate) fn may_place(bytes: u64) -> bool {
    if perf_5496_enabled() {
        return with_look(|figures, _| {
            let Some(f) = figures else { return true };
            let mut placed = PLACEMENTS_OWNER.wait(crate::cpuflow::locks::Kind::Placements)
                .acquired(PLACEMENTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
            // Share the same admission ledger with scratch reservations.
            placed.admit_committed(f.used, bytes, f.budget / 10 * 8)
        });
    }
    let Some(f) = figures() else { return true };
    let may = f.used + PLACED_SINCE.load(Relaxed) + bytes <= f.budget / 10 * 8;
    if may {
        PLACED_SINCE.fetch_add(bytes, Relaxed);
    }
    may
}

/// The experimental ledger separates allocations still in progress from
/// bytes admitted since the last DXGI snapshot. Always lock LOOK before
/// PLACEMENTS if both are needed. Neither guard completion nor rollback
/// acquires LOOK, and no allocation or driver query holds PLACEMENTS.
struct PlacementState {
    committed: u64,
    pending: u64,
}

impl PlacementState {
    const fn new() -> Self {
        Self { committed: 0, pending: 0 }
    }

    fn total(&self) -> u64 {
        self.committed.saturating_add(self.pending)
    }

    fn fits(&self, used: u64, bytes: u64, ceiling: u64) -> bool {
        used.saturating_add(self.total()).saturating_add(bytes) <= ceiling
    }

    fn admit_committed(&mut self, used: u64, bytes: u64, ceiling: u64) -> bool {
        if !self.fits(used, bytes, ceiling) {
            return false;
        }
        self.committed = self.committed.saturating_add(bytes);
        true
    }

    fn refresh(&mut self) {
        self.committed = 0;
    }
}

static PLACEMENTS: Mutex<PlacementState> = Mutex::new(PlacementState::new());

/// RAII reservation against the shared placement ledger that rolls back
/// pending bytes on drop unless [`PlacedGuard::commit`] is called. Prevents failed D3D12
/// allocations from leaving a phantom reservation or subtracting bytes
/// belonging to a newer reservation after a [`look`] reset.
pub(crate) struct PlacedGuard<'a> {
    placed: &'a Mutex<PlacementState>,
    bytes: u64,
}

impl PlacedGuard<'_> {
    /// Commits the reservation so dropping the guard retains the accounted bytes.
    pub(crate) fn commit(mut self) {
        if self.bytes > 0 {
            let mut placed = PLACEMENTS_OWNER.wait(crate::cpuflow::locks::Kind::Placements)
                .acquired(self.placed.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
            placed.pending -= self.bytes;
            placed.committed = placed.committed.saturating_add(self.bytes);
        }
        self.bytes = 0;
    }
}

impl Drop for PlacedGuard<'_> {
    fn drop(&mut self) {
        if self.bytes > 0 {
            let mut placed = PLACEMENTS_OWNER.wait(crate::cpuflow::locks::Kind::Placements)
                .acquired(self.placed.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
            placed.pending -= self.bytes;
        }
    }
}

/// Pure predicate for [`over_target`]: whether `figures` reports usage past
/// [`Figures::target`]. `false` when no figures are reported.
fn is_over_target(figures: Option<Figures>) -> bool {
    figures.is_some_and(|f| f.used > f.target())
}

/// Pure non-mutating check of whether `bytes` fits within
/// `figures.target() - margin` given the placement ledger.
#[cfg(test)]
fn fits_target(figures: Option<Figures>, placed: &PlacementState, bytes: u64, margin: u64) -> bool {
    let Some(f) = figures else { return true };
    let ceiling = f.target().saturating_sub(margin);
    placed.fits(f.used, bytes, ceiling)
}

/// Attempts to reserve `bytes` in the placement ledger within
/// `figures.target() - margin`. Returns `Some(PlacedGuard)` if admitted (which
/// automatically rolls back on drop unless committed), or `None` if denied.
fn reserve_under_target_in<'a>(
    figures: Option<Figures>,
    placed: &'a Mutex<PlacementState>,
    bytes: u64,
    margin: u64,
) -> Option<PlacedGuard<'a>> {
    let Some(f) = figures else {
        return Some(PlacedGuard { placed, bytes: 0 });
    };
    let ceiling = f.target().saturating_sub(margin);
    let mut state = PLACEMENTS_OWNER.wait(crate::cpuflow::locks::Kind::Placements)
        .acquired(placed.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
    if !state.fits(f.used, bytes, ceiling) {
        return None;
    }
    state.pending = state.pending.checked_add(bytes)?;
    Some(PlacedGuard { placed, bytes })
}

/// Reserves `bytes` for a transient card-resident buffer (`crate::host` list
/// scratch chunks) if card memory use stays within [`Figures::target`] with
/// `margin` bytes of hysteresis below it. Unlike [`may_place`] (80% of budget),
/// this keeps hot per-draw scratch buffers in card memory whenever VRAM has
/// headroom below target, only spilling to PC upload memory near/over target.
/// Call [`PlacedGuard::commit`] once the allocation succeeds; dropping the
/// guard rolls back the reservation on allocation failure.
pub(crate) fn reserve_under_target(bytes: u64, margin: u64) -> Option<PlacedGuard<'static>> {
    with_look(|figures, _| reserve_under_target_in(figures, &PLACEMENTS, bytes, margin))
}

/// Non-mutating check of whether `bytes` would currently be admitted by
/// [`reserve_under_target`].
#[cfg(test)]
pub(crate) fn would_fit_target(bytes: u64, margin: u64) -> bool {
    with_look(|figures, _| {
        let placed = PLACEMENTS_OWNER.wait(crate::cpuflow::locks::Kind::Placements)
            .acquired(PLACEMENTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
        fits_target(figures, &placed, bytes, margin)
    })
}

/// Forces the next [`figures`] call to re-query DXGI and [`ASKED`].
#[cfg(test)]
pub(crate) fn refresh_for_test() {
    LOOK_OWNER.wait(crate::cpuflow::locks::Kind::Look)
        .acquired(LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner)).at = None;
}

/// Whether the card's memory use is currently past [`Figures::target`].
/// `false` when the system reports no figures.
pub(crate) fn over_target() -> bool {
    is_over_target(figures())
}

/// Whether the host copies of the title's alias pool share memory as the
/// title's resources share pages (`crate::poolheap`): on a card whose
/// budget is under [`SHARE_UNDER`]. Sharing saves memory and nothing else,
/// so a card with room keeps a host copy of its own for each resource.
/// `LARP_ALIAS_SHARE=1` or `0` says it for the run, whatever the card.
pub(crate) fn share_pool() -> bool {
    static ASKED: std::sync::LazyLock<Option<bool>> =
        std::sync::LazyLock::new(|| match std::env::var("LARP_ALIAS_SHARE").as_deref() {
            Ok("1") => Some(true),
            Ok("0") => Some(false),
            _ => None,
        });
    // By the first figures there are, and then for the run: the budget
    // moves while the title runs, and a pool laid out is not taken apart.
    static BY_BUDGET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ASKED.unwrap_or_else(|| match BY_BUDGET.get() {
        Some(&share) => share,
        None => figures().is_some_and(|f| *BY_BUDGET.get_or_init(|| f.budget < SHARE_UNDER)),
    })
}

/// Whether the small host copies are packed into heaps they share
/// (`crate::copyheaps`): on an AMD card whose budget is under
/// [`SHARE_UNDER`], on Windows ([`packs_on`]), where a committed buffer of
/// 64 KiB takes 256 KiB. Packing saves memory and nothing else, so other
/// cards make each copy committed. `LARP_PACK_COPIES=1` or `0` says it for
/// the run, whatever the card.
pub(crate) fn pack_copies() -> bool {
    static ASKED: std::sync::LazyLock<Option<bool>> =
        std::sync::LazyLock::new(|| match std::env::var("LARP_PACK_COPIES").as_deref() {
            Ok("1") => Some(true),
            Ok("0") => Some(false),
            _ => None,
        });
    // By the first figures there are, and then for the run, as
    // [`share_pool`].
    static BY_CARD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ASKED.unwrap_or_else(|| match BY_CARD.get() {
        Some(&pack) => pack,
        None => figures().is_some_and(|f| {
            *BY_CARD.get_or_init(|| {
                packs_on(crate::host::host().is_some_and(|h| h.is_amd()), crate::host::on_wine(), f.budget)
            })
        }),
    })
}

/// [`pack_copies`]' rule by the card: an AMD card's, with a budget under
/// [`SHARE_UNDER`], on Windows' own driver. Under Wine the calls go to
/// vkd3d-proton, whose small committed buffers were not measured, so there
/// each copy stays committed (`LARP_PACK_COPIES=1` still packs them).
fn packs_on(amd: bool, wine: bool, budget: u64) -> bool {
    amd && !wine && budget < SHARE_UNDER
}

/// The budget under which the alias pool's host copies share memory
/// ([`share_pool`]): as a Series S, with a host copy each, the layer held
/// 9.4 to 9.7 GB on the card. (The system's budget is under the card's
/// size: a card of 10 GB has about 9.)
const SHARE_UNDER: u64 = 10 << 30;

/// Legacy path: the bytes [`may_place`] allowed since the last look at the system.
static PLACED_SINCE: AtomicU64 = AtomicU64::new(0);

// What was given up and what went past the target, since the last line.
const LOOKS: usize = 0;
const LOOKS_OVER: usize = 1;
/// Kept textures dropped for the target, and their bytes.
pub(crate) const KEPT_DROPPED: usize = 2;
pub(crate) const KEPT_DROPPED_BYTES: usize = 3;
/// Textures placed in a heap made past the target (no room in the heaps
/// there were), and textures larger than a heap, given one of their own.
pub(crate) const PAST_TARGET: usize = 4;
pub(crate) const OWN_HEAP: usize = 5;
/// Streamed textures placed; those of them placed on 4 KiB, and the bytes
/// that took less than the default alignment would have
/// (`crate::texheap`).
pub(crate) const PLACED: usize = 6;
pub(crate) const PLACED_SMALL: usize = 7;
pub(crate) const PLACED_SMALL_SAVED: usize = 8;
const COUNTS: usize = 9;

static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Counts `n` of `what` (one of the constants above).
pub(crate) fn add(what: usize, n: u64) {
    COUNT[what].fetch_add(n, Relaxed);
}

/// The budget's part of the account's line (`crate::hostmem` `line`), with
/// `kept` bytes of kept textures and the account `a`; the counts are since
/// the last call.
pub(crate) fn line(a: &crate::hostmem::Account, kept: u64) -> String {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].swap(0, Relaxed));
    let mb = |b: u64| b >> 20;
    let Some(f) = figures() else {
        return "; the card's budget: the system reports no figures, so nothing is bounded".to_owned();
    };
    let mut by = [0u64; CLASSES.len()];
    for (pool, bytes) in a.largest(crate::hostmem::Place::Card) {
        by[class(pool) as usize] += bytes;
    }
    // The kept textures are the streamed pool's cache; the heaps' free
    // space is nobody's.
    let kept = kept.min(by[Class::TitleDemand as usize]);
    by[Class::TitleDemand as usize] -= kept;
    by[Class::Cache as usize] += kept + a.free[crate::hostmem::Place::Card as usize];
    let named: u64 = by.iter().sum();
    by[Class::Required as usize] += f.used.saturating_sub(named);
    let classes = CLASSES.iter().map(|&(class, name)| format!("{name} {}", mb(by[class as usize]))).collect::<Vec<_>>().join(", ");
    let heaps = crate::texheap::blocks().map_or(String::new(), |[blocks, pooled, all]| {
        format!(
            "; the streamed textures' heaps: {blocks} blocks ({} MB pooled), {} MB in heaps of one texture",
            mb(pooled),
            mb(all.saturating_sub(pooled))
        )
    });
    let trim = crate::mips::cache_trim_status(f);
    format!(
        "; the card's budget: target {} of a budget of {}{}, the use {} it by {}; by class: {classes} (what no pool names \
         is with the required){heaps}; since the last line: {} of {} looks over the target, {} kept textures dropped for \
         it ({} MB), {} textures placed in a heap made past it, {} given a heap of their own; of {} streamed textures \
         placed {} on 4 KiB, {} MB less than at 64 KiB{trim}",
        mb(f.target()),
        mb(f.budget),
        if f.budget < f.system { " (--card-budget)" } else { "" },
        if f.used > f.target() { "over" } else { "under" },
        mb(f.used.abs_diff(f.target())),
        c[LOOKS_OVER],
        c[LOOKS],
        c[KEPT_DROPPED],
        mb(c[KEPT_DROPPED_BYTES]),
        c[PAST_TARGET],
        c[OWN_HEAP],
        c[PLACED],
        c[PLACED_SMALL],
        mb(c[PLACED_SMALL_SAVED]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_are_packed_only_on_an_amd_card_short_of_memory() {
        let gb = |n: u64| n << 30;
        // An 8 GB AMD card (a budget of about 6.5 to 7.4 GB): packed.
        assert!(packs_on(true, false, gb(6) + (512 << 20)));
        assert!(packs_on(true, false, gb(10) - 1));
        // A larger AMD card, and any other vendor's: as before.
        assert!(!packs_on(true, false, gb(10)));
        assert!(!packs_on(true, false, gb(15)));
        assert!(!packs_on(false, false, gb(6)));
        assert!(!packs_on(false, false, gb(23)));
    }

    #[test]
    fn copies_are_not_packed_by_default_under_wine() {
        let gb = |n: u64| n << 30;
        // The same 8 GB AMD card under vkd3d-proton: not measured there, so
        // as before.
        assert!(!packs_on(true, true, gb(6) + (512 << 20)));
        assert!(!packs_on(true, true, gb(10) - 1));
        assert!(!packs_on(false, true, gb(6)));
    }

    const MIB: u64 = 1 << 20;

    fn sample(budget_mb: u64, used_mb: u64) -> Figures {
        Figures { budget: budget_mb * MIB, system: budget_mb * MIB, used: used_mb * MIB }
    }

    fn total(placed: &Mutex<PlacementState>) -> u64 {
        placed.lock().unwrap().total()
    }

    #[test]
    fn reserve_under_target_admits_commits_denies_and_rolls_back() {
        let placed = Mutex::new(PlacementState::new());
        // No figures reported: admitted without charging `placed`.
        let g = reserve_under_target_in(None, &placed, 4 * MIB, 64 * MIB).expect("admitted without figures");
        assert_eq!(total(&placed), 0);
        g.commit();
        assert_eq!(total(&placed), 0);

        // Budget 8192 MiB -> target 7680 MiB -> ceiling with 64 MiB margin = 7616 MiB.
        let f = sample(8192, 7600);
        assert_eq!(f.target(), 7680 * MIB);

        // 12 MiB fits (7600 + 12 = 7612 <= 7616); committed reservation persists.
        let g1 = reserve_under_target_in(Some(f), &placed, 12 * MIB, 64 * MIB).expect("fits below ceiling");
        assert_eq!(total(&placed), 12 * MIB);
        g1.commit();
        assert_eq!(total(&placed), 12 * MIB);

        // Exact boundary: +4 MiB -> 7600 + 16 = 7616 == ceiling -> admitted.
        let g2 = reserve_under_target_in(Some(f), &placed, 4 * MIB, 64 * MIB).expect("fits at exact ceiling");
        assert_eq!(total(&placed), 16 * MIB);

        // 1 byte over ceiling while g2 is reserved -> denied, placed unchanged.
        assert!(reserve_under_target_in(Some(f), &placed, 1, 64 * MIB).is_none());
        assert_eq!(total(&placed), 16 * MIB);

        // Dropping g2 without commit rolls back its 4 MiB (failed allocation path).
        drop(g2);
        assert_eq!(total(&placed), 12 * MIB);
        assert!(fits_target(Some(f), &placed.lock().unwrap(), 4 * MIB, 64 * MIB));
    }

    #[test]
    fn refresh_preserves_pending_and_rollback_cannot_erase_newer_reservations() {
        let placed = Mutex::new(PlacementState::new());
        let f = sample(8192, 7600);
        reserve_under_target_in(Some(f), &placed, 4 * MIB, 64 * MIB).unwrap().commit();
        let old = reserve_under_target_in(Some(f), &placed, 8 * MIB, 64 * MIB).unwrap();
        let old_success = reserve_under_target_in(Some(f), &placed, 4 * MIB, 64 * MIB).unwrap();

        placed.lock().unwrap().refresh();
        assert_eq!(total(&placed), 12 * MIB);
        let newer = reserve_under_target_in(Some(f), &placed, 4 * MIB, 64 * MIB).unwrap();
        assert!(reserve_under_target_in(Some(f), &placed, 1, 64 * MIB).is_none());
        newer.commit();
        drop(old);
        assert_eq!(total(&placed), 8 * MIB);

        // A successful allocation crossing the refresh is charged until the
        // next refresh. Failure of an older allocation cannot erase it.
        old_success.commit();
        assert_eq!(placed.lock().unwrap().committed, 8 * MIB);
        assert_eq!(placed.lock().unwrap().pending, 0);
        placed.lock().unwrap().refresh();
        assert_eq!(total(&placed), 0);
    }

    #[test]
    fn reserve_under_target_handles_saturating_arithmetic() {
        let placed = Mutex::new(PlacementState::new());
        let f = sample(1024, 512);
        // Margin larger than target -> ceiling saturates to 0 -> denied.
        assert!(reserve_under_target_in(Some(f), &placed, 4 * MIB, u64::MAX).is_none());
        assert_eq!(total(&placed), 0);
        // Huge allocation bytes -> saturating add never wraps to pass check.
        assert!(reserve_under_target_in(Some(f), &placed, u64::MAX, 64 * MIB).is_none());
        assert_eq!(total(&placed), 0);
    }

    #[test]
    fn scratch_and_copy_admissions_share_the_same_budget() {
        let placed = Mutex::new(PlacementState::new());
        let f = sample(8192, 6500);
        let pending = reserve_under_target_in(Some(f), &placed, 40 * MIB, 64 * MIB).unwrap();
        let copy_ceiling = f.budget / 10 * 8;
        {
            let mut state = placed.lock().unwrap();
            assert!(state.admit_committed(f.used, 12 * MIB, copy_ceiling));
            assert!(!state.admit_committed(f.used, 2 * MIB, copy_ceiling));
        }
        drop(pending);
        assert_eq!(total(&placed), 12 * MIB);
        assert!(placed.lock().unwrap().admit_committed(f.used, 2 * MIB, copy_ceiling));
    }

    #[test]
    fn is_over_target_checks_strictly_past_target() {
        assert!(!is_over_target(None));
        let budget = 8192 * MIB;
        let target = Figures { budget, system: budget, used: 0 }.target();
        assert!(!is_over_target(Some(Figures { budget, system: budget, used: target - 1 })));
        assert!(!is_over_target(Some(Figures { budget, system: budget, used: target })));
        assert!(is_over_target(Some(Figures { budget, system: budget, used: target + 1 })));
    }
}
