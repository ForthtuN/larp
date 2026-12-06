from pathlib import Path

root = Path("crates/larp-gpu/src")
def edit(name, replacements):
    p = root / name
    s = p.read_text(encoding="utf-8")
    for old, new in replacements:
        old, new = old.replace("@BT@", chr(96)), new.replace("@BT@", chr(96))
        assert s.count(old) == 1, (name, old[:180], s.count(old))
        s = s.replace(old, new, 1)
    p.write_text(s, encoding="utf-8")

# Choose physical allocation by the actual cost of this reservation, not the
# first DXGI budget (which cannot predict later mandatory resource growth).
edit("cardmem.rs", [
    ('''/// Whether the host copies of the title's alias pool share memory as the
/// title's resources share pages (@BT@crate::poolheap@BT@): on a card whose
/// budget is under [@BT@SHARE_UNDER@BT@]. Sharing saves memory and nothing else,
/// so a card with room keeps a host copy of its own for each resource.
/// @BT@LARP_ALIAS_SHARE=1@BT@ or @BT@0@BT@ says it for the run, whatever the card.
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

/// The budget under which the alias pool's host copies share memory
/// ([@BT@share_pool@BT@]): as a Series S, with a host copy each, the layer held
/// 9.4 to 9.7 GB on the card. (The system's budget is under the card's
/// size: a card of 10 GB has about 9.)
const SHARE_UNDER: u64 = 10 << 30;''',
     '''/// Explicit diagnostic override; normally each reservation is planned
/// by @BT@poolheap@BT@ using the host's actual aligned allocation sizes.
pub(crate) fn pool_sharing_override() -> Option<bool> {
    static ASKED: std::sync::LazyLock<Option<bool>> =
        std::sync::LazyLock::new(|| match std::env::var("LARP_ALIAS_SHARE").as_deref() {
            Ok("1") => Some(true),
            Ok("0") => Some(false),
            _ => None,
        });
    *ASKED
}

/// Do not duplicate overlapping console resources simply because the first
/// DXGI budget looked large. A layout is immutable once resources use it;
/// compare the actual aligned heap bytes before allocating it.
pub(crate) fn share_pool_for_layout(own: u64, packed: u64, requested: Option<bool>) -> bool {
    requested.unwrap_or(packed < own)
}

#[cfg(test)]
mod alias_budget_tests {
    use super::share_pool_for_layout;

    #[test]
    fn use_real_allocation_cost_not_initial_adapter_budget() {
        assert!(share_pool_for_layout(3 << 30, 1 << 30, None));
        assert!(!share_pool_for_layout(1 << 30, 1 << 30, None));
        assert!(!share_pool_for_layout(1 << 30, 2 << 30, None));
        assert!(!share_pool_for_layout(3 << 30, 1 << 30, Some(false)));
        assert!(share_pool_for_layout(1 << 30, 1 << 30, Some(true)));
    }
}'''),
])
edit("poolheap.rs", [
    ('''    if !crate::cardmem::share_pool() {
        return None;
    }''', '''    let requested = crate::cardmem::pool_sharing_override();
    if requested == Some(false) {
        return None;
    }'''),
    ('''        match lay_out(&s.members, range, placement) {''',
     '''        match lay_out(&s.members, range, placement, requested) {'''),
    ('''            Err(Why::NoHeap) => {''',
     '''            Err(Why::NotWorth) => {
                // A considered reservation must not be replanned at every draw.
                s.refused.push((range.0, range.1, placement));
                return None;
            }
            Err(Why::NoHeap) => {'''),
    ('''enum Why {
    Busy,
    NoHeap,
}''', '''enum Why {
    Busy,
    NoHeap,
    NotWorth,
}'''),
    ('''fn lay_out(members: &BTreeMap<usize, Member>, range: (usize, usize), placement: u64) -> Result<Layout, Why> {''',
     '''fn lay_out(members: &BTreeMap<usize, Member>, range: (usize, usize), placement: u64, requested: Option<bool>) -> Result<Layout, Why> {'''),
    ('''    let mut heaps: Vec<ID3D12Heap> = Vec::new();
    let mut held = 0u64;
    for (n, there) in placed.iter().enumerate() {''',
     '''    let mut descs = Vec::new();
    for (n, there) in placed.iter().enumerate() {'''),
    ('''        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };''',
     '''        descs.push(desc);
    }
    let own: u64 = ones.iter().map(|o| o.size).sum();
    let planned: u64 = descs.iter().map(|d| d.SizeInBytes).sum();
    if !crate::cardmem::share_pool_for_layout(own, planned, requested) {
        tracing::info!(own_mb = own >> 20, packed_mb = planned >> 20,
            "alias pool: independent allocations cost no more than the packed layout");
        return Err(Why::NotWorth);
    }
    let mut heaps: Vec<ID3D12Heap> = Vec::new();
    let mut held = 0u64;
    for (n, desc) in descs.iter().enumerate() {
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        let made = unsafe { host.device.CreateHeap(desc, &mut heap) };'''),
    ('''    let own: u64 = ones.iter().map(|o| o.size).sum();
    COUNT[LAID_OUT].fetch_add(1, Relaxed);''',
     '''    tracing::info!(own_mb = own >> 20, packed_mb = held >> 20,
        saved_mb = own.saturating_sub(held) >> 20,
        automatic = requested.is_none(), "alias pool: allocation layout selected by actual heap cost");
    COUNT[LAID_OUT].fetch_add(1, Relaxed);'''),
])

# Only retired/reset CPU scratch is released. The title's descriptions and
# GPU-visible allocations are not changed.
p = root / "draw.rs"
s = p.read_text(encoding="utf-8")
def replace(old, new, n=1):
    global s
    old, new = old.replace("@BT@", chr(96)), new.replace("@BT@", chr(96))
    assert s.count(old) == n, (old[:120], s.count(old), n)
    s = s.replace(old, new)

replace("    persistent: Vec<Box<Built>>,", "    persistent: Vec<Option<Box<Built>>>,")
replace("self.persistent.iter_mut().for_each(|b| b.made = false);",
        "self.persistent.iter_mut().flatten().for_each(|b| b.made = false);\n        retire_table_cache(&mut self.table_slots, &mut self.persistent, &mut self.lent);")
replace("            lent: _,", "            lent,")
replace("persistent.iter_mut().for_each(|b| b.made = false);",
        "persistent.iter_mut().flatten().for_each(|b| b.made = false);\n        retire_table_cache(table_slots, persistent, lent);")
replace("self.persistent.resize_with(i + 1, Box::default);",
        "self.persistent.resize_with(i + 1, || None);")
replace("                &mut self.persistent[i]", "                self.persistent[i].get_or_insert_with(Box::default)")
replace("At::Persistent(i) => &self.persistent[i as usize],",
        'At::Persistent(i) => self.persistent[i as usize].as_deref().expect("built_mut made the table"),')

anchor = '''/// The counts a list's entries were walked under ([@BT@Built@BT@]):'''
replace(anchor, '''// The individual container reuse limit already used by the host is a
// combined idle limit here: hundreds of table vectors can otherwise keep
// their high-water capacity in every retired list. Only CPU scratch is
// released, after the descriptors have been retired or the list is reset.
static TABLE_CACHE_RECLAIMED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TABLE_CACHE_TRIMS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn table_vec_bytes<T>(v: &Vec<T>) -> usize {
    v.capacity().saturating_mul(std::mem::size_of::<T>())
}

impl Built {
    fn retained_bytes(&self) -> usize {
        table_vec_bytes(&self.entries)
            + table_vec_bytes(&self.owing)
            + table_vec_bytes(&self.at)
            + table_vec_bytes(&self.words)
            + table_vec_bytes(&self.bytes)
            + table_vec_bytes(&self.records)
            + table_vec_bytes(&self.before)
            + table_vec_bytes(&self.before_bytes)
            + table_vec_bytes(&self.found)
    }
}

fn trim_table_cache(
    slots: &mut [Vec<SlotTable>; 2],
    persistent: &mut Vec<Option<Box<Built>>>,
    lent: &mut Option<Box<Built>>,
    limit: usize,
) -> usize {
    let owned = |b: &Built| std::mem::size_of::<Built>() + b.retained_bytes();
    // Root-slot descriptions must survive tables_done. Their boxes stay,
    // but their scratch vectors may be dropped once made is false.
    let bytes = slots.iter().flatten().map(|s| s.built.retained_bytes()).sum::<usize>()
        + table_vec_bytes(persistent)
        + persistent.iter().flatten().map(|b| owned(b)).sum::<usize>()
        + lent.as_deref().map_or(0, owned);
    if bytes <= limit {
        return 0;
    }
    debug_assert!(slots.iter().flatten().all(|s| !s.built.made));
    debug_assert!(persistent.iter().flatten().all(|b| !b.made));
    for slot in slots.iter_mut().flatten() {
        *slot.built = Built::default();
    }
    *persistent = Vec::new();
    *lent = None;
    bytes
}

fn retire_table_cache(
    slots: &mut [Vec<SlotTable>; 2],
    persistent: &mut Vec<Option<Box<Built>>>,
    lent: &mut Option<Box<Built>>,
) {
    let reclaimed = trim_table_cache(slots, persistent, lent, crate::host::KEEP_BYTES);
    if reclaimed != 0 {
        use std::sync::atomic::Ordering::Relaxed;
        TABLE_CACHE_RECLAIMED.fetch_add(reclaimed as u64, Relaxed);
        TABLE_CACHE_TRIMS.fetch_add(1, Relaxed);
    }
}

pub(crate) fn table_cache_reclaimed() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (TABLE_CACHE_RECLAIMED.load(Relaxed), TABLE_CACHE_TRIMS.load(Relaxed))
}

#[cfg(test)]
mod retired_table_cache_tests {
    use super::*;

    #[test]
    fn over_limit_releases_cpu_scratch_preserving_root_description() {
        let mut slot = SlotTable::default();
        slot.table = 42;
        slot.built.records.reserve(8192);
        let mut slots = [vec![slot], Vec::new()];
        let mut persistent = vec![None, Some(Box::new(Built::default()))];
        persistent[1].as_mut().unwrap().words.reserve(32768);
        let mut lent = Some(Box::new(Built::default()));
        let bytes = trim_table_cache(&mut slots, &mut persistent, &mut lent, 1024);
        assert!(bytes >= 8192 * std::mem::size_of::<Option<[u64; 4]>>() + 32768 * 4);
        assert_eq!(slots[0][0].table, 42);
        assert_eq!(slots[0][0].built.records.capacity(), 0);
        assert!(persistent.is_empty());
        assert_eq!(persistent.capacity(), 0);
        assert!(lent.is_none());
    }

    #[test]
    fn small_cache_remains_reusable() {
        let mut slot = SlotTable::default();
        slot.built.words.reserve(16);
        let mut slots = [vec![slot], Vec::new()];
        let mut persistent = Vec::new();
        let mut lent = None;
        assert_eq!(trim_table_cache(&mut slots, &mut persistent, &mut lent, 4096), 0);
        assert!(slots[0][0].built.words.capacity() >= 16);
    }
}

/// The counts a list's entries were walked under ([@BT@Built@BT@]):''')
p.write_text(s, encoding="utf-8")

edit("hostmem.rs", [
    ('''    if requested { tracing::info!("{message}"); } else { tracing::debug!("{message}"); }''',
     '''    if requested {
        tracing::info!("{message}");
        let (bytes, trims) = crate::draw::table_cache_reclaimed();
        tracing::info!(reclaimed_mb = bytes >> 20, trims,
            "retired draw-table CPU scratch: cumulative release");
    } else { tracing::debug!("{message}"); }'''),
])
