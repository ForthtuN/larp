//! Device-free benchmark of the production free-list operations. The trace
//! models one upload heap, not D3D12 allocation, residency or host RAM.

use super::{Free, HEAP, STEP, piece_len};
use std::{hint::black_box, time::Instant};

const SLOTS: usize = 96;
const OPS: usize = 8192;

type Piece = (u64, u64);
type Trace = Vec<(usize, u64)>;

#[derive(Debug, PartialEq, Eq)]
struct Metrics {
    allocations: u64,
    allocation_bytes: u64,
    releases: u64,
    pressure_misses: u64,
    fragmented_misses: u64,
    peak_live_bytes: u64,
    final_free_bytes: u64,
}

fn trace() -> Trace {
    // Fixed seed and mixed sizes/lifetimes; the exact same requests are used
    // for both policies. Each request replaces the named live slot, if any.
    let mut state = 0x7d39_1234_9876_5432u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    (0..OPS)
        .map(|_| {
            let slot = (next() % SLOTS as u64) as usize;
            let size = next();
            let steps = match next() % 8 {
                0..=3 => 1 + size % 16,
                4..=6 => 17 + size % 48,
                _ => 65 + size % 192,
            };
            // Deliberately include unaligned sizes; use production rounding.
            (slot, steps * STEP - size % STEP)
        })
        .collect()
}

fn validate(free: &Free, live: &[Option<Piece>; SLOTS]) {
    // Independent alignment-unit occupancy oracle. Every unit must be covered
    // exactly once by a live allocation or a free range, with no gaps/overlap.
    let mut covered = [false; (HEAP / STEP) as usize];
    let mut mark = |at: u64, len: u64| {
        assert!(at.is_multiple_of(STEP) && len.is_multiple_of(STEP));
        assert!(len > 0 && at + len <= HEAP);
        for unit in &mut covered[(at / STEP) as usize..((at + len) / STEP) as usize] {
            assert!(!*unit, "overlapping range at {at}, len {len}");
            *unit = true;
        }
    };
    let mut free_bytes = 0;
    let mut previous_end = None;
    for (&at, &len) in &free.pieces {
        if let Some(end) = previous_end {
            assert!(end < at, "free ranges must be coalesced");
        }
        previous_end = Some(at + len);
        free_bytes += len;
        mark(at, len);
    }
    let mut live_bytes = 0;
    for &(at, len) in live.iter().flatten() {
        live_bytes += len;
        mark(at, len);
    }
    assert!(covered.iter().all(|&unit| unit));
    assert_eq!(free.bytes, free_bytes);
    assert_eq!(live_bytes + free_bytes, HEAP);
}

fn churn<const CHECK: bool>(trace: &[(usize, u64)], best_fit: bool) -> Metrics {
    let mut free = Free::first_taken(HEAP, 0);
    let mut live = [None; SLOTS];
    let mut cursor = 0;
    let mut m = Metrics {
        allocations: 0,
        allocation_bytes: 0,
        releases: 0,
        pressure_misses: 0,
        fragmented_misses: 0,
        peak_live_bytes: 0,
        final_free_bytes: 0,
    };
    for &(slot, size) in trace {
        if let Some((at, len)) = live[slot].take() {
            free.give_back(at, len);
            m.releases += 1;
        }
        let len = piece_len(size).expect("trace contains only placed sizes");
        let (at, n) = loop {
            if let Some(fit) = free.fit_policy(len, best_fit) {
                break fit;
            }
            m.pressure_misses += 1;
            m.fragmented_misses += u64::from(free.bytes >= len);
            // Same deterministic pressure rule in both arms: free one live
            // slot in rotating order, then retry. No extra heap is created.
            let (at, returned) = (0..SLOTS)
                .find_map(|_| {
                    let victim = cursor;
                    cursor = (cursor + 1) % SLOTS;
                    live[victim].take()
                })
                .expect("a completely free heap must fit the request");
            free.give_back(at, returned);
            m.releases += 1;
            if CHECK {
                validate(&free, &live);
            }
        };
        free.take(at, n, len);
        live[slot] = Some((at, len));
        m.allocations += 1;
        m.allocation_bytes += len;
        m.peak_live_bytes = m.peak_live_bytes.max(HEAP - free.bytes);
        if CHECK {
            validate(&free, &live);
        }
    }
    for slot in &mut live {
        if let Some((at, len)) = slot.take() {
            free.give_back(at, len);
            m.releases += 1;
        }
    }
    m.final_free_bytes = free.bytes;
    if CHECK {
        validate(&free, &live);
        assert_eq!(free.pieces.iter().collect::<Vec<_>>(), [(&0, &HEAP)]);
        assert!(free.empty(HEAP));
    }
    m
}

#[test]
#[ignore = "release-mode performance lab; synthetic free-list churn"]
fn perflab_heap() {
    let trace = trace();
    let requested_bytes = trace.iter().map(|&(_, size)| piece_len(size).unwrap()).sum::<u64>();
    let expected = [churn::<true>(&trace, false), churn::<true>(&trace, true)];
    for m in &expected {
        assert_eq!(m.allocations, OPS as u64);
        assert_eq!(m.releases, m.allocations);
        assert_eq!(m.allocation_bytes, requested_bytes);
        assert!(m.pressure_misses > 0 && m.fragmented_misses > 0);
        assert!(m.peak_live_bytes > HEAP / 2 && m.peak_live_bytes <= HEAP);
        assert_eq!(m.final_free_bytes, HEAP);
    }
    for arm in [false, true] {
        assert_eq!(black_box(churn::<false>(black_box(&trace), arm)), expected[arm as usize]);
    }
    let mut samples = [0; 2];
    // Eight ABBA blocks, sixteen measured samples per arm; correctness
    // comparisons and printing are outside the measured interval.
    for _ in 0..8 {
        for arm in [false, true, true, false] {
            let start = Instant::now();
            let m = black_box(churn::<false>(black_box(&trace), arm));
            let ns = start.elapsed().as_nanos();
            let index = arm as usize;
            assert_eq!(m, expected[index]);
            let label = if arm { "candidate" } else { "baseline" };
            println!(
                "PERFLAB {{\"case\":\"heap_free_list_churn\",\"arm\":\"{label}\",\"sample\":{},\"ns\":{ns},\"allocations\":{},\"allocation_bytes\":{},\"releases\":{},\"pressure_misses\":{},\"fragmented_misses\":{},\"peak_live_bytes\":{},\"capacity_bytes\":{HEAP},\"final_free_bytes\":{}}}",
                samples[index], m.allocations, m.allocation_bytes, m.releases,
                m.pressure_misses, m.fragmented_misses, m.peak_live_bytes, m.final_free_bytes,
            );
            samples[index] += 1;
        }
    }
}
