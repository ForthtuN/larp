//! Stream a single run directly when the input already proves its order and disjointness.

/// Destination and source identity, byte offsets, length and accounting class.
pub(super) type Info = (usize, usize, u64, u64, u64, usize);

pub(super) enum Runs {
    Direct(usize),
    Indexed(Vec<Vec<usize>>),
}

// If already in emission order and disjoint, the input itself is the sole run.
// The destination offset must still increase across source changes.
fn linear(n: usize, info: &impl Fn(usize) -> Info) -> bool {
    let mut prev = None;
    for i in 0..n {
        let (dst, src, at, _, len, _) = info(i);
        let Some(end) = at.checked_add(len) else {
            return false;
        };
        if len == 0 || prev.is_some_and(|(d, s, e)| dst < d || (dst == d && (src < s || at < e))) {
            return false;
        }
        prev = Some((dst, src, end));
    }
    n != 0
}

pub(super) fn prepare(
    n: usize,
    info: impl Fn(usize) -> Info,
    fallback: impl FnOnce() -> Vec<Vec<usize>>,
) -> Runs {
    if linear(n, &info) {
        Runs::Direct(n)
    } else {
        Runs::Indexed(fallback())
    }
}

impl Runs {
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Direct(_) => 1,
            Self::Indexed(r) => r.len(),
        }
    }
    pub(super) fn emit(
        &mut self,
        k: usize,
        info: impl Fn(usize) -> Info,
        batch: bool,
        copy: impl FnMut(usize, u64),
    ) {
        match self {
            Self::Direct(n) => send(0..*n, info, batch, copy),
            Self::Indexed(r) => emit(&mut r[k], info, batch, copy),
        }
    }
}

fn emit(
    run: &mut [usize],
    info: impl Fn(usize) -> Info,
    batch: bool,
    copy: impl FnMut(usize, u64),
) {
    if batch && run.len() > 2 {
        run.sort_unstable_by_key(|&i| {
            let c = info(i);
            (c.0, c.1, c.2)
        });
    }
    send(run.iter().copied(), info, batch, copy);
}

// Fold adjacent source and destination spans only within the same barrier
// interval and accounting class. Never read the next descriptor twice.
fn send(
    indices: impl Iterator<Item = usize>,
    info: impl Fn(usize) -> Info,
    batch: bool,
    mut copy: impl FnMut(usize, u64),
) {
    if !batch {
        for i in indices {
            copy(i, info(i).4)
        }
        return;
    }
    let mut it = indices;
    let Some(mut first) = it.next() else { return };
    let mut current = info(first);
    for i in it {
        let next = info(i);
        let (dst, src, at, off, len, class) = current;
        if (dst, src, class) == (next.0, next.1, next.5)
            && at.checked_add(len) == Some(next.2)
            && off.checked_add(len) == Some(next.3)
            && let Some(total) = len.checked_add(next.4)
        {
            current.4 = total;
        } else {
            copy(first, len);
            first = i;
            current = next;
        }
    }
    copy(first, current.4);
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sequence(v: &[Info], fast: bool, batch: bool) -> Vec<Vec<(usize, u64)>> {
        let fallback = || super::super::copy_runs_core(v.len(), |i| (v[i].0, v[i].2, v[i].4));
        let mut p = if fast {
            prepare(v.len(), |i| v[i], fallback)
        } else {
            Runs::Indexed(fallback())
        };
        (0..p.len())
            .map(|k| {
                let mut ops = vec![];
                p.emit(k, |i| v[i], batch, |i, n| ops.push((i, n)));
                ops
            })
            .collect()
    }

    #[test]
    fn direct_only_for_disjoint_writes_in_emission_order() {
        let mut v = vec![
            (1, 1, 0, 0, 4, 0),
            (1, 1, 4, 4, 4, 0),
            (1, 1, 8, 8, 4, 1),
            (2, 1, 0, 0, 4, 0),
        ];
        assert!(linear(v.len(), &|i| v[i]));
        assert_eq!(sequence(&v, true, true), [vec![(0, 8), (2, 4), (3, 4)]]);
        assert_eq!(sequence(&v, true, false), sequence(&v, false, false));
        for bad in [
            (1, 1, 3, 4, 4, 0),
            (1, 0, 4, 4, 4, 0),
            (0, 1, 4, 4, 4, 0),
            (1, 1, 4, 4, 0, 0),
            (1, 1, u64::MAX, 4, 4, 0),
        ] {
            v[1] = bad;
            assert!(!linear(v.len(), &|i| v[i]));
        }
        assert_eq!(prepare(0, |_| unreachable!(), Vec::new).len(), 0);
    }

    #[test]
    fn direct_and_indexed_emission_agree() {
        let mut seed = 391u64;
        for trial in 0..1200 {
            let mut v = vec![];
            for i in 0..trial % 97 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let d = (seed >> 60) as usize % 3;
                let pos = match trial % 4 {
                    0 => i * 8,
                    1 => ((seed >> 30) % 4) * 7,
                    2 => 0,
                    _ => (seed >> 31) % 48,
                };
                let len = if trial % 4 == 3 { 1 + seed % 20 } else { 7 };
                v.push((d, 2, pos, i * 32, len, i as usize % 2));
            }
            for batch in [false, true] {
                assert_eq!(sequence(&v, true, batch), sequence(&v, false, batch));
            }
        }
    }

    #[test]
    fn direct_emission_preserves_order_and_source_gaps() {
        let mut v = Vec::new();
        for i in 0..512u64 {
            v.push((
                (i / 128) as usize,
                (i / 32) as usize,
                i * 4,
                i * 4 + i / 7,
                4,
                (i / 9) as usize % 2,
            ));
        }
        assert!(linear(v.len(), &|i| v[i]));
        for batch in [false, true] {
            assert_eq!(sequence(&v, true, batch), sequence(&v, false, batch));
        }
        // A source change does not allow overlap in the same destination.
        v[32].2 = v[31].2;
        assert!(!linear(v.len(), &|i| v[i]));
    }

    // Measure real planning and CPU emission helpers without D3D12 objects.
    // "legacy" forces the indexed planner; "flag" follows the current
    // production prepare() path in both arms (only its fallback differs).
    fn lab_plan(v: &[Info], candidate: bool, flag_only: bool) -> Runs {
        let fallback = || {
            super::super::copy_runs(v.len(), |i| (v[i].0, v[i].2, v[i].4), candidate)
        };
        if candidate || flag_only {
            prepare(v.len(), |i| v[i], fallback)
        } else {
            Runs::Indexed(fallback())
        }
    }

    fn lab_fixture(n: usize, kind: &str) -> Vec<Info> {
        let mut v: Vec<_> = (0..n)
            .map(|i| {
                let (dst, slot) = if kind == "disjoint" {
                    (i % 32, i / 32)
                } else {
                    (i / 200, i % 200)
                };
                let at = if kind == "overlap" {
                    // Isolated partial-overlap pairs, including some fully
                    // overwritten spans; gaps separate each pair.
                    (slot / 2 * 128 + (slot % 2) * if slot / 2 % 4 == 0 { 0 } else { 16 }) as u64
                } else {
                    (slot * if kind == "disjoint" { 64 } else { 32 }) as u64
                };
                let src = dst * 4 + slot / 50;
                let off = (slot * 32) as u64;
                (dst, src, at, off, 32, (slot / 25) % 4)
            })
            .collect();
        if kind == "shuffled" {
            let mut seed = 391u64;
            for i in (1..v.len()).rev() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                v.swap(i, ((seed >> 32) as usize) % (i + 1));
            }
        }
        v
    }

    fn lab_reference(v: &[Info], candidate: bool, flag_only: bool) -> (Vec<Vec<(usize, u64)>>, usize) {
        let mut plan = lab_plan(v, candidate, flag_only);
        // Heap capacity of the returned plan only: excludes TLS planner
        // scratch, input, and test-only output capture.
        let scratch = match &plan {
            Runs::Direct(_) => 0,
            Runs::Indexed(runs) => {
                runs.capacity() * std::mem::size_of::<Vec<usize>>()
                    + runs.iter().map(|r| r.capacity() * std::mem::size_of::<usize>()).sum::<usize>()
            }
        };
        let emitted = (0..plan.len())
            .map(|k| {
                let mut ops = Vec::new();
                plan.emit(k, |i| v[i], true, |i, n| ops.push((i, n)));
                ops
            })
            .collect();
        (emitted, scratch)
    }

    fn lab_emit(v: &[Info], candidate: bool, flag_only: bool) -> (usize, u64) {
        use std::hint::black_box;
        let v = black_box(v);
        let mut plan = lab_plan(v, candidate, flag_only);
        let mut copies = 0;
        let mut bytes = 0;
        for k in 0..plan.len() {
            plan.emit(k, |i| v[i], true, |i, n| {
                black_box((v[i], n));
                copies += 1;
                bytes += n;
            });
        }
        black_box((copies, bytes))
    }

    #[test]
    #[ignore = "CPU performance lab: release build, --ignored --nocapture"]
    fn perflab_copy() {
        use std::hint::black_box;
        use std::time::Instant;

        assert!(!cfg!(debug_assertions), "run perflab_copy in release mode");
        const ITERS: usize = 8;
        for n in [6_000, 13_400] {
            for kind in ["sorted", "shuffled", "disjoint", "overlap"] {
                let v = lab_fixture(n, kind);
                assert_eq!(linear(v.len(), &|i| v[i]), kind == "sorted");
                for flag_only in [false, true] {
                    let case = format!("copy_{}_{kind}_{n}", if flag_only { "flag" } else { "legacy" });
                    let (baseline, baseline_scratch) = lab_reference(&v, false, flag_only);
                    let (candidate, candidate_scratch) = lab_reference(&v, true, flag_only);
                    // Includes exact original indices, merged lengths, order,
                    // accounting classes (via indices) and run boundaries.
                    assert_eq!(baseline, candidate, "{case}");
                    let copies = baseline.iter().map(Vec::len).sum::<usize>();
                    let bytes = baseline.iter().flatten().map(|&(_, len)| len).sum::<u64>();
                    assert!(copies > 0 && bytes > 0);
                    for fast in [false, true, true, false] {
                        assert_eq!(lab_emit(&v, fast, flag_only), (copies, bytes));
                    }
                    for round in 0..8 {
                        for (slot, fast) in [false, true, true, false].into_iter().enumerate() {
                            let t0 = Instant::now();
                            let mut total = (0, 0);
                            for _ in 0..ITERS {
                                let (c, b) = lab_emit(&v, fast, flag_only);
                                total.0 += c;
                                total.1 += b;
                            }
                            let ns = t0.elapsed().as_nanos();
                            assert_eq!(black_box(total), (copies * ITERS, bytes * ITERS as u64));
                            let arm = if fast { "candidate" } else { "baseline" };
                            let sample = round * 2 + slot / 2;
                            let scratch = if fast { candidate_scratch } else { baseline_scratch };
                            println!(
                                "PERFLAB {{\"case\":\"{case}\",\"arm\":\"{arm}\",\"sample\":{sample},\"ns\":{ns},\"copies\":{},\"bytes\":{},\"scratch_bytes\":{scratch}}}",
                                total.0, total.1
                            );
                        }
                    }
                }
            }
        }
    }
}
