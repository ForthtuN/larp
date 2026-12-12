//! Windows query-path performance lab. No title assets or writes by the
//! emulator; the stream advances using real returned region bounds.
use super::*;
use std::{hint::black_box, time::Instant};
use windows_sys::Win32::System::Memory::{
    MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
};

const BIG: usize = 512 << 20;
const STREAM: usize = 8 << 20;
const HOT2: usize = 128 << 20;
const HOT2_SIZE: usize = 4 << 20;
const SMALL: usize = RESIDENT_ASK * PAGE as usize;

struct Reservation {
    base: *mut std::ffi::c_void,
    size: usize,
}

impl Reservation {
    fn new(size: usize) -> Self {
        // SAFETY: private reservation, with three trailing pages for protection tests.
        let base = unsafe {
            VirtualAlloc(std::ptr::null(), size + 3 * PAGE as usize, MEM_RESERVE, PAGE_NOACCESS)
        };
        assert!(!base.is_null());
        let this = Self { base, size };
        // SAFETY: commit only inside the reservation; untouched pages remain demand-zero.
        assert_eq!(unsafe { VirtualAlloc(base, size, MEM_COMMIT, PAGE_READWRITE) }, base);
        this
    }

    fn at(&self, offset: usize) -> u64 {
        self.base as u64 + offset as u64
    }

    fn end(&self) -> u64 {
        self.at(self.size)
    }

    fn touch(&self, offset: usize, len: usize) {
        assert!(offset + len <= self.size);
        // SAFETY: the specified range is private committed writable memory.
        unsafe { std::ptr::write_bytes(self.base.cast::<u8>().add(offset), 1, len) };
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        // SAFETY: release our original reservation once.
        unsafe { VirtualFree(self.base, 0, MEM_RELEASE); }
    }
}

#[derive(Clone, Copy)]
enum Mode {
    Original,
    Resident,
    // Experimental policy ONLY in this benchmark: the next address follows
    // a full live resident prefix. Ask VirtualQuery rather than another
    // resident query. Both paths retain the original protection and use limits.
    Adaptive,
}

fn reset() {
    REGIONS.with(|r| r.set(Regions::EMPTY));
    RUN.with(|r| r.set((0, 0, 0)));
}

fn answer(at: u64, mode: Mode) -> Option<u64> {
    writable_end_with(black_box(at), || match mode {
        Mode::Original => false,
        Mode::Resident => true,
        Mode::Adaptive => !RUN.with(|r| {
            let (start, end, uses) = r.get();
            uses > 0 && end == at && end - start == RESIDENT_ASK as u64 * PAGE
        }),
    })
}

#[derive(Clone, Copy)]
struct Request {
    at: u64,
    end: u64,
    // The address is known untouched; the full VirtualQuery bound is required.
    exact: bool,
}

impl Request {
    fn new(region: &Reservation, offset: usize, exact: bool) -> Self {
        Self { at: region.at(offset), end: region.end(), exact }
    }
}

#[derive(Default)]
struct Work {
    requests: u64,
    covered_bytes: u64,
    valid: u64,
}

fn fixed(requests: &[Request], cold: bool, mode: Mode) -> Work {
    let mut work = Work::default();
    for req in requests {
        if cold {
            reset();
        }
        let end = black_box(answer(req.at, mode));
        work.requests += 1;
        work.valid += u64::from(end.is_some_and(|e| {
            e >= req.at + LINE && e <= req.end && (!req.exact || e == req.end)
        }));
        work.covered_bytes += LINE;
    }
    work
}

fn stream(big: &Reservation, mode: Mode) -> Work {
    let mut work = Work::default();
    // Equal logical work, not equal query count: zero() consumes an entire
    // returned run before asking again. No pages are actually zeroed here.
    for _ in 0..8 {
        reset();
        let mut at = big.at(0);
        let limit = big.at(STREAM);
        while at < limit {
            let end = black_box(answer(at, mode)).expect("committed resident stream");
            assert!(end > at && end <= big.end() && end.is_multiple_of(PAGE));
            let next = end.min(limit);
            work.requests += 1;
            work.valid += 1;
            work.covered_bytes += next - at;
            at = next;
        }
    }
    work
}

fn run_case(case: &str, baseline: Mode, candidate: Mode, covered: u64, work: impl Fn(Mode) -> Work) {
    let run = |mode: Mode| {
        reset();
        let q = QUERIES.load(Relaxed);
        let a = RESIDENT_ANSWERS.load(Relaxed);
        let m = RESIDENT_MISSES.load(Relaxed);
        let start = Instant::now();
        let result = black_box(work(mode));
        let ns = start.elapsed().as_nanos().max(1);
        assert_eq!(result.requests, result.valid, "invalid answer in {case}");
        assert_eq!(result.covered_bytes, covered);
        (ns, result.requests, QUERIES.load(Relaxed) - q,
            RESIDENT_ANSWERS.load(Relaxed) - a, RESIDENT_MISSES.load(Relaxed) - m)
    };
    black_box(run(baseline));
    black_box(run(candidate));
    let mut samples = [0; 2];
    for _ in 0..4 {
        for arm in [0, 1, 1, 0] {
            let (ns, requests, virtual_queries, resident_answers, resident_misses) =
                run(if arm == 0 { baseline } else { candidate });
            let label = if arm == 0 { "baseline" } else { "candidate" };
            let committed = BIG + 5 * SMALL + 2 * PAGE as usize;
            let touched = STREAM + HOT2_SIZE + 5 * SMALL;
            println!(r#"PERFLAB {{"case":"{case}","arm":"{label}","sample":{},"ns":{ns},"requests":{requests},"virtual_queries":{virtual_queries},"resident_answers":{resident_answers},"resident_misses":{resident_misses},"fixture_bytes":{committed},"touched_bytes":{touched},"covered_bytes":{covered}}}"#, samples[arm]);
            samples[arm] += 1;
        }
    }
    reset();
}

#[test]
#[ignore = "Performance Lab: large sparse Windows reservation, release-mode"]
fn perflab_intel_mixed() {
    let big = Reservation::new(BIG);
    big.touch(0, STREAM);
    big.touch(HOT2, HOT2_SIZE);
    // More distinct regions than the four slots in the protection cache.
    let small: Vec<_> = (0..5).map(|_| {
        let r = Reservation::new(SMALL);
        r.touch(0, SMALL);
        r
    }).collect();
    // Read-only, guard, and reserved pages after the big writable region.
    for (i, protect) in [PAGE_READONLY, PAGE_READWRITE | PAGE_GUARD].into_iter().enumerate() {
        let at = big.end() + i as u64 * PAGE;
        // SAFETY: these two pages belong to our reservation's untouched tail.
        assert_eq!(unsafe { VirtualAlloc(at as *const _, PAGE as usize, MEM_COMMIT, protect) } as u64, at);
    }
    let untouched = 384 << 20;
    // Confirm real fallback and protection boundaries, with empty caches.
    for mode in [Mode::Original, Mode::Resident, Mode::Adaptive] {
        reset();
        assert_eq!(answer(big.at(untouched), mode), Some(big.end()));
        reset();
        for i in 0..3 {
            reset();
            assert_eq!(answer(big.end() + i * PAGE, mode), None);
        }
    }
    reset();
    assert!(resident_writable_end(big.at(0)).is_some());
    assert_eq!(resident_writable_end(big.at(untouched)), None);
    let mut cold = Vec::new();
    for i in 0..16 {
        cold.push(Request::new(&big, HOT2 + i * 31 * PAGE as usize, false));
        cold.push(Request::new(&big, untouched + i * 127 * PAGE as usize, true));
    }
    let mut mixed = Vec::new();
    for i in 0..32 {
        // Hot repeated requests, five small region switches, one untouched
        // request, then a short sequential scan crossing resident prefixes.
        for j in 0..16 {
            mixed.push(Request::new(&big, HOT2 + ((i + j) % 8) * PAGE as usize + 64, false));
        }
        for r in &small {
            for j in 0..4 {
                mixed.push(Request::new(r, j * PAGE as usize + 64, false));
            }
        }
        mixed.push(Request::new(&big, untouched + i * 127 * PAGE as usize, true));
        for j in 0..64 {
            mixed.push(Request::new(&big, (i * 64 + j) * PAGE as usize, false));
        }
    }
    run_case("intel_large_cold", Mode::Original, Mode::Resident, cold.len() as u64 * LINE,
        |m| fixed(&cold, true, m));
    run_case("intel_large_mixed", Mode::Original, Mode::Resident, mixed.len() as u64 * LINE,
        |m| fixed(&mixed, false, m));
    run_case("intel_large_stream", Mode::Original, Mode::Resident, 8 * STREAM as u64,
        |m| stream(&big, m));
    // Assess the possible sequential promotion separately from production.
    run_case("intel_large_stream_adaptive", Mode::Resident, Mode::Adaptive, 8 * STREAM as u64,
        |m| stream(&big, m));
    run_case("intel_large_mixed_adaptive", Mode::Resident, Mode::Adaptive, mixed.len() as u64 * LINE,
        |m| fixed(&mixed, false, m));
}
