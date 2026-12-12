//! Environment-variable feature flags for GPU CPU-overhead optimizations.
//! Existing optimizations default to ON; experiments with an explicit
//! opt-in are documented at their switch.

use std::sync::OnceLock;

#[inline]
pub(crate) fn env_bool(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = flag_on(std::env::var_os(var).as_deref());
        tracing::info!(on, "perf: {label} ({var})");
        on
    })
}

/// Whether a flag's value leaves its optimization on: unset, or anything but
/// `0` / `off`. The value is trimmed first: `set LARP_OPT_COPY_BATCH=0 ` in a
/// `.cmd` keeps the space, and the switch must still turn the path off.
fn flag_on(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off"))
}

#[inline]
pub(crate) fn fast_heap_tables() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_FAST_HEAP_TABLES", "fast heap table cache")
}

#[inline]
pub(crate) fn opt_copy_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_COPY_BATCH", "copy-upload batching & coalescing")
}

#[inline]
pub(crate) fn opt_view_mirror() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_VIEW_MIRROR", "descriptor view mirror fast path")
}

#[inline]
pub(crate) fn opt_list_reuse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_LIST_REUSE", "command-list reset/recycle fast path")
}

#[inline]
pub(crate) fn opt_release_held() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_RELEASE_HELD",
        "non-blocking release_held + bounded COM reaper",
    )
}

/// Whether to install the title's native fence wait detour on supported builds.
pub fn opt_fence_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_FENCE_WAIT", "title fence wait")
}

#[inline]
pub(crate) fn opt_skip_untouched_lists() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_SKIP_UNTOUCHED_LISTS",
        "skip submitting untouched title command lists",
    )
}

// Earlier custom buffer-heap and memory-retention policy experiments.
// Keep upstream RC4 policy when the switch is absent or off.
#[inline]
pub(crate) fn heap_tuning() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = pr_5499_enabled(std::env::var("LARP_HEAP_TUNING").ok().as_deref());
        tracing::info!(on, "custom heap tuning (LARP_HEAP_TUNING)");
        on
    })
}

/// V2.7 upload-heap churn experiment. Off preserves the V2.6 policy.
/// No shader, descriptor publication or GPU resource-lifetime changes.
#[inline]
pub(crate) fn heap_v27() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let v28 = heap_v28();
        let on = upload_preparation_enabled(v28, std::env::var("LARP_HEAP_V27").ok().as_deref());
        tracing::info!(on, v28, "heap upload preparation (V2.7 and later)");
        on
    })
}

fn upload_preparation_enabled(v28: bool, v27: Option<&str>) -> bool {
    v28 || pr_5499_enabled(v27)
}

/// V2.8 extends V2.7 with upload growth coordination and ahead recovery.
/// Explicit opt-in; selecting V2.8 includes all V2.7 paths.
#[inline]
pub(crate) fn heap_v28() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heap_v29() || pr_5499_enabled(std::env::var("LARP_HEAP_V28").ok().as_deref());
        tracing::info!(on, "Heap V2.8 upload coordination experiment (LARP_HEAP_V28)");
        on
    })
}

/// Corrected V2.9: V2.8 retention, precreation and worker semantics.
/// The only new active allocator policy is exact-equivalent search pruning.
#[inline]
pub(crate) fn heap_v29() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = pr_5499_enabled(std::env::var("LARP_HEAP_V29").ok().as_deref());
        tracing::info!(on, "Heap V2.9 corrected (LARP_HEAP_V29)");
        on
    })
}

#[inline]
pub(crate) fn heap_v29_fast_fit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heap_v29() && flag_on(std::env::var_os("LARP_HEAP_V29_FAST_FIT").as_deref());
        tracing::info!(on, "Heap V2.9 pruned heap search (LARP_HEAP_V29_FAST_FIT)");
        on
    })
}

/// Sampled, paired search measurements; independent of the selected allocator.
#[inline]
pub(crate) fn heap_search_diag() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = pr_5499_enabled(std::env::var("LARP_HEAP_SEARCH_DIAG").ok().as_deref());
        tracing::info!(on, "Heap paired search diagnostics (LARP_HEAP_SEARCH_DIAG)");
        on
    })
}

/// Independent experiments: never silently enable concurrent driver growth.
#[inline]
pub(crate) fn heap_priority_growth() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heap_v29() && pr_5499_enabled(std::env::var("LARP_HEAP_PRIORITY_GROWTH").ok().as_deref());
        tracing::info!(on, "Heap bounded priority growth (LARP_HEAP_PRIORITY_GROWTH)");
        on
    })
}

#[inline]
pub(crate) fn heap_split_pools() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heap_v29() && pr_5499_enabled(std::env::var("LARP_HEAP_SPLIT_POOLS").ok().as_deref());
        tracing::info!(on, "Heap independent pool locks (LARP_HEAP_SPLIT_POOLS)");
        on
    })
}

#[inline]
pub(crate) fn heap_lock_diag() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = pr_5499_enabled(std::env::var("LARP_HEAP_LOCK_DIAG").ok().as_deref());
        tracing::info!(on, "Heap lock attribution diagnostics (LARP_HEAP_LOCK_DIAG)");
        on
    })
}

#[inline]
pub(crate) fn heap_fast_exists() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heap_v29() && flag_on(std::env::var_os("LARP_HEAP_FAST_EXISTS").as_deref());
        tracing::info!(on, "Heap short-circuit existence check (LARP_HEAP_FAST_EXISTS)");
        on
    })
}

#[inline]
pub(crate) fn heap_arena_singleflight() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heap_v29() && heap_v27() && pr_5499_enabled(std::env::var("LARP_HEAP_ARENA_SINGLEFLIGHT").ok().as_deref());
        tracing::info!(on, "Heap texture arena singleflight (LARP_HEAP_ARENA_SINGLEFLIGHT)");
        on
    })
}

#[inline]
pub(crate) fn heap_arena_diag() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = pr_5499_enabled(std::env::var("LARP_HEAP_ARENA_DIAG").ok().as_deref());
        tracing::info!(on, "Heap texture arena diagnostics (LARP_HEAP_ARENA_DIAG)");
        on
    })
}

// V3 policies are independent opt-ins. V2.9 remains the default/reference
// when every new policy flag is off, even in a V3 executable.
macro_rules! heap_v30_flag {
    ($name:ident, $env:literal, $description:literal, $requires_v29:expr) => {
        #[inline]
        pub(crate) fn $name() -> bool {
            static ON: OnceLock<bool> = OnceLock::new();
            *ON.get_or_init(|| {
                let on = (!$requires_v29 || heap_v29())
                    && pr_5499_enabled(std::env::var($env).ok().as_deref());
                tracing::info!(on, $description);
                on
            })
        }
    };
}
heap_v30_flag!(heap_v30_heapfeed, "LARP_HEAP_V30_HEAPFEED", "Heap V3 heapfeed singleflight", true);
heap_v30_flag!(heap_v30_predict, "LARP_HEAP_V30_PREDICT", "Heap V3 predicted backing reserve", true);
heap_v30_flag!(heap_v30_adaptive, "LARP_HEAP_V30_ADAPTIVE", "Heap V3 adaptive reserve retention", true);
heap_v30_flag!(heap_v30_standby, "LARP_HEAP_V30_STANDBY", "Heap V3 adaptive standby", true);
heap_v30_flag!(heap_v30_diag, "LARP_HEAP_V30_DIAG", "Heap V3 source latency diagnostics", false);
heap_v30_flag!(heap_v30_trace, "LARP_HEAP_V30_TRACE", "Heap V3 bounded workload recording", false);

// V3.1 diagnostics and recording are independent opt-ins. The existing
// priority-growth switch remains independent of the recorder and diagnostics.
heap_v30_flag!(heap_v31_trace, "LARP_HEAP_V31_TRACE", "Heap V3.1 continuous bounded recording", false);
heap_v30_flag!(heap_v31_diag, "LARP_HEAP_V31_DIAG", "Heap V3.1 low-overhead diagnostics", false);
heap_v30_flag!(heap_v31_growth_diag, "LARP_HEAP_V31_GROWTH_DIAG", "Heap V3.1 growth concurrency diagnostics", false);
heap_v30_flag!(heap_v31_placement_diag, "LARP_HEAP_V31_PLACEMENT_DIAG", "Heap V3.1 native placement diagnostics", false);

/// Optional V2.8 preparation of an upload backing heap on the ahead worker.
#[inline]
pub(crate) fn heap_v28_precreate() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heap_v28() && pr_5499_enabled(std::env::var("LARP_HEAP_V28_PRECREATE").ok().as_deref());
        tracing::info!(on, "Heap V2.8 optional backing-heap preparation (LARP_HEAP_V28_PRECREATE)");
        on
    })
}

/// Record the title's existing measured intervals in bounded log batches.
#[inline]
pub(crate) fn frame_times() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| pr_5499_enabled(std::env::var("LARP_FRAME_TIMES").ok().as_deref()))
}

/// Isolated #5499 zero-copy sharpening (Forgejo 8b5790f); no O3 or MVFG changes.
#[inline]
pub(crate) fn pr_5499() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = pr_5499_enabled(std::env::var("LARP_PERF_5499").ok().as_deref());
        tracing::info!(on, "perf: #5499 isolated zero-copy sharpening (LARP_PERF_5499), upstream 8b5790f");
        on
    })
}

fn pr_5499_enabled(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    })
}

#[cfg(test)]
mod tests {
    use super::flag_on;
    use std::ffi::OsStr;

    #[test]
    fn heap_version_selection_is_cumulative() {
        use super::upload_preparation_enabled;
        assert!(!upload_preparation_enabled(false, None));
        assert!(!upload_preparation_enabled(false, Some("0")));
        assert!(upload_preparation_enabled(false, Some("1")));
        assert!(upload_preparation_enabled(true, None));
        assert!(upload_preparation_enabled(true, Some("0")));
        assert!(upload_preparation_enabled(true, Some("1")));
    }

    #[test]
    fn corrected_heap_runtime_selection_matches_environment() {
        use super::{heap_v27, heap_v28, heap_v28_precreate, heap_v29, heap_v29_fast_fit, heap_search_diag, pr_5499_enabled};
        let enabled = |name| pr_5499_enabled(std::env::var(name).ok().as_deref());
        let v29 = enabled("LARP_HEAP_V29");
        let v28 = v29 || enabled("LARP_HEAP_V28");
        assert_eq!(heap_v29(), v29);
        assert_eq!(heap_v28(), v28);
        assert_eq!(heap_v27(), v28 || enabled("LARP_HEAP_V27"));
        assert_eq!(heap_v28_precreate(), v28 && enabled("LARP_HEAP_V28_PRECREATE"));
        assert_eq!(heap_v29_fast_fit(), v29 && flag_on(std::env::var_os("LARP_HEAP_V29_FAST_FIT").as_deref()));
        assert_eq!(heap_search_diag(), enabled("LARP_HEAP_SEARCH_DIAG"));
        assert_eq!(super::heap_priority_growth(), v29 && enabled("LARP_HEAP_PRIORITY_GROWTH"));
        assert_eq!(super::heap_split_pools(), v29 && enabled("LARP_HEAP_SPLIT_POOLS"));
        assert_eq!(super::heap_lock_diag(), enabled("LARP_HEAP_LOCK_DIAG"));
        assert_eq!(super::heap_fast_exists(), v29 && flag_on(std::env::var_os("LARP_HEAP_FAST_EXISTS").as_deref()));
        assert_eq!(super::heap_arena_singleflight(), v29 && enabled("LARP_HEAP_ARENA_SINGLEFLIGHT"));
        assert_eq!(super::heap_arena_diag(), enabled("LARP_HEAP_ARENA_DIAG"));
        assert_eq!(super::heap_v30_heapfeed(), v29 && enabled("LARP_HEAP_V30_HEAPFEED"));
        assert_eq!(super::heap_v30_predict(), v29 && enabled("LARP_HEAP_V30_PREDICT"));
        assert_eq!(super::heap_v30_adaptive(), v29 && enabled("LARP_HEAP_V30_ADAPTIVE"));
        assert_eq!(super::heap_v30_standby(), v29 && enabled("LARP_HEAP_V30_STANDBY"));
        assert_eq!(super::heap_v30_diag(), enabled("LARP_HEAP_V30_DIAG"));
        assert_eq!(super::heap_v30_trace(), enabled("LARP_HEAP_V30_TRACE"));
        assert_eq!(super::heap_v31_trace(), enabled("LARP_HEAP_V31_TRACE"));
        assert_eq!(super::heap_v31_diag(), enabled("LARP_HEAP_V31_DIAG"));
        assert_eq!(super::heap_v31_growth_diag(), enabled("LARP_HEAP_V31_GROWTH_DIAG"));
        assert_eq!(super::heap_v31_placement_diag(), enabled("LARP_HEAP_V31_PLACEMENT_DIAG"));
    }

    // Run in a fresh process per configuration: flags are OnceLock-cached.
    // Release-mode timing is informational, not a threshold on shared CI CPUs.
    #[test]
    #[ignore = "CI-only diagnostic overhead measurement"]
    fn heap_v31_scope_overhead() {
        use crate::heaps::trace::{Scope, Source};
        use std::{hint::black_box, time::Instant};
        assert!(!super::heap_v30_trace() && !super::heap_v31_trace());
        let run = |n: u64| {
            for i in 0..n {
                let mut scope = Scope::new(Source::HeapfeedLogical, black_box(64 + (i & 255)));
                black_box(&mut scope).success();
            }
        };
        let count = 500_000u64;
        for workers in [1u64, 4] {
            std::thread::scope(|s| {
                for _ in 0..workers { s.spawn(|| run(10_000)); }
            });
            for repeat in 0..3 {
                let start = Instant::now();
                std::thread::scope(|s| {
                    for _ in 0..workers { s.spawn(|| run(count)); }
                });
                let elapsed = start.elapsed().as_nanos();
                println!("heap_scope_overhead v30_diag={} v31_diag={} workers={workers} repeat={repeat} requests={} elapsed_ns={elapsed} ns_per_request={:.2}",
                    super::heap_v30_diag(), super::heap_v31_diag(), count * workers,
                    elapsed as f64 / (count * workers) as f64);
            }
        }
    }

    // Cross-language fixture: the real Rust writer records a live heap cut,
    // then a later segment frees that cut using its restored physical state.
    // The CI step validates both files with the Python reader.
    #[test]
    #[ignore = "CI-only real writer fixture"]
    fn heap_v31_writer_fixture() {
        use crate::heaps::trace::{self, Event, Scope, Source};
        use std::{io::{Read, Seek, SeekFrom}, path::PathBuf, time::{Duration, Instant}};
        assert!(super::heap_v31_trace() && !super::heap_v30_trace());
        let base = std::env::var_os("LARP_HEAP_TRACE_PATH").expect("CI trace path");
        let path = |suffix: &str| { let mut p = base.clone(); p.push(suffix); PathBuf::from(p) };
        let wait_sealed = |suffix: &str| {
            let deadline = Instant::now() + Duration::from_secs(15);
            loop {
                assert!(!path(".loss.htr").exists(), "writer reported lost events");
                if let Ok(mut f) = std::fs::File::open(path(suffix)) {
                    let mut tail = [0u8;56];
                    if f.seek(SeekFrom::End(-56)).is_ok() && f.read_exact(&mut tail).is_ok() && tail[12] == 255 { break; }
                }
                assert!(Instant::now() < deadline, "no sealed {suffix} from actual writer");
                std::thread::sleep(Duration::from_millis(25));
            }
        };
        let heap = 1u64 << 32;
        let len = 64 * 1024;
        let mut first = Scope::with_flags(Source::Physical, len, 1 | (1 << 8));
        let parent = trace::current_id();
        assert_ne!(parent, 0);
        trace::event(Event::HeapInstall, heap, 128 * 1024 * 1024, 1, 0, 0);
        trace::event(Event::Alloc, heap, 0, len, parent, 1);
        first.success();
        wait_sealed(".initial.htr");

        trace::event(Event::Free, heap, 0, len, 0, 0);
        trace::event(Event::HeapRemove, heap, 1, 0, 0, 0);
        let batch = |n: u64| {
            for _ in 0..n {
                let mut scope = Scope::new(Source::HeapfeedLogical, 96);
                let parent = trace::current_id();
                let cut = trace::id();
                trace::event(Event::LogicalCut, parent, cut, 0, 96, 6);
                trace::event(Event::LogicalCutEnd, cut, 1, 0, 0, 0);
                scope.success();
            }
        };
        std::thread::scope(|s| { for _ in 0..4 { s.spawn(|| batch(1000)); } });
        wait_sealed(".recent-0.htr");
        println!("real writer generated initial and restored-state segments");

        // Informational throughput stress; shared runner speed is not an FPS
        // guarantee. Record any loss separately from the functional fixture.
        let began = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    let start = Instant::now();
                    for i in 1..=50 {
                        batch(1000);
                        let deadline = start + Duration::from_millis(i * 20);
                        std::thread::sleep(deadline.saturating_duration_since(Instant::now()));
                    }
                });
            }
        });
        std::thread::sleep(Duration::from_millis(500));
        println!("heap_writer_stress logical_requests=200000 wall_ms={} loss_file={} (informational)",
            began.elapsed().as_millis(), path(".loss.htr").exists());
    }

    #[test]
    fn pr_5499_is_opt_in() {
        use super::pr_5499_enabled;
        assert!(!pr_5499_enabled(None));
        for value in ["", "0", "off", "false", "invalid"] {
            assert!(!pr_5499_enabled(Some(value)));
        }
        for value in ["1", "on", "TRUE", " 1 "] {
            assert!(pr_5499_enabled(Some(value)));
        }
    }

    #[test]
    fn unset_or_other_values_leave_the_optimization_on() {
        assert!(flag_on(None));
        assert!(flag_on(Some(OsStr::new("1"))));
        assert!(flag_on(Some(OsStr::new("on"))));
        assert!(flag_on(Some(OsStr::new(""))));
    }

    #[test]
    fn zero_or_off_turn_it_off_even_with_spaces() {
        for v in ["0", "off", "OFF", "Off", "0 ", " 0", "off ", "\t0\r\n"] {
            assert!(
                !flag_on(Some(OsStr::new(v))),
                "{v:?} should turn the flag off"
            );
        }
    }
}
