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
        let v29 = heap_v29();
        let on = upload_preparation_enabled(v29, std::env::var("LARP_HEAP_V28").ok().as_deref());
        tracing::info!(on, v29, "Heap V2.8 upload coordination experiment (LARP_HEAP_V28)");
        on
    })
}

/// V2.9 includes V2.8. Explicit opt-in; V2.8 remains the A/B control.
#[inline]
pub(crate) fn heap_v29() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = pr_5499_enabled(std::env::var("LARP_HEAP_V29").ok().as_deref());
        tracing::info!(on, "Heap V2.9 pressure handling (LARP_HEAP_V29)");
        on
    })
}

/// Optional V2.8 preparation of an upload backing heap on the ahead worker.
#[inline]
pub(crate) fn heap_v28_precreate() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // V2.9 baseline must not inherit speculative growth from a V2.8
        // launcher. Its guarded variant has a separate explicit opt-in.
        let var = if heap_v29() { "LARP_HEAP_V29_PRECREATE" } else { "LARP_HEAP_V28_PRECREATE" };
        let on = heap_v28() && pr_5499_enabled(std::env::var(var).ok().as_deref());
        tracing::info!(on, var, "optional backing-heap preparation");
        on
    })
}

/// A separate A/B switch for cold whole-heap reclamation, default on in V2.9.
#[inline]
pub(crate) fn heap_v29_trim() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heap_v29() && flag_on(std::env::var_os("LARP_HEAP_V29_TRIM").as_deref());
        tracing::info!(on, "Heap V2.9 cold heap trim (LARP_HEAP_V29_TRIM)");
        on
    })
}

/// Exact-equivalent search pruning. Separately switchable for A/B.
#[inline]
pub(crate) fn heap_v29_fast_fit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heap_v29() && flag_on(std::env::var_os("LARP_HEAP_V29_FAST_FIT").as_deref());
        tracing::info!(on, "Heap V2.9 pruned heap search (LARP_HEAP_V29_FAST_FIT)");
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
    fn heap_runtime_selection_matches_environment() {
        use super::{heap_v27, heap_v28, heap_v28_precreate, heap_v29, heap_v29_fast_fit, heap_v29_trim, pr_5499_enabled};
        let enabled = |name| pr_5499_enabled(std::env::var(name).ok().as_deref());
        let v29 = enabled("LARP_HEAP_V29");
        let v28 = v29 || enabled("LARP_HEAP_V28");
        let v27 = v28 || enabled("LARP_HEAP_V27");
        assert_eq!(heap_v29(), v29);
        assert_eq!(heap_v28(), v28);
        assert_eq!(heap_v27(), v27);
        assert_eq!(heap_v28_precreate(), v28 && enabled(if v29 { "LARP_HEAP_V29_PRECREATE" } else { "LARP_HEAP_V28_PRECREATE" }));
        assert_eq!(heap_v29_trim(), v29 && flag_on(std::env::var_os("LARP_HEAP_V29_TRIM").as_deref()));
        assert_eq!(heap_v29_fast_fit(), v29 && flag_on(std::env::var_os("LARP_HEAP_V29_FAST_FIT").as_deref()));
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
