//! Single-strength rumble with the PS5 build's motor curve.
//!
//! The title's pad manager holds two rumble emitters: one with a level per
//! motor and one with a single strength that it splits between the motors.
//! Both builds keep the first as it is. They split the single strength
//! differently: the Xbox build (`0x1441c5e30`, with `0x1443a2ba0`) uses a curve
//! for its own motors, the PS5 build (`sub_8B31570`) one for the DualSense's.
//! With strength `v` in [0, 1]:
//!
//! - PS5: below 0.1 only the small motor runs, at `5.8333 v + 0.41667`; from
//!   0.1 the large motor runs at `0.925 v + 0.075`, and from 0.9 the small
//!   motor also runs at full;
//! - Xbox: the small motor runs at `0.996 v + 0.004` (full from 0.9); from
//!   0.5 the large motor also runs, at `0.8 v + 0.2`.
//!
//! This replaces the Xbox emitter's table entry: it splits the strength as
//! the PS5 does and hands the result to the title's two-motor emitter
//! (`0x140c16170`), as the Xbox emitter does with its own split.

// Ported from Darner #276 (vann) and VIctory-xmem #367 (k-qno1).
// SPDX-License-Identifier: GPL-3.0-or-later

#[cfg(windows)]
use std::sync::atomic::{AtomicUsize, Ordering};

/// The single-strength emitter's table entry and the emitter in it.
#[cfg(windows)]
const SLOT: usize = 0x619_4e18;
#[cfg(windows)]
const SINGLE: usize = 0x41c_5e30;
/// The two-motor emitter and its object's table (as the Xbox emitter uses).
#[cfg(windows)]
const DUAL: usize = 0xc1_6170;
#[cfg(windows)]
const DUAL_TABLE: usize = 0x65b_4c68;

#[cfg(windows)]
type Dual = extern "system" fn(*mut u8, usize, usize);

#[cfg(windows)]
static BASE: AtomicUsize = AtomicUsize::new(0);

/// The PS5's split of strength `x`: (large motor, target 0; small motor,
/// target 1). Levels above 1 are full.
#[cfg(any(windows, test))]
fn split(x: f32) -> (f32, f32) {
    let v = if x.is_nan() || x < 0.0 {
        0.0
    } else {
        x.min(1.0)
    };
    if v == 0.0 {
        (0.0, 0.0)
    } else if v < 0.1 {
        (0.0, v * 5.833_333_5 + 0.416_666_7)
    } else if v < 0.9 {
        (v * 0.925 + 0.075, 0.0)
    } else {
        (v * 0.925 + 0.075, 1.0)
    }
}

#[cfg(windows)]
extern "system" fn single(this: *const u8, arg: usize, sink: usize) {
    if sink == 0 || this.is_null() {
        return;
    }
    let base = BASE.load(Ordering::Acquire);
    // SAFETY: `this` is the title's single-strength emitter object (strength
    // at +0x10, its id at +8, as the Xbox emitter reads them); the object
    // built here is what the Xbox emitter builds for the two-motor emitter.
    unsafe {
        let strength = std::ptr::read_unaligned(this.add(0x10) as *const f32);
        let (large, small) = split(strength);
        let mut dual = [0u8; 0x18];
        dual[..8].copy_from_slice(&(base + DUAL_TABLE).to_le_bytes());
        dual[8..12].copy_from_slice(&std::ptr::read_unaligned(this.add(8) as *const [u8; 4]));
        dual[0x10..0x14].copy_from_slice(&small.to_le_bytes());
        dual[0x14..0x18].copy_from_slice(&large.to_le_bytes());
        let emit: Dual = std::mem::transmute(base + DUAL);
        emit(dual.as_mut_ptr(), arg, sink);
    }
}

#[cfg(windows)]
fn supported(size: usize, known_build: bool) -> bool {
    known_build
        && [(SLOT, 8), (SINGLE, 1), (DUAL, 1), (DUAL_TABLE, 8)]
            .iter()
            .all(|(offset, len)| offset + len <= size)
}

/// Points the single-strength emitter's table entry at [`single`].
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and nothing of it runs yet.
#[cfg(windows)]
pub unsafe fn install(base: usize, size: usize, known_build: bool) {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    if !supported(size, known_build) || base.checked_add(size).is_none() {
        tracing::debug!("PS5 rumble curve: unsupported title image");
        return;
    }
    let at = (base + SLOT) as *mut usize;
    // SAFETY: inside the mapped image (checked above); nothing runs yet.
    unsafe {
        if *at != base + SINGLE {
            tracing::warn!(
                "PS5 rumble curve: not installed, the table entry is not the expected emitter (another build?)"
            );
            return;
        }
        let mut old = 0;
        if VirtualProtect(at as *const _, 8, PAGE_READWRITE, &mut old) == 0 {
            tracing::warn!("PS5 rumble curve: not installed, the table would not become writable");
            return;
        }
        BASE.store(base, Ordering::Release);
        *at = single as *const () as usize;
        VirtualProtect(at as *const _, 8, old, &mut old);
    }
    tracing::info!(
        "PS5 rumble curve: single-strength rumble is split between the motors as on the PS5"
    );
}

#[cfg(test)]
mod tests {
    use super::split;

    #[cfg(windows)]
    #[test]
    fn ps5_rumble_refuses_unknown_and_short_images() {
        use super::{DUAL_TABLE, supported};
        assert!(!supported(DUAL_TABLE + 8, false));
        assert!(!supported(DUAL_TABLE + 7, true));
        assert!(supported(DUAL_TABLE + 8, true));
    }

    #[test]
    fn ps5_split() {
        assert_eq!(split(0.0), (0.0, 0.0));
        assert_eq!(split(-1.0), (0.0, 0.0));
        assert_eq!(split(f32::NAN), (0.0, 0.0));
        assert_eq!(split(0.1).1, 0.0);
        assert_eq!(split(0.9).1, 1.0);
        let (l, s) = split(0.05);
        assert_eq!(l, 0.0);
        assert!((s - 0.708_333).abs() < 1e-4);
        let (l, s) = split(0.5);
        assert!((l - 0.5375).abs() < 1e-6);
        assert_eq!(s, 0.0);
        let (l, s) = split(2.0);
        assert!((l - 1.0).abs() < 1e-6);
        assert_eq!(s, 1.0);
    }
}
