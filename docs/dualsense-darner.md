# CNF DualSense port
Darners PS5 trigger decoder and vehicle throttle notch are ported from
[Darner v2026.12.04.01](https://git.gtahub.st/TrustNo1/Darner/releases/tag/v2026.12.04.01),
commit `9b288a707e4a0e0ced054d53d7da00178c9d0a59`, GPL-3.0-or-later.
See source headers for the original authorship and credits. CNF still uses
its own USB/Bluetooth reporting, controller detection and input configuration.
This port does not replace CNF rumble, change PS5 haptics, or touch RCAS.

- Use native DualSense with `LARP_DS_TRIGGERS=1` (the documented launcher default).
- `LARP_DS_VEHICLE_NOTCH=0` disables the R2 vehicle notch without turning off L2/R2 effects.
- `LARP_DS_EFFECTS_LOG=1` logs changes to the vehicle notch decision.
- The port requires CNF's original supported 1.0.2.1 title hash. The launcher
  refuses the new game effects hook for a different title, and the loader
  refuses the notch if its call site no longer matches. Neither writes the
  original game executable.

## Carry forward to a new CNF upstream tag
1. Reapply the RCAS commit(s), then the separate DualSense feature commit.
   The DualSense code lives primarily in `ps5_trigger.rs` and `vehicle_notch.rs`.
2. Check if CNF has picked up these features upstream before reapplying. Drop
   duplicate pieces rather than installing two effect handlers.
3. For a new CNF release on the same title binary, retain the hash and guards.
   For a different title binary, leave the hooks disabled until all layouts
   and call sites are verified; never bypass the guard by only changing the hash.
4. Run the Windows Release and Test jobs. In-game verification still needs
   a native DualSense: check gas resistance, that the notch drops correctly,
   that changing one trigger does not release the other, and USB/Bluetooth.

### Lightbar and legacy vibration

The DualSense lightbar follows the title by default with adaptive triggers enabled.
Use `LARP_DS_LIGHTBAR=game` to enable it independently, `off` for darkness,
or a fixed named/hex colour to override. The current colour is resent on reconnect
and retried on failed writes. DualShock 4 and Xbox light output are unchanged.

`LARP_DS_PS5_RUMBLE=1` selects the optional PS5 motor split for the title's
single-strength legacy vibration. Leave it unset for the existing behavior.
The split acts at the title level, so enable it only for a DualSense-only setup;
it does not change the USB PadHaptics waveform or resistance. The hook refuses
unknown title images or an emitter slot that does not match.

Based on [Darner #276](https://git.gtahub.st/TrustNo1/Darner/pulls/276)
(vann) and [VIctory-xmem #367](https://github.com/lobomfz/VIctory-xmem/pull/367).
