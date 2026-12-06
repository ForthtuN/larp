# DualSense native HD haptics (Windows)

Independent port of Darner v2026.12.04.01, commit `9b288a707e4a0e0ced054d53d7da00178c9d0a59`, GPL-3.0-or-later. Original upstream credits are in `haptics.rs`.

The game's own PadHaptics mixer output is captured at 48 kHz and played on channels 3 and 4 of a wired DualSense's four-channel Windows audio endpoint. The speaker channels are silent. No game files are modified. Adaptive L2/R2 effects and RCAS are independent.

- `LARP_DS_HAPTICS`: auto (unset, native wired DualSense present at launch), `1` force enable (including USB hotplug), `0` disable. Restart required to change the hook.
- `LARP_HAPTICS_GAIN_DB`: default +8 dB, clamped to -24..+20 dB; `LARP_HAPTICS_LOG=1` enables mixer/level diagnostics.
- USB, one native DualSense/Edge only; enable its audio endpoint in Windows. Bluetooth and DS4 keep normal rumble. Unsupported format, ambiguous audio endpoints or playback loss keep/restore normal rumble. No Bluetooth HD haptics is claimed.
- While the verified WASAPI stream is active, the wired pad's compatible rumble flags are cleared, not its adaptive trigger flags. The HID writer notices mode changes and retries failed output; no changes to the graphics path.

## Carry forward

1. Start from the desired stable CNF tag; apply RCAS, the separate adaptive-trigger commits, then this HD-haptics commit. Check upstream for equivalent functionality before applying any of them.
2. Port is isolated in `crates/larp-hle/src/modules/gameinput/haptics.rs`, with one call in gameinput startup, WASAPI dependency/lock entry and a small HID report-mode integration in playstation.rs. CI runs its unit tests alongside the existing controller and RCAS tests.
3. Keep the existing known-title SHA-256 gate AND the exact mixer-prologue check. The supported title's audio RVAs and ABI must be verified for a new title hash; do not simply replace the fingerprint. The known build's output prologue was checked against the actual PE bytes.
4. Check Windows release and test jobs. Hardware acceptance remains: USB HD haptics during driving/footsteps, L2/R2 at the same time, no pad-speaker audio, disconnect/reconnect, fallback via Bluetooth, disabled setting and no unintended output on other sound devices. Watch the haptics logs for frames played and dropped.

No local builds are required. The Windows CI artifact stays EXE-only. This change does not change shader translation, rendering settings, or shader cache policy.

### SDL3

SDL3 touchpad clicks map to View on recognized PlayStation pads. For a single
DualSense with an unambiguous active HID output, SDL3 shares the native output
path while adaptive triggers or USB audio haptics are active. Other pads and
ambiguous setups keep SDL rumble. This scoped integration is inspired by
[wh1te-rgb’s PR #543](https://github.com/gamingwithhomie/larp/pull/543).
