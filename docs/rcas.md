# CNF: optional RCAS after DLSS

Use this update with the matching upstream CNF installation. Back up
`Larp/bin/larp.exe` and replace it with `bin/larp.exe` from this archive.
Keep the existing runtime DLLs, launcher, settings and saves. This is an
executable update, not a standalone distribution.

In **F10 → Picture → DLSS sharpener**, select **NIS** (default) or **RCAS**.
Use **Upscaler sharpening** for strength; **Off** runs neither pass. The
filter can be switched while playing; it does not change DLSS's resolution,
preset, or frame generation. FSR keeps its own RCAS. DittoSR is unchanged.

For launch-time overrides, the equivalent environment variables are
`LARP_DLSS_SHARPENER=RCAS` and `LARP_SHARPENING=0.3`. Existing settings
that do not specify a filter retain NIS.

The post-DLSS RCAS shader is adapted from AMD FidelityFX FSR 1 (MIT);
see the source notice in `crates/larp-gpu/src/rcas.hlsl`. NIS is unchanged.
