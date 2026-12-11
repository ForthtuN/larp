# CNF: optional RCAS after DLSS

Use this update with the matching upstream CNF installation. Back up
`Larp/bin/larp.exe` and replace it with `bin/larp.exe` from this archive.
Keep the existing runtime DLLs, launcher, settings and saves. This is an
executable update, not a standalone distribution.

In **F10 → Picture → DLSS sharpener**, select **NIS** (default) or **RCAS**.
Use **Upscaler sharpening** for strength; **Off** runs neither pass. The
filter can be switched while playing; it does not change DLSS's resolution,
preset, or frame generation. FSR keeps its own RCAS. DittoSR is unchanged.

The filter is selected in F10 or the settings file (`dlss_sharpener`);
there is no launch-time filter override. Existing settings that do not
specify a filter retain NIS. `LARP_SHARPENING` can still override strength.

The post-DLSS RCAS shader is adapted from AMD FidelityFX FSR 1 (MIT);
see the source notice in `crates/larp-gpu/src/rcas.hlsl`. NIS is unchanged.
