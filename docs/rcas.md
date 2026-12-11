# Optional FidelityFX RCAS after DLSS

In **F10 → Picture → DLSS sharpener**, select **NIS** (default) or **RCAS**.
The menu updates `dlss_sharpener` in `settings.ini`; no launch option is needed.
Set **Upscaler sharpening** above zero to use the chosen filter. **Off**
bypasses both filters. The choice applies live. FSR keeps its own RCAS;
DittoSR is unchanged.

The post-DLSS RCAS shader is adapted from AMD FidelityFX FSR 1 (MIT).
See the source notice in `crates/larp-gpu/src/rcas.hlsl`.
