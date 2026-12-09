# Windows 1.3.0 RC1 optional memory experiments

Base: upstream a6a5cf9279acb4074f829c5f505d0dfc183cb930. RCAS, DualSense, diagnostics and the two memory experiments carried forward from 4f9da8745153757db9a3e2f378b020fcc3066762.

- LARP_ALLOCATOR_LIFE=256 (opt-in; default 0): retire idle Larp command allocators after 256 completed lifetimes, instead of keeping their high-water storage indefinitely. 0 disables. Direct and copy pools only, not Streamline SDK internals. No extra GPU fences or GPU waits. Bounded worker queue, fallback to normal reset when full. Best-effort spare creation outside FREE lock. Based on the investigation in https://github.com/larpcity/larp/issues/3285; independently implemented, not the original attachment.
- LARP_VRAM_HEAP_FIX=0 (default): stock three-pool layout and original mip trimming. 1 enables the earlier split-pool and whole-block reclaim experiment together. Diagnostic counters are independently controlled. Optional block-size tuning only applies when the experiment is enabled.

A/B: keep the same executable, launcher, DLSS/FG/HDR settings and scene; change one flag at a time, restart, compare at least 45 minutes. Measure budget, tracked/untracked memory, allocator retirement counters and frame pacing. Passing CI does not establish NVIDIA runtime performance.

- LARP_VRAM_DIAGNOSTICS=1 (default): extra allocation lifetime counters and INFO memory lines every 15 seconds. 0 restores stock DEBUG cadence and skips extra counters.
- LARP_FG_DIAGNOSTICS=1 (default): INFO FG status and return-code counters from the existing SDK status call. 0 disables the additional counters and INFO report. No additional SDK VRAM estimate call; upstream present/tag/switch ordering retained.

- LARP_COMMITTED_RT_TYPELESS_TEST=0 (default): unchanged typed allocation. 1: native NVIDIA only, committed fallback for single-slice 2D RTs of the four observed formats, including rectangular targets, UAV and mip chains, excluding current presentation dimensions. 2: audit committed candidates without converting. The placed/streaming path and existing SDK calls stay unchanged. Creation refusal falls back to typed. Unexpected selected SDK/presentation input aborts the experiment with a clear error; restart with 0. No promise of VRAM savings or visual equivalence; check conversion count, DXGI usage, and frame-time A/B. Arrays, stand-ins, incompatible cast lists and presentation-sized resources remain excluded. SDK/presentation guards remain active.

Expanded startup fix: do not convert any committed RT before the first actual swap-chain size is published; subsequently exclude actual and native output sizes. The observed 3840x2160 format-24 HDR startup target is protected before publication. Unexpected SDK uses still fail explicitly.
