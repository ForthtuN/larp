# Windows 1.2.6 RC1 memory experiment

Base: upstream 6e1c82a249eb1ccbfc7827e426aa54cdb86d12d6. Previous RCAS, DualSense and diagnostic changes ported from 95c38c877ebb3d0a7432a7eca5cd84f7acf69b50.

- LARP_ALLOCATOR_LIFE=256 (default): retire idle Larp command allocators after 256 completed lifetimes, instead of keeping their high-water storage indefinitely. 0 disables. Direct and copy pools only, not Streamline SDK internals. No extra GPU fences or GPU waits. Bounded worker queue, fallback to normal reset when full. Best-effort spare creation outside FREE lock. Based on the investigation in https://github.com/larpcity/larp/issues/3285; independently implemented, not the original attachment.
- LARP_VRAM_HEAP_FIX=0 (default): stock three-pool layout and original mip trimming. 1 enables the earlier split-pool and whole-block reclaim experiment together. Diagnostic counters are retained in both modes. Optional block-size tuning only applies when the experiment is enabled.

A/B: keep the same executable, launcher, DLSS/FG/HDR settings and scene; change one flag at a time, restart, compare at least 45 minutes. Measure budget, tracked/untracked memory, allocator retirement counters and frame pacing. Passing CI does not establish NVIDIA runtime performance.
