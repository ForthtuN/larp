# CPUFlow v1 — standalone work branch

- Base: Larp 1.3.1 upstream-only snapshot [01a5913](https://github.com/ForthtuN/larp/commit/01a5913403c77f5f86823079791e963f92998daf).
- Branch: `work/cpuflow`. No heap changes or dependencies. Compatibility target: [Heap work 259b399](https://github.com/ForthtuN/larp/commit/259b399b1b09332870ce04844ff784082c059d70); do not modify that branch.
- Goal: higher real/base FPS at unchanged rendering quality, first target +15% or more; no ceiling and no measured gain yet.
- [a796055](https://github.com/ForthtuN/larp/commit/a796055): independent CPUFlow flags and diagnostics; [5f3f2d6](https://github.com/ForthtuN/larp/commit/5f3f2d6): interval telemetry including planning/blocking/texture send.
- [8859d94](https://github.com/ForthtuN/larp/commit/8859d94): mip recording uses a pointer index after 16 distinct successful encounters and reuses barrier scratch, preserving operation/state/publication order and retries.
- [e8917d8](https://github.com/ForthtuN/larp/commit/e8917d8): ordered stale-span identity index and in-place sorted range joins; unchanged fence/merge budgets and interval semantics.
- [fdb88b6](https://github.com/ForthtuN/larp/commit/fdb88b6): isolated Windows GitHub Actions validation. No external PRs imported into CPUFlow; custom PRs #5496, #5498 and #5499 are not duplicated.
- `LARP_CPUFLOW=1` enables the package; `LARP_CPUFLOW_MIPS=0` or `LARP_CPUFLOW_SUBMIT=0` disables an individual component. Default master off. `LARP_CPUFLOW_DIAG=1` also works with CPUFlow off; logs aggregate scope timings, not exclusive CPU time. All flags are latched at first use for the process; set before launching.
- CI/build/test only through GitHub Actions. No game launch, installation or local tests by the agents.
- Current build policy: no standalone CPUFlow CI or release builds. Push source commits to `work/cpuflow`; build/test only the combined CPUFlow + Heap V2.7/V2.8 candidate on `work/cpuflow-heap-compat`. Keep the source branch independently mergeable.
- Test plan: same EXE/settings/save/route with CPUFlow off/on, first FG off and then FG x3 regression, keep heap flags constant. Real frame times, draw load and visual/stability checks are required.
- Validation pending: CI regression tests and gameplay A/B. The slow-stage log samples do not establish the fraction of critical-path time spent in these particular operations. No FPS gain is claimed yet.
