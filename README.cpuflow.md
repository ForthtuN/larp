# CPUFlow v1 — standalone work branch

- Base: Larp 1.3.1 upstream-only snapshot [01a5913](https://github.com/ForthtuN/larp/commit/01a5913403c77f5f86823079791e963f92998daf).
- Branch: `work/cpuflow`. No heap changes or dependencies. Compatibility target: [Heap work 259b399](https://github.com/ForthtuN/larp/commit/259b399b1b09332870ce04844ff784082c059d70); do not modify that branch.
- Goal: higher real/base FPS at unchanged rendering quality, first target +15% or more; no ceiling and no measured gain yet.
- New work: opt-in CPUFlow switches and aggregate wall-time diagnostics. Mip/submission optimizations in development. No additional upstream PR integrated yet; existing custom PRs #5496, #5498 and #5499 are intentionally not duplicated.
- `LARP_CPUFLOW=1` enables the package; `LARP_CPUFLOW_MIPS=0` or `LARP_CPUFLOW_SUBMIT=0` isolates a component. Default master off. `LARP_CPUFLOW_DIAG=1` also works with CPUFlow off; logs aggregate scope timings, not exclusive CPU time. Flags latched at process start.
- CI/build/test only through GitHub Actions. No game launch, installation or local tests by the agents.
- Test plan: same EXE/settings/save/route with CPUFlow off/on, first FG off and then FG x3 regression, keep heap flags constant. Real frame times, draw load and visual/stability checks are required.
- Submission worker: adaptive ordered stale-span pointer index (16 distinct copies before indexing), in-place sorted range joins, and opt-in interval diagnostics; deterministic equivalence tests added. CI and gameplay validation pending.
