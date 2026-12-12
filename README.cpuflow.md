# CPUFlow v1 — Larp 1.3.1

Goal: higher base FPS, unchanged quality. Target +15%; unverified.

## Changes
- [CPUFlow flags and diagnostics](https://github.com/ForthtuN/larp/commit/a796055).
- [Interval telemetry](https://github.com/ForthtuN/larp/commit/5f3f2d6) — planning, blocking, texture send.
- [Mip recording](https://github.com/ForthtuN/larp/commit/8859d94) — adaptive pointer index and barrier scratch reuse.
- [Submission](https://github.com/ForthtuN/larp/commit/e8917d8) — stale-span index and sorted range joins.
- [Advanced flags](https://github.com/ForthtuN/larp/commit/fab837a) — grouped and individual opt-in.
- [Card planning](https://github.com/ForthtuN/larp/commit/6853b74) — adaptive range and membership indexes.
- [Overlap checks and timing](https://github.com/ForthtuN/larp/commit/12fedee) — immutable indexes, shared planner path.
- [Windows CI](https://github.com/ForthtuN/larp/commit/fdb88b6) — combined build only.

External PRs: none imported; existing custom PRs remain in Heap README.
Flags: `LARP_CPUFLOW`, `_MIPS`, `_SUBMIT`, `_DIAG`, `_ADVANCED`, `_PLAN`, `_OVERLAP` (set before launch).
A/B: off, base, advanced; same settings and route, FG off then x3.
CI: `work/cpuflow-heap-compat`; gameplay validation pending.
