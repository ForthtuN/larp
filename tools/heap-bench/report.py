"""Summarize deterministic model counters; runner time is advisory only."""
import csv
import pathlib
import statistics
import sys

rows = list(csv.DictReader(pathlib.Path(sys.argv[1]).open(encoding="utf-8")))
policies = ("first_fit_v28_model", "best_fit_v28_model", "best_fit_v29_model", "fast_best_fit_v29_model", "cold_30_model", "cold_adaptive_model", "fast_best_fit_v28_model")
workloads = ("streaming", "fragmented", "burst_idle", "pressure", "long_idle", "pressure_idle")
seeds = {17, 103, 20261212}
expected = {(w, p, s) for w in workloads for p in policies for s in seeds}
actual = {(r["workload"], r["policy"], int(r["seed"])) for r in rows}
if len(rows) != len(expected) or actual != expected:
    raise SystemExit("missing, duplicate or unexpected benchmark rows")
for w in workloads:
    for seed in seeds:
        group = [r for r in rows if r["workload"] == w and int(r["seed"]) == seed]
        for key in ("allocations", "peak_live_mib"):
            if len({r[key] for r in group}) != 1:
                raise SystemExit(f"unpaired workload {w}/{seed}: {key}")
        for baseline, candidate in ((policies[2], policies[3]), (policies[1], policies[6])):
            old = next(r for r in group if r["policy"] == baseline)
            fast = next(r for r in group if r["policy"] == candidate)
            for key in old.keys() - {"policy", "replay_ms"}:
                if old[key] != fast[key]:
                    raise SystemExit(f"fast fit changed deterministic metric {w}/{seed}/{candidate}: {key}")

lines = [
    "## Heap CPU-only laboratory",
    "",
    "Exact checked-out production helpers; synthetic lifecycle replay.",
    "These are modeled backing allocations, not measured physical RAM/VRAM or game FPS.",
    "",
    "| Workload | Policy | Avg PC MiB | Avg card MiB | Peak PC MiB | Creates | Fragmented misses | Cold releases | Regrowth | Replay ms (median, range) |",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for w in workloads:
    for p in policies:
        group = [r for r in rows if r["workload"] == w and r["policy"] == p]
        def med(key):
            return statistics.median(float(r[key]) for r in group)
        times = [float(r["replay_ms"]) for r in group]
        lines.append(
            f"| {w} | {p} | {med('avg_pc_mib'):.1f} | {med('avg_card_mib'):.1f} | "
            f"{med('peak_pc_mib'):.0f} | {med('creates'):.0f} | {med('fragmented_misses'):.0f} | "
            f"{med('cold_releases'):.0f} | {med('regrowths'):.0f} | "
            f"{statistics.median(times):.1f} ({min(times):.1f}–{max(times):.1f}) |"
        )
lines += [
    "",
    "### Paired V2.9 vs V2.8 best-fit (median of per-seed deltas)",
    "",
    "| Workload | Avg PC change MiB | Avg card change MiB | Creates change |",
    "|---|---:|---:|---:|",
]
index = {(r["workload"], r["policy"], int(r["seed"])): r for r in rows}
for w in workloads:
    def delta(key):
        return statistics.median(
            float(index[w, policies[2], seed][key]) - float(index[w, policies[1], seed][key])
            for seed in seeds
        )
    lines.append(f"| {w} | {delta('avg_pc_mib'):+.1f} | {delta('avg_card_mib'):+.1f} | {delta('creates'):+.0f} |")
lines += [
    "",
    "### Exact-equivalent pruned search vs original V2.9",
    "",
    "| Workload | Median replay speedup | Per-seed range | Deterministic metrics |",
    "|---|---:|---:|---|",
]
for w in workloads:
    ratios = [float(index[w, policies[2], s]["replay_ms"]) / float(index[w, policies[3], s]["replay_ms"]) for s in seeds]
    lines.append(f"| {w} | {statistics.median(ratios):.2f}x | {min(ratios):.2f}–{max(ratios):.2f}x | identical |")
lines += [
    "",
    "### Correction candidate: fast search with unchanged V2.8 retention",
    "",
    "| Workload | Median replay speedup | Per-seed range | Deterministic metrics |",
    "|---|---:|---:|---|",
]
for w in workloads:
    ratios = [float(index[w, policies[1], s]["replay_ms"]) / float(index[w, policies[6], s]["replay_ms"]) for s in seeds]
    lines.append(f"| {w} | {statistics.median(ratios):.2f}x | {min(ratios):.2f}–{max(ratios):.2f}x | identical |")
lines += [
    "",
    "### Alternative trim policies (model only), vs current 60s V2.9",
    "",
    "| Workload | Candidate | Avg PC change MiB | Avg card change MiB | Creates change |",
    "|---|---|---:|---:|---:|",
]
for w in workloads:
    for candidate in policies[4:6]:
        def diff(key):
            return statistics.median(
                float(index[w, candidate, s][key]) - float(index[w, policies[3], s][key])
                for s in seeds
            )
        lines.append(f"| {w} | {candidate} | {diff('avg_pc_mib'):+.1f} | {diff('avg_card_mib'):+.1f} | {diff('creates'):+.0f} |")
lines += [
    "",
    "No wall-clock thresholds: shared runners vary. Replay time includes model accounting",
    "and periodic invariant checks. No optional driver precreation, GPU fence timing,",
    "or actual COM releases are simulated. See the raw CSV for all seeds.",
]
report = "\n".join(lines) + "\n"
pathlib.Path(sys.argv[2]).write_text(report, encoding="utf-8")
print(report)
