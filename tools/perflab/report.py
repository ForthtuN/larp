"""Summarize same-runner, release-mode synthetic benchmarks, not gameplay FPS."""
import argparse
import collections
import json
import math
import os
import pathlib
import statistics

MARKER = 'PERFLAB '


def collect(paths):
    groups = collections.defaultdict(dict)
    for path in paths:
        for line in path.read_text(encoding='utf-8-sig', errors='replace').splitlines():
            at = line.find(MARKER + '{')
            if at < 0:
                continue
            item, _ = json.JSONDecoder().raw_decode(line[at + len(MARKER):])
            case, arm, sample, ns = (item[k] for k in ('case', 'arm', 'sample', 'ns'))
            if not isinstance(case, str) or not case or arm not in ('baseline', 'candidate', 'absolute'):
                raise ValueError(f'bad case or arm: {item}')
            if type(sample) is not int or sample < 0 or type(ns) not in (int, float) or not math.isfinite(ns) or ns <= 0:
                raise ValueError(f'bad sample: {item}')
            key = (arm, sample)
            if key in groups[case]:
                raise ValueError(f'duplicate {case} {key}')
            groups[case][key] = item
    if not groups:
        raise ValueError('no PERFLAB samples; benchmark filter may not have run')
    return groups


def numeric_metrics(rows):
    keys = set.intersection(*(set(r) for r in rows)) - {'case', 'arm', 'sample', 'ns'}
    return {k: statistics.median(r[k] for r in rows) for k in sorted(keys)
            if all(type(r[k]) in (int, float) and math.isfinite(r[k]) for r in rows)}


def summarize(groups):
    results = []
    for case, samples in sorted(groups.items()):
        by_arm = collections.defaultdict(dict)
        for (arm, sample), row in samples.items():
            by_arm[arm][sample] = row
        if set(by_arm) == {'absolute'}:
            pairs = None
        elif set(by_arm) == {'baseline', 'candidate'}:
            a, b = by_arm['baseline'], by_arm['candidate']
            if set(a) != set(b):
                raise ValueError(f'unpaired samples in {case}')
            pairs = [b[i]['ns'] / a[i]['ns'] for i in sorted(a)]
        else:
            raise ValueError(f'incomplete arms in {case}: {list(by_arm)}')
        if any(len(rows) < 8 for rows in by_arm.values()):
            raise ValueError(f'need at least eight samples per arm in {case}')
        arms = {}
        for arm, indexed in by_arm.items():
            rows = list(indexed.values())
            times = [r['ns'] for r in rows]
            med = statistics.median(times)
            arms[arm] = {'n': len(times), 'median_ns': med, 'min_ns': min(times), 'max_ns': max(times),
                         'mad_pct': 100 * statistics.median(abs(t - med) for t in times) / med,
                         'metrics': numeric_metrics(rows)}
        result = {'case': case, 'arms': arms}
        if pairs is not None:
            # Keep feed staging CPU costs separate from driver recording costs.
            # A saved command must amortize extra work in the mock, not imply FPS.
            if case.startswith('feed_mock_'):
                a = arms['baseline']
                b = arms['candidate']
                saved = a['metrics']['copies'] - b['metrics']['copies']
                extra_ns = b['median_ns'] - a['median_ns']
                result['feed_tradeoff'] = {
                    'copies_saved': saved,
                    'extra_cpu_ns': extra_ns,
                    'break_even_ns_per_saved_copy': max(0, extra_ns) / saved if saved > 0 else None,
                }
            ratio = statistics.median(pairs)
            mad = statistics.median(abs(x - ratio) for x in pairs)
            # Noise guard, not a significance test or an automatic FPS gate.
            band = max(0.05, 2 * mad)
            verdict = 'faster' if ratio < 1 - band else 'slower' if ratio > 1 + band else 'inconclusive'
            result.update(paired_ratio=ratio, change_pct=100 * (ratio - 1), paired_mad=mad,
                          noise_band_pct=100 * band, verdict=verdict)
        results.append(result)
    return results


def display(x):
    return f'{x:,.2f}' if isinstance(x, float) and not x.is_integer() else f'{int(x):,}'


def markdown(results, sha, runner):
    lines = ['# CPUFlow Performance Lab', '', f'Commit: `{sha}`', f'Runner: {runner}', '',
             'Release-mode synthetic workloads. Timings are wall-clock time per sample (not FPS).',
             'Baseline and candidate run on the same runner. Paired median ratios and MAD-based noise guard;',
             'timing regressions are advisory. Rust assertions enforce correctness.',
             'Logical scratch/capacity is not process RSS or VRAM. No title assets or user logs are used.', '',
             '| Case | Baseline ms | Candidate ms | Time change | Verdict | Samples / arm |',
             '|---|---:|---:|---:|---|---:|']
    for row in results:
        a, b = row['arms'].get('baseline'), row['arms'].get('candidate')
        name = row['case'].replace('|', '\\|')
        if a is None:
            arm = row['arms']['absolute']
            lines.append(f"| {name} | — | {arm['median_ns']/1e6:.4f} | — | absolute only | {arm['n']} |")
        else:
            lines.append(f"| {name} | {a['median_ns']/1e6:.4f} | {b['median_ns']/1e6:.4f} | {row['change_pct']:+.1f}% | {row['verdict']} | {a['n']} |")
    feed = [r for r in results if 'feed_tradeoff' in r]
    if feed:
        lines += ['', '## Feed trade-off (CPU mock, not GPU timing)', '',
                  'Additional median CPU work divided by commands avoided. A real driver must save at least this much per command to break even. No benefit is assumed where no commands are saved.', '',
                  '| Case | Copies saved | Extra CPU ms | Break-even ns / copy |',
                  '|---|---:|---:|---:|']
        for row in feed:
            t = row['feed_tradeoff']
            v = t['break_even_ns_per_saved_copy']
            threshold = '—' if v is None else f'{v:.1f}'
            lines.append(f"| {row['case']} | {t['copies_saved']:,.0f} | {t['extra_cpu_ns']/1e6:+.4f} | {threshold} |")
    lines += ['', '## Counters and dispersion', '']
    for row in results:
        lines.append('### ' + row['case'])
        if 'noise_band_pct' in row:
            lines.append(f"Paired noise band: {row['noise_band_pct']:.1f} percentage points.")
        for arm, values in row['arms'].items():
            m = ', '.join(f'{k}={display(v)}' for k, v in values['metrics'].items())
            lines.append(f"- {arm}: median {values['median_ns']/1e6:.4f} ms; MAD {values['mad_pct']:.1f}%; min/max {values['min_ns']/1e6:.4f}/{values['max_ns']/1e6:.4f} ms" + (f'; {m}' if m else ''))
        lines.append('')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('logs', nargs='+', type=pathlib.Path)
    parser.add_argument('--out', required=True, type=pathlib.Path)
    parser.add_argument('--require', nargs='*', default=[], help='required case prefixes')
    parser.add_argument('--runner', default='unknown')
    args = parser.parse_args()
    groups = collect(args.logs)
    for prefix in args.require:
        if not any(case.startswith(prefix) for case in groups):
            raise ValueError(f'missing benchmark family {prefix!r}')
    results = summarize(groups)
    sha = os.environ.get('GITHUB_SHA', 'unknown')
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'samples.json').write_text(json.dumps({c: list(v.values()) for c, v in groups.items()}, indent=2, allow_nan=False), encoding='utf-8')
    (args.out / 'report.json').write_text(json.dumps({'commit': sha, 'runner': args.runner, 'results': results}, indent=2, allow_nan=False), encoding='utf-8')
    report = markdown(results, sha, args.runner)
    (args.out / 'report.md').write_text(report, encoding='utf-8')
    summary = os.environ.get('GITHUB_STEP_SUMMARY')
    if summary:
        with open(summary, 'a', encoding='utf-8') as f:
            f.write(report)
    print(report)


if __name__ == '__main__':
    main()
