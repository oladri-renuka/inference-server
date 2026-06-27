"""
Aggregates load_test.py run files into the final comparison table: median
throughput and median p50/p95 latency for naive / static / continuous+paged,
all under the identical load profile, plus a memory comparison if /memory
snapshots were captured alongside the runs (see run.py).

Per the project doc's "Common Issues" guidance ("benchmark numbers are
noisy -- run each load test 3 times, report median, discard the first run
as warmup"), this expects 4 JSON files per label in the input directory:
run0 (warmup, discarded) and run1..run3 (the 3 runs the median is taken
over). run.py produces exactly this layout, naming files so that sorting
them lexicographically (e.g. "naive_serial_run0.json" .. "_run3.json")
reproduces chronological run order -- the FIRST file found per label after
sorting is treated as the warmup and dropped.

Usage:
    python -m benchmark.report --results-dir results --out results/comparison.md
"""

import argparse
import json
import statistics
from pathlib import Path
from typing import Dict, List


def _load_runs(results_dir: Path) -> Dict[str, List[dict]]:
    by_label: Dict[str, List[dict]] = {}
    for path in sorted(results_dir.glob("*.json")):
        data = json.loads(path.read_text())
        if "label" not in data:
            continue  # not a load_test run file (e.g. a previous report.json)
        by_label.setdefault(data["label"], []).append(data)
    return by_label


def _median(values: List[float]) -> float:
    return statistics.median(values) if values else float("nan")


def _aggregate_label(runs: List[dict]) -> dict:
    """Drops the first run (warmup) if more than one run is present, then
    takes the median across the rest."""
    usable = runs[1:] if len(runs) > 1 else runs
    throughput = _median([r["throughput_req_per_s"] for r in usable])
    p50 = _median([r["latency_percentiles_s"]["p50"] for r in usable])
    p95 = _median([r["latency_percentiles_s"]["p95"] for r in usable])
    p99 = _median([r["latency_percentiles_s"]["p99"] for r in usable])
    n_failed = sum(r["n_failed"] for r in usable)

    # memory, if present (run.py attaches a "memory_before" / "memory_after"
    # snapshot taken from the server's /memory endpoint around each run)
    mem_summaries = [r["memory_after"] for r in usable if r.get("memory_after")]
    memory = {}
    if mem_summaries:
        # Union of keys across ALL usable runs, not just mem_summaries[0] --
        # a single run's /memory call transiently failing or racing app
        # startup shouldn't be able to delete a key that the other runs
        # have. Each key is still only averaged over the runs that actually
        # have it (a run missing a key doesn't contribute a phantom 0).
        all_mem_keys = {key for m in mem_summaries for key in m}
        for key in all_mem_keys:
            vals = [m[key] for m in mem_summaries if key in m]
            if vals:
                memory[key] = _median(vals)

    ttft_runs = [r["ttft_ms"] for r in usable if "ttft_ms" in r and r["ttft_ms"]]
    ttft = {}
    if ttft_runs:
        ttft = {
            "p50_ms": _median([t["p50"] for t in ttft_runs]),
            "p95_ms": _median([t["p95"] for t in ttft_runs]),
            "mean_ms": _median([t["mean"] for t in ttft_runs]),
        }

    return {
        "n_runs_used": len(usable),
        "n_runs_total": len(runs),
        "throughput_req_per_s": throughput,
        "p50_s": p50,
        "p95_s": p95,
        "p99_s": p99,
        "n_failed_total": n_failed,
        "memory": memory,
        "ttft": ttft,
    }


def build_report(results_dir: Path) -> dict:
    by_label = _load_runs(results_dir)
    return {label: _aggregate_label(runs) for label, runs in by_label.items()}


def format_markdown(report: dict) -> str:
    order = ["naive_serial", "static_batch", "continuous_paged"]
    labels = [l for l in order if l in report] + [l for l in report if l not in order]

    lines = ["# Benchmark Comparison\n"]
    lines.append("| Server | Throughput (req/s) | p50 latency (s) | p95 latency (s) | p99 latency (s) | Failed |")
    lines.append("|---|---|---|---|---|---|")
    for label in labels:
        r = report[label]
        lines.append(
            f"| {label} | {r['throughput_req_per_s']:.2f} | {r['p50_s']:.3f} | "
            f"{r['p95_s']:.3f} | {r['p99_s']:.3f} | {r['n_failed_total']} |"
        )

    has_ttft = any(report[label].get("ttft") for label in labels)
    if has_ttft:
        lines.append("\n## Time to First Token (Streaming)\n")
        lines.append("| Server | TTFT p50 (ms) | TTFT p95 (ms) | TTFT mean (ms) |")
        lines.append("|---|---|---|---|")
        for label in labels:
            t = report[label].get("ttft", {})
            if t:
                lines.append(f"| {label} | {t['p50_ms']:.1f} | {t['p95_ms']:.1f} | {t['mean_ms']:.1f} |")
            else:
                lines.append(f"| {label} | n/a | n/a | n/a |")

    has_memory = any(report[label]["memory"] for label in labels)
    if has_memory:
        lines.append("\n## Memory\n")
        all_keys = sorted({k for label in labels for k in report[label]["memory"]})
        if all_keys:
            lines.append("| Server | " + " | ".join(all_keys) + " |")
            lines.append("|---|" + "---|" * len(all_keys))
            for label in labels:
                mem = report[label]["memory"]
                cells = [f"{mem.get(k, float('nan')):,.0f}" if k in mem else "n/a" for k in all_keys]
                lines.append(f"| {label} | " + " | ".join(cells) + " |")

    lines.append(f"\n(median across {min((report[l]['n_runs_used'] for l in labels), default=0)} "
                  f"runs per server, first run discarded as warmup)")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Aggregate load_test.py runs into a comparison report.")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out", default="results/comparison.md")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    report = build_report(results_dir)
    if not report:
        print(f"No run files with a 'label' field found in {results_dir}/")
        return

    markdown = format_markdown(report)
    print(markdown)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown)
    (out_path.parent / "comparison.json").write_text(json.dumps(report, indent=2))
    print(f"\nwritten to {out_path} and {out_path.parent / 'comparison.json'}")


if __name__ == "__main__":
    main()