"""
Single entry point for this project.

    python run.py serve naive            # just the naive serial baseline, port 8201
    python run.py serve static           # just the static batching baseline, port 8002
    python run.py serve continuous       # the continuous+paged server, port 8000
    python run.py benchmark              # full suite: start each server in turn, run the
                                          # identical load test 4x against it (1 warmup + 3
                                          # measured), stop it, move to the next, then write
                                          # results/comparison.md

Run `python run.py benchmark --help` for load shape / concurrency knobs.
"""

import argparse
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

from benchmark import load_test, report

SERVERS = {
    # Port 8001 is NOT free on every RunPod template -- it was found bound
    # to an nginx process (likely managed by a supervisor that respawns it)
    # on at least one pod. That nginx had its own catch-all route that
    # returned 200 for GET /health, so _wait_for_health() below was fooled
    # into reporting naive_serial as "healthy" while every real /generate
    # request was silently being swallowed by nginx instead of reaching
    # uvicorn -- 0/200 success with no errors in the request log, and zero
    # uvicorn startup/access-log lines for that server. 8000 and 8002 were
    # confirmed clear on the same pod; 8201 is chosen to be far from common
    # service defaults (Jupyter 8888, code-server 8080, TensorBoard 6006,
    # etc.) rather than guessing 8001 is uniquely cursed.
    "naive": {"module": "baselines.naive_serial:app", "port": 8201, "label": "naive_serial"},
    "static": {"module": "baselines.static_batch:app", "port": 8002, "label": "static_batch"},
    "continuous": {"module": "src.server:app", "port": 8000, "label": "continuous_paged"},
}

REPO_ROOT = Path(__file__).resolve().parent


def cmd_serve(args: argparse.Namespace) -> None:
    spec = SERVERS[args.server]
    subprocess.run([
        sys.executable, "-m", "uvicorn", spec["module"],
        "--host", "0.0.0.0", "--port", str(args.port or spec["port"]),
    ], cwd=REPO_ROOT)


def _start_server(spec: dict) -> subprocess.Popen:
    print(f"starting {spec['label']} on port {spec['port']} ...")
    return subprocess.Popen(
        [sys.executable, "-m", "uvicorn", spec["module"], "--host", "0.0.0.0", "--port", str(spec["port"])],
        cwd=REPO_ROOT,
    )


def _wait_for_health(url: str, timeout_s: float = 180.0) -> None:
    """GPT-2 weight loading + (on first run) HuggingFace download can take
    a while, so this polls generously rather than assuming the server is
    instantly ready the moment the process starts."""
    deadline = time.time() + timeout_s
    last_error = None
    while time.time() < deadline:
        try:
            resp = httpx.get(f"{url}/health", timeout=5.0)
            if resp.status_code == 200:
                return
        except Exception as exc:  # noqa: BLE001
            last_error = exc
        time.sleep(1.0)
    raise RuntimeError(f"server at {url} never became healthy: {last_error}")


def cmd_benchmark(args: argparse.Namespace) -> None:
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    servers_to_run = args.servers or list(SERVERS.keys())

    for key in servers_to_run:
        spec = SERVERS[key]
        url = f"http://localhost:{spec['port']}"

        # Without this, a leftover run2.json/run3.json from a PREVIOUS
        # invocation (e.g. one made with a different --runs-per-server or
        # --long-ratio) silently survives and gets median'd together with
        # this run's fresh files in report.py's aggregation -- producing a
        # number that's neither the old experiment nor the new one. Bit us
        # directly: a --long-ratio 0.0 rerun's numbers didn't change in the
        # final table because 2 of the 3 "usable" files were stale 0.3 data.
        for stale in results_dir.glob(f"{spec['label']}_run*.json"):
            stale.unlink()
        for stale in results_dir.glob(f"{spec['label']}_stream_run*.json"):
            stale.unlink()

        proc = _start_server(spec)
        try:
            _wait_for_health(url, timeout_s=args.startup_timeout)
            print(f"{spec['label']} is healthy, running {args.runs_per_server} load test runs "
                  f"(run 0 is warmup and gets discarded)...")
            for run_idx in range(args.runs_per_server):
                out_path = results_dir / f"{spec['label']}_run{run_idx}.json"
                result = asyncio.run(load_test.run_load_test(
                    url=url, concurrency=args.concurrency, total_requests=args.total_requests,
                    long_ratio=args.long_ratio, seed=args.seed, timeout_s=args.request_timeout,
                ))
                result["label"] = spec["label"]
                out_path.write_text(json.dumps(result, indent=2))
                tag = "warmup" if run_idx == 0 else f"run {run_idx}"
                print(f"  [{tag}] {result['n_success']}/{args.total_requests} ok, "
                      f"{result['throughput_req_per_s']:.2f} req/s, "
                      f"p50={result['latency_percentiles_s']['p50']:.3f}s "
                      f"p95={result['latency_percentiles_s']['p95']:.3f}s")

            if key == "continuous" and args.stream:
                stream_out = results_dir / f"{spec['label']}_stream_run{run_idx}.json"
                stream_result = asyncio.run(load_test.run_stream_load_test(
                    url=url, concurrency=args.concurrency, total_requests=args.total_requests,
                    long_ratio=args.long_ratio, seed=args.seed, timeout_s=args.request_timeout,
                ))
                stream_result["label"] = f"{spec['label']}_stream"
                stream_out.write_text(json.dumps(stream_result, indent=2))
                tag = "warmup" if run_idx == 0 else f"run {run_idx}"
                ttft = stream_result.get("ttft_ms", {})
                ttft_p50 = ttft.get("p50", float("nan"))
                print(f"  [{tag} stream] {stream_result['n_success']}/{args.total_requests} ok, "
                      f"TTFT p50={ttft_p50:.1f}ms")
        finally:
            print(f"stopping {spec['label']} ...")
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()

    print("\nall servers benchmarked, building comparison report...\n")
    built = report.build_report(results_dir)
    markdown = report.format_markdown(built)
    print(markdown)
    (results_dir / "comparison.md").write_text(markdown)
    (results_dir / "comparison.json").write_text(json.dumps(built, indent=2))
    print(f"\nwritten to {results_dir / 'comparison.md'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    serve_parser = sub.add_parser("serve", help="run one server in the foreground")
    serve_parser.add_argument("server", choices=list(SERVERS.keys()))
    serve_parser.add_argument("--port", type=int, default=None)
    serve_parser.set_defaults(func=cmd_serve)

    bench_parser = sub.add_parser("benchmark", help="run the full naive vs static vs continuous+paged comparison")
    bench_parser.add_argument("--servers", nargs="+", choices=list(SERVERS.keys()), default=None,
                               help="subset of servers to benchmark (default: all three)")
    bench_parser.add_argument("--concurrency", type=int, default=20)
    bench_parser.add_argument("--total-requests", type=int, default=200)
    bench_parser.add_argument("--long-ratio", type=float, default=0.3)
    bench_parser.add_argument("--seed", type=int, default=42)
    bench_parser.add_argument("--runs-per-server", type=int, default=4,
                               help="run 0 is discarded as warmup; median is taken over the rest")
    bench_parser.add_argument("--request-timeout", type=float, default=120.0)
    bench_parser.add_argument("--startup-timeout", type=float, default=180.0)
    bench_parser.add_argument("--stream", action="store_true", default=True,
                               help="also run streaming benchmark for continuous server (default: on)")
    bench_parser.set_defaults(func=cmd_benchmark)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()