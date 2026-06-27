"""
Benchmark load generator. Drives controlled-concurrency traffic at a
single target server (naive / static / continuous+paged -- whichever URL
you point it at) and records per-request latency.

Deliberately mixes short and long prompts (and short and long max_tokens
requests) rather than uniform-length traffic: per the project doc's
"Common Issues" notes, continuous batching's advantage over static
batching shows up clearly only when request length varies -- a workload
of uniform-length requests gives static batching nothing to lose to head-
of-line blocking. Run the EXACT same load profile (same seed, same
concurrency, same total request count) against all three servers so the
comparison is apples to apples.

Usage:
    python -m benchmark.load_test --url http://localhost:8001 \\
        --concurrency 20 --total-requests 200 --label naive_serial \\
        --out results/naive_serial_run1.json
"""

import argparse
import asyncio
import json
import random
import statistics
import time
from pathlib import Path
from typing import List

import httpx

SHORT_PROMPTS = [
    "The weather today is",
    "My favorite hobby is",
    "In the morning I usually",
    "The capital of France is",
    "She opened the door and",
    "The best way to learn coding is",
    "Once upon a time there was",
    "The stock market today",
    "He looked at the sky and said",
    "Coffee tastes better when",
]

_LONG_PARAGRAPH = (
    "The history of computing is a long and winding story that stretches "
    "back centuries before the invention of the modern electronic computer. "
    "Early mechanical calculators, designed to automate arithmetic, gave way "
    "to electromechanical machines, and eventually to the first general "
    "purpose electronic computers built during and after the Second World "
    "War. Each generation of hardware brought with it new programming "
    "models, new abstractions, and new ways of thinking about what it means "
    "to compute. "
)
LONG_PROMPTS = [
    (_LONG_PARAGRAPH * reps) + tail
    for reps, tail in [
        (1, "Given all of this, the most important lesson is"),
        (2, "Considering these developments, one could argue that"),
        (1, "Looking back at this period, historians generally agree that"),
        (2, "The next major turning point in this story came when"),
    ]
]

SHORT_MAX_TOKENS = 20
LONG_MAX_TOKENS = 150


def build_request_plan(total_requests: int, long_ratio: float, seed: int) -> List[dict]:
    rng = random.Random(seed)
    plan = []
    for i in range(total_requests):
        is_long = rng.random() < long_ratio
        if is_long:
            prompt = rng.choice(LONG_PROMPTS)
            max_tokens = LONG_MAX_TOKENS
            prompt_type = "long"
        else:
            prompt = rng.choice(SHORT_PROMPTS)
            max_tokens = SHORT_MAX_TOKENS
            prompt_type = "short"
        plan.append({"idx": i, "prompt": prompt, "max_tokens": max_tokens, "prompt_type": prompt_type})
    return plan


async def _send_one(client: httpx.AsyncClient, url: str, item: dict, semaphore: asyncio.Semaphore,
                     timeout_s: float) -> dict:
    async with semaphore:
        start = time.perf_counter()
        record = {"idx": item["idx"], "prompt_type": item["prompt_type"], "max_tokens": item["max_tokens"]}
        try:
            resp = await client.post(
                f"{url}/generate",
                json={"prompt": item["prompt"], "max_tokens": item["max_tokens"]},
                timeout=timeout_s,
            )
            resp.raise_for_status()
            record["latency_s"] = time.perf_counter() - start
            record["success"] = True
            record["error"] = None
        except Exception as exc:  # noqa: BLE001 -- we want ANY failure recorded, not raised
            record["latency_s"] = time.perf_counter() - start
            record["success"] = False
            record["error"] = repr(exc)
        return record


async def _send_one_stream(client: httpx.AsyncClient, url: str, item: dict,
                           semaphore: asyncio.Semaphore, timeout_s: float) -> dict:
    async with semaphore:
        start = time.perf_counter()
        record = {"idx": item["idx"], "prompt_type": item["prompt_type"],
                  "max_tokens": item["max_tokens"], "ttft_ms": None}
        try:
            async with client.stream(
                "POST", f"{url}/stream",
                json={"prompt": item["prompt"], "max_tokens": item["max_tokens"]},
                timeout=timeout_s,
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    data = json.loads(payload)
                    if "ttft_ms" in data:
                        record["ttft_ms"] = data["ttft_ms"]
            record["latency_s"] = time.perf_counter() - start
            record["success"] = True
            record["error"] = None
        except Exception as exc:  # noqa: BLE001
            record["latency_s"] = time.perf_counter() - start
            record["success"] = False
            record["error"] = repr(exc)
        return record


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return float("nan")
    values = sorted(values)
    k = (len(values) - 1) * pct
    f, c = int(k), min(int(k) + 1, len(values) - 1)
    if f == c:
        return values[f]
    return values[f] + (values[c] - values[f]) * (k - f)


def _summarize_latencies(records: List[dict]) -> dict:
    latencies = [r["latency_s"] for r in records if r["success"]]
    return {
        "count": len(latencies),
        "p50": _percentile(latencies, 0.50),
        "p95": _percentile(latencies, 0.95),
        "p99": _percentile(latencies, 0.99),
        "mean": statistics.mean(latencies) if latencies else float("nan"),
    }


async def _get_memory_snapshot(client: httpx.AsyncClient, url: str) -> dict:
    try:
        resp = await client.get(f"{url}/memory", timeout=10.0)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return {}


async def run_stream_load_test(url: str, concurrency: int, total_requests: int, long_ratio: float,
                               seed: int, timeout_s: float) -> dict:
    plan = build_request_plan(total_requests, long_ratio, seed)
    semaphore = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient() as client:
        try:
            await client.post(f"{url}/memory/reset", timeout=10.0)
        except Exception:
            pass
        memory_before = await _get_memory_snapshot(client, url)

        start = time.perf_counter()
        records = await asyncio.gather(*[
            _send_one_stream(client, url, item, semaphore, timeout_s) for item in plan
        ])
        wall_clock_s = time.perf_counter() - start

        memory_after = await _get_memory_snapshot(client, url)

    records = list(records)
    n_success = sum(1 for r in records if r["success"])
    n_failed = len(records) - n_success

    ttft_values = [r["ttft_ms"] for r in records if r["success"] and r["ttft_ms"] is not None]
    ttft_stats = {
        "count": len(ttft_values),
        "p50": _percentile(ttft_values, 0.50),
        "p95": _percentile(ttft_values, 0.95),
        "mean": statistics.mean(ttft_values) if ttft_values else float("nan"),
    }

    return {
        "url": url,
        "concurrency": concurrency,
        "total_requests": total_requests,
        "long_ratio": long_ratio,
        "seed": seed,
        "wall_clock_s": wall_clock_s,
        "throughput_req_per_s": n_success / wall_clock_s if wall_clock_s > 0 else 0.0,
        "n_success": n_success,
        "n_failed": n_failed,
        "latency_percentiles_s": _summarize_latencies(records),
        "ttft_ms": ttft_stats,
        "memory_before": memory_before,
        "memory_after": memory_after,
        "requests": records,
    }


async def run_load_test(url: str, concurrency: int, total_requests: int, long_ratio: float,
                         seed: int, timeout_s: float) -> dict:
    plan = build_request_plan(total_requests, long_ratio, seed)
    semaphore = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient() as client:
        try:
            await client.post(f"{url}/memory/reset", timeout=10.0)
        except Exception:
            pass
        memory_before = await _get_memory_snapshot(client, url)

        start = time.perf_counter()
        records = await asyncio.gather(*[
            _send_one(client, url, item, semaphore, timeout_s) for item in plan
        ])
        wall_clock_s = time.perf_counter() - start

        memory_after = await _get_memory_snapshot(client, url)

    records = list(records)
    n_success = sum(1 for r in records if r["success"])
    n_failed = len(records) - n_success

    by_type = {}
    for ptype in ("short", "long"):
        subset = [r for r in records if r["prompt_type"] == ptype]
        if subset:
            by_type[ptype] = _summarize_latencies(subset)

    return {
        "url": url,
        "concurrency": concurrency,
        "total_requests": total_requests,
        "long_ratio": long_ratio,
        "seed": seed,
        "wall_clock_s": wall_clock_s,
        "throughput_req_per_s": n_success / wall_clock_s if wall_clock_s > 0 else 0.0,
        "n_success": n_success,
        "n_failed": n_failed,
        "latency_percentiles_s": _summarize_latencies(records),
        "latency_percentiles_by_type_s": by_type,
        "memory_before": memory_before,
        "memory_after": memory_after,
        "requests": records,
    }


def main():
    parser = argparse.ArgumentParser(description="Load test a generation server.")
    parser.add_argument("--url", required=True, help="Base URL, e.g. http://localhost:8001")
    parser.add_argument("--label", required=True, help="Server label, e.g. naive_serial")
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--total-requests", type=int, default=200)
    parser.add_argument("--long-ratio", type=float, default=0.3,
                         help="Fraction of requests using a long prompt + large max_tokens")
    parser.add_argument("--seed", type=int, default=42,
                         help="Use the SAME seed across servers for an apples-to-apples request mix")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--out", required=True, help="Path to write the raw results JSON")
    args = parser.parse_args()

    result = asyncio.run(run_load_test(
        url=args.url, concurrency=args.concurrency, total_requests=args.total_requests,
        long_ratio=args.long_ratio, seed=args.seed, timeout_s=args.timeout,
    ))
    result["label"] = args.label

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))

    print(f"[{args.label}] {result['n_success']}/{args.total_requests} ok in {result['wall_clock_s']:.2f}s "
          f"-> {result['throughput_req_per_s']:.2f} req/s, "
          f"p50={result['latency_percentiles_s']['p50']:.3f}s "
          f"p95={result['latency_percentiles_s']['p95']:.3f}s")
    if result["n_failed"]:
        print(f"  WARNING: {result['n_failed']} requests failed")
    print(f"  raw results written to {out_path}")


if __name__ == "__main__":
    main()
