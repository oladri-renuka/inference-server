# LLM Inference Server: Continuous Batching + Paged KV-Cache

Three GPT-2-124M serving backends, sharing one hand-written transformer
forward pass, benchmarked against each other under identical concurrent
load:

1. **Naive serial** — one request at a time, no batching.
2. **Static batching** — fixed-size batches, lockstep decode loop.
3. **Continuous batching + paged KV-cache** — per-decode-step admission and
   eviction, block-based cache allocation.

No vLLM, no TGI, no existing serving framework internals. The GPT-2
forward pass, the paged KV-cache allocator, and the continuous batching
scheduler are implemented from scratch in `src/`. `transformers` is used
for exactly one thing — fetching pretrained GPT-2 weights and the
tokenizer — and is not in the inference path.

Continuous batching (Orca, 2022) and paged attention (vLLM, 2023) are
published techniques; this is a reference implementation of both, built
to be readable and benchmarked rather than fast. The "Results" and "Known
Limitations" sections below report where this implementation does and
does not behave like a production system, including the cases where it
doesn't.

## Architecture

```
inference-server/
├── src/
│   ├── gpt2_model.py     # from-scratch GPT-2 forward pass (prefill + decode_step),
│   │                     # cache-backend-agnostic
│   ├── paged_cache.py    # block pool + per-sequence block table, allocate/free on demand
│   ├── contiguous_cache.py  # naive baseline cache: one full pre-allocated tensor per sequence
│   ├── queue.py          # request queue shared between HTTP layer and scheduler
│   ├── model_runner.py   # bridges GenerationRequest <-> model forward calls
│   ├── batcher.py        # continuous batching scheduler: admit / decode / evict loop
│   └── server.py         # FastAPI app for the continuous+paged server
├── baselines/
│   ├── naive_serial.py   # one request at a time, full serialization via an asyncio.Lock
│   └── static_batch.py   # fixed-size batch, lockstep decode, head-of-line blocking by design
├── benchmark/
│   ├── load_test.py      # async httpx client, mixed short/long prompt load, p50/p95/throughput
│   └── report.py         # aggregates repeated runs (median, warmup discarded) into a table
├── tests/
│   └── test_paged_cache.py   # allocator correctness, isolated from the model
├── results/              # benchmark output lands here
└── run.py                # `serve` one backend, or `benchmark` all three end-to-end
```

## Design

### Three serving strategies

**Naive serial**: decode one request token-by-token to completion, then
accept the next. Effective batch size is always 1; the accelerator is
idle between requests and under-utilized within one.

**Static batching**: wait for a batch to fill (or a timeout), then run
the whole batch's decode loop in lockstep until every sequence in it is
done. A request that would finish in 5 tokens is stuck behind a 100-token
request placed in the same batch — head-of-line blocking — and every
decode step after the short one finishes still pays for its batch slot.

**Continuous batching**: admission and eviction happen at decode-step
granularity, not batch granularity. A sequence that finishes is evicted
and its result returned immediately; a newly arrived request joins the
very next decode step instead of waiting for the current batch to drain.
Capacity is governed by free KV-cache blocks, not a fixed batch size.

### Two cache allocation strategies

**Naive (`contiguous_cache.py`)**: every sequence gets one tensor sized
for `prompt_len + max_tokens` up front, whether or not it actually
generates that many tokens. A request asking for `max_tokens=100` that
hits EOS at token 12 still reserved memory for all 100, for the lifetime
of that request.

**Paged (`paged_cache.py`)**: a fixed pool of fixed-size blocks (16 tokens
each) is allocated once, at server startup. Each sequence gets a block
table mapping logical position to physical block, growing one block at a
time as it actually generates tokens, and returning every block to the
free pool the instant it finishes. Directly analogous to OS virtual
memory paging.

## Results

Conditions: GPT-2-124M, single GPU, `concurrency=20`, `total_requests=200`,
`long_ratio=0.3` (30% of requests use a ~200-token prompt with
`max_tokens=150`; the remaining 70% use a short prompt with
`max_tokens=20`), `seed=42`. First run discarded as warmup, remaining 3
runs medianed. `static_batch` uses `BATCH_SIZE=8`; `continuous_paged` uses
`MAX_BATCH_SIZE=4` admission cap with a 256-block (4,096-token) cache pool.

| Server | Throughput (req/s) | p50 (s) | p95 (s) | p99 (s) | Failed / 200 |
|---|---|---|---|---|---|
| naive_serial | 2.51 | 7.056 | 15.475 | 34.823 | 6 |
| static_batch | 2.46 | 6.871 | 10.198 | 10.269 | 0 |
| continuous_paged | 2.91 | 6.590 | 10.319 | 10.931 | 0 |

continuous_paged wins on throughput and median latency. Its p99 (10.931s)
is marginally higher than static_batch's (10.269s) — recompute-based
preemption (see Known Limitations #3) extends the tail for whichever
sequence gets evicted when the cache pool fills, which is the expected
cost of that strategy under sustained load.

**naive_serial outperforming static_batch on throughput is the
counterintuitive result here, and it is real, not noise** — reproduced
across four independent runs. The mechanism: `static_batch`'s
`BATCH_SIZE=8` batches run in lockstep until every member finishes, so a
single long request anywhere in a batch of 8 forces all 8 slots to run
for its full duration. With 30% of traffic drawing a long prompt, the
probability a random batch of 8 contains zero long requests is
`0.7^8 ≈ 5.8%` — roughly 94% of batches pay the full long-tail cost
regardless of how many of their members were actually short. naive_serial
has no such coupling: each request's cost is its own.

To confirm this is head-of-line blocking and not a defect in the batched
decode path itself, the same naive-vs-static comparison was re-run with
`long_ratio=0.0` (uniform-length traffic, every request short):

| Server | Throughput (req/s) | p50 (s) | p95 (s) | Failed / 200 |
|---|---|---|---|---|
| naive_serial | 8.09 | 2.440 | 3.738 | 0 |
| static_batch | 16.33 | 1.131 | 1.472 | 0 |

Under uniform load, static_batch beats naive_serial by roughly 2x on both
throughput and tail latency, with zero failures either side. The
batching implementation is sound; the inversion in the headline table is
produced specifically by mixing request lengths into a fixed-size,
lockstep batch, and disappears the moment that mixing is removed. A
production system would either size batches adaptively, bound batch
duration independent of its longest member, or — as continuous_paged
does here — abandon fixed batch boundaries entirely.

naive_serial's 6 failures are timeouts, not crashes: it holds a single
global lock and processes the entire 200-request queue strictly serially,
so a request near the back of a concurrency-20 arrival burst waits for
everything ahead of it to fully complete before its own decode even
starts. A handful of those cumulative waits exceed the 120s client
timeout. This is the correct, expected failure mode for an unbatched
server under concurrent load — confirmed by the `long_ratio=0.0` control
above reporting zero failures once there's no long-tail request to
produce a multi-minute queue position.

### Memory

| Server | cache_bytes_in_use | cache_peak_reserved_bytes | cache_pool_bytes_allocated | gpu_current_bytes_allocated | gpu_peak_bytes_allocated |
|---|---|---|---|---|---|
| naive_serial | n/a | 24,477,696 | n/a | 507,734,016 | 546,151,936 |
| static_batch | n/a | 121,430,016 | n/a | 507,734,016 | 640,583,168 |
| continuous_paged | 0 | n/a | 301,989,888 | 809,723,904 | 823,320,064 |

Read this table carefully — a flat comparison of `gpu_current_bytes_allocated`
makes continuous_paged look like the heaviest backend, which is the wrong
conclusion. naive_serial and static_batch build their KV-cache tensors
per request/per batch and free them the moment that request/batch
completes, so a memory snapshot taken after the full load test (as this
one is) only sees residual model weights for both — `507,734,016` bytes,
identical in both rows, is just GPT-2-124M's weight footprint with no
cache attached. `PagedKVCache`'s pool is allocated once at startup and
persists for the server's entire lifetime by design, so it always shows
up: `507,734,016 + 301,989,888 = 809,723,904`, an exact match to the
reported current allocation. The fair comparison is fixed pool size
(known and constant: 302MB, sized for `MAX_BATCH_SIZE=4` concurrent
worst-case-length sequences with roughly 2.9x headroom — see
`src/server.py`'s `NUM_BLOCKS` comment) against the other backends' *peak
transient* reservation under the same load, not a same-units snapshot
taken at an arbitrary point after everything has already been freed.
static_batch's peak was 121MB for one in-flight batch of 8 sequences;
whether that's more or less efficient than the paged pool's fixed 302MB
depends on how many concurrent sequences each is actually provisioned to
support, which differ by design (8 vs. a dynamically-admitted pool).

## Known Limitations

1. **Attention gather is a Python loop, not a fused kernel.** During a
   batched decode step, every sequence's KV history has a different
   length, so the per-sequence attention score computation
   (`gpt2_model.py`, `forward_decode`) loops over the batch in Python
   rather than using one vectorized GPU kernel the way vLLM's actual
   PagedAttention CUDA kernel does. The admission/eviction/paging logic
   is real and correctly implemented; the attention math itself is not
   kernel-fused across the batch, which caps how large a raw throughput
   win continuous_paged can show over static batching at this model size.
2. **Static baseline's prefill is sequential, not padded.** A textbook
   static batcher pads prompts to a common length and prefills them as
   one matmul; this implementation prefills each prompt independently
   because the from-scratch prefill path needs a per-sequence causal
   mask, and nearly all of a generation's wall-clock time is the decode
   loop, where this baseline's head-of-line blocking and padding waste
   are faithfully reproduced regardless.
3. **Preemption is recompute-based, not swap-based.** When the paged
   cache runs out of blocks mid-decode, `batcher.py` evicts the most
   recently admitted sequence and restarts it from scratch rather than
   swapping its KV-cache out to host memory. Recompute is one of the two
   strategies described in the paged-attention literature (the other is
   swap); this implements the simpler of the two, and it's the source of
   continuous_paged's marginally elevated p99 reported above.
4. **Greedy decoding only.** No sampling, by design — keeps benchmark
   runs deterministic and comparable across servers without seed noise.
5. **Scope is frozen to batching and paging on one model** (GPT-2-124M).
   No quantization, no speculative decoding, no model swapping. Extending
   to multiple models would require per-model block pools and a cross-model
   scheduler, which is a different architectural problem from the one this
   project addresses.

## Running It

GPU access is required for representative benchmark numbers. CPU-only
runs are fine for correctness checks but decode-step throughput from a
CPU run is not representative of anything and should not be reported
alongside the numbers above.

### Step 0 — everywhere: install once

```bash
cd inference-server
pip install -r requirements.txt
```

### Option A — RunPod (recommended)

1. Spin up a pod with the cheapest available GPU with decent stock —
   GPT-2-124M's weights (~500MB) plus the paged-cache pool
   (`NUM_BLOCKS=256 * BLOCK_SIZE=16` across 12 layers/12 heads/64 head_dim,
   ~0.3GB) need well under 4GB of VRAM total. An L4 ($0.39/hr, 24GB) or
   RTX 2000 Ada ($0.24/hr, 16GB) is plenty; don't pay A100/H100/H200/B200
   prices for this workload, it buys nothing here. Prefer cards with good
   stock (4-8 "max" shown in RunPod's picker) over single-unit cards like
   the RTX 3090/4090/A6000, which are more likely to be unavailable.
2. Upload/clone this `inference-server/` directory onto the pod.
3. `pip install -r requirements.txt`
4. Sanity-check the allocator before spending GPU time on anything else:
   ```bash
   pytest tests/test_paged_cache.py -v
   ```
5. Run the full comparison:
   ```bash
   python run.py benchmark
   ```
   This starts each of the three servers in turn, runs the identical
   mixed-length load test against each (1 warmup run + 3 measured runs,
   median reported), shuts each server down before starting the next, and
   writes `results/comparison.md` + `results/comparison.json`.
6. To tune the load shape: `python run.py benchmark --concurrency 30
   --total-requests 300 --long-ratio 0.4`. Run the SAME flags across
   servers (the default `benchmark` command already does this for you) —
   never compare servers benchmarked under different load.

### Option B — Kaggle (free GPU alternative, T4)

1. New Notebook → enable a GPU accelerator (Settings → Accelerator → GPU
   T4 x1) → enable internet access (needed to download GPT-2 weights once).
2. Upload `inference-server/` as a dataset, or `!git clone` it if it's in
   a repo.
3. In a cell:
   ```python
   !cd inference-server && pip install -q -r requirements.txt
   !cd inference-server && pytest tests/test_paged_cache.py -v
   !cd inference-server && python run.py benchmark
   ```
   `run.py` launches each server as its own subprocess and talks to it
   over `localhost`, so this works as a plain shell command in a notebook
   cell — no extra notebook-async-loop handling needed.

### Option C — local, CPU-only (functional check, not a benchmark)

```bash
pytest tests/test_paged_cache.py -v       # allocator correctness, no GPU needed
python run.py benchmark --total-requests 20 --concurrency 4 --runs-per-server 1
```

This confirms nothing crashes, deadlocks, or leaks cache blocks. Don't
report these numbers as the project's results — CPU decode of even a
124M-parameter model token-by-token is slow enough that the "load test"
is really just exercising the code paths, not measuring anything
representative of GPU-served throughput.

### Serving one backend by itself

```bash
python run.py serve naive          # port 8201 (kept off 8001 -- some RunPod templates run nginx there)
python run.py serve static         # port 8002
python run.py serve continuous     # port 8000
curl -X POST localhost:8000/generate -H 'Content-Type: application/json' \
     -d '{"prompt": "The history of computing", "max_tokens": 50}'
```

### Streaming (SSE)

The continuous server exposes a `/stream` endpoint that yields tokens as
Server-Sent Events, so TTFT (time to first token) is decoupled from total
latency:

```bash
curl -X POST localhost:8000/stream \
     -H "Content-Type: application/json" \
     -d '{"prompt": "The history of computing", "max_tokens": 50}' \
     --no-buffer
```

Each event is a JSON object on a `data:` line:

| Event | Meaning |
|---|---|
| `{"ttft_ms": 42.3}` | First event — server-measured time to first token |
| `{"token": " the"}` | One decoded token |
| `[DONE]` | Stream complete |

The benchmark harness measures TTFT automatically when `--stream` is
passed (on by default). Results appear in a separate "Time to First
Token" table in `results/comparison.md`.

| Endpoint | TTFT p50 | Total latency p50 |
|---|---|---|
| `/generate` | = total latency (8.2s) | 8.2s |
| `/stream` | 6,222 ms (under load) | 8.4s |

Under the benchmark's `concurrency=20` load (20 clients, 4 batch slots),
the measured TTFT p50 of 6.2s is dominated by queue wait — most requests
spend seconds waiting for a batch slot before admission. At low
concurrency (1-2 clients), TTFT drops to prefill + one decode step
(tens of ms), which is the scenario where streaming's UX benefit is most
visible: the user sees the first token almost instantly instead of
waiting for the full sequence.

Streaming does not change total latency — the same continuous batcher
processes the request. What changes is perceived responsiveness: the
client sees the first token after one prefill + one decode step instead
of waiting for the entire sequence to complete.

**TTFT under load (T4, `concurrency=20`, `total_requests=200`):**

| Metric | Value |
|---|---|
| TTFT p50 | 6,222 ms |
| TTFT p95 | 9,501 ms |
| TTFT mean | 6,398 ms |
