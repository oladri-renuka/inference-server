# Custom LLM Inference Server: Continuous Batching + Paged KV-Cache, Built From Scratch

Three GPT-2-124M serving backends, sharing one hand-written transformer
forward pass, compared under identical concurrent load:

1. **Naive serial** — one request at a time, no batching.
2. **Static batching** — fixed-size batches, padded/blocked decode loop.
3. **Continuous batching + paged KV-cache** — dynamic admission/eviction
   per decode step, block-based cache allocation.

No vLLM, no TGI, no existing serving framework internals. The GPT-2
forward pass, the paged KV-cache allocator, and the continuous batching
scheduler are all implemented from scratch in `src/`. `transformers` is
used for exactly one thing: fetching pretrained GPT-2 weights and the
tokenizer — it is not in the inference path.

## Why this is worth showing in an interview

Most "I deployed an LLM" projects mean `vllm serve model_name`. That
demonstrates reading documentation. It says nothing about whether the
candidate understands *why* vLLM is fast. Continuous batching and paged
KV-cache allocation are the two techniques that actually make production
LLM serving fast, and almost nobody who uses them has built them. This
project builds both and benchmarks the result honestly — including
reporting it plainly if the optimized server *doesn't* clearly win, which
is a realistic and likely outcome with this implementation (see "Known
Limitations" below). That honesty is itself part of the pitch: it shows
you understand the difference between an algorithmic reference
implementation and a production kernel, which is exactly the distinction
an infra interviewer is checking for.

This is a reference implementation, not original research — continuous
batching (Orca, 2022) and paged attention (vLLM, 2023) are published
techniques. The interesting/rare part is having built them yourself
instead of only ever calling someone else's implementation of them.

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

### How continuous batching differs from the alternatives

**Naive serial**: decode one request token-by-token to completion, then
accept the next. Effective batch size is always 1; the accelerator is
idle between requests and under-utilized within one.

**Static batching**: wait for a batch to fill (or a timeout), run the
whole batch's decode loop in lockstep until every sequence in it is done.
A short request that would finish in 5 tokens is stuck behind a 100-token
request in the same batch — head-of-line blocking — and every decode step
after the short one finishes still "pays" for its batch slot.

**Continuous batching**: admission and eviction happen at decode-step
granularity, not batch granularity. A sequence that finishes is evicted
and its result returned immediately; a newly arrived request can join the
very next decode step instead of waiting for the current batch to drain.
Capacity is governed by free KV-cache blocks, not a fixed N.

### How the paged KV-cache differs from naive allocation

**Naive (`contiguous_cache.py`)**: every sequence gets one tensor sized
for `prompt_len + max_tokens` up front, whether or not it actually
generates that many tokens. A request that asks for `max_tokens=100` but
hits EOS at token 12 still reserved memory for all 100.

**Paged (`paged_cache.py`)**: a fixed pool of fixed-size blocks (16 tokens
each, the standard starting point in published paged-attention work) is
allocated once. Each sequence gets a block table mapping logical position
to physical block, growing one block at a time as it actually generates
tokens, and returning every block to the free pool the instant it
finishes. Directly analogous to OS virtual memory paging.

## Known Limitations (read before claiming results in an interview)

Stated plainly, because pretending these don't exist is what would
actually undermine the project's credibility under questioning:

1. **Attention gather is a Python loop, not a fused kernel.** During a
   batched decode step, every sequence's history has a different length,
   so the per-sequence attention score computation (`gpt2_model.py`,
   `forward_decode`) loops over the batch in Python rather than using one
   vectorized GPU kernel the way vLLM's actual PagedAttention CUDA kernel
   does. This is the single biggest reason the continuous+paged server may
   not show a large *raw throughput* win over static batching — the
   serving logic (admission/eviction/paging) is real and correctly
   implemented, but the attention math itself isn't kernel-fused across
   the batch. Where this implementation SHOULD still show a clear,
   honest advantage is **p95/p99 latency** under mixed-length load (no
   head-of-line blocking) and **memory usage** (no fixed pre-allocation
   waste) — measure and report both, not just req/s.
2. **Static baseline's prefill is sequential, not padded.** A textbook
   static batcher pads prompts to a common length and prefills them as one
   matmul; this implementation prefills each prompt independently because
   the from-scratch prefill path needs a per-sequence causal mask, and
   essentially all of a generation's wall-clock time is the decode loop
   anyway (where this baseline's head-of-line blocking and padding waste
   are faithfully reproduced).
3. **Preemption is recompute-based, not swap-based.** When the paged
   cache runs out of blocks mid-decode, `batcher.py` evicts the most
   recently admitted sequence and restarts it from scratch rather than
   swapping its KV-cache out to host memory. Recompute is one of the two
   real strategies described in the paged-attention literature (the other
   is swap) — this project implements the simpler of the two.
4. **Greedy decoding only.** No sampling, by design — keeps benchmark
   runs deterministic and comparable across servers without seed noise.
5. **Scope is intentionally frozen** to batching + paging on one model
   (GPT-2-124M). No quantization, no speculative decoding, no model
   swapping mid-project — see the project doc's "What Cannot Drift"
   section. Don't add these even if tempted; scope creep here weakens the
   pitch rather than strengthening it.

## Running it

This was developed without GPU access — write the code, verify the logic,
hand it off to run for real. **Run it in one of these environments, not
on a laptop CPU for the actual benchmark** (CPU works for the unit tests
and a quick correctness smoke test, but decode-step throughput numbers
from a CPU run are not representative of anything and shouldn't go in a
results table).

### Step 0 — everywhere: install once

```bash
cd inference-server
pip install -r requirements.txt
```

### Option A — RunPod (recommended; matches the project doc's target hardware)

1. Spin up a pod with an A5000 (24GB) or similar — this project doesn't
   need more than that; GPT-2-124M is small.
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
python run.py serve naive          # port 8001
python run.py serve static         # port 8002
python run.py serve continuous     # port 8000
curl -X POST localhost:8000/generate -H 'Content-Type: application/json' \
     -d '{"prompt": "The history of computing", "max_tokens": 50}'
```

## Interview talking points

"I implemented continuous batching and paged KV-cache allocation from
scratch in PyTorch — the same two techniques vLLM uses internally — and
benchmarked naive serial, static batching, and my continuous+paged
implementation under identical concurrent, mixed-length load. I can walk
through exactly how the block allocator avoids the memory waste of fixed
pre-allocation, the same way OS virtual-memory paging avoids
fragmentation, and I can explain precisely where my Python-loop attention
gather differs from a production fused kernel and why that's the
explanation for [whatever the actual throughput numbers showed], not a
flaw I'm hiding."

Fill in `[whatever the actual throughput numbers showed]` with the real
result from `results/comparison.md` once you've run it. If continuous+paged
doesn't clearly beat static batching at your tested concurrency, that's a
correct and useful thing to be able to explain — say so, and point to
which limitation above accounts for it.
