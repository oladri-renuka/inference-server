"""
Static batching baseline.

Collects requests into a fixed-size batch (or flushes early on a timeout
so the server doesn't hang under low traffic), then steps every sequence
in that batch's decode loop in lockstep -- using the SAME batched
decode_step() the continuous+paged server uses -- until EVERY sequence in
the batch is finished. No sequence's result is returned, and no new
request is admitted, until the whole batch completes.

Two costs fall out of this, both intentional and both what continuous
batching is built to eliminate:

  1. Head-of-line blocking: a request that would finish in 5 tokens is
     stuck behind one that needs 100, because results are only released
     batch-wide.
  2. Padding / wasted compute: a finished sequence still occupies a slot
     in every subsequent batched forward pass until the last sequence in
     its batch finishes -- the decode-step analog of padding a short
     prompt up to the longest prompt's length.

Note on prefill: "real" static batching pads input *prompts* to a common
length and prefills them together as one matmul. This implementation
prefills each prompt independently instead, because gpt2_model.py's
prefill path needs a per-sequence causal mask and almost all of a
generation's wall-clock time is the decode loop, not the one-time prefill
-- the padding-waste and head-of-line-blocking properties this baseline
exists to demonstrate both live entirely in the decode loop below, not in
prefill. This is flagged explicitly rather than glossed over: see README
"Known Limitations".

Run:
    uvicorn baselines.static_batch:app --host 0.0.0.0 --port 8002
"""

import asyncio
import os
import sys
import time
from dataclasses import dataclass, field
from typing import List

import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import GPT2TokenizerFast

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.contiguous_cache import ContiguousKVCache
from src.gpt2_model import GPT2FromScratch

BATCH_SIZE = 8
BATCH_TIMEOUT_S = 0.2
POLL_INTERVAL_S = 0.01

app = FastAPI(title="Static Batching Baseline")


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 100


class GenerateResponse(BaseModel):
    text: str
    latency_s: float


@dataclass
class _PendingItem:
    req: GenerateRequest
    future: "asyncio.Future"
    arrival_time: float = field(default_factory=time.time)


@dataclass
class _Slot:
    sid: str
    req: GenerateRequest
    future: "asyncio.Future"
    generated: List[int]
    position: int
    finished: bool


@app.on_event("startup")
async def startup() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    app.state.device = device
    app.state.tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    app.state.model = GPT2FromScratch.from_pretrained_gpt2(device=device)
    app.state.pending: List[_PendingItem] = []
    app.state.lock = asyncio.Lock()
    app.state.batch_counter = 0
    # See naive_serial.py's identical field for why this lives on app.state
    # rather than on the cache object: a fresh ContiguousKVCache is built
    # per BATCH here (shared by every slot in that batch), not per server
    # lifetime, so nothing persists across batches to ask for its own peak.
    app.state.peak_reserved_bytes = 0
    app.state.batch_loop_task = asyncio.create_task(_batch_loop())


@app.on_event("shutdown")
async def shutdown() -> None:
    app.state.batch_loop_task.cancel()


async def _form_batch() -> List[_PendingItem]:
    """Waits for BATCH_SIZE requests to queue up, or BATCH_TIMEOUT_S to
    elapse since the first one arrived, whichever comes first."""
    deadline = None
    while True:
        async with app.state.lock:
            n = len(app.state.pending)
        if n >= BATCH_SIZE:
            break
        if n > 0:
            if deadline is None:
                deadline = time.time() + BATCH_TIMEOUT_S
            elif time.time() >= deadline:
                break
        await asyncio.sleep(POLL_INTERVAL_S)

    async with app.state.lock:
        batch = app.state.pending[:BATCH_SIZE]
        app.state.pending = app.state.pending[BATCH_SIZE:]
    return batch


async def _batch_loop() -> None:
    while True:
        batch = await _form_batch()
        if not batch:
            await asyncio.sleep(POLL_INTERVAL_S)
            continue
        try:
            await _process_batch(batch)
        except Exception as exc:  # surface failures to callers instead of hanging them
            for item in batch:
                if not item.future.done():
                    item.future.set_exception(exc)


async def _process_batch(batch: List[_PendingItem]) -> None:
    tokenizer = app.state.tokenizer
    model = app.state.model
    cfg = model.config
    device = app.state.device

    app.state.batch_counter += 1
    batch_tag = app.state.batch_counter

    cache = ContiguousKVCache(
        num_layers=cfg.n_layer, num_heads=cfg.n_head, head_dim=cfg.head_dim,
        max_seq_len=cfg.n_positions, device=device,
    )

    slots: List[_Slot] = []
    for i, item in enumerate(batch):
        sid = f"b{batch_tag}-s{i}"
        prompt_ids = tokenizer.encode(item.req.prompt)
        max_len = len(prompt_ids) + item.req.max_tokens
        cache.allocate(sid, max_len=max_len)
        logits = model.prefill(torch.tensor(prompt_ids, dtype=torch.long), sid, cache)
        next_id = int(torch.argmax(logits).item())
        finished = next_id == tokenizer.eos_token_id or item.req.max_tokens <= 1
        slots.append(_Slot(
            sid=sid, req=item.req, future=item.future,
            generated=[next_id], position=len(prompt_ids), finished=finished,
        ))

    # All BATCH_SIZE slots' allocations are in by this point and the decode
    # loop below only ever reuses them (no new slots, no growth past
    # max_len) -- so this is the batch's true peak, not just a snapshot.
    app.state.peak_reserved_bytes = max(
        app.state.peak_reserved_bytes, cache.reserved_bytes_for_active()
    )

    max_tokens_in_batch = max(s.req.max_tokens for s in slots)
    step = 1
    # Every slot is stepped every iteration -- including ones that already
    # finished -- until the whole batch is done. A finished slot's output
    # is simply discarded; that recomputation is the deliberate, visible
    # cost this baseline is here to demonstrate.
    while not all(s.finished for s in slots) and step < max_tokens_in_batch:
        token_ids = torch.tensor([s.generated[-1] for s in slots], dtype=torch.long)
        positions = torch.tensor([s.position for s in slots], dtype=torch.long)
        sids = [s.sid for s in slots]
        logits = model.decode_step(token_ids, positions, sids, cache)
        next_ids = torch.argmax(logits, dim=-1)
        for i, s in enumerate(slots):
            if s.finished:
                continue
            s.position += 1
            nid = int(next_ids[i].item())
            s.generated.append(nid)
            if nid == tokenizer.eos_token_id or len(s.generated) >= s.req.max_tokens:
                s.finished = True
        step += 1

    for s in slots:
        text = tokenizer.decode(s.generated, skip_special_tokens=True)
        cache.free(s.sid)
        if not s.future.done():
            s.future.set_result(text)


@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest) -> GenerateResponse:
    start = time.time()
    loop = asyncio.get_running_loop()
    future = loop.create_future()
    async with app.state.lock:
        app.state.pending.append(_PendingItem(req=req, future=future))
    text = await future
    return GenerateResponse(text=text, latency_s=time.time() - start)


@app.get("/health")
async def health():
    return {"status": "ok", "mode": "static_batch", "pending": len(app.state.pending)}


@app.get("/memory")
async def memory():
    result = {"cache_peak_reserved_bytes": app.state.peak_reserved_bytes}
    if torch.cuda.is_available():
        result["gpu_peak_bytes_allocated"] = torch.cuda.max_memory_allocated()
        result["gpu_current_bytes_allocated"] = torch.cuda.memory_allocated()
    return result


@app.post("/memory/reset")
async def memory_reset():
    app.state.peak_reserved_bytes = 0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    return {"status": "ok"}