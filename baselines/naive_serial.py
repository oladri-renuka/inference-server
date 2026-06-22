"""
Naive serial baseline.

One request at a time: accept it, run the model token-by-token to
completion, return the result, only then accept the next request. The GPU
(or CPU) sits idle waiting for the next request to arrive, and is poorly
utilized even while "busy" because the effective batch size is always 1.

This is the floor every other server in this project is benchmarked
against. Uses the exact same gpt2_model.py forward pass as the continuous
+ paged server -- only the cache backend (ContiguousKVCache, one full
pre-allocated tensor per request) and the complete absence of batching
differ.

Run:
    uvicorn baselines.naive_serial:app --host 0.0.0.0 --port 8201
    # (run.py defaults to 8201, not 8001 -- some RunPod templates run an
    # nginx process on 8001 that will shadow this server; see run.py's
    # SERVERS dict comment for the full story)
"""

import asyncio
import os
import sys
import time

import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import GPT2TokenizerFast

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.contiguous_cache import ContiguousKVCache
from src.gpt2_model import GPT2FromScratch

app = FastAPI(title="Naive Serial Baseline")


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 100


class GenerateResponse(BaseModel):
    text: str
    latency_s: float


@app.on_event("startup")
async def startup() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    app.state.device = device
    app.state.tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    app.state.model = GPT2FromScratch.from_pretrained_gpt2(device=device)
    # Forces true one-request-at-a-time processing even though uvicorn can
    # accept connections concurrently -- without this, two requests' model
    # calls could interleave on the GPU and this wouldn't be "naive serial"
    # anymore.
    app.state.lock = asyncio.Lock()
    app.state.request_counter = 0
    # High-water mark of reserved_bytes_for_active() across every
    # per-request cache this server has constructed. A fresh ContiguousKVCache
    # is created and freed inside every /generate call, so there's no
    # single long-lived cache object to ask "what was your peak" the way
    # server.py can ask PagedKVCache -- this accumulator on app.state is
    # the equivalent for a cache backend that doesn't persist between
    # requests.
    app.state.peak_reserved_bytes = 0


@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest) -> GenerateResponse:
    start = time.time()
    async with app.state.lock:
        model = app.state.model
        tokenizer = app.state.tokenizer
        cfg = model.config
        device = app.state.device

        app.state.request_counter += 1
        seq_id = f"req-{app.state.request_counter}"

        prompt_ids = tokenizer.encode(req.prompt)
        max_len = len(prompt_ids) + req.max_tokens
        cache = ContiguousKVCache(
            num_layers=cfg.n_layer,
            num_heads=cfg.n_head,
            head_dim=cfg.head_dim,
            max_seq_len=max_len,
            device=device,
        )

        logits = model.prefill(torch.tensor(prompt_ids, dtype=torch.long), seq_id, cache)
        # ContiguousKVCache allocates lazily on first write(), which prefill
        # just triggered -- this is the first point where reserved_bytes_for_active()
        # reflects real allocation, and a per-request cache never grows
        # past this one allocation, so checking once here is enough.
        app.state.peak_reserved_bytes = max(app.state.peak_reserved_bytes, cache.reserved_bytes_for_active())
        generated = [int(torch.argmax(logits).item())]
        position = len(prompt_ids)

        for _ in range(req.max_tokens - 1):
            if generated[-1] == tokenizer.eos_token_id:
                break
            token_ids = torch.tensor([generated[-1]], dtype=torch.long)
            positions = torch.tensor([position], dtype=torch.long)
            step_logits = model.decode_step(token_ids, positions, [seq_id], cache)
            next_id = int(torch.argmax(step_logits[0]).item())
            generated.append(next_id)
            position += 1

        text = tokenizer.decode(generated, skip_special_tokens=True)
        cache.free(seq_id)

    return GenerateResponse(text=text, latency_s=time.time() - start)


@app.get("/health")
async def health():
    return {"status": "ok", "mode": "naive_serial"}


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