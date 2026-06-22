"""
The optimized server: continuous batching + paged KV-cache.

POST /generate enqueues a request and awaits the scheduler's result
future -- it does NOT run the model inline. The actual generation happens
in ContinuousBatcher.run_forever(), started once as a background asyncio
task at startup, which is the component admitting, stepping, and evicting
requests (src/batcher.py).

Run:
    uvicorn src.server:app --host 0.0.0.0 --port 8000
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
from src.batcher import ContinuousBatcher
from src.gpt2_model import GPT2FromScratch
from src.paged_cache import PagedKVCache
from src.queue import RequestQueue

MAX_BATCH_SIZE = int(os.environ.get("MAX_BATCH_SIZE", 4))
BLOCK_SIZE = int(os.environ.get("BLOCK_SIZE", 16))
NUM_BLOCKS = int(os.environ.get("NUM_BLOCKS", 256))  # 256 * 16 = 4,096 tokens of cache capacity -- right-sized for MAX_BATCH_SIZE=4, see paged_cache.py sizing math

app = FastAPI(title="Continuous Batching + Paged KV-Cache Server")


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
    cfg = app.state.model.config

    app.state.cache = PagedKVCache(
        num_layers=cfg.n_layer,
        num_heads=cfg.n_head,
        head_dim=cfg.head_dim,
        block_size=BLOCK_SIZE,
        num_blocks=NUM_BLOCKS,
        device=device,
    )
    app.state.queue = RequestQueue()
    app.state.batcher = ContinuousBatcher(
        model=app.state.model,
        cache=app.state.cache,
        queue=app.state.queue,
        tokenizer=app.state.tokenizer,
        max_batch_size=MAX_BATCH_SIZE,
    )
    app.state.batcher_task = asyncio.create_task(app.state.batcher.run_forever())


@app.on_event("shutdown")
async def shutdown() -> None:
    app.state.batcher.stop()
    app.state.batcher_task.cancel()


@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest) -> GenerateResponse:
    start = time.time()
    prompt_ids = app.state.tokenizer.encode(req.prompt)
    gen_req = app.state.queue.submit(req.prompt, req.max_tokens, prompt_ids)
    text = await gen_req.result
    return GenerateResponse(text=text, latency_s=time.time() - start)


@app.get("/health")
async def health():
    batcher = app.state.batcher
    return {
        "status": "ok",
        "mode": "continuous_batching_paged",
        "active_sequences": len(batcher.active),
        "queued": len(app.state.queue),
        "free_blocks": app.state.cache.num_free_blocks,
        "total_blocks": app.state.cache.num_blocks,
        "total_admitted": batcher.total_admitted,
        "total_finished": batcher.total_finished,
        "total_preemptions": batcher.total_preemptions,
    }


@app.get("/memory")
async def memory():
    """Peak memory since the last reset, plus the paged cache's own
    accounting -- used vs. allocated -- for the memory-efficiency
    comparison against the contiguous baselines (project doc Step 6)."""
    cache = app.state.cache
    result = {
        "cache_bytes_in_use": cache.memory_bytes_in_use(),
        "cache_pool_bytes_allocated": cache.pool_bytes_allocated(),
    }
    if torch.cuda.is_available():
        result["gpu_peak_bytes_allocated"] = torch.cuda.max_memory_allocated()
        result["gpu_current_bytes_allocated"] = torch.cuda.memory_allocated()
    return result


@app.post("/memory/reset")
async def memory_reset():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    return {"status": "ok"}
