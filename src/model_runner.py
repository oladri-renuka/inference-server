"""
Bridges GenerationRequest objects (src/queue.py) to the raw model forward
pass (src/gpt2_model.py). The scheduler (src/batcher.py) only ever calls
these two functions -- it never touches model internals directly.

Decoding is greedy (argmax) throughout this project, deliberately: the
benchmark is about serving infrastructure (batching, paging), not sampling
quality, and greedy decoding makes runs deterministic and comparable
across the three servers without sampling-seed noise muddying the numbers.
"""

from typing import List

import torch

EOS_TOKEN_ID = 50256  # GPT-2's <|endoftext|>


@torch.no_grad()
def run_prefill(model, cache, req, eos_token_id: int = EOS_TOKEN_ID) -> bool:
    """Runs a brand-new request's full prompt through the model, writing
    its KV-cache, and produces its first generated token.

    Returns True if the request is ALREADY finished after this single
    token (immediate EOS, or max_tokens == 1) -- the scheduler should not
    add it to the active decode batch in that case."""
    logits = model.prefill(torch.tensor(req.prompt_ids, dtype=torch.long), req.request_id, cache)
    next_id = int(torch.argmax(logits).item())
    req.position = len(req.prompt_ids)
    req.generated_ids.append(next_id)
    if req.stream and req.token_queue is not None:
        req.token_queue.put_nowait(next_id)
    return next_id == eos_token_id or len(req.generated_ids) >= req.max_tokens


@torch.no_grad()
def run_decode_step(model, cache, active_reqs: List, eos_token_id: int = EOS_TOKEN_ID) -> List[int]:
    """Advances every currently-active request by exactly one token in a
    single batched forward pass. Returns the request_ids that just
    finished (hit EOS or their own max_tokens) so the caller can evict and
    free them.
    """
    token_ids = torch.tensor([r.generated_ids[-1] for r in active_reqs], dtype=torch.long)
    positions = torch.tensor([r.position for r in active_reqs], dtype=torch.long)
    seq_ids = [r.request_id for r in active_reqs]

    logits = model.decode_step(token_ids, positions, seq_ids, cache)  # (N, vocab_size)
    next_ids = torch.argmax(logits, dim=-1)

    finished_ids = []
    for i, req in enumerate(active_reqs):
        nid = int(next_ids[i].item())
        req.generated_ids.append(nid)
        req.position += 1
        if req.stream and req.token_queue is not None:
            req.token_queue.put_nowait(nid)
        if nid == eos_token_id or len(req.generated_ids) >= req.max_tokens:
            finished_ids.append(req.request_id)
    return finished_ids
