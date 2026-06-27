"""
Continuous batching scheduler.

At every tick:
  1. ADMIT: while there's room in the active batch (< max_batch_size) and
     the paged cache has enough free blocks for the next queued request's
     prompt, pull it off the queue and prefill it straight into the active
     batch. If the cache doesn't have room, leave it queued and try again
     next tick -- never crash on a full cache (see "Common Issues" in the
     project doc: "Scheduler deadlocks when no free blocks").
  2. DECODE: run exactly one batched forward pass, advancing every
     sequence currently in the active batch by one token.
  3. EVICT: any sequence that just hit EOS or its own max_tokens is
     removed from the active batch and its KV-cache blocks are freed
     IMMEDIATELY -- which is the actual mechanism that lets a short
     request finish and return without waiting for longer requests in the
     same batch, and is also what makes those blocks available for a
     newly queued request on the very next tick.

This is what makes continuous batching different from static batching:
admission and eviction both happen at decode-step granularity instead of
batch granularity, so the GPU is never idle waiting for a slow sequence to
finish and a fast sequence is never held hostage waiting for one either.
"""

import asyncio
import logging
from typing import Dict

from . import model_runner
from .paged_cache import OutOfBlocksError, PagedKVCache
from .queue import GenerationRequest, RequestQueue

logger = logging.getLogger("batcher")


class ContinuousBatcher:
    def __init__(
        self,
        model,
        cache: PagedKVCache,
        queue: RequestQueue,
        tokenizer,
        max_batch_size: int = 4,
        tick_sleep: float = 0.0,
    ):
        self.model = model
        self.cache = cache
        self.queue = queue
        self.tokenizer = tokenizer
        self.max_batch_size = max_batch_size
        self.tick_sleep = tick_sleep
        self.active: Dict[int, GenerationRequest] = {}
        self._stop = False

        # lightweight running counters, surfaced on /health for the
        # benchmark report's "what actually happened" sanity check
        self.total_admitted = 0
        self.total_finished = 0
        self.total_preemptions = 0

    def _try_admit(self) -> None:
        while len(self.active) < self.max_batch_size and len(self.queue) > 0:
            req = self.queue.peek()
            if not self.cache.can_admit(len(req.prompt_ids)):
                break  # not enough free blocks right now; retry next tick
            self.queue.popleft()
            try:
                already_finished = model_runner.run_prefill(
                    self.model, self.cache, req, self.tokenizer.eos_token_id
                )
            except OutOfBlocksError:
                # Lost a race against our own can_admit() check (shouldn't
                # normally happen since nothing else allocates between the
                # check and the prefill, but fail safe rather than crash).
                self.cache.free(req.request_id)
                self.queue.push_front(req)
                break
            self.total_admitted += 1
            if already_finished:
                self._finish(req)
            else:
                self.active[req.request_id] = req

    def _finish(self, req: GenerationRequest) -> None:
        self.cache.free(req.request_id)
        self.active.pop(req.request_id, None)
        self.total_finished += 1
        text = self.tokenizer.decode(req.generated_ids, skip_special_tokens=True)
        if req.stream and req.token_queue is not None:
            req.token_queue.put_nowait(None)
        if not req.result.done():
            req.result.set_result(text)

    def _preempt_victim(self) -> None:
        """Called proactively, before a decode step starts, when the cache
        doesn't have enough free blocks for everything that step is about
        to write. Evicts the most-recently-admitted active sequence, frees
        its blocks, and re-queues it from scratch.

        This is recompute-based preemption -- one of the two strategies
        the paged-attention paper describes for handling cache pressure
        (the other being swap-to-host-memory, which this project doesn't
        implement; see README "Known Limitations"). Recompute is simple
        and always correct, at the cost of throwing away the victim's
        progress so far.
        """
        if not self.active:
            return
        victim_id = max(self.active.keys())  # most recently admitted
        victim = self.active.pop(victim_id)
        self.cache.free(victim_id)
        victim.generated_ids = []
        victim.position = 0
        self.total_preemptions += 1
        self.queue.push_front(victim)

    async def run_forever(self) -> None:
        while not self._stop:
            self._try_admit()
            if self.active:
                # Guarantee every sequence in this decode step has a free
                # block available BEFORE the forward pass starts. A decode
                # step writes K/V one layer at a time across every active
                # sequence; discovering exhaustion mid-forward-pass (by
                # catching OutOfBlocksError from write()) would be too
                # late -- sequences processed earlier in that pass (and
                # earlier layers of the sequence that fails) would already
                # have this step's cache entries applied while the rest of
                # the step, including bumping req.position, never runs.
                # That leaves seq_len bookkeeping ahead of what later
                # layers actually contain. Checking capacity up front
                # makes that partial-write state structurally impossible
                # instead of catching it after the fact.
                seq_positions = [(req.request_id, req.position) for req in self.active.values()]
                needed = self.cache.blocks_needed_for_step(seq_positions)
                while needed > self.cache.num_free_blocks and self.active:
                    self._preempt_victim()
                    seq_positions = [(req.request_id, req.position) for req in self.active.values()]
                    needed = self.cache.blocks_needed_for_step(seq_positions)

            if self.active:
                try:
                    finished_ids = model_runner.run_decode_step(
                        self.model, self.cache, list(self.active.values()), self.tokenizer.eos_token_id
                    )
                except OutOfBlocksError as exc:
                    # Should be unreachable given the pre-check above. If
                    # this ever fires, blocks_needed_for_step's accounting
                    # has drifted from write()'s actual behavior -- treat
                    # it as a bug to investigate, not steady-state cache
                    # pressure to paper over.
                    logger.error(
                        "OutOfBlocksError survived the pre-admission check (%s) -- this means "
                        "blocks_needed_for_step disagrees with write(), which is a bug.", exc
                    )
                    self._preempt_victim()
                    finished_ids = []
                for rid in finished_ids:
                    self._finish(self.active[rid])
            await asyncio.sleep(self.tick_sleep)

    def stop(self) -> None:
        self._stop = True