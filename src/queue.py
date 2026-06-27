"""
Request queue shared between the HTTP layer and the continuous batching
scheduler.

This is a plain deque, not asyncio.Queue, deliberately: the scheduler
needs to PEEK at the next request (to check whether the paged cache has
room for it) without committing to removing it from the queue, and it
needs to push a request back to the FRONT when admission fails this tick
so retry order stays fair. asyncio.Queue supports neither operation
cleanly. Safety comes from single-threaded asyncio semantics (there is
exactly one event loop; nothing here ever awaits mid-mutation), not from
any locking.
"""

import asyncio
import itertools
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional

_request_id_counter = itertools.count(1)


@dataclass
class GenerationRequest:
    prompt: str
    max_tokens: int
    prompt_ids: List[int]
    arrival_time: float = field(default_factory=time.time)
    request_id: int = field(default_factory=lambda: next(_request_id_counter))
    result: "asyncio.Future" = field(
        default_factory=lambda: asyncio.get_running_loop().create_future()
    )
    stream: bool = False
    token_queue: Optional["asyncio.Queue"] = field(default=None, repr=False)

    # mutated by model_runner.py as generation proceeds
    generated_ids: List[int] = field(default_factory=list)
    position: int = 0  # next absolute position to write into the cache


class RequestQueue:
    def __init__(self):
        self._pending: Deque[GenerationRequest] = deque()

    def submit(self, prompt: str, max_tokens: int, prompt_ids: List[int],
               stream: bool = False) -> GenerationRequest:
        req = GenerationRequest(prompt=prompt, max_tokens=max_tokens, prompt_ids=prompt_ids,
                                stream=stream)
        if stream:
            req.token_queue = asyncio.Queue()
        self._pending.append(req)
        return req

    def peek(self) -> Optional[GenerationRequest]:
        return self._pending[0] if self._pending else None

    def popleft(self) -> GenerationRequest:
        return self._pending.popleft()

    def push_front(self, req: GenerationRequest) -> None:
        """Used when a request couldn't be admitted this tick (e.g. not
        enough free KV-cache blocks) -- it goes back to the FRONT so it's
        retried next tick ahead of requests that arrived later."""
        self._pending.appendleft(req)

    def __len__(self) -> int:
        return len(self._pending)
