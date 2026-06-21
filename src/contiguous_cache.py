"""
Naive contiguous KV-cache: every sequence gets its own pre-allocated
[max_seq_len, n_head, head_dim] tensor, sized for the maximum length that
sequence's request declared (prompt length + max_tokens) -- regardless of
whether the sequence actually finishes early (e.g. hits EOS at token 12 of
a requested 100). That gap between "reserved" and "actually used" is
exactly the memory waste PagedKVCache is built to eliminate.

Exposes the SAME write/read/free interface as PagedKVCache, so the model
code in gpt2_model.py is completely unaware of which cache backend it's
talking to -- the naive and optimized servers run byte-for-byte identical
attention math, which is what makes the benchmark comparison fair rather
than comparing two different model implementations.

One instance can hold multiple sequences at once (each gets its own
tensor, keyed by seq_id) -- the static batching baseline relies on this to
run several sequences' decode steps through one shared cache object.
"""

from typing import Dict, Optional, Tuple

import torch


class ContiguousKVCache:
    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        max_seq_len: int,
        dtype: torch.dtype = torch.float32,
        device: str = "cpu",
    ):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len  # default size if a per-call override isn't given
        self.dtype = dtype
        self.device = device
        self._k: Dict[object, torch.Tensor] = {}
        self._v: Dict[object, torch.Tensor] = {}
        self._allocated_len: Dict[object, int] = {}
        self.seq_len: Dict[object, int] = {}

    def allocate(self, seq_id, max_len: Optional[int] = None) -> None:
        """Pre-allocates the full [max_len, ...] tensor up front -- this
        single allocation, regardless of how much of it ends up used, is
        the wasteful step paging avoids."""
        max_len = max_len or self.max_seq_len
        self._k[seq_id] = torch.zeros(
            self.num_layers, max_len, self.num_heads, self.head_dim, dtype=self.dtype, device=self.device
        )
        self._v[seq_id] = torch.zeros_like(self._k[seq_id])
        self._allocated_len[seq_id] = max_len
        self.seq_len[seq_id] = 0

    def write(self, seq_id, layer_idx: int, pos: int, k: torch.Tensor, v: torch.Tensor) -> None:
        if seq_id not in self._k:
            self.allocate(seq_id)
        self._k[seq_id][layer_idx, pos] = k
        self._v[seq_id][layer_idx, pos] = v
        self.seq_len[seq_id] = max(self.seq_len.get(seq_id, 0), pos + 1)

    def read(self, seq_id, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        length = self.seq_len.get(seq_id, 0)
        return self._k[seq_id][layer_idx, :length], self._v[seq_id][layer_idx, :length]

    def free(self, seq_id) -> None:
        self._k.pop(seq_id, None)
        self._v.pop(seq_id, None)
        self._allocated_len.pop(seq_id, None)
        self.seq_len.pop(seq_id, None)

    def reserved_bytes_for_active(self) -> int:
        """Total bytes RESERVED for currently-allocated sequences -- this
        is allocated_len, not actual seq_len, which is the whole point:
        it's paid up front whether or not it's ever used."""
        total = 0
        for seq_id, tensor in self._k.items():
            total += tensor.numel() * tensor.element_size() * 2  # *2 for K and V
        return total

    def used_bytes_for_active(self) -> int:
        """Bytes that hold real, generated tokens right now (for
        comparison against reserved_bytes_for_active -- the gap between
        the two is the waste this cache backend incurs)."""
        total = 0
        for seq_id, length in self.seq_len.items():
            per_token = self.num_layers * self.num_heads * self.head_dim * self._k[seq_id].element_size()
            total += length * per_token * 2
        return total
