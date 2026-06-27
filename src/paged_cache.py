"""
Paged KV-cache allocator.

Mirrors OS virtual-memory paging: a fixed pool of fixed-size physical
blocks is allocated ONCE, up front. Each sequence gets a logical block
table -- "the tokens at positions [k*block_size, (k+1)*block_size) live in
physical block X" -- and physical blocks are handed out lazily as a
sequence grows, then returned to the free pool the instant the sequence
finishes. No sequence ever reserves memory for tokens it hasn't generated
yet, which is exactly what the naive ContiguousKVCache does and exactly
why it wastes memory whenever actual generated length < max_tokens.
"""

from typing import Dict, List, Tuple

import torch


class OutOfBlocksError(Exception):
    """Raised when the block pool is exhausted and a sequence needs a new
    physical block. Callers (the scheduler) are expected to catch this and
    back off / requeue rather than let it propagate -- see batcher.py."""


class PagedKVCache:
    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        block_size: int = 16,
        num_blocks: int = 512,
        dtype: torch.dtype = torch.float32,
        device: str = "cpu",
    ):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.device = device

        # Physical storage, allocated exactly once: every block, for every
        # layer, lives in one contiguous tensor. [num_layers, num_blocks,
        # block_size, num_heads, head_dim].
        self.k_blocks = torch.zeros(
            num_layers, num_blocks, block_size, num_heads, head_dim, dtype=dtype, device=device
        )
        self.v_blocks = torch.zeros_like(self.k_blocks)

        self.free_blocks: List[int] = list(range(num_blocks))
        self.block_table: Dict[object, List[int]] = {}
        self.seq_len: Dict[object, int] = {}
        # High-water mark of blocks-in-use, separate from the instantaneous
        # free_blocks count. A load test's /memory snapshot is taken AFTER
        # all requests finish, by which point every sequence has correctly
        # freed its blocks -- so memory_bytes_in_use() always reads back 0
        # at exactly the moment anyone checks it. That's not "this cache
        # used no memory," it's a snapshot-timing artifact. This tracks the
        # real peak instead.
        self._peak_blocks_in_use = 0

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_blocks)

    def can_admit(self, prompt_len: int) -> bool:
        """Would a brand-new sequence with this prompt length fit in the
        blocks we have free right now?"""
        blocks_needed = (prompt_len + self.block_size - 1) // self.block_size
        blocks_needed = max(blocks_needed, 1)
        return blocks_needed <= self.num_free_blocks

    def blocks_needed_for_step(self, seq_positions) -> int:
        """How many NEW physical blocks would be consumed if each
        (seq_id, pos) pair in seq_positions is written next.

        The scheduler calls this BEFORE running a batched decode step, not
        after, and preempts sequences until the answer is <= num_free_blocks.
        A decode step writes every active sequence's new K/V one layer at a
        time; if block exhaustion were instead discovered mid-forward-pass
        (by catching OutOfBlocksError from write()), some sequences would
        already have this step's cache entries applied at the layers
        processed so far and others would not, corrupting seq_len
        bookkeeping for no recoverable benefit. Checking capacity up front
        makes that situation structurally impossible instead of catching it
        after the fact.
        """
        needed = 0
        for seq_id, pos in seq_positions:
            block_idx_in_seq = pos // self.block_size
            current_blocks = len(self.block_table.get(seq_id, []))
            if block_idx_in_seq >= current_blocks:
                needed += 1
        return needed

    def _ensure_block(self, seq_id, pos: int) -> None:
        block_idx_in_seq = pos // self.block_size
        table = self.block_table.setdefault(seq_id, [])
        if block_idx_in_seq >= len(table):
            if not self.free_blocks:
                raise OutOfBlocksError(f"no free blocks available for sequence {seq_id!r}")
            phys_block = self.free_blocks.pop()
            table.append(phys_block)
            blocks_in_use = self.num_blocks - len(self.free_blocks)
            self._peak_blocks_in_use = max(self._peak_blocks_in_use, blocks_in_use)

    def write(self, seq_id, layer_idx: int, pos: int, k: torch.Tensor, v: torch.Tensor) -> None:
        self._ensure_block(seq_id, pos)
        block_idx_in_seq = pos // self.block_size
        offset = pos % self.block_size
        phys_block = self.block_table[seq_id][block_idx_in_seq]
        self.k_blocks[layer_idx, phys_block, offset] = k
        self.v_blocks[layer_idx, phys_block, offset] = v
        self.seq_len[seq_id] = max(self.seq_len.get(seq_id, 0), pos + 1)

    def read(self, seq_id, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        length = self.seq_len.get(seq_id, 0)
        if length == 0:
            empty = torch.zeros(0, self.num_heads, self.head_dim, device=self.device)
            return empty, empty
        table = self.block_table[seq_id]
        k_chunks, v_chunks = [], []
        remaining = length
        for phys_block in table:
            take = min(self.block_size, remaining)
            k_chunks.append(self.k_blocks[layer_idx, phys_block, :take])
            v_chunks.append(self.v_blocks[layer_idx, phys_block, :take])
            remaining -= take
            if remaining <= 0:
                break
        return torch.cat(k_chunks, dim=0), torch.cat(v_chunks, dim=0)

    def free(self, seq_id) -> None:
        for phys_block in self.block_table.pop(seq_id, []):
            self.free_blocks.append(phys_block)
        self.seq_len.pop(seq_id, None)

    def active_sequence_ids(self):
        return list(self.block_table.keys())

    def memory_bytes_in_use(self) -> int:
        """Bytes actually committed to active sequences right now (the
        number that matters for the paged-vs-naive memory comparison)."""
        used_blocks = self.num_blocks - len(self.free_blocks)
        per_block = self.block_size * self.num_heads * self.head_dim * self.k_blocks.element_size()
        return used_blocks * per_block * 2 * self.num_layers  # *2 for K and V

    def pool_bytes_allocated(self) -> int:
        """Total bytes the block pool occupies regardless of usage -- the
        one-time, fixed cost of the pool itself."""
        return self.k_blocks.numel() * self.k_blocks.element_size() * 2

    def peak_memory_bytes_in_use(self) -> int:
        """High-water mark of memory_bytes_in_use() since the cache was
        created (or since reset_peak() was last called). Use this, not
        memory_bytes_in_use(), for an after-the-fact benchmark snapshot --
        see the _peak_blocks_in_use comment in __init__ for why."""
        per_block = self.block_size * self.num_heads * self.head_dim * self.k_blocks.element_size()
        return self._peak_blocks_in_use * per_block * 2 * self.num_layers

    def reset_peak(self) -> None:
        """Resets the high-water mark to CURRENT usage (not to zero --
        zeroing unconditionally would understate the peak if called while
        sequences are still active). Safe to call between benchmark runs,
        where the previous run's requests have already fully drained."""
        self._peak_blocks_in_use = self.num_blocks - len(self.free_blocks)
