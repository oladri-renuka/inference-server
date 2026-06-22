"""
Unit tests for the paged KV-cache allocator, in isolation from the model.

Per the project's build order, this allocator is meant to be verified
correct BEFORE the continuous batching scheduler is built on top of it --
the scheduler depends on these invariants holding:
  - two active sequences never share a physical block
  - blocks are returned to the free pool the instant a sequence frees
  - reads return exactly the tokens written, in order, nothing more
  - exhausting the pool raises rather than silently corrupting state

Run with: pytest tests/test_paged_cache.py -v
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import pytest

from src.paged_cache import PagedKVCache, OutOfBlocksError

NUM_LAYERS = 2
NUM_HEADS = 4
HEAD_DIM = 8
BLOCK_SIZE = 4


def make_cache(num_blocks=8):
    return PagedKVCache(
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS,
        head_dim=HEAD_DIM,
        block_size=BLOCK_SIZE,
        num_blocks=num_blocks,
    )


def kv(value):
    # Force float32 explicitly: torch.full() infers dtype from the Python
    # type of `value`, and every call site here passes an int (`pos`), so
    # without this cast it silently builds int64 tensors. The cache itself
    # is float32, so two independently-built kv() calls compared via
    # torch.allclose() then raise "Float did not match Long" -- a test-
    # helper bug, not a cache bug.
    value = float(value)
    k = torch.full((NUM_HEADS, HEAD_DIM), value, dtype=torch.float32)
    v = torch.full((NUM_HEADS, HEAD_DIM), value + 0.5, dtype=torch.float32)
    return k, v


def test_single_sequence_write_and_read_roundtrip():
    cache = make_cache()
    for pos in range(10):
        k, v = kv(pos)
        cache.write("seq-a", layer_idx=0, pos=pos, k=k, v=v)

    k_hist, v_hist = cache.read("seq-a", layer_idx=0)
    assert k_hist.shape == (10, NUM_HEADS, HEAD_DIM)
    for pos in range(10):
        expected_k, expected_v = kv(pos)
        assert torch.allclose(k_hist[pos], expected_k)
        assert torch.allclose(v_hist[pos], expected_v)


def test_blocks_allocated_on_demand_not_up_front():
    cache = make_cache(num_blocks=8)
    assert cache.num_free_blocks == 8
    cache.write("seq-a", 0, 0, *kv(0))
    # one token written, block_size=4 -> exactly one block consumed so far
    assert cache.num_free_blocks == 7
    for pos in range(1, 4):
        cache.write("seq-a", 0, pos, *kv(pos))
    assert cache.num_free_blocks == 7  # still fits in the first block
    cache.write("seq-a", 0, 4, *kv(4))  # 5th token -> needs a 2nd block
    assert cache.num_free_blocks == 6


def test_no_two_active_sequences_share_a_block():
    cache = make_cache(num_blocks=8)
    for seq_id in ["seq-a", "seq-b", "seq-c"]:
        for pos in range(5):
            cache.write(seq_id, 0, pos, *kv(pos))

    all_blocks_in_use = []
    for seq_id in ["seq-a", "seq-b", "seq-c"]:
        all_blocks_in_use.extend(cache.block_table[seq_id])

    assert len(all_blocks_in_use) == len(set(all_blocks_in_use)), (
        "two sequences were assigned the same physical block"
    )


def test_free_returns_blocks_to_pool_and_clears_state():
    cache = make_cache(num_blocks=8)
    for pos in range(9):  # spans 3 blocks (block_size=4)
        cache.write("seq-a", 0, pos, *kv(pos))
    assert cache.num_free_blocks == 5

    cache.free("seq-a")
    assert cache.num_free_blocks == 8
    assert "seq-a" not in cache.block_table
    assert "seq-a" not in cache.seq_len


def test_freed_blocks_are_reusable_by_a_new_sequence():
    cache = make_cache(num_blocks=4)  # only 4 blocks total, 16 tokens
    for pos in range(16):
        cache.write("seq-a", 0, pos, *kv(pos))
    assert cache.num_free_blocks == 0

    cache.free("seq-a")
    assert cache.num_free_blocks == 4

    # a brand-new sequence can now claim those exact blocks
    for pos in range(16):
        cache.write("seq-b", 0, pos, *kv(pos + 100))
    k_hist, _ = cache.read("seq-b", 0)
    assert torch.allclose(k_hist[0], kv(100)[0])


def test_pool_exhaustion_raises_instead_of_corrupting():
    cache = make_cache(num_blocks=2)  # 2 blocks * block_size 4 = 8 tokens total
    for pos in range(8):
        cache.write("seq-a", 0, pos, *kv(pos))
    assert cache.num_free_blocks == 0

    with pytest.raises(OutOfBlocksError):
        cache.write("seq-a", 0, 8, *kv(8))  # would need a 3rd block; none free

    # state must be unchanged after the failed write
    assert cache.seq_len["seq-a"] == 8
    k_hist, _ = cache.read("seq-a", 0)
    assert k_hist.shape[0] == 8


def test_can_admit_reflects_free_block_count():
    cache = make_cache(num_blocks=2)  # 8 tokens of capacity, block_size=4
    assert cache.can_admit(prompt_len=8) is True
    assert cache.can_admit(prompt_len=9) is False

    cache.write("seq-a", 0, 0, *kv(0))  # consumes one block (4 tokens worth)
    assert cache.can_admit(prompt_len=4) is True   # exactly the 1 remaining block
    assert cache.can_admit(prompt_len=5) is False  # needs 2 more blocks, only 1 free


def test_blocks_needed_for_step_counts_only_crossings():
    cache = make_cache(num_blocks=8)  # block_size=4
    cache.write("seq-a", 0, 0, *kv(0))
    cache.write("seq-a", 0, 1, *kv(1))
    cache.write("seq-a", 0, 2, *kv(2))  # 3 tokens in; still inside block 0
    cache.write("seq-b", 0, 0, *kv(0))
    cache.write("seq-b", 0, 1, *kv(1))
    cache.write("seq-b", 0, 2, *kv(2))
    cache.write("seq-b", 0, 3, *kv(3))  # 4 tokens in; block 0 exactly full

    # seq-a's next write (pos=3) still fits in its existing block -> 0 needed.
    # seq-b's next write (pos=4) would cross into a brand-new block -> 1 needed.
    needed = cache.blocks_needed_for_step([("seq-a", 3), ("seq-b", 4)])
    assert needed == 1


def test_blocks_needed_for_step_for_brand_new_sequence():
    cache = make_cache(num_blocks=8)
    # a sequence with no entry in block_table yet always needs its first block
    assert cache.blocks_needed_for_step([("seq-new", 0)]) == 1


def test_blocks_needed_for_step_matches_actual_consumption():
    """blocks_needed_for_step's prediction must agree with what write()
    actually consumes -- this is the invariant the scheduler's pre-check
    relies on to make mid-decode-step OutOfBlocksError structurally
    impossible (see batcher.py run_forever)."""
    cache = make_cache(num_blocks=8)  # block_size=4
    for pos in range(8):  # fills exactly 2 full blocks: positions 0-3, 4-7
        cache.write("seq-a", 0, pos, *kv(pos))
    free_before = cache.num_free_blocks

    # pos=8 is the first position of a 3rd block -> a crossing, 1 new block.
    predicted = cache.blocks_needed_for_step([("seq-a", 8)])
    cache.write("seq-a", 0, 8, *kv(8))
    actual_consumed = free_before - cache.num_free_blocks
    assert predicted == actual_consumed == 1

    # pos=9 still fits in the block pos=8 just allocated (positions 8-11) ->
    # no crossing, 0 new blocks.
    predicted_next = cache.blocks_needed_for_step([("seq-a", 9)])
    free_before_next = cache.num_free_blocks
    cache.write("seq-a", 0, 9, *kv(9))
    actual_consumed_next = free_before_next - cache.num_free_blocks
    assert predicted_next == actual_consumed_next == 0


def test_multiple_layers_are_independent():
    cache = make_cache(num_blocks=8)
    cache.write("seq-a", layer_idx=0, pos=0, k=torch.ones(NUM_HEADS, HEAD_DIM),
                v=torch.ones(NUM_HEADS, HEAD_DIM))
    cache.write("seq-a", layer_idx=1, pos=0, k=torch.zeros(NUM_HEADS, HEAD_DIM),
                v=torch.zeros(NUM_HEADS, HEAD_DIM))

    k0, _ = cache.read("seq-a", layer_idx=0)
    k1, _ = cache.read("seq-a", layer_idx=1)
    assert torch.allclose(k0[0], torch.ones(NUM_HEADS, HEAD_DIM))
    assert torch.allclose(k1[0], torch.zeros(NUM_HEADS, HEAD_DIM))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))