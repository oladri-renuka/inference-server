"""
Minimal from-scratch GPT-2 forward pass with a pluggable KV-cache backend.

This re-implements the GPT-2 forward pass by hand (no `transformers`
GPT2Model / generate() call in the inference path) so attention reads and
writes go through OUR OWN cache abstraction instead of HuggingFace's
internal `past_key_values`. Pretrained GPT-2-124M weights are loaded from
HuggingFace purely to get correct, recognizable output text -- the math
that runs at inference time is the code below, not transformers' code.

Two entry points, matching how a real continuous-batching server actually
operates on a sequence:

  prefill(prompt_ids, seq_id, cache)
      Processes a brand-new sequence's full prompt in one parallel,
      causally-masked pass (standard transformer prefill) and populates
      its KV-cache. Returns logits for the next token.

  decode_step(token_ids, positions, seq_ids, cache)
      Advances a batch of N *currently active* sequences by exactly one
      token each, in a single pass. Sequences in this batch can be at
      completely different positions / have completely different history
      lengths (that's the whole point of continuous batching) -- so the
      per-token linear/MLP/layernorm math is batched across all N in one
      matmul (those operations don't care how long each sequence's history
      is), but the *attention score* computation gathers each sequence's
      own KV history via the cache interface and is computed per-sequence
      in a Python loop.

      That Python loop is the one place this implementation is a
      reference implementation rather than a production one: a real
      kernel (e.g. vLLM's PagedAttention CUDA kernel) vectorizes exactly
      this gather-and-attend step across the whole batch on the GPU. Doing
      it in Python is correct and is exactly the algorithm being run, just
      without the kernel fusion. See README "Known Limitations".

Cache interface expected (duck-typed -- satisfied by both
ContiguousKVCache and PagedKVCache, which is what makes it possible to run
identical model code against either baseline or optimized cache backends):

    cache.write(seq_id, layer_idx, pos, k, v)   # k, v: (n_head, head_dim)
    cache.read(seq_id, layer_idx) -> (k, v)     # k, v: (seq_len, n_head, head_dim)
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPT2Config:
    vocab_size: int = 50257
    n_positions: int = 1024
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12
    layer_norm_epsilon: float = 1e-5

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head


class GPT2Block(nn.Module):
    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_attn_proj = nn.Linear(config.n_embd, config.n_embd)
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.c_mlp_proj = nn.Linear(4 * config.n_embd, config.n_embd)

    def _qkv(self, x: torch.Tensor):
        n_head, head_dim = self.config.n_head, self.config.head_dim
        T = x.shape[0]
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.config.n_embd, dim=-1)
        q = q.view(T, n_head, head_dim)
        k = k.view(T, n_head, head_dim)
        v = v.view(T, n_head, head_dim)
        return q, k, v

    def _mlp(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c_fc(x)
        h = F.gelu(h, approximate="tanh")
        return self.c_mlp_proj(h)

    def forward_prefill(self, x: torch.Tensor, seq_id, layer_idx: int, cache):
        """x: (L, n_embd) for one brand-new sequence. Standard causal masked
        attention computed over the whole prompt at once, with every
        position's K/V also written into the cache as we go."""
        L = x.shape[0]
        head_dim = self.config.head_dim
        residual = x
        h = self.ln_1(x)
        q, k, v = self._qkv(h)  # each (L, n_head, head_dim)

        for t in range(L):
            cache.write(seq_id, layer_idx, t, k[t], v[t])

        qh = q.transpose(0, 1)  # (n_head, L, head_dim)
        kh = k.transpose(0, 1)
        vh = v.transpose(0, 1)
        scores = (qh @ kh.transpose(-1, -2)) / math.sqrt(head_dim)  # (n_head, L, L)
        causal_mask = torch.triu(
            torch.ones(L, L, dtype=torch.bool, device=x.device), diagonal=1
        )
        scores = scores.masked_fill(causal_mask, float("-inf"))
        probs = F.softmax(scores, dim=-1)
        attn_out = probs @ vh  # (n_head, L, head_dim)
        attn_out = attn_out.transpose(0, 1).reshape(L, self.config.n_embd)
        attn_out = self.c_attn_proj(attn_out)
        x = residual + attn_out

        residual = x
        x = residual + self._mlp(self.ln_2(x))
        return x

    def forward_decode(self, x: torch.Tensor, positions: torch.Tensor, seq_ids, layer_idx: int, cache):
        """x: (N, n_embd), exactly one new token per currently-active
        sequence. Each sequence attends over its OWN KV history gathered
        from the cache -- a Python loop because history lengths differ
        across sequences in the batch (this is the part a fused kernel
        would vectorize; see module docstring)."""
        N = x.shape[0]
        n_head, head_dim = self.config.n_head, self.config.head_dim
        residual = x
        h = self.ln_1(x)
        q, k, v = self._qkv(h)  # each (N, n_head, head_dim)

        attn_out = torch.empty(N, n_head, head_dim, dtype=x.dtype, device=x.device)
        for i in range(N):
            pos = int(positions[i])
            cache.write(seq_ids[i], layer_idx, pos, k[i], v[i])
            k_hist, v_hist = cache.read(seq_ids[i], layer_idx)  # (hist_len, n_head, head_dim)
            qi = q[i].unsqueeze(1)              # (n_head, 1, head_dim)
            ki = k_hist.transpose(0, 1)         # (n_head, hist_len, head_dim)
            vi = v_hist.transpose(0, 1)
            scores = (qi @ ki.transpose(-1, -2)) / math.sqrt(head_dim)  # (n_head, 1, hist_len)
            probs = F.softmax(scores, dim=-1)
            attn_out[i] = (probs @ vi).squeeze(1)  # (n_head, head_dim)

        attn_out = attn_out.reshape(N, self.config.n_embd)
        attn_out = self.c_attn_proj(attn_out)
        x = residual + attn_out

        residual = x
        x = residual + self._mlp(self.ln_2(x))
        return x


class GPT2FromScratch(nn.Module):
    def __init__(self, config: GPT2Config = None):
        super().__init__()
        self.config = config or GPT2Config()
        c = self.config
        self.wte = nn.Embedding(c.vocab_size, c.n_embd)
        self.wpe = nn.Embedding(c.n_positions, c.n_embd)
        self.blocks = nn.ModuleList([GPT2Block(c) for _ in range(c.n_layer)])
        self.ln_f = nn.LayerNorm(c.n_embd, eps=c.layer_norm_epsilon)

    @torch.no_grad()
    def prefill(self, prompt_ids: torch.Tensor, seq_id, cache) -> torch.Tensor:
        """prompt_ids: 1D LongTensor (L,). Returns next-token logits, (vocab_size,)."""
        device = self.wte.weight.device
        prompt_ids = prompt_ids.to(device)
        L = prompt_ids.shape[0]
        positions = torch.arange(L, device=device)
        x = self.wte(prompt_ids) + self.wpe(positions)
        for layer_idx, block in enumerate(self.blocks):
            x = block.forward_prefill(x, seq_id, layer_idx, cache)
        x = self.ln_f(x)
        return x[-1] @ self.wte.weight.T

    @torch.no_grad()
    def decode_step(self, token_ids: torch.Tensor, positions: torch.Tensor, seq_ids, cache) -> torch.Tensor:
        """token_ids, positions: 1D LongTensor (N,), one entry per active
        sequence. Returns logits, shape (N, vocab_size); row i is seq_ids[i]."""
        device = self.wte.weight.device
        token_ids = token_ids.to(device)
        positions = positions.to(device)
        x = self.wte(token_ids) + self.wpe(positions)
        for layer_idx, block in enumerate(self.blocks):
            x = block.forward_decode(x, positions, seq_ids, layer_idx, cache)
        x = self.ln_f(x)
        return x @ self.wte.weight.T

    @classmethod
    def from_pretrained_gpt2(cls, device: str = "cpu") -> "GPT2FromScratch":
        """Loads pretrained GPT-2-124M weights from HuggingFace into this
        from-scratch module. `transformers` is used ONLY to fetch and
        convert the weight tensors below -- none of its model or
        generation code runs at inference time; the forward pass above is
        what actually executes."""
        from transformers import GPT2LMHeadModel

        hf_model = GPT2LMHeadModel.from_pretrained("gpt2")
        hf_config = hf_model.config
        config = GPT2Config(
            vocab_size=hf_config.vocab_size,
            n_positions=hf_config.n_positions,
            n_embd=hf_config.n_embd,
            n_layer=hf_config.n_layer,
            n_head=hf_config.n_head,
            layer_norm_epsilon=hf_config.layer_norm_epsilon,
        )
        model = cls(config)
        sd = hf_model.state_dict()

        model.wte.weight.data.copy_(sd["transformer.wte.weight"])
        model.wpe.weight.data.copy_(sd["transformer.wpe.weight"])
        model.ln_f.weight.data.copy_(sd["transformer.ln_f.weight"])
        model.ln_f.bias.data.copy_(sd["transformer.ln_f.bias"])

        for i, block in enumerate(model.blocks):
            p = f"transformer.h.{i}."
            # NB: HuggingFace GPT-2 stores its attn/mlp projections as
            # Conv1D, whose weight layout is (in_features, out_features) --
            # the TRANSPOSE of nn.Linear's (out_features, in_features).
            # Forgetting this transpose is the single most common bug when
            # porting GPT-2 weights into a hand-written model -- output
            # would silently look like plausible-but-wrong token soup.
            block.ln_1.weight.data.copy_(sd[p + "ln_1.weight"])
            block.ln_1.bias.data.copy_(sd[p + "ln_1.bias"])
            block.c_attn.weight.data.copy_(sd[p + "attn.c_attn.weight"].T)
            block.c_attn.bias.data.copy_(sd[p + "attn.c_attn.bias"])
            block.c_attn_proj.weight.data.copy_(sd[p + "attn.c_proj.weight"].T)
            block.c_attn_proj.bias.data.copy_(sd[p + "attn.c_proj.bias"])
            block.ln_2.weight.data.copy_(sd[p + "ln_2.weight"])
            block.ln_2.bias.data.copy_(sd[p + "ln_2.bias"])
            block.c_fc.weight.data.copy_(sd[p + "mlp.c_fc.weight"].T)
            block.c_fc.bias.data.copy_(sd[p + "mlp.c_fc.bias"])
            block.c_mlp_proj.weight.data.copy_(sd[p + "mlp.c_proj.weight"].T)
            block.c_mlp_proj.bias.data.copy_(sd[p + "mlp.c_proj.bias"])

        model.eval()
        model.to(device)
        del hf_model
        return model
