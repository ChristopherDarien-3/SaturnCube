"""Attention and Transformer family (A3)."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import register
from .sequence import Core, MambaBlock, SequenceModel, SeqNet, _CoreModel


def sinusoid(T, d, device, offset=0):
    """Sinusoidal position encodings for positions offset .. offset+T-1 (offset > 0 when streaming)."""
    pos = (torch.arange(T, device=device) + offset).float()[:, None]
    div = torch.exp(-math.log(10000.0) * torch.arange(0, d, 2, device=device).float() / d)
    pe = torch.zeros(T, d, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)[:, : d // 2]
    return pe


class RMSNorm(nn.Module):
    """Root-mean-square normalisation (Zhang & Sennrich, 2019): x / rms(x) * weight. No mean subtraction, no bias."""

    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps, self.weight = eps, nn.Parameter(torch.ones(d))

    def forward(self, x):
        return self.weight * x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def norm_layer(kind, d):
    """LayerNorm (the default) or RMSNorm by name."""
    if kind == "layernorm":
        return nn.LayerNorm(d)
    if kind == "rmsnorm":
        return RMSNorm(d)
    raise ValueError("norm must be 'layernorm' or 'rmsnorm', got %r" % (kind,))


class SwiGLU(nn.Module):
    """SwiGLU activation: split the last axis in two and return silu(first) * second."""

    def forward(self, x):
        a, b = x.chunk(2, dim=-1)
        return F.silu(a) * b


def apply_rope(x, offset=0, base=10000.0):
    """Rotary position embedding (Su et al., 2021) for (batch, heads, steps, head_dim), starting at `offset`.
    Rotates pairs of features by an angle proportional to the position, so a dot product depends on the distance only."""
    d = x.shape[-1]
    if d % 2:
        raise ValueError("RoPE needs an even head size, but head_dim is %d" % d)
    pos = torch.arange(offset, offset + x.shape[2], device=x.device, dtype=torch.float32)
    inv = base ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    angle = pos[:, None] * inv[None, :]
    cos, sin = angle.cos()[None, None], angle.sin()[None, None]
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)


_FLEX_MASKS = {}  # (T, causal, window, stride, device) -> FlexAttention block mask


def flex_mask_mod(causal, window, stride):
    """The mask function FlexAttention takes: True where a query may attend to a key (same rules as make_mask)."""
    def mask_mod(b, h, q_idx, kv_idx):
        allowed = (kv_idx <= q_idx) if causal else torch.ones_like(q_idx, dtype=torch.bool)
        if window is not None or stride is not None:
            band = ((q_idx - kv_idx).abs() <= window) if window is not None else torch.zeros_like(q_idx, dtype=torch.bool)
            if stride:
                band = band | ((q_idx - kv_idx) % stride == 0)
            allowed = allowed & band
        return allowed
    return mask_mod


def flex_block_mask(T, causal=False, window=None, stride=None, device=None):
    """A cached FlexAttention block mask for the same (T, T) pattern as make_mask. The blocks it can skip are
    what makes the cost sub-quadratic; torch.nn.attention.flex_attention is imported here, only when used."""
    from torch.nn.attention.flex_attention import create_block_mask
    key = (T, bool(causal), window, stride, str(device))
    cached = _FLEX_MASKS.get(key)
    if cached is None:
        cached = create_block_mask(flex_mask_mod(causal, window, stride), None, None, T, T, device=device)
        if len(_FLEX_MASKS) >= 32:
            _FLEX_MASKS.pop(next(iter(_FLEX_MASKS)))
        _FLEX_MASKS[key] = cached
    return cached


def alibi_bias(T, n_heads, device, seen=0):
    """ALiBi additive attention bias (Press et al., 2022), shape (n_heads, T, seen + T): -slope * distance,
    with one geometrically spaced slope per head. Add it to the scores and -inf where attention is not allowed."""
    slopes = 2.0 ** (-torch.arange(1, n_heads + 1, device=device, dtype=torch.float32) * 8.0 / n_heads)
    i = torch.arange(T, device=device)[:, None] + seen
    j = torch.arange(seen + T, device=device)[None, :]
    return -slopes[:, None, None] * (i - j).clamp(min=0).float()[None]


_MASKS = {}   # (T, causal, window, stride, device) -> mask, so a layer stack does not rebuild the same T x T mask in every layer


def make_mask(T, causal=False, window=None, stride=None, device=None):
    """Boolean (T, T) attention mask. **True means the query row may attend to the key column**
    (the convention of torch.nn.functional.scaled_dot_product_attention's boolean `attn_mask`).
    window -> a local band of +-window positions; stride -> every stride-th position as well (sparse, Child et al.);
    causal -> only positions at or before the query. The result is cached and shared: do not modify it in place."""
    key = (T, bool(causal), window, stride, str(device))
    cached = _MASKS.get(key)
    if cached is not None:
        return cached
    i = torch.arange(T, device=device)[:, None]
    j = torch.arange(T, device=device)[None, :]
    allowed = torch.ones(T, T, dtype=torch.bool, device=device)
    if window is not None or stride is not None:
        allowed = (i - j).abs() <= window if window is not None else torch.zeros_like(allowed)
        if stride:
            allowed = allowed | ((i - j) % stride == 0)
    allowed = allowed & (j <= i) if causal else allowed
    if len(_MASKS) >= 64:
        _MASKS.pop(next(iter(_MASKS)))
    _MASKS[key] = allowed
    return allowed


def make_cached_mask(T, seen, window=None, stride=None, device=None):
    """Boolean (T, seen + T) mask for T new positions that continue a cached prefix of `seen` positions: row i is
    position seen+i and may attend to every column j <= seen+i (causal), plus the `window` / `stride` links of
    make_mask when given. True = may attend. Not cached: the cached length changes at every decoding step."""
    i = torch.arange(T, device=device)[:, None] + seen
    j = torch.arange(seen + T, device=device)[None, :]
    if window is not None or stride is not None:
        allowed = ((i - j).abs() <= window) if window is not None else torch.zeros(T, seen + T, dtype=torch.bool, device=device)
        if stride:
            allowed = allowed | ((i - j) % stride == 0)
    else:
        allowed = torch.ones(T, seen + T, dtype=torch.bool, device=device)
    return allowed & (j <= i)


class MultiHeadAttention(nn.Module):
    """Multi-head (n_kv_heads=n_heads), multi-query (1) or grouped-query (1 < g < heads)
    attention. Pass `context` for cross-attention."""

    def __init__(self, d, n_heads=4, n_kv_heads=None):
        super().__init__()
        kv = n_kv_heads or n_heads
        if d % n_heads or n_heads % kv:
            raise ValueError("d must divide by n_heads and n_heads by n_kv_heads")
        self.h, self.kv, self.dh = n_heads, kv, d // n_heads
        self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, kv * self.dh), nn.Linear(d, kv * self.dh)
        self.o = nn.Linear(d, d)

    def forward(self, x, context=None, mask=None, is_causal=False, past=None, return_kv=False, rope=False, offset=0, flex_mask=None):
        """`past=(k, v)` continues an earlier call (a KV cache for causal decoding); `return_kv=True` also returns the
        concatenated `(k, v)` so the next call can continue from them. The mask then covers the new rows against the
        cached columns (see make_cached_mask). rope=True rotates queries and new keys by their position, starting at
        `offset` (the cached length), so the cache stays valid. flex_mask (from flex_block_mask) runs the attention
        through torch's FlexAttention instead of the dense-mask path; do not pass both a mask and flex_mask."""
        ctx = x if context is None else context
        B, Tq, _ = x.shape
        Tk = ctx.shape[1]
        q = self.q(x).view(B, Tq, self.h, self.dh).transpose(1, 2)
        k = self.k(ctx).view(B, Tk, self.kv, self.dh).transpose(1, 2)
        v = self.v(ctx).view(B, Tk, self.kv, self.dh).transpose(1, 2)
        if rope:
            q, k = apply_rope(q, offset), apply_rope(k, offset)
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        cache = (k, v)  # kept before the head repeat: an MQA/GQA cache stays small and concatenates with fresh heads
        if self.kv != self.h:
            k, v = k.repeat_interleave(self.h // self.kv, 1), v.repeat_interleave(self.h // self.kv, 1)
        if flex_mask is not None:
            from torch.nn.attention.flex_attention import flex_attention
            if mask is not None:
                raise ValueError("pass either mask or flex_mask, not both")
            y = flex_attention(q, k, v, block_mask=flex_mask)
        else:
            # is_causal lets PyTorch use its fused causal kernels instead of a dense T x T mask; it is ignored when a mask is given
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=bool(is_causal) and mask is None and context is None)
        out = self.o(y.transpose(1, 2).reshape(B, Tq, -1))
        return (out, cache) if return_kv else out


class LinearAttention(nn.Module):
    """Linear attention (Katharopoulos et al.): softmax replaced by a positive feature map,
    so cost is linear in sequence length. causal=True keeps running sums and is computed in chunks of `chunk`
    positions: inside a chunk with a small (chunk x chunk) product, across chunks with a running (head x head) state.
    Memory is O(chunk^2 + head^2) per step of the scan instead of O(T * head^2), and the state can be carried:
    forward(x, state=state, return_state=True) and step(x, state) process new tokens without recomputing the prefix
    (the state is the pair (S, z) of running sums; None starts from empty).

    Measured on one CPU core (1 row, width 64, 4 heads, forward + backward): T=4096 0.13 s / +25 MB, 8192 0.28 s / +27 MB,
    16384 1.05 s / +53 MB, 32768 4.14 s / +79 MB peak over the base process. Activations still grow linearly with T and
    there is no fused kernel, but 32K steps run."""

    def __init__(self, d, n_heads=4, causal=False, chunk=64):
        super().__init__()
        if chunk < 1:
            raise ValueError("chunk must be at least 1")
        self.h, self.dh, self.causal, self.chunk = n_heads, d // n_heads, causal, chunk
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))

    def init_state(self, batch, device=None):
        """An empty state for `batch` sequences."""
        device = device if device is not None else self.q.weight.device
        return (torch.zeros(batch, self.h, self.dh, self.dh, device=device), torch.zeros(batch, self.h, self.dh, device=device))

    def forward(self, x, context=None, mask=None, state=None, return_state=False):
        B, T, _ = x.shape
        split = lambda t: t.view(B, T, self.h, self.dh).transpose(1, 2)
        q, k, v = (split(f(x)) for f in (self.q, self.k, self.v))
        q, k = F.elu(q) + 1, F.elu(k) + 1
        if not self.causal:
            if state is not None or return_state:
                raise ValueError("a state is only defined for causal linear attention (causal=True)")
            y = torch.einsum("bhtd,bhde->bhte", q, torch.einsum("bhtd,bhte->bhde", k, v))
            y = y / (torch.einsum("bhtd,bhd->bht", q, k.sum(2))[..., None] + 1e-6)
            return self.o(y.transpose(1, 2).reshape(B, T, -1))
        S, z = self.init_state(B, x.device) if state is None else state
        outs = []
        for s in range(0, T, self.chunk):
            qc, kc, vc = q[:, :, s:s + self.chunk], k[:, :, s:s + self.chunk], v[:, :, s:s + self.chunk]
            inner = torch.tril(qc @ kc.transpose(-1, -2))                              # (B, h, c, c): position t sees chunk positions <= t
            num = inner @ vc + qc @ S                                                  # chunk part + everything before the chunk
            den = inner.sum(-1, keepdim=True) + (qc * z.unsqueeze(2)).sum(-1, keepdim=True)
            outs.append(num / (den + 1e-6))
            S = S + kc.transpose(-1, -2) @ vc
            z = z + kc.sum(2)
        out = self.o(torch.cat(outs, dim=2).transpose(1, 2).reshape(B, T, -1))
        return (out, (S, z)) if return_state else out

    def step(self, x, state=None):
        """Process new tokens x (batch, steps, d) given the running state; returns (output, new_state)."""
        return self.forward(x, state=state, return_state=True)


class TransformerLayer(nn.Module):
    """Pre-norm layer: self-attention (full / local / sparse / linear), optional
    cross-attention to `context`, feed-forward. pos says how positions are encoded: 'sinusoid' (added by the core),
    'rope' or 'alibi' (applied here), or 'none'. norm is 'layernorm' or 'rmsnorm'; ff is 'gelu' or 'swiglu'."""

    def __init__(self, d, n_heads=4, n_kv_heads=None, ff_mult=2, attention="full", window=None,
                 stride=None, causal=False, cross=False, dropout=0.0, pos="sinusoid", norm="layernorm", ff="gelu", flex=False):
        super().__init__()
        if attention == "local" and window is None:
            raise ValueError("attention='local' needs window=")
        if attention == "sparse" and (window is None or stride is None):
            raise ValueError("attention='sparse' needs window= and stride=")
        if pos not in ("sinusoid", "rope", "alibi", "none"):
            raise ValueError("pos must be 'sinusoid', 'rope', 'alibi' or 'none', got %r" % (pos,))
        if ff not in ("gelu", "swiglu"):
            raise ValueError("ff must be 'gelu' or 'swiglu', got %r" % (ff,))
        self.attention, self.causal, self.pos, self.flex = attention, causal, pos, bool(flex)
        self.window = window if attention in ("local", "sparse") else None
        self.stride = stride if attention == "sparse" else None
        self.attn = (LinearAttention(d, n_heads, causal) if attention == "linear"
                     else MultiHeadAttention(d, n_heads, n_kv_heads))
        self.cross = MultiHeadAttention(d, n_heads, n_kv_heads) if cross else None
        self.ln1, self.ln2, self.lnc = norm_layer(norm, d), norm_layer(norm, d), norm_layer(norm, d)
        self.ff = (nn.Sequential(nn.Linear(d, 2 * ff_mult * d), SwiGLU(), nn.Linear(ff_mult * d, d)) if ff == "swiglu"
                   else nn.Sequential(nn.Linear(d, ff_mult * d), nn.GELU(), nn.Linear(ff_mult * d, d)))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, context=None, mask=None, state=None, return_state=False):
        linear = self.attention == "linear"
        cached = not linear and self.causal and (state is not None or return_state)  # softmax attention with a KV cache
        if (state is not None or return_state) and not (linear and self.causal) and not cached:
            raise ValueError("a state is only available for causal attention: linear attention (attention='linear', causal=True) "
                             "or a causal softmax transformer")
        causal_only = self.causal and not linear and not self.window and not self.stride
        seen = (0 if state is None else state[0].shape[2]) if cached else 0
        # FlexAttention replaces the dense mask (and skips its construction). It has no cached path, no ALiBi here, and
        # PyTorch does not support its backward pass on the CPU, so a CPU training step falls back to the dense path.
        use_flex = (self.flex and not linear and not cached and mask is None and self.pos != "alibi"
                    and not (torch.is_grad_enabled() and x.device.type == "cpu"))
        if not linear and not use_flex:  # the mask this call needs, and for ALiBi the additive bias built from it
            if self.pos == "alibi":
                if mask is None:
                    mask = (make_cached_mask(x.shape[1], seen, self.window, self.stride, x.device) if cached
                            else make_mask(x.shape[1], self.causal, self.window, self.stride, x.device))
                mask = alibi_bias(x.shape[1], self.attn.h, x.device, seen).masked_fill(~mask[None], float("-inf"))
            elif cached and mask is None:
                mask = make_cached_mask(x.shape[1], seen, self.window, self.stride, x.device)
            elif mask is None and not causal_only and (self.causal or self.window or self.stride):
                mask = make_mask(x.shape[1], self.causal, self.window, self.stride, x.device)
        new_state = None
        if linear:
            if return_state:
                a, new_state = self.attn(self.ln1(x), state=state, return_state=True)
            else:
                a = self.attn(self.ln1(x))
        elif cached:
            a, new_state = self.attn(self.ln1(x), mask=mask, past=state, return_kv=True, rope=self.pos == "rope", offset=seen)
        elif use_flex:
            a = self.attn(self.ln1(x), flex_mask=flex_block_mask(x.shape[1], self.causal, self.window, self.stride, x.device),
                          rope=self.pos == "rope")
        elif causal_only and mask is None:
            a = self.attn(self.ln1(x), is_causal=True, rope=self.pos == "rope")
        else:
            a = self.attn(self.ln1(x), mask=mask, rope=self.pos == "rope")
        x = x + self.drop(a)
        if self.cross is not None and context is not None:
            x = x + self.drop(self.cross(self.lnc(x), context=context))
        x = x + self.drop(self.ff(self.ln2(x)))
        return (x, new_state) if return_state else x


# ----------------------------------------------------------------------- cores ---
class TransformerCore(Core):
    def __init__(self, d, n_layers=2, n_heads=4, n_kv_heads=None, attention="full", window=None,
                 stride=None, causal=False, dropout=0.0, pos="sinusoid", norm="layernorm", ff="gelu", flex=False):
        super().__init__()
        self.layers = nn.ModuleList([TransformerLayer(d, n_heads, n_kv_heads, 2, attention, window,
                                                      stride, causal, False, dropout, pos, norm, ff, flex) for _ in range(n_layers)])
        self.pos, self.ln, self.out_dim = pos, norm_layer(norm, d), d

    def _positions(self, x, offset=0):
        """Add sinusoidal encodings when pos='sinusoid'; RoPE, ALiBi and 'none' are handled inside the layers."""
        return x + sinusoid(x.shape[1], x.shape[2], x.device, offset) if self.pos == "sinusoid" else x

    def forward(self, x):
        x = self._positions(x)
        for layer in self.layers:
            x = layer(x)
        return self.ln(x)

    @property
    def supports_stream(self):
        """True when every layer is causal: causal linear attention carries its running state, and causal softmax
        attention (full, local or sparse) carries its keys and values. Then stream() continues without the prefix."""
        return all(l.causal for l in self.layers)

    def stream(self, x, state=None):
        """Process new positions x (batch, steps, d) continuing from `state` (None starts fresh). Returns (output, new_state);
        the state holds each layer's running state (linear-attention sums, or a causal softmax layer's keys and values)
        and the number of positions seen, so position encodings continue."""
        if not self.supports_stream:
            raise ValueError("streaming needs causal attention in every layer")
        pos = 0 if state is None else state["pos"]
        per_layer = [None] * len(self.layers) if state is None else state["layers"]
        x = self._positions(x, pos)
        new = []
        for layer, st in zip(self.layers, per_layer):
            x, st = layer(x, state=st, return_state=True)
            new.append(st)
        return self.ln(x), {"pos": pos + x.shape[1], "layers": new}


class UniversalCore(Core):
    """Universal Transformer: one layer applied repeatedly (shared weights, depth recurrence)
    with a per-step embedding. Fixed number of steps (no adaptive halting)."""

    def __init__(self, d, n_steps=4, n_heads=4, causal=False):
        super().__init__()
        self.layer = TransformerLayer(d, n_heads, causal=causal)
        self.step_emb = nn.Parameter(torch.randn(n_steps, d) * 0.1)
        self.ln, self.out_dim = nn.LayerNorm(d), d

    def forward(self, x):
        x = x + sinusoid(x.shape[1], x.shape[2], x.device)
        for e in self.step_emb:
            x = self.layer(x + e)
        return self.ln(x)


class MemoryCore(Core):
    """Memory-augmented Transformer: learned memory slots are prepended and take part in attention in every layer,
    giving the model a scratchpad. The slots can persist between calls: forward(..., memory=..., return_memory=True)
    reads the given slots and returns their updated version (what the layers made of them, after seeing x), and
    MemoryAugmentedTransformer.write_memory() stores that on the model for later calls (reset_memory() clears it).
    Without an explicit memory every call starts from the learned slots, so predict() stays pure."""

    def __init__(self, d, n_mem=8, n_layers=2, n_heads=4, causal=False):
        super().__init__()
        self.mem = nn.Parameter(torch.randn(n_mem, d) * 0.1)
        self.layers = nn.ModuleList([TransformerLayer(d, n_heads) for _ in range(n_layers)])
        self.ln, self.out_dim, self.n_mem, self.causal = nn.LayerNorm(d), d, n_mem, causal
        self.memory = None  # (n_mem, d) once written; not a buffer, so it is not part of save/load

    def forward(self, x, memory=None, return_memory=False):
        B, T, d = x.shape
        n = self.n_mem
        memory = self.memory if memory is None else memory  # a written memory is read by every later call
        mem = self.mem.expand(B, -1, -1) if memory is None else torch.as_tensor(memory, dtype=x.dtype, device=x.device)
        if mem.ndim == 2:
            mem = mem.expand(B, -1, -1)
        if mem.shape != (B, n, d):
            raise ValueError("memory must have shape (%d, %d) or (batch, %d, %d), got %s" % (n, d, n, d, tuple(mem.shape)))
        x = torch.cat([mem, x + sinusoid(T, d, x.device)], 1)
        mask = None
        if self.causal:
            mask = torch.zeros(n + T, n + T, dtype=torch.bool, device=x.device)
            mask[:, :n] = True
            mask[:n, :n] = True
            mask[:n, n:] = True   # the memory may read x, so the returned slots summarise what was seen
            mask[n:, n:] = make_mask(T, True, device=x.device)
        for layer in self.layers:
            x = layer(x, mask=mask)
        return (self.ln(x[:, n:]), self.ln(x[:, :n])) if return_memory else self.ln(x[:, n:])


class PerceiverCore(Core):
    """Perceiver: a small latent array cross-attends to the (possibly long) input, then
    processes it with self-attention. Cost does not grow quadratically with input length."""
    no_all = True

    def __init__(self, d, n_latents=8, n_layers=2, n_heads=4):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(n_latents, d) * 0.1)
        self.cross, self.ln_l, self.ln_i = MultiHeadAttention(d, n_heads), nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff, self.ln_f = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)), nn.LayerNorm(d)
        self.layers = nn.ModuleList([TransformerLayer(d, n_heads) for _ in range(n_layers)])
        self.out_dim = d

    def forward(self, x):
        x = self.ln_i(x + sinusoid(x.shape[1], x.shape[2], x.device))
        lat = self.latents.expand(x.shape[0], -1, -1)
        lat = lat + self.cross(self.ln_l(lat), context=x)
        lat = lat + self.ff(self.ln_f(lat))
        for layer in self.layers:
            lat = layer(lat)
        return lat

    def pool(self, y, mode):
        return y.mean(1)


class HybridCore(Core):
    """State-space / attention hybrid: Mamba-style blocks alternate with attention layers."""

    def __init__(self, d, n_layers=2, n_heads=4, state_dim=8, causal=False):
        super().__init__()
        self.ssm = nn.ModuleList([MambaBlock(d, state_dim) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_layers)])
        self.attn = nn.ModuleList([TransformerLayer(d, n_heads, causal=causal) for _ in range(n_layers)])
        self.out_dim = d

    def forward(self, x):
        for s, n, a in zip(self.ssm, self.norms, self.attn):
            x = a(x + s(n(x)))
        return x


class RecurrentAttentionCore(Core):
    """Recurrent attention: a GRU controller repeatedly queries the whole input
    ('glimpses'), reading a context vector each step."""
    no_all = True

    def __init__(self, d, n_glimpses=4, n_heads=4):
        super().__init__()
        self.attn, self.cell = MultiHeadAttention(d, n_heads), nn.GRUCell(d, d)
        self.n_glimpses, self.out_dim, self.d = n_glimpses, d, d

    def forward(self, x):
        x = x + sinusoid(x.shape[1], x.shape[2], x.device)
        h, hs = torch.zeros(x.shape[0], self.d, device=x.device), []
        for _ in range(self.n_glimpses):
            h = self.cell(self.attn(h.unsqueeze(1), context=x).squeeze(1), h)
            hs.append(h)
        return torch.stack(hs, 1)


# ---------------------------------------------------------------------- models ---
class _AttnModel(_CoreModel):
    attention, n_kv_heads_default, causal_default = "full", None, False

    def __init__(self, hidden=32, n_layers=2, n_heads=4, n_kv_heads=None, window=None, stride=None,
                 causal=None, dropout=0.0, pos="sinusoid", norm="layernorm", ff="gelu", flex=False, **kw):
        kw.setdefault("readout", "mean")
        super().__init__(hidden=hidden, **kw)
        self.n_layers, self.n_heads, self.dropout = n_layers, n_heads, dropout
        self.n_kv_heads = n_kv_heads or self.n_kv_heads_default
        self.window, self.stride = window, stride
        self.causal = self.causal_default if causal is None else causal
        self.pos, self.norm, self.ff, self.flex = pos, norm, ff, flex

    def make_core(self):
        return TransformerCore(self.hidden, self.n_layers, self.n_heads, self.n_kv_heads, self.attention,
                               self.window, self.stride, self.causal, self.dropout, self.pos, self.norm, self.ff, self.flex)


@register("transformer_encoder", family="sequence")
class TransformerEncoder(_AttnModel):
    """Transformer encoder: bidirectional self-attention with a mean-pooled readout over the sequence."""
    pass


@register("transformer_decoder", family="sequence")
class TransformerDecoder(_AttnModel):
    """Causal Transformer; use fit(tokens) with vocab_size for language modelling."""
    causal_default = True


@register("linear_attention", family="sequence")
class LinearAttentionTransformer(_AttnModel):
    """Transformer with linear attention (positive feature map instead of softmax), linear in sequence length."""
    attention = "linear"


@register("local_attention", family="sequence")
class LocalAttentionTransformer(_AttnModel):
    """Transformer whose attention is restricted to a local window (`window`)."""
    attention = "local"

    def __init__(self, window=3, **kw):
        super().__init__(window=window, **kw)


@register("sparse_attention", family="sequence")
class SparseAttentionTransformer(_AttnModel):
    """Transformer with sparse attention: a local window plus every `stride`-th position."""
    attention = "sparse"

    def __init__(self, window=2, stride=4, **kw):
        super().__init__(window=window, stride=stride, **kw)


@register("multi_query", family="sequence")
class MultiQueryTransformer(_AttnModel):
    """Transformer with multi-query attention: all query heads share one key/value head."""
    n_kv_heads_default = 1


@register("grouped_query", family="sequence")
class GroupedQueryTransformer(_AttnModel):
    """Transformer with grouped-query attention: query heads share `n_kv_heads` key/value heads (2 by default)."""
    n_kv_heads_default = 2


class _OwnCore(_CoreModel):
    def __init__(self, hidden=32, n_layers=2, n_heads=4, causal=False, **kw):
        kw.setdefault("readout", "mean")
        super().__init__(hidden=hidden, **kw)
        self.n_layers, self.n_heads, self.causal = n_layers, n_heads, causal


@register("universal_transformer", family="sequence")
class UniversalTransformer(_OwnCore):
    """Universal Transformer: one shared layer applied repeatedly (`n_steps`)."""
    def __init__(self, n_steps=4, **kw):
        super().__init__(**kw)
        self.n_steps = n_steps

    def make_core(self):
        return UniversalCore(self.hidden, self.n_steps, self.n_heads, self.causal)


@register("memory_transformer", family="sequence")
class MemoryAugmentedTransformer(_OwnCore):
    """Memory-augmented Transformer: learned memory slots (`n_memory`) take part in attention. After fit, write_memory(X)
    stores the slots updated by X on the model, so later predictions read them; reset_memory() goes back to the
    learned ones (the written memory lives in the session only, not in save files)."""
    def __init__(self, n_memory=8, **kw):
        super().__init__(**kw)
        self.n_memory = n_memory

    def make_core(self):
        return MemoryCore(self.hidden, self.n_memory, self.n_layers, self.n_heads, self.causal)

    def write_memory(self, X):
        """Fold X into the persistent memory slots (they are read by every later call). Returns self."""
        self._check_fitted()
        net = self._module
        core = net.core
        net.eval()
        with torch.no_grad():
            _, mem = core(net.embed(self._norm(self._as_x(X))), return_memory=True)
            core.memory = mem.mean(0)  # one set of slots, shared by every row
        return self

    def reset_memory(self):
        """Drop the written memory; the model reads its learned slots again. Returns self."""
        if self._module is not None:
            self._module.core.memory = None
        return self


@register("perceiver", family="sequence")
class Perceiver(_OwnCore):
    """Perceiver: a small latent array (`n_latents`) cross-attends to the input."""
    def __init__(self, n_latents=8, **kw):
        super().__init__(**kw)
        self.n_latents = n_latents

    def make_core(self):
        return PerceiverCore(self.hidden, self.n_latents, self.n_layers, self.n_heads)


@register("ssm_attention_hybrid", family="sequence")
class SSMAttentionHybrid(_OwnCore):
    """Hybrid of Mamba-style state-space blocks and attention layers."""
    def make_core(self):
        return HybridCore(self.hidden, self.n_layers, self.n_heads, causal=self.causal)


@register("recurrent_attention", family="sequence")
class RecurrentAttention(_OwnCore):
    """Recurrent attention: a GRU controller repeatedly queries the whole input (`n_glimpses`)."""
    def __init__(self, n_glimpses=4, **kw):
        super().__init__(**kw)
        self.n_glimpses = n_glimpses

    def make_core(self):
        return RecurrentAttentionCore(self.hidden, self.n_glimpses, self.n_heads)


# ------------------------------------------------------------ retrieval-augmented ---
class RetrievalNet(nn.Module):
    """The input sequence (mean-pooled) is a query into an external key/value knowledge
    base; the entries are retrieved by cosine similarity and read by cross-attention.
    With soft_topk the weights are a softmax over every entry (so keys receive gradients)
    instead of the hard top-k indices; trainable_keys / trainable_values make the base
    itself learnable instead of fixed."""

    def __init__(self, d_in, hidden, d_out, keys, values, k, n_heads, trainable_keys=False, trainable_values=False,
                 soft_topk=False, temperature=1.0):
        super().__init__()
        keys = F.normalize(torch.as_tensor(keys, dtype=torch.float32), dim=1)
        values = torch.as_tensor(values, dtype=torch.float32)
        if trainable_keys:
            self.keys = nn.Parameter(keys)
        else:
            self.register_buffer("keys", keys)
        if trainable_values:
            self.values = nn.Parameter(values)
        else:
            self.register_buffer("values", values)
        self.q_embed = nn.Linear(d_in, hidden)
        self.v_embed = nn.Linear(values.shape[1], hidden)
        self.read = MultiHeadAttention(hidden, n_heads)
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, d_out))
        self.k = min(k, len(keys))
        self.soft, self.temperature = bool(soft_topk), float(temperature)

    def forward(self, x):
        q = x.mean(1)
        sims = F.normalize(q, dim=1) @ F.normalize(self.keys, dim=1).T                # (B, M)
        if self.soft:  # every entry contributes, weighted by a softmax: differentiable through the keys
            w = F.softmax(sims / self.temperature, dim=1)
            retrieved = self.v_embed(self.values).unsqueeze(0) * w.unsqueeze(-1)      # (B, M, hidden)
        else:
            idx = sims.topk(self.k, dim=1).indices                                   # (B, k)
            retrieved = self.v_embed(self.values[idx])                               # (B, k, hidden)
        qe = self.q_embed(q).unsqueeze(1)
        return self.head(torch.cat([qe, self.read(qe, context=retrieved)], -1).squeeze(1))


@register("retrieval_augmented", family="sequence")
class RetrievalAugmented(SequenceModel):
    """Retrieval-augmented model. `knowledge=(keys, values)`: keys (M, d_in) live in the same
    space as the (unnormalised) input features, values (M, d_v) are what the model may read.
    soft_topk=True replaces the hard top-k with softmax weights over all entries and
    trainable_keys / trainable_values let training move the knowledge base itself."""
    def __init__(self, knowledge, hidden=32, k=3, n_heads=4, trainable_keys=False, trainable_values=False,
                 soft_topk=False, temperature=1.0, **kw):
        kw.setdefault("normalize", False)
        super().__init__(hidden=hidden, **kw)
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.knowledge, self.k, self.n_heads = knowledge, k, n_heads
        self.trainable_keys, self.trainable_values = trainable_keys, trainable_values
        self.soft_topk, self.temperature = soft_topk, temperature

    def build(self, d_in, d_out):
        keys, values = self.knowledge
        return RetrievalNet(d_in, self.hidden, d_out, keys, values, self.k, self.n_heads, self.trainable_keys,
                            self.trainable_values, self.soft_topk, self.temperature)


# --------------------------------------------------------- encoder-decoder model ---
class Seq2SeqNet(nn.Module):
    def __init__(self, vocab, d=32, n_layers=2, n_heads=4):
        super().__init__()
        self.src_emb, self.tgt_emb = nn.Embedding(vocab, d), nn.Embedding(vocab + 1, d)
        self.enc = TransformerCore(d, n_layers, n_heads)
        self.dec = nn.ModuleList([TransformerLayer(d, n_heads, causal=True, cross=True) for _ in range(n_layers)])
        self.ln, self.head, self.bos = nn.LayerNorm(d), nn.Linear(d, vocab), vocab

    def forward(self, src, tgt_in):
        mem = self.enc(self.src_emb(src))
        x = self.tgt_emb(tgt_in)
        x = x + sinusoid(x.shape[1], x.shape[2], x.device)
        for layer in self.dec:
            x = layer(x, context=mem)
        return self.head(self.ln(x))

    @torch.no_grad()
    def decode(self, src, length):
        tgt = torch.full((len(src), 1), self.bos, device=src.device)
        for _ in range(length):
            tgt = torch.cat([tgt, self(src, tgt)[:, -1].argmax(-1, keepdim=True)], 1)
        return tgt[:, 1:]


@register("encoder_decoder", family="sequence")
class EncoderDecoderTransformer(SequenceModel):
    """Sequence-to-sequence Transformer over integer tokens: fit(src, tgt), predict(src)."""
    def __init__(self, vocab_size, hidden=32, n_layers=2, n_heads=4, **kw):
        super().__init__(hidden=hidden, vocab_size=vocab_size, **kw)
        self.n_layers, self.n_heads, self.tgt_len = n_layers, n_heads, None

    def build(self, d_in, d_out):
        return Seq2SeqNet(self.vocab_size, self.hidden, self.n_layers, self.n_heads)

    def fit(self, X, y, epochs=None, val_data=None):
        y = np.asarray(y)
        self.tgt_len, self.task = y.shape[1], "classification"
        self._declared_classes = np.arange(self.vocab_size)
        return super().fit(X, y, epochs=epochs)

    def _train_batch(self, m, opt, xb, yb):
        tgt_in = torch.cat([torch.full((len(yb), 1), m.bos, device=yb.device), yb[:, :-1]], 1)
        opt.zero_grad()
        loss = self._loss(m(xb, tgt_in), yb)
        loss.backward()
        opt.step()
        return loss.item()

    def predict(self, X):
        self._check_fitted()
        self._module.eval()
        return self._module.decode(self._norm(self._as_x(X)), self.tgt_len).cpu().numpy()

    def evaluate(self, X, y):
        pred, y = self.predict(X), np.asarray(y)
        return {"token_accuracy": float((pred == y).mean()), "sequence_accuracy": float((pred == y).all(1).mean())}
