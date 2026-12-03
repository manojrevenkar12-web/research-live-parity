"""Two predictors of the forward return. Both normalise inputs inside the module, so the artifact that trains is the
artifact that serves.

TickMLP reads one tick's features. TickAttention reads the last `context` ticks with one causal attention layer whose
keys and values depend only on their own tick, so a live server can cache them (a KV cache) instead of recomputing
the window every tick. Positions are encoded as ALiBi biases on relative distance, so a cached key stays valid as the
window slides."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class Normalise(nn.Module):
    mu: torch.Tensor
    sd: torch.Tensor

    def __init__(self, n: int) -> None:
        super().__init__()
        self.register_buffer("mu", torch.zeros(n))
        self.register_buffer("sd", torch.ones(n))

    def fit(self, x: torch.Tensor) -> None:
        self.mu.copy_(x.mean(0))
        self.sd.copy_(x.std(0).clamp_min(1e-6))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mu) / self.sd


class TickMLP(nn.Module):
    def __init__(self, n_in: int = 16, hidden: int = 128) -> None:
        super().__init__()
        self.norm = Normalise(n_in)
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(x)).squeeze(-1)


def alibi_slopes(heads: int) -> torch.Tensor:
    return torch.tensor([2.0 ** (-8.0 * (i + 1) / heads) for i in range(heads)])


class TickAttention(nn.Module):
    slopes: torch.Tensor
    bias: torch.Tensor

    """x: (n, context, 16), oldest first. Predicts for the last tick."""

    def __init__(self, n_in: int = 16, d_model: int = 48, heads: int = 4, context: int = 32) -> None:
        super().__init__()
        assert d_model % heads == 0
        self.norm = Normalise(n_in)
        self.embed = nn.Linear(n_in, d_model)
        self.kv = nn.Linear(d_model, 2 * d_model)
        self.q = nn.Linear(d_model, d_model)
        self.head = nn.Sequential(nn.Linear(2 * d_model, 64), nn.GELU(), nn.Linear(64, 1))
        self.heads, self.d_model, self.context = heads, d_model, context
        self.register_buffer("slopes", alibi_slopes(heads))
        dist = torch.arange(context - 1, -1, -1, dtype=torch.float32)  # oldest key is furthest away
        self.register_buffer("bias", -self.slopes[:, None] * dist[None, :])  # (heads, context)

    # ---- pieces a live server reuses ----
    def token(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-tick hidden state and its key and value: x (m, 16) -> h, k, v (m, d)."""
        h = F.gelu(self.embed(self.norm(x)))
        k, v = self.kv(h).chunk(2, dim=-1)
        return h, k, v

    def attend(self, h_last: torch.Tensor, keys: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """h_last (n, d); keys, values (n, context, d) oldest first. Returns (n,)."""
        n, c, d = keys.shape
        hd = d // self.heads
        q = self.q(h_last).view(n, self.heads, 1, hd)
        k = keys.view(n, c, self.heads, hd).transpose(1, 2)
        v = values.view(n, c, self.heads, hd).transpose(1, 2)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(hd) + self.bias[None, :, None, -c:]
        att = torch.softmax(scores, dim=-1) @ v
        att = att.transpose(1, 2).reshape(n, d)
        return self.head(torch.cat([h_last, att], dim=-1)).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, f = x.shape
        h, k, v = self.token(x.reshape(n * c, f))
        return self.attend(h.view(n, c, -1)[:, -1], k.view(n, c, -1), v.view(n, c, -1))


def int8_weights(model: nn.Module) -> nn.Module:
    """Per-output-channel symmetric INT8 weights, dequantised in place (weight-only quantisation)."""
    import copy

    m = copy.deepcopy(model)
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, nn.Linear):
                w = mod.weight
                scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
                mod.weight.copy_(torch.round(w / scale).clamp(-127, 127) * scale)
    return m
