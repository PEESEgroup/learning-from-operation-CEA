"""Compact decoder-only transformer for in-context regression.

It follows the Garg et al. (2022) "transformers as in-context learners"
construction: a sequence of (input, label) pairs is fed to
a causal transformer, and at every *input* position the model predicts the
corresponding label given all preceding pairs.  Trained across many *tasks*
(here: local transition relations), it learns to infer the task from context
and regress -- i.e. it performs in-context learning.

Edge-friendly defaults (d_model=128, 6 layers, 4 heads) keep it deployable on
greenhouse controllers; scale up via ICTConfig (e.g. d_model=512, 12 layers,
8 heads) when GPU training budget allows.

Sequence layout for N context pairs and one query:
    [ x_1, y_1, x_2, y_2, ..., x_N, y_N, x_query ]
prediction of y_i is read from the hidden state at the x_i token.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class ICTConfig:
    dim_x: int = 11  # regressor input dim (state + action + disturbance)
    dim_y: int = 4  # response dim (next state)
    d_model: int = 128
    n_layers: int = 6
    n_heads: int = 4
    d_ff: int = 512
    dropout: float = 0.0
    max_pairs: int = 128


@dataclass(frozen=True)
class ICTContextCache:
    """Per-layer keys and values for one frozen interleaved context.

    The cache contains no parameters or buffers, so adding it does not change
    the transformer's state dict or checkpoint format.  It is an inference-only
    object: training continues to use :meth:`InContextTransformer.forward`.
    """

    n_pairs: int
    batch_size: int
    keys: tuple[torch.Tensor, ...]
    values: tuple[torch.Tensor, ...]


class _CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, Tq, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, Tq, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, Tq, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, Tq, self.n_heads, self.d_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        mask = torch.tril(torch.ones(Tq, Tq, device=x.device)).view(1, 1, Tq, Tq)
        att = att.masked_fill(mask == 0, float("-inf"))
        att = torch.softmax(att, dim=-1)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, Tq, C)
        return self.drop(self.proj(y))


class _Block(nn.Module):
    def __init__(self, cfg: ICTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = _CausalSelfAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff),
            nn.GELU(),
            nn.Linear(cfg.d_ff, cfg.d_model),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class InContextTransformer(nn.Module):
    """Maps interleaved (x, y) context + query x -> predicted y at each x token."""

    def __init__(self, cfg: ICTConfig):
        super().__init__()
        self.cfg = cfg
        self.read_x = nn.Linear(cfg.dim_x, cfg.d_model)
        self.read_y = nn.Linear(cfg.dim_y, cfg.d_model)
        self.pos = nn.Embedding(2 * cfg.max_pairs + 1, cfg.d_model)
        self.blocks = nn.ModuleList([_Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.dim_y)
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def _interleave(self, xs, ys, x_query):
        """Build token sequence. xs:[B,N,dx] ys:[B,N,dy] x_query:[B,dx] -> tokens [B,2N+1,d]."""
        B, N, _ = xs.shape
        tx = self.read_x(xs)  # [B,N,d]
        ty = self.read_y(ys)  # [B,N,d]
        if N:
            toks = torch.stack([tx, ty], dim=2).view(B, 2 * N, -1)  # x1,y1,...
        else:
            toks = tx.new_empty((B, 0, self.cfg.d_model))
        q = self.read_x(x_query).unsqueeze(1)  # [B,1,d]
        toks = torch.cat([toks, q], dim=1)  # [B,2N+1,d]
        return toks

    def forward(self, xs, ys, x_query):
        """Return predicted y for the query (and for every context x position).

        xs: [B,N,dim_x], ys: [B,N,dim_y], x_query: [B,dim_x].
        Returns: y_query [B,dim_y], y_context_preds [B,N,dim_y].
        """
        B, N, _ = xs.shape
        toks = self._interleave(xs, ys, x_query)
        T = toks.shape[1]
        toks = toks + self.pos(torch.arange(T, device=toks.device)).unsqueeze(0)
        h = toks
        for blk in self.blocks:
            h = blk(h)
        h = self.ln_f(h)
        preds = self.head(h)  # [B,T,dim_y]
        # predictions of y_i live at x_i positions = even indices 0,2,4,...
        ctx_pred = preds[:, 0 : 2 * N : 2, :]  # [B,N,dim_y]
        y_query = preds[:, -1, :]  # prediction at final query token
        return y_query, ctx_pred

    @staticmethod
    def _project_qkv(attn, x):
        """Project tokens using an existing attention layer's unchanged weights."""

        batch, tokens, channels = x.shape
        q, k, v = attn.qkv(x).split(channels, dim=2)
        shape = (batch, tokens, attn.n_heads, attn.d_head)
        return tuple(value.view(shape).transpose(1, 2) for value in (q, k, v))

    @torch.no_grad()
    def encode_context(self, xs, ys) -> ICTContextCache:
        """Encode a frozen context once for repeated inference queries.

        Causality makes every context-token representation independent of the
        later query token.  Reusing those representations therefore gives the
        same query prediction as ``forward(xs, ys, x_query)`` while avoiding a
        full context pass for every MPC operating point.  Dropout must be
        disabled, as it is for normal deployment through ``model.eval()``.
        """

        if self.training:
            raise RuntimeError("context caching is inference-only; call model.eval() first")
        if xs.ndim != 3 or ys.ndim != 3:
            raise ValueError("xs and ys must be rank-three context tensors")
        batch, n_pairs, dim_x = xs.shape
        if ys.shape != (batch, n_pairs, self.cfg.dim_y) or dim_x != self.cfg.dim_x:
            raise ValueError("context tensors have incompatible shapes")
        if n_pairs > self.cfg.max_pairs:
            raise ValueError(
                f"context has {n_pairs} pairs but max_pairs={self.cfg.max_pairs}"
            )

        tx = self.read_x(xs)
        ty = self.read_y(ys)
        if n_pairs:
            h = torch.stack([tx, ty], dim=2).view(batch, 2 * n_pairs, -1)
        else:
            h = tx.new_empty((batch, 0, self.cfg.d_model))
        positions = torch.arange(2 * n_pairs, device=h.device)
        h = h + self.pos(positions).unsqueeze(0)

        keys = []
        values = []
        for block in self.blocks:
            if h.shape[1] == 0:
                empty = h.new_empty(
                    (batch, block.attn.n_heads, 0, block.attn.d_head)
                )
                keys.append(empty)
                values.append(empty)
                continue

            q, k, v = self._project_qkv(block.attn, block.ln1(h))
            attention = (q @ k.transpose(-2, -1)) / math.sqrt(block.attn.d_head)
            token_count = h.shape[1]
            mask = torch.tril(torch.ones(token_count, token_count, device=h.device))
            attention = attention.masked_fill(
                mask.view(1, 1, token_count, token_count) == 0,
                float("-inf"),
            )
            attended = torch.softmax(attention, dim=-1) @ v
            attended = attended.transpose(1, 2).contiguous().view_as(h)
            h = h + block.attn.drop(block.attn.proj(attended))
            h = h + block.mlp(block.ln2(h))
            keys.append(k)
            values.append(v)

        return ICTContextCache(
            n_pairs=n_pairs,
            batch_size=batch,
            keys=tuple(keys),
            values=tuple(values),
        )

    def predict_with_context(
        self,
        cache: ICTContextCache,
        x_query: torch.Tensor,
    ) -> torch.Tensor:
        """Predict query labels using a cache produced by ``encode_context``."""

        if self.training:
            raise RuntimeError("context caching is inference-only; call model.eval() first")
        if x_query.ndim != 2 or x_query.shape[1] != self.cfg.dim_x:
            raise ValueError(f"x_query must have shape (B, {self.cfg.dim_x})")
        if x_query.shape[0] != cache.batch_size:
            raise ValueError("query and cached context batch sizes differ")
        if len(cache.keys) != len(self.blocks) or len(cache.values) != len(self.blocks):
            raise ValueError("context cache does not match transformer depth")

        query_position = torch.tensor(
            [2 * cache.n_pairs], dtype=torch.long, device=x_query.device
        )
        h = self.read_x(x_query).unsqueeze(1)
        h = h + self.pos(query_position).unsqueeze(0)

        for block, context_k, context_v in zip(
            self.blocks, cache.keys, cache.values
        ):
            q, query_k, query_v = self._project_qkv(block.attn, block.ln1(h))
            k = torch.cat([context_k, query_k], dim=2)
            v = torch.cat([context_v, query_v], dim=2)
            # The query is the final token, so its causal row can attend to all
            # cached context tokens and to itself; no triangular mask is needed.
            attention = (q @ k.transpose(-2, -1)) / math.sqrt(block.attn.d_head)
            attended = torch.softmax(attention, dim=-1) @ v
            attended = attended.transpose(1, 2).contiguous().view_as(h)
            h = h + block.attn.drop(block.attn.proj(attended))
            h = h + block.mlp(block.ln2(h))

        return self.head(self.ln_f(h))[:, 0, :]
