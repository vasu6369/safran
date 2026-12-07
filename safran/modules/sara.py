"""Module 3: Script-Aware Relational Attention (SARA) -- the core novelty.

Implements, from SAFRAN_Research_Approach.docx Section 9:
    Q,K,V = ZW_Q, ZW_K, ZW_V
    R = R_geo + R_stroke + R_script
    R_geo(i,j)    = exp(-||u_i-u_j||^2 / sigma_g^2)
    R_stroke(i,j) = exp(-||s_i-s_j||^2 / sigma_s^2)
    R_script(i,j) = MLP_r([z_i, z_j, |z_i-z_j|, z_i (*) z_j])
    A_sa = softmax(QK^T/sqrt(d) + alpha*R_geo + beta*R_stroke + gamma*R_script)
    H = A_sa V

Memory note: R_geo and R_stroke are Gaussian kernels of pairwise distances, so
they are computed with torch.cdist (an efficient matmul-based expansion, no
N x N x d intermediate). R_script is fundamentally different -- it concatenates
[z_i, z_j, |z_i-z_j|, z_i*z_j] per pair before an MLP, which cannot be reduced
to an inner product. That pairwise tensor is computed in row-chunks, and each
chunk runs under activation checkpointing: looping alone only shrinks the
*forward* activation at any instant, but autograd still retains every chunk's
intermediate for backward, so peak memory during training grows with
N/chunk_size and eventually OOMs anyway. Checkpointing discards each chunk's
activations right after use and recomputes them during backward, so at most
one chunk's worth (not all of them at once) is ever resident.

Chunk *row count* is derived from `relation_chunk_budget` (a target element
count for the [B, rows, N, 4d] pair tensor), not a fixed row number -- an
earlier version used a fixed row count and silently OOM'd the first time
batch size changed, because that tensor's size scales with B too. Deriving
rows = budget / (B * N * 4*d_model) keeps memory bounded regardless of how
batch size, N, or d_model are configured, and only splits into multiple
(slower, since each is a separate checkpointed call) chunks when the full
N-row pass would actually exceed the budget.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class ScriptRelationMLP(nn.Module):
    """MLP_r: scores one pair (z_i, z_j) -> scalar script-morphological compatibility."""

    def __init__(self, d_model: int, hidden: int = None):
        super().__init__()
        hidden = hidden or max(32, d_model // 2)
        self.net = nn.Sequential(
            nn.Linear(4 * d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, zi: torch.Tensor, zj: torch.Tensor) -> torch.Tensor:
        # zi: [B, C, 1, d] broadcastable, zj: [B, 1, N, d] broadcastable -> [B, C, N, d]
        zi_b, zj_b = torch.broadcast_tensors(zi, zj)
        pair = torch.cat([zi_b, zj_b, (zi_b - zj_b).abs(), zi_b * zj_b], dim=-1)
        return self.net(pair).squeeze(-1)  # [B, C, N]


class SARA(nn.Module):
    def __init__(self, d_model: int, num_heads: int = 4, dropout: float = 0.1,
                 relation_chunk_budget: int = 100_000_000,
                 use_geo: bool = True, use_stroke: bool = True, use_script: bool = True):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.relation_chunk_budget = relation_chunk_budget
        self.use_geo, self.use_stroke, self.use_script = use_geo, use_stroke, use_script

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        # log-sigma so sigma = exp(log_sigma) always stays positive.
        self.log_sigma_g = nn.Parameter(torch.tensor(0.0))
        self.log_sigma_s = nn.Parameter(torch.tensor(0.0))
        self.alpha = nn.Parameter(torch.tensor(0.1))
        self.beta = nn.Parameter(torch.tensor(0.1))
        self.gamma = nn.Parameter(torch.tensor(0.1))

        if use_script:
            self.relation_mlp = ScriptRelationMLP(d_model)

    def _relation_chunk(self, zi_chunk: torch.Tensor, z_full: torch.Tensor) -> torch.Tensor:
        zi = zi_chunk.unsqueeze(2)   # [B, C, 1, d]
        zj = z_full.unsqueeze(1)     # [B, 1, N, d]
        return self.relation_mlp(zi, zj)  # [B, C, N]

    def _compute_r_script(self, z: torch.Tensor) -> torch.Tensor:
        b, n, d = z.shape
        # rows such that b * rows * n * 4d stays within the element budget
        max_rows = max(1, self.relation_chunk_budget // max(1, b * n * 4 * d))
        chunk_rows = min(n, max_rows)
        chunks = []
        for start in range(0, n, chunk_rows):
            end = min(start + chunk_rows, n)
            zi_chunk = z[:, start:end, :]
            # Checkpointed: the [B, chunk, N, 4d] pair tensor this builds is
            # discarded right after use and recomputed during backward, so only
            # one chunk's worth is ever resident instead of all of them at once.
            out = checkpoint(self._relation_chunk, zi_chunk, z, use_reentrant=False)
            chunks.append(out)
        return torch.cat(chunks, dim=1)  # [B, N, N]

    def forward(self, z: torch.Tensor, centers: torch.Tensor, stroke_desc: torch.Tensor,
                attn_mask: torch.Tensor = None) -> torch.Tensor:
        b, n, d = z.shape
        h = self.num_heads

        q = self.q_proj(z).view(b, n, h, self.d_head).transpose(1, 2)  # [B,H,N,dh]
        k = self.k_proj(z).view(b, n, h, self.d_head).transpose(1, 2)
        v = self.v_proj(z).view(b, n, h, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_head ** 0.5)  # [B,H,N,N]

        bias = torch.zeros(b, n, n, device=z.device, dtype=scores.dtype)
        if self.use_geo:
            d2_geo = torch.cdist(centers, centers, p=2).pow(2)
            sigma_g2 = self.log_sigma_g.exp().pow(2) + 1e-6
            bias = bias + self.alpha * torch.exp(-d2_geo / sigma_g2)
        if self.use_stroke:
            d2_stroke = torch.cdist(stroke_desc, stroke_desc, p=2).pow(2)
            sigma_s2 = self.log_sigma_s.exp().pow(2) + 1e-6
            bias = bias + self.beta * torch.exp(-d2_stroke / sigma_s2)
        if self.use_script:
            bias = bias + self.gamma * self._compute_r_script(z)

        scores = scores + bias.unsqueeze(1)  # broadcast relation bias over heads

        if attn_mask is not None:
            scores = scores.masked_fill(~attn_mask.unsqueeze(1), float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)  # [B,H,N,dh]
        out = out.transpose(1, 2).reshape(b, n, d)
        return self.out_proj(out)


class SARABlock(nn.Module):
    """Pre-norm Transformer block wrapping SARA with a residual + FFN, so it
    forms a standard, trainable Transformer layer (the doc defines the
    attention operator itself; the surrounding block is conventional)."""

    def __init__(self, d_model: int, num_heads: int, ffn_ratio: float = 2.0,
                 dropout: float = 0.1, relation_chunk_budget: int = 100_000_000,
                 use_geo: bool = True, use_stroke: bool = True, use_script: bool = True):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = SARA(d_model, num_heads, dropout, relation_chunk_budget,
                          use_geo, use_stroke, use_script)
        self.norm2 = nn.LayerNorm(d_model)
        hidden = int(d_model * ffn_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, d_model), nn.Dropout(dropout),
        )

    def forward(self, z, centers, stroke_desc, attn_mask=None):
        z = z + self.attn(self.norm1(z), centers, stroke_desc, attn_mask)
        z = z + self.ffn(self.norm2(z))
        return z


class SARAEncoder(nn.Module):
    """Stack of SARABlock layers."""

    def __init__(self, d_model: int, num_heads: int, num_layers: int, ffn_ratio: float = 2.0,
                 dropout: float = 0.1, relation_chunk_budget: int = 100_000_000,
                 use_geo: bool = True, use_stroke: bool = True, use_script: bool = True):
        super().__init__()
        self.layers = nn.ModuleList([
            SARABlock(d_model, num_heads, ffn_ratio, dropout, relation_chunk_budget,
                      use_geo, use_stroke, use_script)
            for _ in range(num_layers)
        ])

    def forward(self, z, centers, stroke_desc, attn_mask=None):
        for layer in self.layers:
            z = layer(z, centers, stroke_desc, attn_mask)
        return z
