"""Module 2: Fractal Multi-Scale Patch Encoder (FMPE).

Implements, from SAFRAN_Research_Approach.docx Section 8:
    P^(l) = {p_1^(l), ..., p_{M_l}^(l)},  l in {1..L}      patch sets per scale
    z_i^(l) = W_p^(l) p_i^(l) + e_i^(l)                    patch embedding
    Z = union_l {z_i^(l)}                                   multi-scale tokens

Design note: rather than re-patchifying the raw pixels L times, FMPE patchifies
STEM's fused feature map F_0 at L different *grid resolutions* using adaptive
average pooling. This keeps the "fractal" nested-scale idea (stroke -> character
-> word -> line) while being resolution-agnostic: STEM can be fed a small
uTHCD character crop (stage 1) or a full page (stage 3) and FMPE will always
emit the same fixed token layout, so the rest of the network (SARA, LRPA, the
detection head) needs no special-casing per stage.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaleLevel(nn.Module):
    """One entry of P^(l): adaptive-pools F_0 (and the stroke feature) to a
    grid_size x grid_size patch grid, projects, and adds a learned positional
    embedding sized exactly for that grid (no interpolation needed)."""

    def __init__(self, d_model: int, stroke_channels: int, grid_size: int):
        super().__init__()
        self.grid_size = grid_size
        self.pool = nn.AdaptiveAvgPool2d(grid_size)
        self.stroke_pool = nn.AdaptiveAvgPool2d(grid_size)
        self.proj = nn.Conv2d(d_model, d_model, kernel_size=1)   # W_p^(l)
        self.pos_embed = nn.Parameter(torch.zeros(1, d_model, grid_size, grid_size))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.stroke_proj = nn.Linear(stroke_channels, d_model)

        centers = self._grid_centers(grid_size)
        self.register_buffer("centers", centers, persistent=False)  # [g*g, 2], normalized (x, y)

    @staticmethod
    def _grid_centers(grid_size: int) -> torch.Tensor:
        coords = (torch.arange(grid_size, dtype=torch.float32) + 0.5) / grid_size
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)

    def forward(self, fused: torch.Tensor, stroke_feat: torch.Tensor):
        b = fused.shape[0]
        pooled = self.pool(fused)                      # [B, d, g, g]
        z = self.proj(pooled) + self.pos_embed          # [B, d, g, g]
        z = z.flatten(2).transpose(1, 2)                # [B, g*g, d]

        stroke_pooled = self.stroke_pool(stroke_feat)   # [B, stroke_ch, g, g]
        stroke_desc = stroke_pooled.flatten(2).transpose(1, 2)  # [B, g*g, stroke_ch]
        stroke_desc = self.stroke_proj(stroke_desc)             # [B, g*g, d]

        centers = self.centers.unsqueeze(0).expand(b, -1, -1)   # [B, g*g, 2]
        return z, stroke_desc, centers


class FMPE(nn.Module):
    """Fractal Multi-Scale Patch Encoder.

    Returns Z [B, N, d_model] plus per-token auxiliary tensors needed by SARA
    (spatial centers, stroke descriptors) and by the scale-consistency loss
    (per-scale index ranges).
    """

    def __init__(self, d_model: int, stroke_channels: int, grid_sizes=(8, 16, 32)):
        super().__init__()
        self.grid_sizes = list(grid_sizes)
        self.levels = nn.ModuleList(
            [ScaleLevel(d_model, stroke_channels, g) for g in self.grid_sizes]
        )

    def forward(self, fused: torch.Tensor, stroke_feat: torch.Tensor) -> dict:
        tokens, stroke_descs, centers, scale_ids = [], [], [], []
        ranges = []
        cursor = 0
        for scale_idx, level in enumerate(self.levels):
            z, s_desc, c = level(fused, stroke_feat)
            n = z.shape[1]
            tokens.append(z)
            stroke_descs.append(s_desc)
            centers.append(c)
            scale_ids.append(z.new_full((n,), scale_idx, dtype=torch.long))
            ranges.append((cursor, cursor + n))
            cursor += n

        return {
            "tokens": torch.cat(tokens, dim=1),               # [B, N, d]
            "stroke_desc": torch.cat(stroke_descs, dim=1),     # [B, N, d]
            "centers": torch.cat(centers, dim=1),              # [B, N, 2]
            "scale_ids": torch.cat(scale_ids, dim=0),          # [N]
            "scale_ranges": ranges,                             # list[(start, end)] len L
            "grid_sizes": self.grid_sizes,
        }
