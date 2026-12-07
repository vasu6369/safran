"""Full SAFRAN model assembly: STEM -> FMPE -> SARA(xN) -> [LRPA] -> [DetectionHead].

Exposes three stage-specific wrappers matching the multi-stage training
strategy in SAFRAN_Research_Approach.docx Section 14:

    SAFRANEncoder        shared STEM+FMPE+SARA backbone, reused by all stages
    SAFRANClassifier      stage 1: uTHCD Tamil character pretraining
    SAFRANWordAdapter      stage 2: IIIT-INDIC-HW-WORDS cross-script adaptation (LRPA)
    SAFRANDetector          stage 3: CHIPS-style page-level detection fine-tuning
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from safran.modules.stem import STEM
from safran.modules.fmpe import FMPE
from safran.modules.sara import SARAEncoder
from safran.modules.lrpa import LRPA
from safran.modules.detection_head import DetectionHead


class StrokeDecoder(nn.Module):
    """Decodes STEM's fused feature F_0 back to a stroke-map prediction Ŝ, used by
    L_stroke = ||S - Ŝ||_1 (Section 12) to keep stroke information alive through
    the fused representation."""

    def __init__(self, d_model: int, stroke_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(d_model, 32, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(32, stroke_channels, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, fused: torch.Tensor) -> torch.Tensor:
        return self.net(fused)


class SAFRANEncoder(nn.Module):
    def __init__(self, cfg: dict, in_channels: int = 3, stroke_channels: int = 8):
        super().__init__()
        d_model = cfg["d_model"]
        self.stem = STEM(in_channels=in_channels, out_channels=cfg["stem_out_channels"],
                          d_model=d_model, stroke_channels=stroke_channels)
        # FMPE pools STEM's stroke *encoder* output (F_s, stem_out_channels-wide),
        # not the raw Psi edge map (stroke_channels-wide) -- those are different tensors.
        self.fmpe = FMPE(d_model=d_model, stroke_channels=cfg["stem_out_channels"],
                          grid_sizes=cfg["scale_grid_sizes"])
        self.sara = SARAEncoder(
            d_model=d_model, num_heads=cfg["num_heads"], num_layers=cfg["num_sara_layers"],
            ffn_ratio=cfg["ffn_ratio"], dropout=cfg["dropout"],
            relation_chunk_budget=cfg["relation_chunk_budget"],
            use_geo=cfg.get("use_geo", True), use_stroke=cfg.get("use_stroke", True),
            use_script=cfg.get("use_script", True),
        )
        self.stroke_decoder = StrokeDecoder(d_model, stroke_channels)

    def forward(self, image: torch.Tensor) -> dict:
        stem_out = self.stem(image)
        fmpe_out = self.fmpe(stem_out["fused"], stem_out["stroke_feat"])
        tokens = self.sara(fmpe_out["tokens"], fmpe_out["centers"], fmpe_out["stroke_desc"])
        stroke_recon = self.stroke_decoder(stem_out["fused"])
        return {
            "tokens": tokens,                          # [B, N, d]  post-SARA
            "centers": fmpe_out["centers"],             # [B, N, 2]
            "scale_ids": fmpe_out["scale_ids"],          # [N]
            "scale_ranges": fmpe_out["scale_ranges"],    # list[(start,end)]
            "grid_sizes": fmpe_out["grid_sizes"],
            "stroke_map": stem_out["stroke_map"],        # S   (L_stroke target, detach before use)
            "stroke_recon": stroke_recon,                 # Ŝ
        }

    def pooled(self, image: torch.Tensor) -> torch.Tensor:
        """Global-average-pooled token representation, used for classification /
        prototype-alignment heads that need one vector per sample."""
        out = self.forward(image)
        return out["tokens"].mean(dim=1), out


class SAFRANClassifier(nn.Module):
    """Stage 1: uTHCD Tamil character-level structural pretraining."""

    def __init__(self, cfg: dict, num_classes: int, in_channels: int = 1):
        super().__init__()
        self.encoder = SAFRANEncoder(cfg, in_channels=in_channels)
        self.classifier = nn.Linear(cfg["d_model"], num_classes)

    def forward(self, image: torch.Tensor) -> dict:
        pooled, enc_out = self.encoder.pooled(image)
        logits = self.classifier(pooled)
        return {"logits": logits, "pooled": pooled, **enc_out}


class SAFRANWordAdapter(nn.Module):
    """Stage 2: IIIT-INDIC-HW-WORDS cross-script adaptation via LRPA."""

    def __init__(self, cfg: dict, in_channels: int = 1):
        super().__init__()
        self.encoder = SAFRANEncoder(cfg, in_channels=in_channels)
        self.lrpa = LRPA(cfg["d_model"], num_scripts=cfg["num_scripts"],
                          momentum=cfg["proto_momentum"])

    def forward(self, image: torch.Tensor, script_labels: torch.Tensor) -> dict:
        pooled, enc_out = self.encoder.pooled(image)
        lrpa_out = self.lrpa(pooled, script_labels)
        return {"pooled": pooled, **lrpa_out, **enc_out}


class SAFRANDetector(nn.Module):
    """Stage 3: full page-level SAFRAN -- STEM+FMPE+SARA+LRPA+DetectionHead."""

    def __init__(self, cfg: dict, in_channels: int = 1):
        super().__init__()
        self.encoder = SAFRANEncoder(cfg, in_channels=in_channels)
        self.detection_head = DetectionHead(cfg["d_model"])
        self.lrpa = LRPA(cfg["d_model"], num_scripts=cfg["num_scripts"],
                          momentum=cfg["proto_momentum"])

    def forward(self, image: torch.Tensor, script_labels: torch.Tensor = None) -> dict:
        enc_out = self.encoder(image)
        det_out = self.detection_head(enc_out["tokens"])
        out = {**enc_out, **det_out}
        if script_labels is not None:
            pooled = enc_out["tokens"].mean(dim=1)
            out.update(self.lrpa(pooled, script_labels))
        return out
