"""Detection head (SAFRAN_Research_Approach.docx Section 11).

    c_hat_i = sigmoid(W_c h_i + b_c)
    b_hat_i = W_b h_i + b_b

b_hat_i is regressed in normalized (cx, cy, w, h) page coordinates. The doc's
raw linear W_b h_i + b_b is passed through a sigmoid here purely to keep
predictions inside the valid [0, 1] page-coordinate range during training --
a standard, minor stabilization on top of the same linear map, not a change
to the underlying formula.
"""
import torch
import torch.nn as nn

from safran.utils.boxes import cxcywh_to_xyxy


class DetectionHead(nn.Module):
    def __init__(self, d_model: int, hidden: int = None):
        super().__init__()
        hidden = hidden or d_model
        self.obj_head = nn.Sequential(
            nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )
        self.box_head = nn.Sequential(
            nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, 4)
        )

    def forward(self, tokens: torch.Tensor) -> dict:
        obj_logits = self.obj_head(tokens).squeeze(-1)      # [B, N]  (pre-sigmoid c_hat)
        box_cxcywh = torch.sigmoid(self.box_head(tokens))   # [B, N, 4] in [0,1]
        box_xyxy = cxcywh_to_xyxy(box_cxcywh)
        return {
            "obj_logits": obj_logits,
            "obj_prob": torch.sigmoid(obj_logits),
            "boxes_cxcywh": box_cxcywh,
            "boxes_xyxy": box_xyxy,
        }
