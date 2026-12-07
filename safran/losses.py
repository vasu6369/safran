"""Target assignment + the full SAFRAN training objective.

    L_det   = L_box + lambda_obj * L_obj                        (Section 11)
    L_total = L_det + lambda1*L_proto + lambda2*L_stroke + lambda3*L_scale  (Section 12)

L_proto comes straight from LRPA.forward()'s "loss" key (Section 10) and is
combined by the training loop; everything else lives here.
"""
from typing import List

import torch
import torch.nn.functional as F

from safran.utils.boxes import generalized_box_iou, xyxy_to_cxcywh


@torch.no_grad()
def assign_targets(centers: torch.Tensor, scale_ids: torch.Tensor, grid_sizes: List[int],
                    gt_boxes: List[torch.Tensor]) -> dict:
    """FCOS-style center assignment, scale-matched by cell size to box size.

    centers:    [N, 2] normalized (x, y), identical across the batch (fixed grid)
    scale_ids:  [N] long, which of the L scales each token belongs to
    grid_sizes: length-L list, grid_sizes[k] is the side length of scale k's patch grid
    gt_boxes:   length-B list of [M_b, 4] xyxy tensors (normalized), possibly empty

    Returns obj_targets [B,N], box_targets [B,N,4], pos_mask [B,N] (all on centers.device).

    Scale is matched by sqrt(w*h) (geometric-mean "footprint" size, as in FPN/YOLO
    scale assignment), not max(w,h). Handwritten words are wide and short (this
    dataset measured mean width 0.215 vs mean height 0.039, ~5.5x), so max(w,h)
    is dominated by width and routed ~59% of all words to the single coarsest
    scale regardless of how many finer cells were available -- collapsing most
    of the page onto a handful of cells and making box regression unlearnable
    (confirmed: box_loss plateaued near a no-overlap GIoU and val P/R/F1/IoU
    stayed exactly 0 for 4+ epochs even after the grid was made finer). Area-based
    sizing spreads the same boxes ~41%/59% across the two finer scales instead.
    """
    n = centers.shape[0] if centers.dim() == 2 else centers.shape[1]
    device = centers.device
    cell_sizes = centers.new_tensor([1.0 / g for g in grid_sizes])  # [L]

    batch_obj, batch_box, batch_pos = [], [], []
    for boxes in gt_boxes:
        obj_t = torch.zeros(n, device=device)
        box_t = torch.zeros(n, 4, device=device)
        pos = torch.zeros(n, dtype=torch.bool, device=device)

        if boxes.numel() > 0:
            areas = (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)
            order = torch.argsort(areas, descending=True)  # assign large boxes first, small override
            box_sizes = areas.clamp(min=0).sqrt()  # sqrt(w*h), see docstring

            for idx in order.tolist():
                box = boxes[idx]
                size = box_sizes[idx]
                scale_k = int(torch.argmin((cell_sizes - size).abs()).item())
                cand = (scale_ids == scale_k).nonzero(as_tuple=True)[0]
                if cand.numel() == 0:
                    continue
                cx, cy = centers[cand, 0], centers[cand, 1]
                inside = (cx >= box[0]) & (cx <= box[2]) & (cy >= box[1]) & (cy <= box[3])
                chosen = cand[inside]
                if chosen.numel() == 0:
                    box_center = (box[:2] + box[2:]) / 2
                    d2 = (centers[cand, 0] - box_center[0]) ** 2 + (centers[cand, 1] - box_center[1]) ** 2
                    chosen = cand[torch.argmin(d2)].unsqueeze(0)
                obj_t[chosen] = 1.0
                box_t[chosen] = box
                pos[chosen] = True

        batch_obj.append(obj_t)
        batch_box.append(box_t)
        batch_pos.append(pos)

    return {
        "obj_targets": torch.stack(batch_obj),
        "box_targets": torch.stack(batch_box),
        "pos_mask": torch.stack(batch_pos),
    }


def detection_loss(det_out: dict, targets: dict, lambda_obj: float = 1.0, lambda_l1: float = 2.0) -> dict:
    """L_box is GIoU *plus* an L1 term on (cx,cy,w,h), not GIoU alone as
    Section 11 literally states. Confirmed empirically (see safran/losses.py
    git history / project notes) that pure GIoU has a degenerate optimum here:
    with the words in this dataset averaging ~0.21x0.04 (tiny relative to the
    page) and box_head predictions starting near sigmoid(0)=0.5 in every
    dimension for every token (undifferentiated at init), GIoU is *easier* to
    improve by growing the predicted box until it engulfs the target (which
    flips GIoU from strongly negative to near-zero-positive for almost any
    target, regardless of where it actually is) than by learning true
    per-token localization. Measured: 60 steps of pure-GIoU training grew
    predicted mean (w,h) from (0.50,0.48) to (0.90,0.87) -- moving *away* from
    the (0.21,0.04) target the whole time -- then the sigmoid saturates near 1
    and gradients vanish, matching the stuck box_loss/zero val-F1 seen in real
    training runs. L1 directly penalizes size/position error regardless of
    overlap, removing the "grow to engulf" shortcut. This is standard practice
    in GIoU-based detectors (e.g. DETR combines L1 + GIoU for exactly this
    reason), not a deviation from the architecture's intent.
    """
    obj_logits = det_out["obj_logits"]          # [B, N]
    boxes_xyxy = det_out["boxes_xyxy"]           # [B, N, 4]
    boxes_cxcywh = det_out["boxes_cxcywh"]       # [B, N, 4]
    obj_targets = targets["obj_targets"]
    box_targets = targets["box_targets"]         # xyxy
    pos_mask = targets["pos_mask"]

    obj_loss = F.binary_cross_entropy_with_logits(obj_logits, obj_targets)

    if pos_mask.any():
        giou = generalized_box_iou(boxes_xyxy[pos_mask], box_targets[pos_mask])
        giou_loss = (1 - giou).mean()
        target_cxcywh = xyxy_to_cxcywh(box_targets[pos_mask])
        l1_loss = F.l1_loss(boxes_cxcywh[pos_mask], target_cxcywh)
        box_loss = giou_loss + lambda_l1 * l1_loss
    else:
        box_loss = boxes_xyxy.sum() * 0.0  # zero, but keeps graph connected

    det = box_loss + lambda_obj * obj_loss
    return {"loss": det, "box_loss": box_loss.detach(), "obj_loss": obj_loss.detach()}


def stroke_consistency_loss(stroke_map: torch.Tensor, stroke_recon: torch.Tensor) -> torch.Tensor:
    """L_stroke = ||S - Ŝ||_1. S is detached: it's the reconstruction *target*,
    produced by STEM's Psi, not something the decoder should be able to drag."""
    target = stroke_map.detach()
    if target.shape[-2:] != stroke_recon.shape[-2:]:
        target = F.interpolate(target, size=stroke_recon.shape[-2:], mode="bilinear", align_corners=False)
    return F.l1_loss(stroke_recon, target)


def scale_consistency_loss(tokens: torch.Tensor, scale_ranges: List[tuple], grid_sizes: List[int]) -> torch.Tensor:
    """L_scale = sum_l || Pool(H^(l)) - Pool(H^(l+1)) ||_2^2 over adjacent scale pairs."""
    b, _, d = tokens.shape
    grids = []
    for (start, end), g in zip(scale_ranges, grid_sizes):
        feat = tokens[:, start:end, :].transpose(1, 2).reshape(b, d, g, g)
        grids.append(feat)

    loss = tokens.new_zeros(())
    for l in range(len(grids) - 1):
        target_size = min(grids[l].shape[-1], grids[l + 1].shape[-1])
        a = F.adaptive_avg_pool2d(grids[l], target_size)
        b_ = F.adaptive_avg_pool2d(grids[l + 1], target_size)
        loss = loss + F.mse_loss(a, b_)
    return loss


def total_loss(det_out: dict, targets: dict, loss_cfg: dict, lrpa_loss: torch.Tensor = None) -> dict:
    det = detection_loss(det_out, targets, lambda_obj=loss_cfg["lambda_obj"],
                          lambda_l1=loss_cfg.get("lambda_l1", 2.0))
    stroke = stroke_consistency_loss(det_out["stroke_map"], det_out["stroke_recon"])
    scale = scale_consistency_loss(det_out["tokens"], det_out["scale_ranges"], det_out["grid_sizes"])

    total = det["loss"] + loss_cfg["lambda_stroke"] * stroke + loss_cfg["lambda_scale"] * scale
    out = {
        "loss": total, "det_loss": det["loss"].detach(),
        "box_loss": det["box_loss"], "obj_loss": det["obj_loss"],
        "stroke_loss": stroke.detach(), "scale_loss": scale.detach(),
    }
    if lrpa_loss is not None:
        total = total + loss_cfg["lambda_proto"] * lrpa_loss
        out["loss"] = total
        out["proto_loss"] = lrpa_loss.detach()
    return out
