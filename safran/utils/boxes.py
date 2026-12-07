"""Box format conversions and GIoU, shared by the detection head and losses.

Boxes are represented as (x1, y1, x2, y2) in normalized [0, 1] page coordinates
unless a function name says otherwise.
"""
import torch


def cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    return torch.stack([x1, y1, x2, y2], dim=-1)


def xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dim=-1)


def ltrb_to_xyxy(centers: torch.Tensor, ltrb: torch.Tensor) -> torch.Tensor:
    """FCOS-style decode: centers (..., 2) + distances (..., 4) -> xyxy box."""
    cx, cy = centers.unbind(-1)
    l, t, r, b = ltrb.unbind(-1)
    return torch.stack([cx - l, cy - t, cx + r, cy + b], dim=-1)


def box_area(boxes: torch.Tensor) -> torch.Tensor:
    x1, y1, x2, y2 = boxes.unbind(-1)
    return (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Elementwise IoU between paired boxes of identical leading shape."""
    x1 = torch.max(boxes1[..., 0], boxes2[..., 0])
    y1 = torch.max(boxes1[..., 1], boxes2[..., 1])
    x2 = torch.min(boxes1[..., 2], boxes2[..., 2])
    y2 = torch.min(boxes1[..., 3], boxes2[..., 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    union = box_area(boxes1) + box_area(boxes2) - inter
    return inter / union.clamp(min=eps)


def generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Elementwise GIoU between paired boxes of identical leading shape, matching
    L_box = 1 - GIoU(b_i, b_hat_i) in the SAFRAN doc."""
    iou = box_iou(boxes1, boxes2, eps)

    x1 = torch.min(boxes1[..., 0], boxes2[..., 0])
    y1 = torch.min(boxes1[..., 1], boxes2[..., 1])
    x2 = torch.max(boxes1[..., 2], boxes2[..., 2])
    y2 = torch.max(boxes1[..., 3], boxes2[..., 3])
    enclosing_area = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)

    x1i = torch.max(boxes1[..., 0], boxes2[..., 0])
    y1i = torch.max(boxes1[..., 1], boxes2[..., 1])
    x2i = torch.min(boxes1[..., 2], boxes2[..., 2])
    y2i = torch.min(boxes1[..., 3], boxes2[..., 3])
    inter = (x2i - x1i).clamp(min=0) * (y2i - y1i).clamp(min=0)
    union = box_area(boxes1) + box_area(boxes2) - inter

    giou = iou - (enclosing_area - union) / enclosing_area.clamp(min=eps)
    return giou


def pairwise_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Full IoU matrix between M and K boxes -> (M, K), used for eval matching."""
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)
    x1 = torch.max(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = torch.max(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = torch.min(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = torch.min(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    union = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp(min=eps)
