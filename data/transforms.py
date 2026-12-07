"""Shared image/box preprocessing for all three stages.

Resize-then-pad (never crop, never distort aspect ratio) so that a page's
text geometry -- which SARA's R_geo term relies on -- stays undistorted.
Padding is bottom/right only, so the top-left origin is preserved and
ground-truth boxes only need a uniform scale, no offset.

Padding is filled with white (255), not black (0): every image the model has
ever trained on -- uTHCD characters, IIIT-INDIC-HW-WORDS crops, CHIPS
synthetic pages -- has a white background. All of that training data also
happened to be exactly square, so padding was always zero in practice and
this never mattered until a real, non-square photo was tried at inference:
a wide/tall image could end up with was a solid black region covering ~40%+
of the canvas, wildly out-of-distribution.
"""
import numpy as np
import torch


def resize_pad_image(image: np.ndarray, target_size: int) -> torch.Tensor:
    """image: HxW or HxWxC uint8/float array -> [C, target_size, target_size] float32 in [-1, 1]."""
    import cv2

    if image.ndim == 2:
        image = image[:, :, None]
    h, w = image.shape[:2]
    scale = target_size / max(h, w)
    new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    if resized.ndim == 2:
        resized = resized[:, :, None]

    canvas = np.full((target_size, target_size, resized.shape[2]), 255.0, dtype=np.float32)
    canvas[:new_h, :new_w, :] = resized.astype(np.float32)
    canvas = canvas / 127.5 - 1.0

    tensor = torch.from_numpy(canvas).permute(2, 0, 1).contiguous()
    return tensor, scale


def resize_pad_with_boxes(image: np.ndarray, boxes_xyxy_px: np.ndarray, target_size: int):
    """Also rescales pixel-space xyxy boxes into normalized [0,1] coords in the
    padded target_size x target_size frame."""
    tensor, scale = resize_pad_image(image, target_size)
    if boxes_xyxy_px.size == 0:
        boxes_norm = np.zeros((0, 4), dtype=np.float32)
    else:
        boxes_norm = (boxes_xyxy_px * scale) / target_size
        boxes_norm = np.clip(boxes_norm, 0.0, 1.0)
    return tensor, torch.from_numpy(boxes_norm.astype(np.float32))
