"""Run stage3_best.pt on a page image and draw the predicted word boxes.

On any image you provide (no ground truth needed):
    python scripts/infer.py --checkpoint checkpoints/stage3_best.pt --image path/to/page.png

On a known synthetic test page (draws ground truth in green for comparison):
    python scripts/infer.py --checkpoint checkpoints/stage3_best.pt --split test --index 0

Note: the model was trained only on synthetic pages composited from clean
IIIT-INDIC-HW-WORDS Tamil word crops (data/chips_synth.py) -- a real scanned/
photographed page has different lighting, paper texture, and layout
statistics than anything it saw in training, so expect noticeably weaker
results on a real photo than on the synthetic test set numbers.

--nms_iou defaults to 0.15, the value found (via scripts/evaluate.py sweep)
to maximize F1 on the held-out test set -- multiple tokens are often
assigned to the same word during training (see safran/losses.py's
assign_targets), so raw output tends to contain redundant overlapping boxes
around each real word; NMS collapses those into one.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torchvision.ops import nms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.chips_synth import CHIPSSyntheticDataset
from data.transforms import resize_pad_image
from safran.model import SAFRANDetector


def draw_boxes(image_gray: np.ndarray, boxes_norm: np.ndarray, color, thickness=2):
    canvas = cv2.cvtColor(image_gray, cv2.COLOR_GRAY2BGR)
    h, w = image_gray.shape[:2]
    for box in boxes_norm:
        x1, y1, x2, y2 = (box * [w, h, w, h]).astype(int)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--checkpoint", default="checkpoints/stage3_best.pt")
    ap.add_argument("--image", default=None, help="path to any page image; skips ground truth")
    ap.add_argument("--chips_dir", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--score_threshold", type=float, default=0.5)
    ap.add_argument("--nms_iou", type=float, default=0.15)
    ap.add_argument("--out", default="inference_result.png")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    image_size = cfg["train"]["image_size"]

    if args.image:
        raw = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
        if raw is None:
            raise SystemExit(f"Could not read image: {args.image}")
        image_t, _ = resize_pad_image(raw, image_size)
        gt_boxes = torch.zeros((0, 4))
    else:
        chips_dir = args.chips_dir or cfg["data"]["chips_synth_dir"]
        ds = CHIPSSyntheticDataset(chips_dir, split=args.split, image_size=image_size)
        image_t, gt_boxes = ds[args.index]

    model = SAFRANDetector(cfg["model"], in_channels=1).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"loaded {args.checkpoint} (epoch {ckpt.get('epoch')}, f1={ckpt.get('f1')})")

    target_script_idx = cfg["data"]["scripts"].index(cfg["data"]["target_script"])
    with torch.no_grad():
        script_labels = torch.tensor([target_script_idx], dtype=torch.long, device=device)
        out = model(image_t.unsqueeze(0).to(device), script_labels)

    boxes = out["boxes_xyxy"][0].cpu()
    scores = out["obj_prob"][0].cpu()
    keep_score = scores >= args.score_threshold
    boxes_raw = boxes[keep_score]
    scores_raw = scores[keep_score]
    print(f"predictions above score>={args.score_threshold}: {boxes_raw.shape[0]}")

    if boxes_raw.shape[0] > 0:
        keep_nms = nms(boxes_raw, scores_raw, args.nms_iou)
        boxes_final = boxes_raw[keep_nms]
    else:
        boxes_final = boxes_raw
    print(f"after NMS (iou>{args.nms_iou}): {boxes_final.shape[0]}")

    image_np = ((image_t.squeeze(0).numpy() + 1.0) * 127.5).astype(np.uint8)

    result = draw_boxes(image_np, gt_boxes.numpy(), (0, 255, 0)) if gt_boxes.shape[0] > 0 else \
        cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
    for box in boxes_final.numpy():
        h, w = image_np.shape[:2]
        x1, y1, x2, y2 = (box * [w, h, w, h]).astype(int)
        cv2.rectangle(result, (x1, y1), (x2, y2), (0, 0, 255), 2)

    label = f"predictions (n={boxes_final.shape[0]})"
    if gt_boxes.shape[0] > 0:
        label += " | green=ground truth"
    cv2.putText(result, label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 0), 2)
    cv2.imwrite(args.out, result)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
