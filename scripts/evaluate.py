"""Standalone stage-3 detection evaluation (Section 17: Precision/Recall/F1/IoU).

    python scripts/evaluate.py --config configs/default.yaml \
        --checkpoint checkpoints/stage3_best.pt --split test
"""
import argparse
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from torchvision.ops import nms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.chips_synth import CHIPSSyntheticDataset
from safran.model import SAFRANDetector
from safran.metrics import DetectionAccumulator
from scripts.train import chips_collate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--chips_dir", default=None)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--score_threshold", type=float, default=0.5)
    ap.add_argument("--iou_threshold", type=float, default=0.5)
    ap.add_argument("--nms_iou", type=float, default=None,
                     help="if set, suppress overlapping predictions above this IoU before matching "
                          "(multiple tokens are often assigned to the same word during training, so "
                          "the raw output tends to contain redundant duplicate boxes -- see scripts/infer.py)")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    chips_dir = args.chips_dir or cfg["data"]["chips_synth_dir"]
    ds = CHIPSSyntheticDataset(chips_dir, split=args.split, image_size=cfg["train"]["image_size"])
    loader = DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=False, collate_fn=chips_collate)

    model = SAFRANDetector(cfg["model"], in_channels=1).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    target_script_idx = cfg["data"]["scripts"].index(cfg["data"]["target_script"])
    acc = DetectionAccumulator()
    with torch.no_grad():
        for images, boxes in loader:
            images = images.to(device)
            script_labels = torch.full((images.shape[0],), target_script_idx, dtype=torch.long, device=device)
            out = model(images, script_labels)
            for b in range(images.shape[0]):
                pred_boxes, pred_scores = out["boxes_xyxy"][b], out["obj_prob"][b]
                if args.nms_iou is not None:
                    keep = pred_scores >= args.score_threshold
                    pred_boxes, pred_scores = pred_boxes[keep], pred_scores[keep]
                    if pred_boxes.shape[0] > 0:
                        keep_idx = nms(pred_boxes, pred_scores, args.nms_iou)
                        pred_boxes, pred_scores = pred_boxes[keep_idx], pred_scores[keep_idx]
                    acc.update(pred_boxes, pred_scores, boxes[b].to(device),
                               iou_threshold=args.iou_threshold, score_threshold=0.0)
                else:
                    acc.update(pred_boxes, pred_scores, boxes[b].to(device),
                               iou_threshold=args.iou_threshold, score_threshold=args.score_threshold)

    metrics = acc.compute()
    print(f"split={args.split} P={metrics['precision']:.4f} R={metrics['recall']:.4f} "
          f"F1={metrics['f1']:.4f} mean_IoU={metrics['mean_iou']:.4f} "
          f"(TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']})")


if __name__ == "__main__":
    main()
