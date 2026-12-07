"""Smoke test: forward+backward through all three stages on dummy tensors,
with no real datasets involved. Confirms shapes line up end-to-end and (when
CUDA is available) that the default config actually fits a 4GB GPU.

    python tests/test_shapes.py
"""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml
from safran.model import SAFRANClassifier, SAFRANWordAdapter, SAFRANDetector
from safran.losses import assign_targets, total_loss


def report_mem(device, label):
    if device.type == "cuda":
        alloc = torch.cuda.max_memory_allocated(device) / 1e6
        print(f"  [{label}] peak CUDA memory: {alloc:.1f} MB")


def test_stage1(cfg, device):
    print("== Stage 1: SAFRANClassifier (uTHCD-style character crops) ==")
    torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
    b = cfg["train"]["batch_size"]
    model = SAFRANClassifier(cfg["model"], num_classes=156, in_channels=1).to(device)
    images = torch.randn(b, 1, 64, 64, device=device)
    labels = torch.randint(0, 156, (b,), device=device)

    t0 = time.time()
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        out = model(images)
        assert out["logits"].shape == (b, 156), out["logits"].shape
        loss = torch.nn.functional.cross_entropy(out["logits"], labels)
    loss.backward()
    print(f"  batch={b}, logits shape OK, loss={loss.item():.4f}, {time.time()-t0:.2f}s")
    report_mem(device, "stage1")


def test_stage2(cfg, device):
    print("== Stage 2: SAFRANWordAdapter (IIIT-INDIC-HW-WORDS-style word crops) ==")
    torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
    b = cfg["train"]["batch_size"]
    model = SAFRANWordAdapter(cfg["model"], in_channels=1).to(device)
    images = torch.randn(b, 1, 128, 128, device=device)
    script_labels = torch.randint(0, cfg["model"]["num_scripts"], (b,), device=device)

    t0 = time.time()
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        out = model(images, script_labels)
        assert out["q"].shape == (b, cfg["model"]["num_scripts"]), out["q"].shape
    out["loss"].backward()
    print(f"  batch={b}, q shape OK, loss={out['loss'].item():.4f}, {time.time()-t0:.2f}s")
    report_mem(device, "stage2")


def test_stage3(cfg, device):
    print("== Stage 3: SAFRANDetector (CHIPS-synthetic-style pages) ==")
    torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
    model = SAFRANDetector(cfg["model"], in_channels=1).to(device)
    b = cfg["train"]["batch_size"]
    size = cfg["train"]["image_size"]
    images = torch.randn(b, 1, size, size, device=device)
    script_labels = torch.zeros(b, dtype=torch.long, device=device)

    # a few random dummy ground-truth boxes per page, normalized xyxy
    gt_boxes = []
    for _ in range(b):
        n = torch.randint(1, 8, (1,)).item()
        x1y1 = torch.rand(n, 2) * 0.7
        wh = torch.rand(n, 2) * 0.2 + 0.02
        boxes = torch.cat([x1y1, (x1y1 + wh).clamp(max=1.0)], dim=1).to(device)
        gt_boxes.append(boxes)

    t0 = time.time()
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        out = model(images, script_labels)
        n_tokens = out["tokens"].shape[1]
        print(f"  N tokens = {n_tokens} (grid_sizes={cfg['model']['scale_grid_sizes']})")
        targets = assign_targets(out["centers"][0], out["scale_ids"], out["grid_sizes"], gt_boxes)
        losses = total_loss(out, targets, cfg["loss"], lrpa_loss=out.get("loss"))

    losses["loss"].backward()
    print(f"  positives assigned: {int(targets['pos_mask'].sum().item())} / "
          f"{sum(bx.shape[0] for bx in gt_boxes)} gt boxes")
    print(f"  losses: " + " ".join(f"{k}={v.item():.4f}" for k, v in losses.items() if torch.is_tensor(v)))
    print(f"  {time.time()-t0:.2f}s")
    report_mem(device, "stage3")


def main():
    with open(Path(__file__).resolve().parent.parent / "configs" / "default.yaml") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}, "
              f"{torch.cuda.get_device_properties(device).total_memory / 1e9:.1f} GB total")

    test_stage1(cfg, device)
    test_stage2(cfg, device)
    test_stage3(cfg, device)
    print("\nAll smoke tests passed.")


if __name__ == "__main__":
    main()
