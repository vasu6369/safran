"""Multi-stage SAFRAN training driver (SAFRAN_Research_Approach.docx Section 14).

    python scripts/train.py --stage 1 --config configs/default.yaml
    python scripts/train.py --stage 2 --config configs/default.yaml --init_from checkpoints/stage1_best.pt
    python scripts/train.py --stage 3 --config configs/default.yaml --init_from checkpoints/stage2_best.pt

Each stage shares one SAFRANEncoder (STEM+FMPE+SARA); --init_from warm-starts
that encoder's weights from the previous stage's checkpoint (strict=False,
since stage 1's classifier head / stage 3's detection head don't exist in
earlier stages -- only the encoder submodule is transferred).

To stop a run (Ctrl+C) and continue it later without losing progress, use
--resume instead of --init_from -- it restores the *entire* model, optimizer,
AMP scaler, and epoch/best-metric counters from a checkpoint of the SAME
stage, so training picks up exactly where it left off:

    python scripts/train.py --stage 1 --resume checkpoints/stage1_last.pt

A checkpoint is written after every epoch, so at most one epoch's worth of
work is ever lost (a few minutes at this project's default settings), not
the whole run. --resume and --init_from are mutually exclusive: resuming
already restores the encoder, so there's nothing for init_from to add.
"""
import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.uthcd import UTHCDDataset
from data.iiit_indic_hw_words import IIITIndicHWWordsDataset
from data.chips_synth import CHIPSSyntheticDataset
from safran.model import SAFRANClassifier, SAFRANWordAdapter, SAFRANDetector
from safran.losses import assign_targets, total_loss
from safran.metrics import DetectionAccumulator


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_encoder_weights(encoder: torch.nn.Module, ckpt_path: str, device):
    """strict=False only forgives missing/extra keys, not shape mismatches on a
    key present in both -- that still raises. A shape mismatch is expected and
    fine here whenever scale_grid_sizes changed between the checkpoint's run and
    now (FMPE's per-scale pos_embed is sized by grid_size), since those cells
    have to be relearned for the new grid anyway. So shape-mismatched keys are
    dropped up front instead of loaded, and reported separately from the normal
    missing/unexpected counts."""
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["model"]
    encoder_state = {k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")}

    own_state = encoder.state_dict()
    reshaped = [k for k in encoder_state if k in own_state and encoder_state[k].shape != own_state[k].shape]
    for k in reshaped:
        del encoder_state[k]

    missing, unexpected = encoder.load_state_dict(encoder_state, strict=False)
    print(f"[init_from] loaded encoder weights from {ckpt_path} "
          f"({len(encoder_state)} tensors, {len(missing)} missing, {len(unexpected)} unexpected, "
          f"{len(reshaped)} skipped for shape mismatch: {reshaped})")


def load_full_model_weights(model: torch.nn.Module, ckpt_path: str, device):
    """Like load_encoder_weights, but for the *whole* model (encoder + detection
    head + LRPA) -- used for fine-tuning stage 3 on new (e.g. real-photo) data
    starting from a fully-trained stage 3 checkpoint, so the already-learned
    detection head isn't thrown away and reinitialized the way --init_from's
    encoder-only transfer would do."""
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["model"]

    own_state = model.state_dict()
    reshaped = [k for k in state if k in own_state and state[k].shape != own_state[k].shape]
    state = {k: v for k, v in state.items() if k not in reshaped}

    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[full_init_from] loaded full model weights from {ckpt_path} "
          f"({len(state)} tensors, {len(missing)} missing, {len(unexpected)} unexpected, "
          f"{len(reshaped)} skipped for shape mismatch: {reshaped})")


def chips_collate(batch):
    images = torch.stack([b[0] for b in batch])
    boxes = [b[1] for b in batch]
    return images, boxes


def save_ckpt(path: Path, model, optimizer, scaler, epoch, extra=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_full_checkpoint(model, optimizer, scaler, path: str, device, metric_key: str) -> tuple:
    """Restores model+optimizer+scaler+epoch from a same-stage checkpoint for
    --resume. Returns (start_epoch, best_metric_so_far)."""
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"], strict=True)
    optimizer.load_state_dict(ckpt["optimizer"])
    if "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])
    start_epoch = ckpt["epoch"] + 1
    best_metric = ckpt.get(metric_key, 0.0)
    print(f"[resume] restored from {path}: resuming at epoch {start_epoch+1}, "
          f"best {metric_key} so far = {best_metric:.4f}")
    return start_epoch, best_metric


def train_stage1(cfg, args, device):
    m = cfg["model"]
    train_ds = UTHCDDataset(args.uthcd_h5, split="train", image_size=64)
    test_ds = UTHCDDataset(args.uthcd_h5, split="test", image_size=64)
    print(f"uTHCD: {len(train_ds)} train / {len(test_ds)} test, {train_ds.num_classes} classes")

    train_loader = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True,
                               num_workers=cfg["train"]["num_workers"], drop_last=True)
    test_loader = DataLoader(test_ds, batch_size=cfg["train"]["batch_size"], shuffle=False,
                              num_workers=cfg["train"]["num_workers"])

    model = SAFRANClassifier(m, num_classes=train_ds.num_classes, in_channels=1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"]["stage1"],
                                   weight_decay=cfg["train"]["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["train"]["amp"] and device.type == "cuda")
    epochs = args.epochs or cfg["train"]["epochs"]["stage1"]
    accum = cfg["train"]["grad_accum_steps"]

    start_epoch, best_acc = 0, 0.0
    if args.resume:
        start_epoch, best_acc = load_full_checkpoint(model, optimizer, scaler, args.resume, device, "acc")
    elif args.init_from:
        load_encoder_weights(model.encoder, args.init_from, device)

    for epoch in range(start_epoch, epochs):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"stage1 epoch {epoch+1}/{epochs}", unit="step")
        for step, (images, labels) in enumerate(pbar):
            images, labels = images.to(device), labels.to(device)
            with torch.amp.autocast("cuda", enabled=cfg["train"]["amp"] and device.type == "cuda"):
                out = model(images)
                loss = F.cross_entropy(out["logits"], labels) / accum
            scaler.scale(loss).backward()
            if (step + 1) % accum == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            running_loss += loss.item() * accum
            pbar.set_postfix(loss=f"{running_loss/(step+1):.4f}")

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in tqdm(test_loader, desc="stage1 eval", unit="batch", leave=False):
                images, labels = images.to(device), labels.to(device)
                out = model(images)
                correct += (out["logits"].argmax(-1) == labels).sum().item()
                total += labels.shape[0]
        acc = correct / max(total, 1)
        print(f"[stage1][epoch {epoch+1}/{epochs}] loss={running_loss/len(train_loader):.4f} "
              f"test_acc={acc:.4f} ({time.time()-t0:.1f}s)")

        ckpt_dir = Path(cfg["paths"]["checkpoints"])
        save_ckpt(ckpt_dir / "stage1_last.pt", model, optimizer, scaler, epoch, {"acc": acc})
        if acc > best_acc:
            best_acc = acc
            save_ckpt(ckpt_dir / "stage1_best.pt", model, optimizer, scaler, epoch, {"acc": acc})


def train_stage2(cfg, args, device):
    m = cfg["model"]
    target_script = cfg["data"]["target_script"]
    train_ds = IIITIndicHWWordsDataset(args.iiit_dir, scripts=cfg["data"]["scripts"],
                                        target_script=target_script, split="train",
                                        image_size=128, max_per_script=args.max_per_script)
    val_ds = IIITIndicHWWordsDataset(args.iiit_dir, scripts=cfg["data"]["scripts"],
                                      target_script=target_script, split="val",
                                      image_size=128, max_per_script=args.max_per_script)
    print(f"IIIT-INDIC-HW-WORDS: {len(train_ds)} train / {len(val_ds)} val "
          f"(official split), {len(cfg['data']['scripts'])} configured scripts")

    train_loader = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True,
                               num_workers=cfg["train"]["num_workers"], drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["train"]["batch_size"], shuffle=False,
                             num_workers=cfg["train"]["num_workers"])

    model = SAFRANWordAdapter(m, in_channels=1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"]["stage2"],
                                   weight_decay=cfg["train"]["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["train"]["amp"] and device.type == "cuda")
    epochs = args.epochs or cfg["train"]["epochs"]["stage2"]
    accum = cfg["train"]["grad_accum_steps"]

    start_epoch, best_acc = 0, 0.0
    if args.resume:
        start_epoch, best_acc = load_full_checkpoint(model, optimizer, scaler, args.resume, device, "acc")
    elif args.init_from:
        load_encoder_weights(model.encoder, args.init_from, device)

    for epoch in range(start_epoch, epochs):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"stage2 epoch {epoch+1}/{epochs}", unit="step")
        for step, (images, script_labels) in enumerate(pbar):
            images, script_labels = images.to(device), script_labels.to(device)
            with torch.amp.autocast("cuda", enabled=cfg["train"]["amp"] and device.type == "cuda"):
                out = model(images, script_labels)
                loss = out["loss"] / accum
            scaler.scale(loss).backward()
            if (step + 1) % accum == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            running_loss += loss.item() * accum
            pbar.set_postfix(loss=f"{running_loss/(step+1):.4f}")

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, script_labels in tqdm(val_loader, desc="stage2 eval", unit="batch", leave=False):
                images, script_labels = images.to(device), script_labels.to(device)
                out = model(images, script_labels)
                correct += (out["q"].argmax(-1) == script_labels).sum().item()
                total += script_labels.shape[0]
        acc = correct / max(total, 1)
        print(f"[stage2][epoch {epoch+1}/{epochs}] loss={running_loss/len(train_loader):.4f} "
              f"proto_acc={acc:.4f} ({time.time()-t0:.1f}s)")

        ckpt_dir = Path(cfg["paths"]["checkpoints"])
        save_ckpt(ckpt_dir / "stage2_last.pt", model, optimizer, scaler, epoch, {"acc": acc})
        if acc > best_acc:
            best_acc = acc
            save_ckpt(ckpt_dir / "stage2_best.pt", model, optimizer, scaler, epoch, {"acc": acc})


def train_stage3(cfg, args, device):
    m = cfg["model"]
    image_size = cfg["train"]["image_size"]
    train_ds = CHIPSSyntheticDataset(args.chips_dir, split="train", image_size=image_size)
    val_ds = CHIPSSyntheticDataset(args.chips_dir, split="val", image_size=image_size)
    print(f"CHIPS-synthetic: {len(train_ds)} train / {len(val_ds)} val pages")

    # drop_last=True would silently yield zero batches if the dataset (e.g. a
    # small hand-annotated real-page set) is smaller than one batch.
    train_drop_last = len(train_ds) > cfg["train"]["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True,
                               num_workers=cfg["train"]["num_workers"], drop_last=train_drop_last,
                               collate_fn=chips_collate)
    val_loader = DataLoader(val_ds, batch_size=cfg["train"]["batch_size"], shuffle=False,
                             num_workers=cfg["train"]["num_workers"], collate_fn=chips_collate)

    model = SAFRANDetector(m, in_channels=1).to(device)
    lr = args.lr or cfg["train"]["lr"]["stage3"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                   weight_decay=cfg["train"]["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["train"]["amp"] and device.type == "cuda")
    epochs = args.epochs or cfg["train"]["epochs"]["stage3"]
    accum = cfg["train"]["grad_accum_steps"]
    target_script_idx = cfg["data"]["scripts"].index(cfg["data"]["target_script"])

    start_epoch, best_f1 = 0, 0.0
    if args.resume:
        start_epoch, best_f1 = load_full_checkpoint(model, optimizer, scaler, args.resume, device, "f1")
    elif args.full_init_from:
        load_full_model_weights(model, args.full_init_from, device)
    elif args.init_from:
        load_encoder_weights(model.encoder, args.init_from, device)

    for epoch in range(start_epoch, epochs):
        model.train()
        t0 = time.time()
        running = {}
        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"stage3 epoch {epoch+1}/{epochs}", unit="step")
        for step, (images, boxes) in enumerate(pbar):
            images = images.to(device)
            boxes = [b.to(device) for b in boxes]
            script_labels = torch.full((images.shape[0],), target_script_idx, dtype=torch.long, device=device)

            with torch.amp.autocast("cuda", enabled=cfg["train"]["amp"] and device.type == "cuda"):
                out = model(images, script_labels)
                targets = assign_targets(out["centers"][0], out["scale_ids"], out["grid_sizes"], boxes)
                losses = total_loss(out, targets, cfg["loss"], lrpa_loss=out.get("loss"))
                loss = losses["loss"] / accum

            scaler.scale(loss).backward()
            if (step + 1) % accum == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            for k, v in losses.items():
                running[k] = running.get(k, 0.0) + (v.item() if torch.is_tensor(v) else v)
            pbar.set_postfix(loss=f"{running['loss']/(step+1):.4f}")

        model.eval()
        acc = DetectionAccumulator()
        with torch.no_grad():
            for images, boxes in tqdm(val_loader, desc="stage3 eval", unit="batch", leave=False):
                images = images.to(device)
                script_labels = torch.full((images.shape[0],), target_script_idx, dtype=torch.long, device=device)
                out = model(images, script_labels)
                for b in range(images.shape[0]):
                    acc.update(out["boxes_xyxy"][b], out["obj_prob"][b], boxes[b].to(device))
        metrics = acc.compute()
        n_batches = len(train_loader)
        loss_str = " ".join(f"{k}={v/n_batches:.4f}" for k, v in running.items())
        print(f"[stage3][epoch {epoch+1}/{epochs}] {loss_str} | "
              f"val P={metrics['precision']:.3f} R={metrics['recall']:.3f} "
              f"F1={metrics['f1']:.3f} IoU={metrics['mean_iou']:.3f} ({time.time()-t0:.1f}s)")

        ckpt_dir = Path(cfg["paths"]["checkpoints"])
        save_ckpt(ckpt_dir / "stage3_last.pt", model, optimizer, scaler, epoch, {"f1": metrics["f1"]})
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            save_ckpt(ckpt_dir / "stage3_best.pt", model, optimizer, scaler, epoch, {"f1": metrics["f1"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--init_from", default=None, help="checkpoint to warm-start the encoder from (different stage)")
    ap.add_argument("--full_init_from", default=None,
                     help="stage-3-only: checkpoint to warm-start the FULL model (encoder + detection "
                          "head + LRPA) from -- for fine-tuning stage 3 on new data without losing the "
                          "already-trained detection head the way --init_from's encoder-only transfer would")
    ap.add_argument("--resume", default=None, help="checkpoint to fully resume this stage's run from (same stage)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None, help="override this stage's config learning rate "
                                                             "(e.g. a lower rate for fine-tuning)")
    ap.add_argument("--uthcd_h5", default=None, help="path to the uTHCD .h5 file (stage 1)")
    ap.add_argument("--iiit_dir", default=None, help="IIIT-INDIC-HW-WORDS root (stage 2)")
    ap.add_argument("--chips_dir", default=None, help="CHIPS-synthetic root (stage 3)")
    ap.add_argument("--max_per_script", type=int, default=None)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    if sum(bool(x) for x in (args.resume, args.init_from, args.full_init_from)) > 1:
        ap.error("--resume, --init_from, and --full_init_from are mutually exclusive")
    if args.full_init_from and args.stage != 3:
        ap.error("--full_init_from is stage-3-only (stages 1/2 don't have a detection head to preserve)")

    cfg = load_config(args.config)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    print(f"device={device}")

    if args.stage == 1:
        args.uthcd_h5 = args.uthcd_h5 or cfg["data"]["uthcd_h5"]
        train_stage1(cfg, args, device)
    elif args.stage == 2:
        args.iiit_dir = args.iiit_dir or cfg["data"]["iiit_indic_dir"]
        train_stage2(cfg, args, device)
    else:
        args.chips_dir = args.chips_dir or cfg["data"]["chips_synth_dir"]
        train_stage3(cfg, args, device)


if __name__ == "__main__":
    main()
