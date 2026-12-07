# SAFRAN

**SAFRAN** is a PyTorch multi-stage handwritten word detection framework designed for low-resource Indic scripts (targeting **Tamil (`ta`)** by default). It combines stroke-topology filtering, multi-scale grid tokenization, script-aware relational attention, and low-resource prototype alignment in a compact architecture sized to train on a 4 GB VRAM GPU.

---

## Architecture Overview

The shared backbone (`SAFRANEncoder` in `safran/model.py`) is reused across three progressive training stages (`STEM -> FMPE -> SARA(xN)`), paired with stage-specific heads:

1. **STEM — Stroke-Topology Enhancement Module (`safran/modules/stem.py`)**
   - `StrokeTopologyFilter` ($\Psi$): Converts input images to grayscale, applies Sobel $x/y$-initialized $3\times 3$ convolutions, and refines them into an 8-channel stroke-topology map $S$.
   - `VisualEncoder` ($E_v$) and `StrokeEncoder` ($E_s$): Lightweight stride-4 residual CNN branches over the raw image and $S$, respectively.
   - Projects and fuses both streams into $F_0 \in \mathbb{R}^{B \times d_{\text{model}} \times H/4 \times W/4}$.
   - `StrokeDecoder` ($\hat{S}$, in `safran/model.py`): Reconstructs $S$ from $F_0$ for auxiliary stroke-consistency supervision.

2. **FMPE — Fractal Multi-Scale Patch Encoder (`safran/modules/fmpe.py`)**
   - `ScaleLevel` & `FMPE`: Adaptive-average-pools $F_0$ and $F_s$ across multiple grid resolutions (`scale_grid_sizes: [4, 8, 16]` by default, yielding $N = 16 + 64 + 256 = 336$ tokens).
   - Produces multi-scale token embeddings `tokens`, projected `stroke_desc` descriptors, normalized `[0, 1]` grid `centers`, and `scale_ids` / `scale_ranges` regardless of input image size.

3. **SARA — Script-Aware Relational Attention (`safran/modules/sara.py`)**
   - `SARA`, `SARABlock`, `SARAEncoder`: Pre-norm Transformer layers whose attention logits combine scaled dot-product attention with three learnable relational biases:
     - $R_{\text{geo}}$: Gaussian kernel over pairwise Euclidean token center distances.
     - $R_{\text{stroke}}$: Gaussian kernel over pairwise stroke descriptor distances.
     - $R_{\text{script}}$: `ScriptRelationMLP` over $[z_i, z_j, |z_i - z_j|, z_i \odot z_j]$, evaluated in activation-checkpointed row chunks bounded by `relation_chunk_budget`.

4. **LRPA — Low-Resource Prototype Alignment (`safran/modules/lrpa.py`)**
   - `LRPA`: Maintains an EMA prototype bank (`prototypes`) over `num_scripts` (default `8`) with `proto_momentum: 0.9` and temperature $\tau = 0.1$, computing cosine-similarity cross-entropy loss $L_{\text{proto}}$.

5. **Detection Head (`safran/modules/detection_head.py`)**
   - `DetectionHead`: Predicts per-token objectness logits (`obj_logits` / `obj_prob`) and normalized `[0, 1]` bounding boxes (`boxes_cxcywh`, `boxes_xyxy`).

### Stage Wrappers (`safran/model.py`)
- **Stage 1 (`SAFRANClassifier`)**: Character-level classification on uTHCD (156 Tamil character classes).
- **Stage 2 (`SAFRANWordAdapter`)**: Cross-script word-crop alignment on IIIT-INDIC-HW-WORDS via `LRPA`.
- **Stage 3 (`SAFRANDetector`)**: Page-level word detection combining `SAFRANEncoder`, `LRPA`, and `DetectionHead`.

### Loss & Target Assignment (`safran/losses.py`)
- `assign_targets`: FCOS-style scale-matched center assignment where each ground-truth box is matched to the grid scale closest to its geometric-mean footprint $\sqrt{w \cdot h}$.
- `detection_loss`: $L_{\text{det}} = L_{\text{box}} + \lambda_{\text{obj}} L_{\text{obj}}$, where $L_{\text{box}} = (1 - \text{GIoU}) + \lambda_{\text{l1}} L_1$.
- `total_loss`: Combines detection loss with `L_proto`, `L_stroke` ($L_1$ between $S$ and $\hat{S}$), and `L_scale` (MSE between adjacent pooled scale feature grids).

---

## Project Structure

```text
safran/
├── checkpoints/                 # Saved stage1/stage2/stage3 *_best.pt and *_last.pt weights
├── configs/
│   └── default.yaml             # Default model, loss, training, and dataset configuration
├── data/
│   ├── chips_synth.py           # CHIPSSyntheticDataset (page images + normalized xyxy boxes)
│   ├── iiit_indic_hw_words.py   # IIITIndicHWWordsDataset (word crops + script labels)
│   ├── transforms.py            # Aspect-preserving resize + bottom-right white-pad utilities
│   └── uthcd.py                 # UTHCDDataset (HDF5 loader for Tamil character crops)
├── datasets_raw/                # Downloaded/generated datasets (uthcd, iiit_indic_hw_words, chips_synth)
├── safran/
│   ├── modules/
│   │   ├── detection_head.py    # Objectness + bounding-box prediction head
│   │   ├── fmpe.py              # Fractal Multi-Scale Patch Encoder
│   │   ├── lrpa.py              # Low-Resource Prototype Alignment
│   │   ├── sara.py              # Script-Aware Relational Attention + SARABlock/SARAEncoder
│   │   └── stem.py              # Stroke-Topology Enhancement Module
│   ├── utils/
│   │   └── boxes.py             # Box format conversions, IoU, GIoU, pairwise IoU
│   ├── losses.py                # Target assignment and SAFRAN loss functions
│   ├── metrics.py               # DetectionAccumulator (P/R/F1/IoU) + CER/WER helpers
│   └── model.py                 # StrokeDecoder, SAFRANEncoder, and Stage 1/2/3 wrappers
├── scripts/
│   ├── annotate.py              # Interactive OpenCV bbox annotation tool for real pages
│   ├── build_chips_synthetic.py # Generates CHIPS-style synthetic pages from IIIT word crops
│   ├── download_datasets.py     # Downloads uTHCD (Kaggle) and IIIT-INDIC-HW-WORDS (HTTP)
│   ├── evaluate.py              # Evaluates stage-3 detection Precision/Recall/F1/mean IoU
│   ├── infer.py                 # Runs detection inference on a page image and draws boxes
│   ├── inspect_h5.py            # Prints dataset keys/shapes/dtypes inside an HDF5 file
│   └── train.py                 # Multi-stage training driver (Stages 1, 2, and 3)
├── tests/
│   └── test_shapes.py           # End-to-end forward/backward smoke test for all 3 stages
└── requirements.txt
```

---

## Installation

1. **Install PyTorch & torchvision** (CUDA build recommended; install separately before `requirements.txt`):
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
   ```

2. **Install remaining dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   Dependencies in `requirements.txt`: `numpy`, `opencv-python`, `Pillow`, `pyyaml`, `tqdm`, `tensorboard`, `scikit-learn`, `h5py`, `kaggle`, `scipy`.

---

## Smoke Test

Verify tensor shapes, gradient flow across all three stages, and peak GPU memory without needing datasets:

```bash
python tests/test_shapes.py
```

---

## Dataset Setup

### 1. Stage 1 — uTHCD (Tamil Handwritten Characters)
Requires a Kaggle API token (`kaggle.json` placed at `~/.kaggle/kaggle.json` or `C:\Users\<you>\.kaggle\kaggle.json`):

```bash
python scripts/download_datasets.py --uthcd
```

Optionally inspect the HDF5 structure before training:
```bash
python scripts/inspect_h5.py "datasets_raw/uthcd/uTHCD_b(80-20-split)/80-20-split/uTHCD_8020_compressed.h5"
```

> **Note:** `data/uthcd.py` reads the full HDF5 image array into RAM once during initialization (~294 MB uncompressed) to avoid slow per-sample `(4485, 4, 4)` chunk decompression.

### 2. Stage 2 — IIIT-INDIC-HW-WORDS (Cross-Script Word Crops)
Downloaded directly over HTTP (no authentication required). Supported script codes: `bn`, `gu`, `pn`, `kn`, `od`, `ma`, `ta`, `ur`.

```bash
# Example: Tamil only
python scripts/download_datasets.py --iiit --scripts ta

# Or all 8 scripts
python scripts/download_datasets.py --iiit --scripts bn gu pn kn od ma ta ur
```

`IIITIndicHWWordsDataset` supports both:
- **Flat layout**: `<root>/{train,val,test}/...` (mapped to `target_script`)
- **Multi-script layout**: `<root>/<script_code>/{train,val,test}/...`

### 3. Stage 3 — CHIPS-Style Synthetic Pages
Since the original CHIPS dataset has no public download, `scripts/build_chips_synthetic.py` composites word crops from IIIT-INDIC-HW-WORDS onto 1024×1024 white canvases with mild row slant and generates `images/`, `labels/`, and `manifest.txt`:

```bash
python scripts/build_chips_synthetic.py \
    --iiit_dir datasets_raw/iiit_indic_hw_words \
    --out_dir datasets_raw/chips_synth \
    --scripts ta \
    --num_pages 1500 \
    --page_size 1024
```

### 4. Optional — Annotating Real Handwritten Pages
For domain adaptation / fine-tuning on real photographed or scanned pages, `scripts/annotate.py` provides an OpenCV GUI that outputs the same `images/`, `labels/`, and `manifest.txt` format:

```bash
python scripts/annotate.py --input_dir datasets_raw/real_pages_raw --out_dir datasets_raw/real_pages
```
Controls: click-and-drag to draw a box, `u` undo, `n` / `Enter` save & next, `s` skip, `q` / `Esc` quit.

---

## Training

Run the 3-stage training pipeline using `scripts/train.py`:

```bash
# Stage 1: Character-level structural pretraining (uTHCD, 64x64)
python scripts/train.py --stage 1 --config configs/default.yaml

# Stage 2: Cross-script prototype alignment (IIIT-INDIC-HW-WORDS, 128x128)
python scripts/train.py --stage 2 --config configs/default.yaml --init_from checkpoints/stage1_best.pt

# Stage 3: Page-level word detection (CHIPS-synthetic, 384x384)
python scripts/train.py --stage 3 --config configs/default.yaml --init_from checkpoints/stage2_best.pt
```

### Additional Training Options
- **Resume an interrupted run** (restores model, optimizer, AMP scaler, epoch, and best metric):
  ```bash
  python scripts/train.py --stage 3 --resume checkpoints/stage3_last.pt
  ```
- **Fine-tune Stage 3 on new data** (e.g., real annotated pages while keeping the trained `DetectionHead` and `LRPA`):
  ```bash
  python scripts/train.py --stage 3 --config configs/default.yaml \
      --full_init_from checkpoints/stage3_best.pt \
      --chips_dir datasets_raw/real_pages \
      --lr 2e-5 --epochs 20
  ```
- **Useful CLI flags**: `--epochs`, `--lr`, `--uthcd_h5`, `--iiit_dir`, `--chips_dir`, `--max_per_script`, `--cpu`.
- Checkpoints (`stage{1,2,3}_best.pt` and `stage{1,2,3}_last.pt`) are written after every epoch to `paths.checkpoints` (`checkpoints/`).

---

## Evaluation

Evaluate Stage 3 word detection Precision, Recall, F1, and mean IoU on a dataset split (`train`, `val`, or `test`):

```bash
python scripts/evaluate.py \
    --config configs/default.yaml \
    --checkpoint checkpoints/stage3_best.pt \
    --split test \
    --nms_iou 0.15
```

Options:
- `--score_threshold` (default `0.5`)
- `--iou_threshold` (default `0.5`)
- `--nms_iou` (optional; suppresses overlapping multi-token predictions around the same word)
- `--chips_dir`, `--cpu`

---

## Inference

Run `scripts/infer.py` to predict word bounding boxes and save a visualization image (`inference_result.png` by default; predicted boxes in red, ground truth in green when evaluating a dataset page):

```bash
# On a custom page image
python scripts/infer.py --checkpoint checkpoints/stage3_best.pt --image path/to/page.png --out result.png

# On a synthetic test page with ground-truth overlay
python scripts/infer.py --checkpoint checkpoints/stage3_best.pt --split test --index 0 --out result.png
```

Default post-processing thresholds: `--score_threshold 0.5`, `--nms_iou 0.15`.

---

## Default Configuration (`configs/default.yaml`)

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `model.d_model` | `128` | Transformer and fused feature dimension |
| `model.num_heads` | `4` | SARA attention heads |
| `model.num_sara_layers` | `2` | Number of `SARABlock` layers |
| `model.scale_grid_sizes` | `[4, 8, 16]` | FMPE multi-scale grids ($N = 336$ tokens) |
| `model.relation_chunk_budget` | `100000000` | Max element budget per checkpointed `R_script` chunk |
| `model.num_scripts` | `8` | Number of script prototypes in LRPA |
| `train.image_size` | `384` | Stage 3 page input resolution (resize + white pad) |
| `train.batch_size` / `grad_accum_steps` | `16` / `2` | Effective batch size `32` (tuned for 4 GB VRAM / ~8 GB RAM) |
| `train.amp` | `true` | Automatic Mixed Precision on CUDA |
| `train.epochs` | `15` / `10` / `30` | Epochs for Stage 1 / Stage 2 / Stage 3 |
| `train.lr` | `3e-4` / `1.5e-4` / `1e-4` | AdamW learning rates for Stage 1 / 2 / 3 |
| `loss` weights | `obj=1.0`, `l1=5.0`, `proto=0.5`, `stroke=1.0`, `scale=0.5` | Loss term weights |
| `data.target_script` | `ta` | Primary target low-resource script |
