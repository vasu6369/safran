"""Build a CHIPS-style page-level dataset by pasting IIIT-INDIC-HW-WORDS word
crops onto page canvases -- reproducing the generation process the PLATTER
paper itself used to build CHIPS (Section 13), since CHIPS has no public
download. See data/chips_synth.py for why.

Usage (run from the safran/ root):
    python scripts/build_chips_synthetic.py \
        --iiit_dir datasets_raw/iiit_indic_hw_words \
        --out_dir datasets_raw/chips_synth \
        --scripts ta \
        --num_pages 2000 --page_size 1024
"""
import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.iiit_indic_hw_words import IIITIndicHWWordsDataset, DEFAULT_SCRIPTS  # noqa: E402


def load_word_crop(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return img


def compose_page(word_paths, page_size: int, margin: int = 24, rng: random.Random = None) -> tuple:
    rng = rng or random.Random()
    canvas = np.full((page_size, page_size), 255, dtype=np.uint8)
    boxes = []

    y = margin
    idx = 0
    n = len(word_paths)
    attempts = 0
    while y < page_size - margin and idx < n and attempts < n * 2:
        line_height = rng.randint(28, 56)
        if y + line_height > page_size - margin:
            break
        x = margin
        max_h_in_line = 0
        row_slope = rng.uniform(-0.03, 0.03)  # mild per-line slant, matches doc's "layout robustness" note
        while x < page_size - margin and idx < n:
            crop = load_word_crop(word_paths[idx])
            idx += 1
            attempts += 1
            if crop is None:
                continue
            h, w = crop.shape
            scale = line_height / h
            new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
            if x + new_w > page_size - margin:
                break
            crop_resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

            y_off = int((x - margin) * row_slope)
            y0 = min(max(y + y_off, 0), page_size - new_h)
            y1 = y0 + new_h
            x1 = x + new_w

            region = canvas[y0:y1, x:x1]
            canvas[y0:y1, x:x1] = np.minimum(region, crop_resized)
            boxes.append([x, y0, x1, y1])

            max_h_in_line = max(max_h_in_line, new_h)
            gap = rng.randint(8, 24)
            x = x1 + gap
        y += max(max_h_in_line, line_height) + rng.randint(10, 20)

    return canvas, np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iiit_dir", required=True, help="Root dir with extracted IIIT-INDIC-HW-WORDS zips (per-script subfolders)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--scripts", nargs="+", default=None, help="Script codes to draw words from, e.g. ta. Default: all.")
    ap.add_argument("--num_pages", type=int, default=1000)
    ap.add_argument("--page_size", type=int, default=1024)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--test_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    scripts = args.scripts or DEFAULT_SCRIPTS
    ds = IIITIndicHWWordsDataset(args.iiit_dir, scripts=scripts, image_size=32)  # image_size unused for path listing
    word_paths = [p for p, _ in ds.samples]
    if not word_paths:
        raise SystemExit(f"No word crops found under {args.iiit_dir} for scripts {scripts}")
    rng.shuffle(word_paths)
    print(f"Found {len(word_paths)} word crops across scripts {scripts}")

    out_dir = Path(args.out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)

    manifest_lines = []
    cursor = 0
    for page_idx in range(args.num_pages):
        # cycle through the word pool if a page's worth runs it dry
        if cursor >= len(word_paths):
            rng.shuffle(word_paths)
            cursor = 0
        chunk = word_paths[cursor: cursor + 400]
        cursor += len(chunk)

        page, boxes = compose_page(chunk, args.page_size, rng=rng)
        page_id = f"page_{page_idx:06d}"
        cv2.imwrite(str(out_dir / "images" / f"{page_id}.png"), page)
        np.savetxt(out_dir / "labels" / f"{page_id}.txt", boxes, fmt="%.2f")

        r = rng.random()
        split = "test" if r < args.test_frac else ("val" if r < args.test_frac + args.val_frac else "train")
        manifest_lines.append(f"{page_id} {split}")

        if (page_idx + 1) % 100 == 0:
            print(f"  generated {page_idx + 1}/{args.num_pages} pages")

    with open(out_dir / "manifest.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(manifest_lines) + "\n")

    print(f"Done. Pages written to {out_dir}")


if __name__ == "__main__":
    main()
