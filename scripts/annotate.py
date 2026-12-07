"""Manual bounding-box annotation tool for real handwritten pages.

Draw a box with click-and-drag around every word on a page, then move to the
next image. Output is written in the exact same images/ + labels/ +
manifest.txt layout scripts/build_chips_synthetic.py produces, so
data/chips_synth.py's CHIPSSyntheticDataset (despite the name, it just reads
that generic layout) can load this real-page set with zero code changes --
you just point --chips_dir at it instead of datasets_raw/chips_synth.

Usage:
    1. Put your raw photos/scans (any format cv2 can read) in one folder,
       e.g. datasets_raw/real_pages_raw/
    2. python scripts/annotate.py --input_dir datasets_raw/real_pages_raw \
           --out_dir datasets_raw/real_pages

Controls (must be run in a real terminal with a display, not this chat):
    click + drag   draw a box around one word
    u              undo the last box on this image
    n / Enter      save this image's boxes and move to the next image
    s              skip this image without saving (e.g. nothing to label)
    q / Esc        quit (already-saved images stay saved)

Aim for at least ~15-20 annotated pages before fine-tuning -- enough for the
model to see real paper/lighting/stroke statistics, even though it's far
below the 1219-page synthetic set in volume.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


class BoxAnnotator:
    def __init__(self, image: np.ndarray):
        self.base = image
        self.display = image.copy()
        self.boxes = []
        self.drawing = False
        self.start = None

    def _redraw(self):
        self.display = self.base.copy()
        for (x1, y1, x2, y2) in self.boxes:
            cv2.rectangle(self.display, (x1, y1), (x2, y2), (0, 255, 0), 2)

    def mouse_cb(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self._redraw()
            cv2.rectangle(self.display, self.start, (x, y), (0, 0, 255), 2)
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            x1, x2 = sorted([self.start[0], x])
            y1, y2 = sorted([self.start[1], y])
            if x2 - x1 > 3 and y2 - y1 > 3:
                self.boxes.append((x1, y1, x2, y2))
            self._redraw()

    def run(self, window_name: str):
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, self.mouse_cb)
        while True:
            hud = self.display.copy()
            cv2.putText(hud, f"boxes: {len(self.boxes)}  |  u=undo  n=save+next  s=skip  q=quit",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            cv2.imshow(window_name, hud)
            key = cv2.waitKey(20) & 0xFF
            if key == ord("u") and self.boxes:
                self.boxes.pop()
                self._redraw()
            elif key in (ord("n"), 13):  # n or Enter
                return "save"
            elif key == ord("s"):
                return "skip"
            elif key in (ord("q"), 27):  # q or Esc
                return "quit"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True, help="folder of raw photos/scans to annotate")
    ap.add_argument("--out_dir", required=True, help="output dataset dir (images/, labels/, manifest.txt)")
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--start_index", type=int, default=0, help="resume numbering from here if re-running")
    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)

    paths = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not paths:
        raise SystemExit(f"No images found in {input_dir}")
    print(f"{len(paths)} images to annotate. Controls: drag=box, u=undo, n=save+next, s=skip, q=quit")

    manifest_path = out_dir / "manifest.txt"
    existing = manifest_path.read_text(encoding="utf-8").splitlines() if manifest_path.exists() else []

    idx = args.start_index
    saved_count = 0
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"skip (unreadable): {path}")
            continue

        annotator = BoxAnnotator(image)
        action = annotator.run(f"annotate: {path.name}")
        cv2.destroyAllWindows()

        if action == "quit":
            break
        if action == "skip" or not annotator.boxes:
            print(f"skipped: {path.name}")
            continue

        page_id = f"real_{idx:04d}"
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        cv2.imwrite(str(out_dir / "images" / f"{page_id}.png"), gray)
        boxes = np.array(annotator.boxes, dtype=np.float32)
        np.savetxt(out_dir / "labels" / f"{page_id}.txt", boxes, fmt="%.2f")

        split = "val" if (idx % int(round(1 / args.val_frac))) == 0 else "train"
        existing.append(f"{page_id} {split}")
        idx += 1
        saved_count += 1
        print(f"saved {page_id} ({len(annotator.boxes)} boxes, split={split})")

    manifest_path.write_text("\n".join(existing) + "\n", encoding="utf-8")
    print(f"\nDone. {saved_count} pages annotated and saved to {out_dir}")


if __name__ == "__main__":
    main()
