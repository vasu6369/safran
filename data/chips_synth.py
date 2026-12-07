"""Stage 3 dataset: CHIPS-style synthetic page-level word-detection data.

The real CHIPS dataset (Section 13, from the PLATTER paper) has no public
download -- confirmed by checking the paper's own repo and IITB/CVIT project
pages. The PLATTER paper describes how CHIPS itself was built: word-level
crops from IIIT-Indic-HW-Words pasted onto 1024x1024 page canvases with
auto-derived bounding boxes. `scripts/build_chips_synthetic.py` reproduces
exactly that generation process using the IIIT-INDIC-HW-WORDS crops, so this
loader reads *our* generated pages -- same idea as CHIPS, generated locally
instead of relying on an unavailable download. Swap in real CHIPS/PLATTER
data later (if obtained from the authors) by pointing `chips_synth_dir` at
data in the same images/ + labels/ + manifest.txt layout.
"""
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from data.transforms import resize_pad_with_boxes


class CHIPSSyntheticDataset(Dataset):
    def __init__(self, root_dir: str, split: str = "train", image_size: int = 384):
        self.root_dir = Path(root_dir)
        self.image_size = image_size
        manifest_path = self.root_dir / "manifest.txt"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"{manifest_path} not found. Run scripts/build_chips_synthetic.py first."
            )

        self.page_ids = []
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                page_id, page_split = line.strip().split()
                if page_split == split:
                    self.page_ids.append(page_id)

        if not self.page_ids:
            raise ValueError(f"No pages found for split='{split}' in {manifest_path}")

    def __len__(self):
        return len(self.page_ids)

    def __getitem__(self, idx):
        import cv2

        page_id = self.page_ids[idx]
        image = cv2.imread(str(self.root_dir / "images" / f"{page_id}.png"), cv2.IMREAD_GRAYSCALE)
        label_path = self.root_dir / "labels" / f"{page_id}.txt"
        boxes = np.loadtxt(label_path, dtype=np.float32).reshape(-1, 4) if label_path.stat().st_size else np.zeros((0, 4), dtype=np.float32)

        tensor, boxes_norm = resize_pad_with_boxes(image, boxes, self.image_size)
        return tensor, boxes_norm
