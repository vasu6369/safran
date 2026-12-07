"""Stage 2 dataset: IIIT-INDIC-HW-WORDS cross-script word crops (Section 13).

Source (direct download, no login needed):
    https://cvit.iiit.ac.in/images/Projects/iiit-indic-hw-words/{code}.zip
    code in {bengal, gu, pn, kn, od, ma, ta, ur}  (bn maps to bengal.zip)

Confirmed against the real downloaded Tamil zip: it extracts *flat*, i.e.
train/, val/, test/, train.txt, val.txt, test.txt, vocab.txt sit directly in
the extraction root -- there's no per-script subfolder unless you make one
yourself. This loader handles both layouts:
    - flat (one script's zip extracted straight into root_dir)              -> single script
    - root_dir/<script_code>/{train,val,test}/  (each zip extracted into
      its own code-named subfolder, for multi-script downloads)             -> multiple scripts

LRPA (Section 10) only needs script identity per sample, not transcription
text, so the *.txt label/vocab files are intentionally unused here -- images
are just globbed per split folder.
"""
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from data.transforms import resize_pad_image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

DEFAULT_SCRIPTS = ["bn", "gu", "pn", "kn", "od", "ma", "ta", "ur"]
_SPLIT_DIRS = ("train", "val", "test")


def _is_flat_script_dir(d: Path) -> bool:
    return any((d / s).is_dir() for s in _SPLIT_DIRS)


def _list_images(d: Path, split: str):
    search_root = d / split if (d / split).is_dir() else d
    return [p for p in search_root.rglob("*") if p.suffix.lower() in IMAGE_EXTS]


class IIITIndicHWWordsDataset(Dataset):
    def __init__(self, root_dir: str, scripts=None, target_script: str = "ta",
                 split: str = None, image_size: int = 128, max_per_script: int = None):
        self.root_dir = Path(root_dir)
        self.scripts = scripts or DEFAULT_SCRIPTS
        self.image_size = image_size
        self.samples = []  # list of (path, script_idx)

        if _is_flat_script_dir(self.root_dir):
            script_idx = self.scripts.index(target_script) if target_script in self.scripts else 0
            paths = _list_images(self.root_dir, split) if split else \
                [p for p in self.root_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS]
            if max_per_script is not None:
                paths = paths[:max_per_script]
            self.samples.extend((p, script_idx) for p in paths)
        else:
            for script_idx, code in enumerate(self.scripts):
                script_dir = self.root_dir / code
                if not script_dir.exists():
                    continue
                paths = _list_images(script_dir, split) if split else \
                    [p for p in script_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS]
                if max_per_script is not None:
                    paths = paths[:max_per_script]
                self.samples.extend((p, script_idx) for p in paths)

        if not self.samples:
            raise FileNotFoundError(
                f"No images found under {self.root_dir} (split={split}) for scripts {self.scripts}. "
                "Expected either <root>/{train,val,test}/... (single script) or "
                "<root>/<script_code>/{train,val,test}/... (multi-script)."
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        import cv2

        path, script_idx = self.samples[idx]
        # Grayscale, not color: keeps STEM's input channel count identical across
        # all three stages (uTHCD and the synthetic CHIPS pages are grayscale too),
        # which is what makes encoder-weight transfer between stages work cleanly.
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            image = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        tensor, _ = resize_pad_image(image, self.image_size)
        return tensor, script_idx
