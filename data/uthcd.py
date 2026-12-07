"""Stage 1 dataset: uTHCD Tamil handwritten characters (156 classes, ~91K samples).

Source: https://www.kaggle.com/datasets/faizalhajamohideen/uthcdtamil-handwritten-database

Confirmed against the real downloaded file (uTHCD_8020_compressed.h5, the
80-20 split): datasets are nested one level under group names, not at the
file root --
    Train Data/x_train  (71760, 64, 64) uint8
    Train Data/y_train  (71760,)        int64, already 0-indexed, 156 classes
    Test Data/x_test    (19190, 64, 64) uint8
    Test Data/y_test    (19190,)        int64
Key lookup below searches the whole file tree by basename (not just the
root), so it also tolerates the other split files (70-30, 85-15, 90-10)
which follow the same nested layout.

Also confirmed the hard way: this file's internal HDF5 chunking is
(4485, 4, 4) -- each chunk covers 4485 samples but only a 4x4 pixel tile, so
reading one full 64x64 image means decompressing up to 256 separate gzip
chunks (~25ms/image measured). At 71760 training images that's ~30 minutes
of pure I/O per epoch before any GPU work happens, which is what actually
made a "quick" training run take hours. The whole array is only ~294MB
uncompressed, so __init__ just reads it into RAM once with a single
contiguous x[:] call (1.4s measured) and __getitem__ becomes a plain numpy
slice -- no repeated per-item HDF5 decompression.
"""
import h5py
import numpy as np
from torch.utils.data import Dataset

from data.transforms import resize_pad_image

_KEY_CANDIDATES = {
    "train_x": ["x_train", "X_train", "train_x", "trainX"],
    "train_y": ["y_train", "Y_train", "train_y", "trainY"],
    "test_x": ["x_test", "X_test", "test_x", "testX"],
    "test_y": ["y_test", "Y_test", "test_y", "testY"],
}


def _find_dataset_path(h5file: h5py.File, candidates) -> str:
    by_basename = {}

    def visitor(name, obj):
        if isinstance(obj, h5py.Dataset):
            by_basename[name.rsplit("/", 1)[-1]] = name

    h5file.visititems(visitor)
    for c in candidates:
        if c in by_basename:
            return by_basename[c]
    raise KeyError(
        f"None of {candidates} found anywhere in the HDF5 file. "
        f"Available datasets: {list(by_basename.values())}"
    )


class UTHCDDataset(Dataset):
    def __init__(self, h5_path: str, split: str = "train", image_size: int = 64):
        assert split in ("train", "test")
        self.image_size = image_size
        self.h5_path = h5_path
        self.split = split

        with h5py.File(h5_path, "r") as f:
            x_key = _find_dataset_path(f, _KEY_CANDIDATES[f"{split}_x"])
            y_key = _find_dataset_path(f, _KEY_CANDIDATES[f"{split}_y"])
            self.images = np.asarray(f[x_key][:])  # single contiguous read, see module docstring
            labels = f[y_key][:]
        self.length = self.images.shape[0]
        self.labels = np.asarray(labels).reshape(-1).astype(np.int64)
        if self.labels.min() > 0:
            self.labels = self.labels - self.labels.min()  # normalize to 0-indexed
        self.num_classes = int(self.labels.max()) + 1

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        image = self.images[idx]
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
        tensor, _ = resize_pad_image(image, self.image_size)
        label = int(self.labels[idx])
        return tensor, label
