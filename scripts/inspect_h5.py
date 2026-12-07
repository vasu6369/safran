"""Print the key/shape/dtype structure of an HDF5 file. Run this on the
downloaded uTHCD file before stage-1 training to confirm (or correct) the key
names assumed in data/uthcd.py.

Usage: python scripts/inspect_h5.py path/to/uthcd.h5
"""
import sys

import h5py


def main(path: str):
    with h5py.File(path, "r") as f:
        def visitor(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"{name:40s} shape={obj.shape} dtype={obj.dtype}")
        f.visititems(visitor)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/inspect_h5.py path/to/file.h5")
    main(sys.argv[1])
