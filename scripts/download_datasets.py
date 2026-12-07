"""Download and lay out the two real datasets SAFRAN needs.

uTHCD (stage 1) is on Kaggle and needs a Kaggle API token:
    1. https://www.kaggle.com/settings -> Create New Token -> save kaggle.json
    2. Place it at C:\\Users\\<you>\\.kaggle\\kaggle.json  (Windows) or ~/.kaggle/kaggle.json
Then:
    python scripts/download_datasets.py --uthcd

IIIT-INDIC-HW-WORDS (stage 2) is a plain HTTP download, no auth needed:
    python scripts/download_datasets.py --iiit --scripts ta

CHIPS (stage 3) has no public download -- see data/chips_synth.py and
scripts/build_chips_synthetic.py, which builds an equivalent dataset locally
from the IIIT-INDIC-HW-WORDS crops.
"""
import argparse
import subprocess
import sys
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

IIIT_BASE = "https://cvit.iiit.ac.in/images/Projects/iiit-indic-hw-words"
IIIT_ZIP_NAMES = {
    "bn": "bengal.zip", "gu": "gu.zip", "pn": "pn.zip", "kn": "kn.zip",
    "od": "od.zip", "ma": "ma.zip", "ta": "ta.zip", "ur": "ur.zip",
}


def _progress(count, block_size, total_size):
    if total_size <= 0:
        return
    pct = min(100, count * block_size * 100 // total_size)
    sys.stdout.write(f"\r  {pct}%")
    sys.stdout.flush()


def download_uthcd(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Downloading uTHCD via Kaggle API (requires ~/.kaggle/kaggle.json) ...")
    subprocess.run(
        ["kaggle", "datasets", "download", "-d",
         "faizalhajamohideen/uthcdtamil-handwritten-database",
         "-p", str(out_dir), "--unzip"],
        check=True,
    )
    print(f"uTHCD downloaded to {out_dir}. Run scripts/inspect_h5.py on the .h5 file to confirm its layout.")


def download_iiit(out_dir: Path, scripts):
    out_dir.mkdir(parents=True, exist_ok=True)
    for code in scripts:
        zip_name = IIIT_ZIP_NAMES[code]
        zip_path = out_dir / zip_name
        target_dir = out_dir / code
        if target_dir.exists() and any(target_dir.iterdir()):
            print(f"[{code}] already extracted at {target_dir}, skipping")
            continue
        url = f"{IIIT_BASE}/{zip_name}"
        print(f"[{code}] downloading {url}")
        urlretrieve(url, zip_path, reporthook=_progress)
        print(f"\n[{code}] extracting ...")
        target_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(target_dir)
        zip_path.unlink()
        print(f"[{code}] done -> {target_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uthcd", action="store_true")
    ap.add_argument("--iiit", action="store_true")
    ap.add_argument("--scripts", nargs="+", default=["ta"], help="IIIT-INDIC-HW-WORDS script codes to fetch")
    ap.add_argument("--uthcd_dir", default="datasets_raw/uthcd")
    ap.add_argument("--iiit_dir", default="datasets_raw/iiit_indic_hw_words")
    args = ap.parse_args()

    if not args.uthcd and not args.iiit:
        ap.error("Pass --uthcd and/or --iiit")

    if args.uthcd:
        download_uthcd(Path(args.uthcd_dir))
    if args.iiit:
        download_iiit(Path(args.iiit_dir), args.scripts)


if __name__ == "__main__":
    main()
