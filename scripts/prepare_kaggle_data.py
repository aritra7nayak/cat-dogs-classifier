"""Turn a downloaded Kaggle Cats-vs-Dogs dataset into the layout this pipeline
expects:

    data/raw/cat/*.jpg
    data/raw/dog/*.jpg

Works with the common Kaggle layouts automatically:
  * Microsoft "Cats and Dogs":        PetImages/Cat, PetImages/Dog
  * chetankv "dogs-cats-images":       dataset/training_set/cats, .../dogs
  * classic "Dogs vs Cats":            flat files named cat.0.jpg, dog.0.jpg

It validates each image (skips corrupt ones — the Microsoft set has a few) and
copies a balanced sample into data/raw. Use --limit to keep CPU training fast.

Usage:
    python scripts/prepare_kaggle_data.py --src <unzipped_download_dir> --limit 2000
"""
from __future__ import annotations

import argparse
import os
import shutil

from PIL import Image

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def find_class_files(src: str, keyword: str):
    """Collect image paths for a class using folder-name and filename heuristics."""
    files = []
    for root, _dirs, fnames in os.walk(src):
        root_l = root.lower()
        folder_match = keyword in os.path.basename(root_l)
        for fn in fnames:
            if not fn.lower().endswith(IMG_EXT):
                continue
            name_match = fn.lower().startswith(keyword)  # e.g. cat.0.jpg
            if folder_match or name_match:
                files.append(os.path.join(root, fn))
    # De-duplicate while keeping order.
    seen, out = set(), []
    for f in files:
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def copy_valid(files, out_dir, prefix, limit):
    # Start clean so re-runs (or leftover synthetic data) don't mix in.
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    written = 0
    for path in files:
        if limit and written >= limit:
            break
        try:
            with Image.open(path) as im:      # validate it opens as an image
                im.convert("RGB")
        except Exception:
            continue                           # skip corrupt / non-image
        dst = os.path.join(out_dir, f"{prefix}_{written:05d}.jpg")
        try:
            shutil.copyfile(path, dst)
            written += 1
        except Exception:
            continue
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True,
                    help="folder where you unzipped the Kaggle download")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--limit", type=int, default=2000,
                    help="max images PER CLASS (keeps CPU training feasible; "
                         "use 0 for all)")
    args = ap.parse_args()

    if not os.path.isdir(args.src):
        raise SystemExit(f"--src not found: {args.src}")

    cats = find_class_files(args.src, "cat")
    dogs = find_class_files(args.src, "dog")
    print(f"found {len(cats)} candidate cat images, {len(dogs)} candidate dog images")
    if not cats or not dogs:
        raise SystemExit(
            "Could not locate both classes. Point --src at the unzipped dataset "
            "root (the folder that contains the Cat/Dog or cats/dogs sub-folders)."
        )

    n_cat = copy_valid(cats, os.path.join(args.out, "cat"), "cat", args.limit)
    n_dog = copy_valid(dogs, os.path.join(args.out, "dog"), "dog", args.limit)
    print(f"wrote {n_cat} -> {args.out}/cat")
    print(f"wrote {n_dog} -> {args.out}/dog")
    print("Dataset ready. Now run:  python -m src.train")


if __name__ == "__main__":
    main()
