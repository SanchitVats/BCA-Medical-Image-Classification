"""
download_dataset.py
Downloads public medical image datasets from Kaggle and organises them into:

    data/<dataset>/train/<class>/
    data/<dataset>/val/<class>/
    data/<dataset>/test/<class>/

Usage (PowerShell, from the project folder):
    python download_dataset.py --dataset xray
    python download_dataset.py --dataset derma
    python download_dataset.py --dataset derma --max-per-class 1000

Educational use only. Respect each dataset's licence on Kaggle.
"""

import argparse
import random
import shutil
from pathlib import Path

import kagglehub
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SEED = 42
IMG_EXTS = {".jpg", ".jpeg", ".png"}

KAGGLE_SLUGS = {
    "xray": "paultimothymooney/chest-xray-pneumonia",
    "derma": "kmader/skin-cancer-mnist-ham10000",
}

VAL_FRAC = 0.15
TEST_FRAC = 0.15


def find_images(folder: Path):
    """Recursively list image files, skipping macOS junk and duplicate copies."""
    seen = set()
    out = []
    for p in folder.rglob("*"):
        if p.suffix.lower() not in IMG_EXTS:
            continue
        if "__MACOSX" in p.parts or p.name.startswith("._"):
            continue
        key = (p.name, p.stat().st_size)  # same name + size = duplicate copy
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out


def reset_split_folders(out_dir: Path, classes):
    """Create empty <out_dir>/<split>/<class> folders (removes old contents)."""
    for split in ("train", "val", "test"):
        for cls in classes:
            d = out_dir / split / cls
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)


def copy_files(out_dir: Path, items, split):
    """items: list of (source_path, class_name)."""
    for src, cls in tqdm(items, desc=f"Copying {split}", unit="img"):
        dst = out_dir / split / cls / src.name
        if dst.exists():
            dst = dst.with_name(f"{src.parent.name}_{src.name}")
        shutil.copy2(src, dst)


def three_way_split(items, groups=None):
    """
    Stratified train/val/test split on (path, label) tuples.
    If groups is given (e.g. lesion_id), images from the same group stay
    together to prevent data leakage between splits.
    """
    labels = [lbl for _, lbl in items]
    idx = list(range(len(items)))

    if groups is None:
        train_idx, rest_idx = train_test_split(
            idx, test_size=VAL_FRAC + TEST_FRAC, stratify=labels, random_state=SEED
        )
        rest_labels = [labels[i] for i in rest_idx]
        val_idx, test_idx = train_test_split(
            rest_idx, test_size=TEST_FRAC / (VAL_FRAC + TEST_FRAC),
            stratify=rest_labels, random_state=SEED,
        )
    else:
        group_df = pd.DataFrame({"g": groups, "label": labels}).drop_duplicates("g")
        g_train, g_rest = train_test_split(
            group_df["g"], test_size=VAL_FRAC + TEST_FRAC,
            stratify=group_df["label"], random_state=SEED,
        )
        rest_df = group_df[group_df["g"].isin(g_rest)]
        try:
            g_val, g_test = train_test_split(
                rest_df["g"], test_size=TEST_FRAC / (VAL_FRAC + TEST_FRAC),
                stratify=rest_df["label"], random_state=SEED,
            )
        except ValueError:
            g_val, g_test = train_test_split(
                rest_df["g"], test_size=TEST_FRAC / (VAL_FRAC + TEST_FRAC),
                random_state=SEED,
            )
        g_train, g_val, g_test = set(g_train), set(g_val), set(g_test)
        train_idx = [i for i in idx if groups[i] in g_train]
        val_idx = [i for i in idx if groups[i] in g_val]
        test_idx = [i for i in idx if groups[i] in g_test]

    pick = lambda ids: [items[i] for i in ids]
    return pick(train_idx), pick(val_idx), pick(test_idx)


def cap_per_class(items, max_per_class, groups=None):
    """Optionally limit images per class (useful for CPU-only training)."""
    if not max_per_class:
        return items, groups
    random.seed(SEED)
    by_class = {}
    for i, (_, lbl) in enumerate(items):
        by_class.setdefault(lbl, []).append(i)
    keep = []
    for ids in by_class.values():
        random.shuffle(ids)
        keep.extend(ids[:max_per_class])
    keep.sort()
    new_items = [items[i] for i in keep]
    new_groups = [groups[i] for i in keep] if groups else None
    return new_items, new_groups


def prepare_xray(path: Path, out_dir: Path, max_per_class):
    """
    Kaggle's X-ray set has its own train/val/test folders, but its val set has
    only 16 images. We pool everything and re-split properly.
    """
    classes = ["NORMAL", "PNEUMONIA"]
    items = []
    for img in find_images(path):
        parent_names = [p.name.upper() for p in img.parents]
        for cls in classes:
            if cls in parent_names:
                items.append((img, cls))
                break
    if not items:
        raise RuntimeError("No X-ray images found. Check the downloaded folder structure.")

    items, _ = cap_per_class(items, max_per_class)
    train, val, test = three_way_split(items)
    reset_split_folders(out_dir, classes)
    copy_files(out_dir, train, "train")
    copy_files(out_dir, val, "val")
    copy_files(out_dir, test, "test")
    return classes, (train, val, test)


def prepare_derma(path: Path, out_dir: Path, max_per_class):
    """
    HAM10000: labels live in HAM10000_metadata.csv (column 'dx'). Several photos
    can share one lesion_id, so we split by lesion_id to avoid leakage.
    """
    meta_files = list(path.rglob("HAM10000_metadata*.csv"))
    if not meta_files:
        raise RuntimeError("HAM10000_metadata.csv not found in the download.")
    meta = pd.read_csv(meta_files[0])

    lookup = {}
    for img in find_images(path):
        lookup.setdefault(img.stem, img)

    items, groups = [], []
    for _, row in meta.iterrows():
        src = lookup.get(row["image_id"])
        if src is not None:
            items.append((src, row["dx"]))
            groups.append(row["lesion_id"])
    if not items:
        raise RuntimeError("No dermatology images matched the metadata.")

    items, groups = cap_per_class(items, max_per_class, groups)
    classes = sorted({lbl for _, lbl in items})
    train, val, test = three_way_split(items, groups)
    reset_split_folders(out_dir, classes)
    copy_files(out_dir, train, "train")
    copy_files(out_dir, val, "val")
    copy_files(out_dir, test, "test")
    return classes, (train, val, test)


def print_summary(classes, splits):
    names = ("train", "val", "test")
    print("\nImages per class:")
    print(f"{'class':<12}" + "".join(f"{n:>8}" for n in names))
    for cls in classes:
        counts = [sum(1 for _, l in s if l == cls) for s in splits]
        print(f"{cls:<12}" + "".join(f"{c:>8}" for c in counts))
    print(f"{'TOTAL':<12}" + "".join(f"{len(s):>8}" for s in splits))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["xray", "derma"], required=True)
    parser.add_argument("--max-per-class", type=int, default=None,
                        help="Limit images per class (e.g. 1000) for faster CPU training")
    args = parser.parse_args()

    slug = KAGGLE_SLUGS[args.dataset]
    out_dir = DATA_DIR / args.dataset

    print(f"Downloading '{slug}' from Kaggle (cached after first run)...")
    try:
        path = Path(kagglehub.dataset_download(slug))
    except Exception as e:
        print("\nDownload failed:", e)
        if "CRC" in str(e) or "zip" in str(e).lower():
            print("The download was corrupted. Delete the cache folder "
                  "C:\\Users\\<you>\\.cache\\kagglehub\\datasets\\... for this dataset "
                  "and run the script again.")
        else:
            print("Check your Kaggle token (KAGGLE_API_TOKEN) and that you have "
                  "accepted the dataset terms on its Kaggle page.")
        raise SystemExit(1)

    print("Downloaded to:", path)
    prep = prepare_xray if args.dataset == "xray" else prepare_derma
    classes, splits = prep(path, out_dir, args.max_per_class)
    print_summary(classes, splits)
    print("\nDone. Images are in:", out_dir)


if __name__ == "__main__":
    main()