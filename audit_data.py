"""Audit the YOLO dataset before trusting any metric: broken labels and train/test duplicates.

Read-only: it never changes data/yolo. Writes a report to results/data_audit.json.

Checks
  1. Labels: class id out of range, coordinates outside [0, 1], tiny boxes (< 3 px), duplicated boxes
     (same object labelled twice), conflicting boxes (same object, two different classes),
     images with no label at all.
  2. Duplicates: identical files (MD5) and near-identical images (perceptual "difference hash",
     <= 4 of 64 bits different). A test image with a twin in train inflates the test score (leakage).

Usage:  python audit_data.py
"""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("data/yolo")
SPLITS = ("train", "val", "test")
N_CLASSES = 6
IMG = 416           # all images are 416 x 416
TINY_PX = 3         # boxes narrower or shorter than this are almost certainly errors
NEAR_DUP_BITS = 4   # max differing bits (out of 64) to call two images near-duplicates


def iou(a, b):
    """Intersection over union of two boxes given as (cx, cy, w, h), normalised."""
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0


def dhash(path, size=8):
    """64-bit difference hash: shrink to 9x8 greyscale, compare each pixel with its right neighbour."""
    g = np.asarray(Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def check_labels():
    issues = defaultdict(list)
    stats = Counter()
    for split in SPLITS:
        for img in sorted((ROOT / split / "images").iterdir()):
            lbl = ROOT / split / "labels" / (img.stem + ".txt")
            key = f"{split}/{img.name}"
            rows = [r.split() for r in lbl.read_text().splitlines() if r.strip()] if lbl.exists() else []
            if not rows:
                issues["no_labels"].append(key)
                continue
            boxes = []
            for r in rows:
                c, cx, cy, w, h = int(r[0]), *map(float, r[1:5])
                stats["boxes"] += 1
                if not 0 <= c < N_CLASSES:
                    issues["bad_class"].append(key)
                if min(cx - w / 2, cy - h / 2) < -0.01 or max(cx + w / 2, cy + h / 2) > 1.01:
                    issues["out_of_image"].append(key)
                if w * IMG < TINY_PX or h * IMG < TINY_PX:
                    issues["tiny_box"].append(key)
                boxes.append((c, (cx, cy, w, h)))
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    o = iou(boxes[i][1], boxes[j][1])
                    if o > 0.9:
                        kind = "duplicate_box" if boxes[i][0] == boxes[j][0] else "conflicting_classes"
                        issues[kind].append(key)
    return {k: sorted(set(v)) for k, v in issues.items()}, stats


def check_duplicates():
    files = [(s, p) for s in SPLITS for p in sorted((ROOT / s / "images").iterdir())]
    md5 = defaultdict(list)
    hashes = []
    for s, p in files:
        md5[hashlib.md5(p.read_bytes()).hexdigest()].append(f"{s}/{p.name}")
        hashes.append(dhash(p))
    exact = [v for v in md5.values() if len(v) > 1]

    # Hamming distance between all pairs of 64-bit hashes, in blocks to keep memory small
    h = np.array(hashes, dtype=np.uint64)
    bits = np.unpackbits(h.view(np.uint8).reshape(-1, 8), axis=1).astype(bool)
    names = [f"{s}/{p.name}" for s, p in files]
    pairs = []
    for start in range(0, len(h), 500):
        block = bits[start:start + 500]
        dist = (block[:, None, :] != bits[None, :, :]).sum(-1)
        for i, j in zip(*np.nonzero(dist <= NEAR_DUP_BITS)):
            gi = start + i
            if j > gi:
                pairs.append((names[gi], names[j], int(dist[i, j])))
    return exact, pairs


def main():
    issues, stats = check_labels()
    exact, near = check_duplicates()

    cross = Counter()
    for a, b, _ in near:
        cross["-".join(sorted((a.split("/")[0], b.split("/")[0])))] += 1
    test_leaks = sorted({x for a, b, _ in near for x in (a, b)
                         if x.startswith("test/") and ({a.split("/")[0], b.split("/")[0]} & {"train", "val"})})

    report = {
        "boxes": stats["boxes"],
        "label_issue_counts": {k: len(v) for k, v in issues.items()},
        "label_issues": issues,
        "exact_duplicate_groups": exact,
        "near_duplicate_pairs_by_split": dict(cross),
        "near_duplicate_pairs": near,
        "test_images_with_twin_in_train_or_val": test_leaks,
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/data_audit.json").write_text(json.dumps(report, indent=1))
    print("boxes:", stats["boxes"])
    print("label issues (images):", report["label_issue_counts"])
    print("exact duplicate groups:", len(exact))
    print("near-duplicate pairs by split:", dict(cross))
    print("test images with a twin in train/val:", len(test_leaks), "of 1570")


if __name__ == "__main__":
    main()
