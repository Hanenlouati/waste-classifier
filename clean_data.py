"""Build a cleaned copy of the dataset (data/yolo_clean) from data/yolo. The original is never modified.

Only fixes that are certain are applied automatically:
  1. Tiny boxes (< 3 px wide or high) are removed: annotation slips, not objects.
  2. Duplicate boxes (same class, IoU > 0.9) are merged: one object labelled twice.
  3. Images where one object carries two different classes (IoU > 0.9) are dropped: ambiguous truth.
  4. Val/test images that look like a train image (32x32 thumbnail correlation > 0.95, mirror included)
     are moved to train, so the test score is not inflated by images the model has already seen.
     The rule is deliberately conservative: some look-alikes are only similar, but moving them costs nothing.

Model-assisted flags (results/label_flags.json, from the baseline model) were reviewed by eye and were
mostly model errors, not label errors, so labels are NOT changed from model predictions: that would
teach the model its own mistakes and bias the test set in its favour.

Usage:  python clean_data.py   ->  data/yolo_clean/{train,val,test} + data/waste_clean.yaml + results/cleaning_report.json
"""
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

SRC, OUT = Path("data/yolo"), Path("data/yolo_clean")
SPLITS = ("train", "val", "test")
IMG, TINY_PX, SAME_BOX, LOOKALIKE = 416, 3, 0.9, 0.95


def iou(a, b):
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0


def clean_labels(rows, stats):
    """Return cleaned label rows, or None if the image must be dropped."""
    boxes = []
    for r in rows:
        c, *xywh = r.split()
        c, xywh = int(c), list(map(float, xywh))
        if xywh[2] * IMG < TINY_PX or xywh[3] * IMG < TINY_PX:
            stats["tiny_boxes_removed"] += 1
            continue
        boxes.append((c, xywh))
    kept = []
    for c, b in boxes:
        clash = [kc for kc, kb in kept if iou(b, kb) > SAME_BOX]
        if any(kc != c for kc in clash):
            return None
        if clash:
            stats["duplicate_boxes_merged"] += 1
            continue
        kept.append((c, b))
    return [f"{c} " + " ".join(f"{v:.6f}" for v in b) for c, b in kept]


def lookalikes():
    """Val/test images whose 32x32 greyscale thumbnail correlates > 0.95 with a train image (or its mirror)."""
    def thumbs(split):
        files = sorted((SRC / split / "images").iterdir())
        x = np.stack([np.asarray(Image.open(p).convert("L").resize((32, 32), Image.BILINEAR), np.float32).ravel()
                      for p in files])
        return files, x

    def norm(a):
        a = a - a.mean(1, keepdims=True)
        return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-6)

    _, tr = thumbs("train")
    tr_n = norm(tr)
    tr_flip = norm(tr.reshape(-1, 32, 32)[:, :, ::-1].reshape(len(tr), -1))
    found = {}
    for split in ("val", "test"):
        files, x = thumbs(split)
        xn = norm(x)
        sim = np.maximum(xn @ tr_n.T, xn @ tr_flip.T).max(1)
        found[split] = {f.name for f, s in zip(files, sim) if s > LOOKALIKE}
    return found


def main():
    stats = Counter()
    moved = lookalikes()
    if OUT.exists():
        shutil.rmtree(OUT)
    for split in SPLITS:
        (OUT / split / "images").mkdir(parents=True)
        (OUT / split / "labels").mkdir(parents=True)

    for split in SPLITS:
        for img in sorted((SRC / split / "images").iterdir()):
            lbl = SRC / split / "labels" / (img.stem + ".txt")
            rows = [r for r in lbl.read_text().splitlines() if r.strip()]
            cleaned = clean_labels(rows, stats)
            if cleaned is None:
                stats["images_dropped_conflicting_classes"] += 1
                continue
            dest = split
            if split != "train" and img.name in moved[split]:
                dest = "train"
                stats[f"{split}_lookalikes_moved_to_train"] += 1
            shutil.copy(img, OUT / dest / "images" / img.name)
            (OUT / dest / "labels" / lbl.name).write_text("\n".join(cleaned))

    counts = {s: len(list((OUT / s / "images").iterdir())) for s in SPLITS}
    yaml = (SRC.parent / "waste.yaml").read_text().replace(str(SRC.resolve()), str(OUT.resolve()))
    (OUT.parent / "waste_clean.yaml").write_text(yaml)
    report = {"changes": dict(stats), "images_per_split": counts}
    Path("results/cleaning_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
