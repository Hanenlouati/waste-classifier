"""Convert the Roboflow COCO export to YOLO format and re-split it.

The original train/valid/test split is very unbalanced per class (e.g. only 33 paper boxes
in validation, 20 cardboard boxes in test), so all images are pooled and re-split randomly
70/15/15 with a fixed seed.

Usage:  python prepare_data.py   ->  data/yolo/{train,val,test}/{images,labels} + data/waste.yaml
"""
import json
import random
import shutil
from collections import Counter
from pathlib import Path

RAW, OUT = Path("data/raw"), Path("data/yolo")
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}


def main():
    items, names = [], None
    for split in ("train", "valid", "test"):
        coco = json.loads((RAW / split / "_annotations.coco.json").read_text())
        cats = sorted(coco["categories"], key=lambda c: c["id"])
        cat_index = {c["id"]: i for i, c in enumerate(cats)}
        names = names or [c["name"] for c in cats]
        boxes = {}
        for a in coco["annotations"]:
            boxes.setdefault(a["image_id"], []).append((cat_index[a["category_id"]], a["bbox"]))
        for img in coco["images"]:
            items.append((RAW / split / img["file_name"], img["width"], img["height"], boxes.get(img["id"], [])))

    random.Random(42).shuffle(items)
    n = len(items)
    cut1, cut2 = int(n * SPLITS["train"]), int(n * (SPLITS["train"] + SPLITS["val"]))
    parts = {"train": items[:cut1], "val": items[cut1:cut2], "test": items[cut2:]}

    if OUT.exists():
        shutil.rmtree(OUT)
    for split, rows in parts.items():
        (OUT / split / "images").mkdir(parents=True)
        (OUT / split / "labels").mkdir(parents=True)
        counts = Counter()
        for path, w, h, bxs in rows:
            shutil.copy(path, OUT / split / "images" / path.name)
            lines = []
            for cls, (x, y, bw, bh) in bxs:  # COCO: top-left x, y, width, height in pixels
                cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
                lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}")
                counts[names[cls]] += 1
            (OUT / split / "labels" / (path.stem + ".txt")).write_text("\n".join(lines))
        print(f"{split}: {len(rows)} images, boxes {dict(counts)}")

    yaml = [f"path: {OUT.resolve()}", "train: train/images", "val: val/images", "test: test/images", "names:"]
    yaml += [f"  {i}: {name}" for i, name in enumerate(names)]
    Path("data/waste.yaml").write_text("\n".join(yaml) + "\n")
    print("wrote data/waste.yaml with classes", names)


if __name__ == "__main__":
    main()
