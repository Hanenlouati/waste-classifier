"""Fine-tune YOLO11n (pretrained on COCO) to detect 6 waste types, then evaluate on the test split.

Usage:  python train.py [--epochs 40] [--device mps|cpu|0]
        python train.py --eval-only runs/detect/runs/waste/weights/best.pt   (test + export an existing model)
Outputs: <ultralytics run dir>/weights/best.pt, results/test_metrics.json, models/waste_yolo11n.onnx
"""
import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO


# Training recipes. "tuned" fixes what the baseline learning curves showed (still improving at the
# last epoch = under-fitting) and adds regularisation for a bigger model on a crowded, imbalanced dataset.
RECIPES = {
    "baseline": dict(batch=32, patience=10),
    "tuned": dict(
        batch=24,            # bigger model -> smaller batch to fit in memory
        patience=15,         # early stopping: stop if validation mAP stalls for 15 epochs
        cos_lr=True,         # cosine learning-rate decay: big steps early, fine steps at the end
        warmup_epochs=3,     # gentle start so pretrained COCO weights are not destroyed
        weight_decay=5e-4,   # L2 regularisation on the weights
        mixup=0.1,           # blend two images: regularisation, harder examples
        mosaic=1.0,          # 4 images in one: many small objects, like the real piles of waste
        close_mosaic=10,     # turn mosaic off for the last 10 epochs to fine-tune on real-looking images
        scale=0.5,           # random zoom in/out: robustness to object size
        fliplr=0.5,          # horizontal flips
    ),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n.pt", help="yolo11n.pt (baseline) or yolo11s.pt (improved)")
    ap.add_argument("--recipe", choices=["baseline", "tuned"], default="baseline")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=416)  # the dataset images are 416x416
    ap.add_argument("--device", default="mps")
    ap.add_argument("--data", default="data/waste.yaml", help="data/waste.yaml (original) or data/waste_clean.yaml (cleaned)")
    ap.add_argument("--batch", type=int, help="override the recipe batch size (e.g. 12 at imgsz 640 on a 16 GB Mac)")
    ap.add_argument("--finetune", action="store_true",
                    help="start from an already-trained model: 5x smaller learning rate, no warmup")
    ap.add_argument("--name", help="run name (default: waste or waste_<model>_tuned)")
    ap.add_argument("--eval-only", metavar="WEIGHTS", help="skip training, evaluate and export these weights")
    args = ap.parse_args()

    if args.eval_only:
        return evaluate_and_export(args.eval_only, args)

    name = args.name or ("waste" if args.recipe == "baseline" else f"waste_{Path(args.model).stem}_tuned")
    recipe = dict(RECIPES[args.recipe], **({"batch": args.batch} if args.batch else {}))
    if args.finetune:
        # A converged model needs small steps: the full learning rate + warmup undid the 416 training
        # (val mAP50 0.68 -> 0.53 in 3 epochs). Fixing the optimiser stops Ultralytics overriding lr0.
        recipe.update(optimizer="AdamW", lr0=0.0002, warmup_epochs=0)
    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, device=args.device, seed=42,
                project="runs", name=name, exist_ok=True, plots=True, **recipe)

    # Ultralytics decides the run folder (e.g. runs/detect/runs/waste), so ask the trainer where it saved
    evaluate_and_export(model.trainer.best, args)


def evaluate_and_export(weights, args):
    best = YOLO(str(weights))
    m = best.val(data=args.data, split="test", imgsz=args.imgsz, device=args.device, project="runs", name="test", exist_ok=True)
    names = best.names
    metrics = {
        "split": "test", "data": args.data, "images": int(m.seen) if hasattr(m, "seen") else None,
        "precision": float(m.box.mp), "recall": float(m.box.mr),
        "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map),
        "per_class_mAP50_95": {names[int(c)]: float(v) for c, v in zip(m.box.ap_class_index, m.box.maps[m.box.ap_class_index])},
    }
    Path("results").mkdir(exist_ok=True)
    tag = Path(weights).parent.parent.name  # run folder name, e.g. waste or waste_yolo11s_tuned
    if "clean" in args.data:
        tag += "_cleantest"
    Path(f"results/test_metrics_{tag}.json").write_text(json.dumps(metrics, indent=1))
    Path("results/test_metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1))

    # Export to ONNX for the FastAPI service (no PyTorch needed at serving time)
    onnx_path = best.export(format="onnx", imgsz=args.imgsz, simplify=True)
    Path("models").mkdir(exist_ok=True)
    out = f"models/{tag}.onnx"
    shutil.copy(onnx_path, out)
    print("saved", out)


if __name__ == "__main__":
    main()
