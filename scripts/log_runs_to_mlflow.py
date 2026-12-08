"""Import the YOLO training runs into MLflow, so all models can be compared in one place.

For each run in runs/detect/runs/<name>/ it logs:
  - params:   model, epochs, image size, batch, learning rate, cosine LR, mixup (args.yaml)
  - metrics:  per-epoch losses, precision, recall, mAP50, mAP50-95 (results.csv)
  - test:     scores on the held-out test set (results/test_metrics_*.json), when available

Usage:  pip install mlflow pyyaml pandas
        python scripts/log_runs_to_mlflow.py     then:  mlflow ui   (→ http://localhost:5000)

New runs can be tracked directly during training with Ultralytics' built-in MLflow
integration:  yolo settings mlflow=True
"""
import json
from pathlib import Path

import mlflow
import pandas as pd
import yaml

ROOT = Path(__file__).parent.parent
RUNS = ROOT / "runs" / "detect" / "runs"
PARAMS = ["model", "epochs", "imgsz", "batch", "optimizer", "lr0", "lrf", "cos_lr", "mixup", "patience", "seed"]
# Test-metric files whose name differs from the run folder.
TEST_FILE = {"waste": "test_metrics_yolo11n_baseline.json"}


def clean(name):
    # MLflow metric names cannot contain parentheses.
    return name.replace("(B)", "").replace("/", "_").strip()


mlflow.set_experiment("waste-detection-yolo11")
for run_dir in sorted(p for p in RUNS.iterdir() if (p / "results.csv").exists()):
    args = yaml.safe_load((run_dir / "args.yaml").read_text())
    curves = pd.read_csv(run_dir / "results.csv")
    curves.columns = [c.strip() for c in curves.columns]
    test_path = ROOT / "results" / TEST_FILE.get(run_dir.name, f"test_metrics_{run_dir.name}.json")

    with mlflow.start_run(run_name=run_dir.name):
        mlflow.log_params({k: args[k] for k in PARAMS if k in args})
        for _, row in curves.iterrows():
            step = int(row["epoch"])
            for col in curves.columns:
                if col not in ("epoch", "time"):
                    mlflow.log_metric(clean(col), float(row[col]), step=step)
        mlflow.log_metric("epochs_trained", len(curves))
        if test_path.exists():
            test = json.loads(test_path.read_text())
            mlflow.log_metrics({f"test_{k}": test[k] for k in ("precision", "recall", "mAP50", "mAP50_95")})
            mlflow.log_metrics({f"test_mAP50_95_{c}": v for c, v in test["per_class_mAP50_95"].items()})
            mlflow.log_artifact(str(test_path))
        print(f"logged {run_dir.name}: {len(curves)} epochs, test metrics: {test_path.exists()}")
