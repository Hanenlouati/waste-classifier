# Waste Detection for Recycling (YOLO11)

[![CI](https://github.com/Hanenlouati/waste-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/Hanenlouati/waste-classifier/actions/workflows/ci.yml)

A YOLO11 object detector that finds each waste item in a photo and sorts it into **biodegradable, cardboard, glass, metal, paper or plastic**.

**▶ Live demo: [huggingface.co/spaces/hanenlouati/waste-classifier](https://huggingface.co/spaces/hanenlouati/waste-classifier)**: upload a photo or use your camera. The model runs entirely in your browser (ONNX Runtime Web), so photos never leave your device.

## Results

Test set: **1,570 images / 11,176 objects** the model never saw during training or model selection.

| Model | Params | Image size | mAP50 | mAP50-95 | Precision | Recall | ONNX size | CPU time* |
|---|---|---|---|---|---|---|---|---|
| YOLO11n (baseline) | 2.6 M | 416 | 0.641 | 0.456 | 0.745 | 0.564 | 11 MB | 7 ms |
| **YOLO11s (deployed)** | 9.4 M | 416 | **0.660** | **0.472** | 0.744 | 0.586 | 38 MB | 18 ms |
| YOLO11s, fine-tuned at 640 px | 9.4 M | 640 | 0.669 | 0.469 | 0.759 | 0.590 | 38 MB | 42 ms |
| YOLO11m | 20 M | 416 | 0.668 | 0.475 | 0.757 | 0.571 | 80 MB | 44 ms |

\*ONNX Runtime, CPU, 4 threads, Apple M4, one image, model only. In the browser (WebAssembly, one thread) the deployed model takes ~200 ms.

Per class (mAP50-95, deployed model): glass 0.57, paper 0.52, plastic 0.49, metal 0.47, cardboard 0.41, biodegradable 0.37.

**Why the deployed model is not the best one:** the 640 px model and YOLO11m are +0.8 to +0.9 mAP50 better, but 2.3-2.4x slower.
For a live camera demo in a browser, speed matters more than one point of mAP.

**What limits the score:** a 7.7x bigger network, 2.4x more pixels and test-time augmentation all plateau at about 0.67 mAP50.
The limit is the data, not the model: crowded piles of food waste with many small objects (most of the test boxes),
and cardboard vs paper, which look alike.

## What I did

1. **Re-split the data.** The original Roboflow split was very unbalanced (e.g. only 20 cardboard boxes in test). All images were pooled and re-split 70/15/15 with a fixed seed ([prepare_data.py](prepare_data.py)).
2. **Audited the data before trusting any metric** ([audit_data.py](audit_data.py), [clean_data.py](clean_data.py)): broken boxes, duplicate and conflicting labels, and test images that look like training images (leakage). Fixing them changed the test score by 0.001, so the evaluation is trustworthy.
3. **Trained and compared four models** ([train.py](train.py)): wider network (YOLO11n → s → m), higher resolution (416 → 640, fine-tuned with a 5x smaller learning rate), cosine learning rate, mixup.
4. **Exported to ONNX** and served it two ways: in the browser ([web/](web/)) and as a REST API ([app/](app/), FastAPI + Docker, with tests).
5. **Checked the browser matches Python:** same boxes and scores on all example images.

## Limitations

- **Crowded scenes:** on a pile of 20 food items, the model finds about half of them.
- **Cardboard vs paper** are often confused.
- **Shortcut learning:** the dataset has close-ups of white paper filling the whole frame, so the model predicts "paper" on a blank white image. A real sorting system would need more varied backgrounds.
- The photos are mostly single items on plain backgrounds; real bins and conveyor belts will be harder.

## Run it

Browser demo (no install):
```bash
cd web && python -m http.server 8000   # then open http://localhost:8000
```

REST API:
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload          # http://localhost:8000, API docs at /docs
pytest                                 # needs pytest and httpx
```
or with Docker: `docker build -t waste-classifier . && docker run -p 8000:8000 waste-classifier`

Training (Apple Silicon GPU or CUDA):
```bash
pip install -r requirements-train.txt
python prepare_data.py                 # after downloading the dataset to data/raw (COCO format)
python train.py --model yolo11s.pt --recipe tuned
```

## Experiment tracking (MLflow)

All training runs (YOLO11n/s/m, 416 vs 640 px, learning-rate variants) are logged in MLflow: settings, per-epoch losses and mAP curves, and test-set scores per class, so models can be compared side by side.

```bash
pip install mlflow pyyaml pandas
python scripts/log_runs_to_mlflow.py   # imports runs/detect/runs/* and results/test_metrics_*.json
mlflow ui                              # → http://localhost:5000
```

New training runs can be tracked live with Ultralytics' built-in integration: `yolo settings mlflow=True`.

## Data and credits

Dataset: [GARBAGE CLASSIFICATION 3](https://universe.roboflow.com/material-identification/garbage-classification-3) (Roboflow Universe), **CC BY 4.0**.
The example images in `web/examples/` come from its test split. Model: [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) (AGPL-3.0).

License: AGPL-3.0, because the model is trained with Ultralytics YOLO11 (AGPL-3.0).
