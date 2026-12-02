"""FastAPI service: upload a photo, get the waste items it contains (type, confidence, box).

Run locally:  uvicorn app.main:app --reload   ->  http://localhost:8000  (API docs at /docs)
"""
import io
import os
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from app.detector import CLASSES, DEFAULT_MODEL, WasteDetector

STATIC = Path(__file__).parent / "static"
EXAMPLES = Path(__file__).parent.parent / "web" / "examples"
MAX_BYTES = 10 * 1024 * 1024

app = FastAPI(
    title="Waste Classifier API",
    description="Detects and classifies waste items (biodegradable, cardboard, glass, metal, paper, plastic) "
                "in a photo with a YOLO11s model served by ONNX Runtime.",
    version="1.0.0",
)
detector = WasteDetector(os.getenv("MODEL_PATH", DEFAULT_MODEL))


class Item(BaseModel):
    label: str
    confidence: float
    box: list[float]


class Prediction(BaseModel):
    width: int
    height: int
    count: int
    summary: dict[str, int]
    items: list[Item]
    inference_ms: float


@app.get("/health")
def health():
    return {"status": "ok", "classes": CLASSES}


@app.post("/predict", response_model=Prediction)
async def predict(file: UploadFile = File(..., description="Image (JPEG/PNG)"),
                  conf: float = Query(0.25, ge=0.05, le=0.95, description="Minimum confidence")):
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image larger than 10 MB")
    try:
        img = Image.open(io.BytesIO(data))
    except UnidentifiedImageError:
        raise HTTPException(400, "Not a valid image")
    t0 = time.perf_counter()
    dets = detector.predict(img, conf=conf)
    summary = {c: sum(d.label == c for d in dets) for c in CLASSES if any(d.label == c for d in dets)}
    return Prediction(width=img.width, height=img.height, count=len(dets), summary=summary,
                      items=[Item(**d.__dict__) for d in dets],
                      inference_ms=round((time.perf_counter() - t0) * 1000, 1))


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


app.mount("/examples", StaticFiles(directory=EXAMPLES), name="examples")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
