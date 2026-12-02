"""API tests (run with: pytest). They use the real ONNX model and example images."""
import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.detector import CLASSES
from app.main import app

client = TestClient(app)
EXAMPLES = sorted((Path(__file__).parent.parent / "web/examples").glob("*.jpg"))


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["classes"] == CLASSES


def test_home_page():
    r = client.get("/")
    assert r.status_code == 200
    assert "Waste Classifier" in r.text


def test_predict_example_image():
    assert EXAMPLES, "no example images found"
    with open(EXAMPLES[0], "rb") as f:
        r = client.post("/predict", files={"file": ("ex.jpg", f, "image/jpeg")})
    assert r.status_code == 200
    data = r.json()
    assert data["count"] == len(data["items"]) > 0
    for item in data["items"]:
        assert item["label"] in CLASSES
        assert 0 <= item["confidence"] <= 1
        x1, y1, x2, y2 = item["box"]
        assert 0 <= x1 <= x2 <= data["width"] and 0 <= y1 <= y2 <= data["height"]


def test_blank_image_has_no_confident_detections():
    # A black image, not white: the dataset has close-ups of white paper filling the whole frame,
    # so the model (every size we trained) predicts "paper" on a blank white image. Known shortcut, see README.
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), "black").save(buf, format="PNG")
    r = client.post("/predict?conf=0.8", files={"file": ("blank.png", buf.getvalue(), "image/png")})
    assert r.status_code == 200
    assert r.json()["count"] == 0


def test_rejects_non_image():
    r = client.post("/predict", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400
