"""YOLO11 waste detector running on ONNX Runtime (no PyTorch needed at serving time)."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

CLASSES = ["biodegradable", "cardboard", "glass", "metal", "paper", "plastic"]


@dataclass
class Detection:
    label: str
    confidence: float
    box: list  # [x1, y1, x2, y2] in original image pixels


def _nms(boxes, scores, iou_thr):
    """Greedy non-maximum suppression: keep the best box, drop boxes that overlap it too much."""
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
        iou = inter / (area(boxes[i]) + area(boxes[order[1:]]) - inter + 1e-9)
        order = order[1:][iou < iou_thr]
    return keep


class WasteDetector:
    def __init__(self, model_path, img_size=416):
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.size = img_size

    def _letterbox(self, img):
        """Resize keeping the aspect ratio and pad to a square, as YOLO was trained."""
        w, h = img.size
        scale = self.size / max(w, h)
        nw, nh = round(w * scale), round(h * scale)
        canvas = Image.new("RGB", (self.size, self.size), (114, 114, 114))
        pad_x, pad_y = (self.size - nw) // 2, (self.size - nh) // 2
        canvas.paste(img.resize((nw, nh), Image.BILINEAR), (pad_x, pad_y))
        x = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        return x, scale, pad_x, pad_y

    def predict(self, img: Image.Image, conf=0.25, iou=0.45):
        img = img.convert("RGB")
        x, scale, pad_x, pad_y = self._letterbox(img)
        out = self.session.run(None, {self.input_name: x})[0][0]  # (4 + n_classes, n_anchors)
        out = out.T
        scores_all = out[:, 4:]
        cls = scores_all.argmax(1)
        scores = scores_all[np.arange(len(cls)), cls]
        mask = scores >= conf
        if not mask.any():
            return []
        cx, cy, w, h = out[mask, :4].T
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        scores, cls = scores[mask], cls[mask]

        dets = []
        for c in np.unique(cls):  # NMS per class
            idx = np.where(cls == c)[0]
            for k in _nms(boxes[idx], scores[idx], iou):
                b = boxes[idx[k]].copy()
                b[[0, 2]] = (b[[0, 2]] - pad_x) / scale
                b[[1, 3]] = (b[[1, 3]] - pad_y) / scale
                b = np.clip(b, 0, [img.width, img.height, img.width, img.height])
                dets.append(Detection(CLASSES[c], round(float(scores[idx[k]]), 3), [round(float(v), 1) for v in b]))
        return sorted(dets, key=lambda d: -d.confidence)


DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "web" / "waste_yolo11s_tuned.onnx"
