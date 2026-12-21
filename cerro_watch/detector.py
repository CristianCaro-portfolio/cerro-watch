"""Smoke candidate detector: Pyronear YOLO11s exported to ONNX, run with onnxruntime.

The detector is used as a candidate generator. It runs with a low confidence floor so
that the re-scorer downstream sees weak detections too; the alert decision is taken
later, not here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Box:
    """A detection in normalized image coordinates (0..1), center format."""

    cx: float
    cy: float
    w: float
    h: float
    conf: float

    @property
    def x0(self) -> float:
        return self.cx - self.w / 2

    @property
    def y0(self) -> float:
        return self.cy - self.h / 2

    @property
    def x1(self) -> float:
        return self.cx + self.w / 2

    @property
    def y1(self) -> float:
        return self.cy + self.h / 2


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))
    iy = max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
    inter = ix * iy
    union = a.w * a.h + b.w * b.h - inter
    return min(1.0, inter / union) if union > 0 else 0.0


def letterbox(img: Image.Image, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize keeping aspect ratio and pad to a square, like the Ultralytics export."""
    w, h = img.size
    scale = size / max(w, h)
    nw, nh = round(w * scale), round(h * scale)
    resized = img.convert("RGB").resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas.paste(resized, (px, py))
    arr = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    return arr, scale, (px, py)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """Plain greedy NMS on xyxy boxes."""
    order = scores.argsort()[::-1]
    keep: list[int] = []
    x0, y0, x1, y1 = boxes.T
    areas = (x1 - x0) * (y1 - y0)
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx0 = np.maximum(x0[i], x0[order[1:]])
        yy0 = np.maximum(y0[i], y0[order[1:]])
        xx1 = np.minimum(x1[i], x1[order[1:]])
        yy1 = np.minimum(y1[i], y1[order[1:]])
        inter = np.clip(xx1 - xx0, 0, None) * np.clip(yy1 - yy0, 0, None)
        ious = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][ious < iou_thr]
    return keep


def decode(
    raw: np.ndarray,
    scale: float,
    pad: tuple[int, int],
    img_size: tuple[int, int],
    conf_floor: float,
    iou_thr: float,
    max_det: int = 20,
) -> list[Box]:
    """Turn the raw (1, 5, N) YOLO head into normalized boxes."""
    pred = raw[0].T  # (N, 5): cx, cy, w, h, score in letterboxed pixels
    pred = pred[pred[:, 4] >= conf_floor]
    if pred.size == 0:
        return []
    w_img, h_img = img_size
    cx = (pred[:, 0] - pad[0]) / scale
    cy = (pred[:, 1] - pad[1]) / scale
    bw = pred[:, 2] / scale
    bh = pred[:, 3] / scale
    xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
    keep = nms(xyxy, pred[:, 4], iou_thr)[:max_det]
    out = []
    for i in keep:
        x0, y0, x1, y1 = np.clip(xyxy[i], 0, [w_img, h_img, w_img, h_img])
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        out.append(
            Box(
                cx=float((x0 + x1) / 2 / w_img),
                cy=float((y0 + y1) / 2 / h_img),
                w=float((x1 - x0) / w_img),
                h=float((y1 - y0) / h_img),
                conf=float(pred[i, 4]),
            )
        )
    return out


class SmokeDetector:
    """Thin onnxruntime wrapper. One instance per process."""

    def __init__(self, onnx_path: Path, img_size: int = 1024, conf_floor: float = 0.05, iou_thr: float = 0.2):
        import onnxruntime as ort

        if not Path(onnx_path).exists():
            raise FileNotFoundError(f"detector weights not found: {onnx_path}. Run `cerro-watch fetch` first.")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.img_size = img_size
        self.conf_floor = conf_floor
        self.iou_thr = iou_thr

    def __call__(self, img: Image.Image) -> list[Box]:
        arr, scale, pad = letterbox(img, self.img_size)
        raw = self.session.run(None, {self.input_name: arr})[0]
        return decode(raw, scale, pad, img.size, self.conf_floor, self.iou_thr)
