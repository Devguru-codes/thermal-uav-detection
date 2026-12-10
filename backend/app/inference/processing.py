"""Frame preparation and model-output decoding, matching Ultralytics' own letterbox and NMS.

Kept free of ONNX Runtime so it can be unit-tested and reused (e.g. for drawing).
"""

from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np

from .types import Detection

PAD_VALUE = 114  # Ultralytics letterbox fill


class LetterboxMeta(NamedTuple):
    ratio: float
    pad_x: float
    pad_y: float
    width: int  # source frame size
    height: int


def to_bgr8(frame: np.ndarray) -> np.ndarray:
    """Any frame -> uint8 BGR. 16-bit/float thermal is stretched between its 1st and 99th percentile (as the
    research data prep); grey is replicated to 3 channels."""
    a = frame
    if a.dtype != np.uint8:
        f = a.astype(np.float32)
        lo, hi = np.percentile(f, (1, 99))
        a = np.clip((f - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    if a.ndim == 2:
        return cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    if a.shape[2] == 4:
        return cv2.cvtColor(a, cv2.COLOR_BGRA2BGR)
    if a.shape[2] == 1:
        return cv2.cvtColor(a[..., 0], cv2.COLOR_GRAY2BGR)
    return a


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, LetterboxMeta]:
    """Resize keeping aspect so the long side is `size`, pad to size x size (centred), as Ultralytics LetterBox."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = round(w * r), round(h * r)
    dw, dh = (size - nw) / 2, (size - nh) / 2
    if (w, h) != (nw, nh):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(PAD_VALUE,) * 3)
    return img, LetterboxMeta(r, left, top, w, h)


def preprocess(frame: np.ndarray, size: int, dtype=np.float32) -> tuple[np.ndarray, LetterboxMeta]:
    """Frame (any dtype/channels, BGR if colour) -> NCHW RGB tensor in [0, 1]."""
    img, meta = letterbox(to_bgr8(frame), size)
    x = np.ascontiguousarray(img[..., ::-1].transpose(2, 0, 1)[None], dtype=dtype)
    x *= 1 / 255.0
    return x, meta


def postprocess(out: np.ndarray, meta: LetterboxMeta, conf: float, iou: float = 0.7, max_det: int = 300,
                classes: set[int] | None = None) -> list[Detection]:
    """Decode either YOLO output layout to boxes in source-frame pixels.

    [1, N, 6]      end-to-end head (x1, y1, x2, y2, score, class): no NMS.
    [1, 4 + C, A]  standard head (cx, cy, w, h, C class scores per anchor): class-aware NMS at `iou`.
    """
    o = out[0]
    if o.ndim != 2:
        raise ValueError(f"unexpected model output shape {out.shape}")
    if o.shape[-1] == 6 and o.shape[0] != 6:
        xyxy, scores, cls = o[:, :4], o[:, 4], o[:, 5].astype(np.int64)
        keep = scores >= conf
        xyxy, scores, cls = xyxy[keep], scores[keep], cls[keep]
    else:
        p = o.T  # [A, 4 + C]
        cls_scores = p[:, 4:]
        cls = cls_scores.argmax(1)
        scores = cls_scores[np.arange(len(p)), cls]
        keep = scores >= conf
        p, scores, cls = p[keep], scores[keep], cls[keep]
        if classes is not None:
            m = np.isin(cls, list(classes))
            p, scores, cls = p[m], scores[m], cls[m]
        if len(p) == 0:
            return []
        cx, cy, bw, bh = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
        order = np.argsort(-scores)[:30000]  # Ultralytics' max_nms
        xyxy, scores, cls = xyxy[order], scores[order], cls[order]
        idx = _nms_by_class(xyxy, scores, cls, iou)[:max_det]
        xyxy, scores, cls = xyxy[idx], scores[idx], cls[idx]
    if classes is not None:
        m = np.isin(cls, list(classes))
        xyxy, scores, cls = xyxy[m], scores[m], cls[m]
    if len(scores) == 0:
        return []
    xyxy = xyxy.copy()
    xyxy[:, [0, 2]] = ((xyxy[:, [0, 2]] - meta.pad_x) / meta.ratio).clip(0, meta.width)
    xyxy[:, [1, 3]] = ((xyxy[:, [1, 3]] - meta.pad_y) / meta.ratio).clip(0, meta.height)
    return [Detection(int(c), float(s), (float(b[0]), float(b[1]), float(b[2]), float(b[3])))
            for b, s, c in zip(xyxy, scores, cls, strict=True)]


def _nms_by_class(xyxy: np.ndarray, scores: np.ndarray, cls: np.ndarray, iou: float) -> np.ndarray:
    """Greedy NMS within each class (Ultralytics offsets boxes by class; same result). Input sorted by score."""
    off = xyxy + (cls[:, None] * 7680.0)  # Ultralytics' max_wh offset trick
    x1, y1, x2, y2 = off.T
    area = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order, keep = np.arange(len(off)), []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        w = (np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest])).clip(0)
        h = (np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest])).clip(0)
        inter = w * h
        ov = inter / (area[i] + area[rest] - inter + 1e-9)
        order = rest[ov <= iou]
    return np.asarray(keep, dtype=np.int64)


COLOURS = [(0, 200, 255), (255, 160, 0), (80, 220, 80), (200, 80, 255)]  # BGR per class id
ALERT_COLOUR = (0, 0, 255)


def draw(img: np.ndarray, items: list[tuple[tuple[float, float, float, float], int, str]],
         alert_ids: frozenset[int] = frozenset(), thickness: int = 2) -> np.ndarray:
    """Draw (box, class_id, label) items on a BGR uint8 image in place. Items whose index is in `alert_ids` are red."""
    for k, (box, cid, label) in enumerate(items):
        colour = ALERT_COLOUR if k in alert_ids else COLOURS[cid % len(COLOURS)]
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, thickness + (k in alert_ids))
        if label:
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            y = max(y1, th + 3)
            cv2.rectangle(img, (x1, y - th - 3), (x1 + tw + 2, y), colour, -1)
            cv2.putText(img, label, (x1 + 1, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    return img
