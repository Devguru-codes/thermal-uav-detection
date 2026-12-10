"""Export trained Ultralytics weights (.pt) to the ONNX file the backend serves, and print its SHA-256.

    python scripts/export_model.py --weights best.pt --out ../models/weights/yolo26s-p2-hitmonet20-s0.onnx

The ONNX is static batch 1, square --imgsz input, FP32 (TensorRT builds its own FP16 engine from it at run time),
with YOLO26's end-to-end head, so the output is [1, 300, 6] = x1, y1, x2, y2, score, class and needs no NMS.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True, help="Ultralytics .pt file")
    ap.add_argument("--out", type=Path, required=True, help="destination .onnx path")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=None, help="ONNX opset (default: Ultralytics' choice)")
    a = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(str(a.weights))
    print("classes:", model.names)
    onnx = Path(model.export(format="onnx", imgsz=a.imgsz, batch=1, dynamic=False, simplify=True, half=False,
                             opset=a.opset, device="cpu"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(onnx), a.out)
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e6:.1f} MB)\nsha256 {sha256(a.out)}")


if __name__ == "__main__":
    main()
