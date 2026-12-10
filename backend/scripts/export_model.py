"""Export trained Ultralytics weights (.pt) to the ONNX file the backend serves, and print its SHA-256.

    python scripts/export_model.py --weights best.pt --out ../models/weights/yolo26s-p2-hitmonet20-s0.onnx

The ONNX is static batch 1, square --imgsz input, FP32 (TensorRT builds its own FP16 engine from it at run time).
Its output depends on the head: the deployed P2 model has the standard head, [1, 4 + classes, anchors] (here
[1, 8, 34000]), which needs class-aware NMS; an end-to-end head gives [1, 300, 6] and needs none. The backend
handles both (`postprocess` in app/inference/processing.py).
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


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
