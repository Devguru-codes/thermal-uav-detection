"""HIT-UAV baseline: fetch the official data, train a YOLO model, evaluate on the official test split.

Runs as a Kaggle script kernel (GPU + internet on); results land in /kaggle/working.
Local check of the data-prep logic, no GPU needed:  python hituav_yolo_baseline.py --selfcheck
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = "https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset.git"
COMMIT = "c5ce70a049d38036fe767b68692c3411ef04e900"  # pinned so reruns see the same labels
CLASSES = ["Person", "Car", "Bicycle", "OtherVehicle"]  # source class 4 (DontCare) is dropped
EXPECTED = {"train": 2029, "val": 290, "test": 579}  # official split


def git(*args):
    subprocess.run(["git", *args], check=True)


def fetch(dst, paths):
    """Sparse, shallow fetch of the pinned commit: only the folders we use, not the XML/rotated duplicates."""
    git("init", "-q", str(dst))
    git("-C", str(dst), "remote", "add", "origin", REPO)
    git("-C", str(dst), "sparse-checkout", "set", *paths)
    git("-C", str(dst), "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", COMMIT)
    git("-C", str(dst), "checkout", "-q", "FETCH_HEAD")


def build_layout(src, out, splits=tuple(EXPECTED)):
    """Copy images to out/images/<split> and labels, minus DontCare boxes, to out/labels/<split>.

    Images with no boxes keep an empty label file, so they stay in the split as background.
    Returns the image count per split.
    """
    counts = {}
    for split in splits:
        img_dir, lab_dir = out / "images" / split, out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lab_dir.mkdir(parents=True, exist_ok=True)
        imgs = sorted((src / "normal_json" / split).glob("*.jpg"))
        for img in imgs:
            shutil.copy2(img, img_dir / img.name)
            lab = src / "yolo_labels" / split / f"{img.stem}.txt"
            lines = lab.read_text().splitlines() if lab.exists() else []
            kept = [ln for ln in lines if ln.strip() and int(ln.split()[0]) < len(CLASSES)]
            (lab_dir / lab.name).write_text("".join(f"{ln}\n" for ln in kept))
        counts[split] = len(imgs)
    names = "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES))
    (out / "hituav.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}"
    )
    return counts


def train_and_test(data_yaml, model_name, epochs, seed, out_dir):
    import torch
    import ultralytics
    from ultralytics import YOLO

    n_gpu = torch.cuda.device_count()
    run = f"{model_name}_s{seed}"
    YOLO(f"{model_name}.pt").train(
        data=str(data_yaml), imgsz=640, epochs=epochs, patience=50, batch=32, seed=seed,
        deterministic=True, cache="ram", device=list(range(n_gpu)) if n_gpu > 1 else 0,
        project=str(out_dir), name=run, exist_ok=True,
    )
    # DDP trains in a subprocess, so reload the best weights here rather than reuse the model object
    m = YOLO(out_dir / run / "weights" / "best.pt").val(
        data=str(data_yaml), split="test", imgsz=640, batch=32, device=0,
        project=str(out_dir), name=f"{run}_test", exist_ok=True,
    )
    result = {
        "model": model_name, "seed": seed, "epochs_max": epochs, "imgsz": 640, "gpus": n_gpu,
        "ultralytics": ultralytics.__version__, "data_commit": COMMIT,
        "test_mAP50": float(m.box.map50), "test_mAP50_95": float(m.box.map),
        "test_AP50_per_class": {CLASSES[i]: float(a) for i, a in zip(m.box.ap_class_index, m.box.ap50)},
        "speed_ms_per_image": m.speed,
    }
    (out_dir / f"{run}_test_metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def selfcheck():
    with tempfile.TemporaryDirectory() as t:
        src, out = Path(t) / "src", Path(t) / "out"
        for split in EXPECTED:
            (src / "normal_json" / split).mkdir(parents=True)
            (src / "yolo_labels" / split).mkdir(parents=True)
            (src / "normal_json" / split / "a.jpg").write_bytes(b"x")
            (src / "normal_json" / split / "b.jpg").write_bytes(b"x")  # no label file: background image
            (src / "yolo_labels" / split / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n4 0.2 0.2 0.1 0.1\n3 0.7 0.7 0.1 0.1\n\n")
        counts = build_layout(src, out)
        assert counts == {s: 2 for s in EXPECTED}, counts
        assert (out / "labels/train/a.txt").read_text() == "0 0.5 0.5 0.1 0.1\n3 0.7 0.7 0.1 0.1\n"
        assert (out / "labels/test/b.txt").read_text() == ""
        assert "  3: OtherVehicle\n" in (out / "hituav.yaml").read_text()
        assert "DontCare" not in (out / "hituav.yaml").read_text()
    print("selfcheck ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26s")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selfcheck", action="store_true")
    args, _ = ap.parse_known_args()  # Kaggle may pass extra argv
    if args.selfcheck:
        selfcheck()
        sys.exit()

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "ultralytics"], check=True)
    src, data = Path("/tmp/hituav_src"), Path("/tmp/hituav")  # /tmp keeps the data out of saved outputs
    fetch(src, ["normal_json/train", "normal_json/val", "normal_json/test", "yolo_labels"])
    counts = build_layout(src, data)
    assert counts == EXPECTED, f"split sizes {counts} != official {EXPECTED}"
    train_and_test(data / "hituav.yaml", args.model, args.epochs, args.seed, Path("/kaggle/working/runs"))
