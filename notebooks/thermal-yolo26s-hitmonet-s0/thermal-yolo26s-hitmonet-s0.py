"""HIT-UAV training run: fetch the official data, train one model, evaluate on the official test split.

One file for both families (Ultralytics YOLO and RF-DETR) so every run shares the same data prep.
Runs as a Kaggle script kernel (GPU + internet on); results land in /kaggle/working/runs.
kaggle/make_kernels.py copies this file into one kernel folder per run and rewrites the RUN line.
Local check of the data-prep logic, no GPU needed:  python hituav_train.py --selfcheck
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

RUN = {"model": "yolo26s", "seed": 0, "epochs": 100, "data": "hitmonet"}

REPO = "https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset.git"
COMMIT = "c5ce70a049d38036fe767b68692c3411ef04e900"  # pinned so reruns see the same labels
CLASSES = ["Person", "Car", "Bicycle", "OtherVehicle"]  # source class 4 (DontCare) is dropped
EXPECTED = {"train": 2029, "val": 290, "test": 579}  # official split
IMGSZ = 640  # native width; RF-DETR needs a multiple of 32, which 640 is
DATA = Path("/tmp/hituav")  # /tmp keeps the data out of saved outputs
OUT = Path("/kaggle/working/runs")
PINS = {"yolo": "ultralytics==8.4.220", "rfdetr": "rfdetr[train]==1.12.1"}  # same code for every run and seed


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
    Writes out/data.yaml, readable by both Ultralytics and RF-DETR. Returns the image count per split.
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
    # no `path:` key: both libraries then resolve splits relative to this file's folder
    names = "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES))
    (out / "data.yaml").write_text(
        f"train: images/train\nval: images/val\ntest: images/test\nnc: {len(CLASSES)}\nnames:\n{names}"
    )
    return counts


def add_monet(data_dir, input_root=Path("/kaggle/input")):
    """Merge MONET train/val (from the thermal-extra-data notebook output) into the HIT-UAV layout.

    The HIT-UAV test split stays untouched, so official-split scores remain comparable. Returns counts added.
    """
    found = sorted(input_root.rglob("monet/data.yaml"))
    assert found, f"MONET not found under {input_root}: attach the thermal-extra-data notebook output"
    monet = found[0].parent
    added = {}
    for split in ("train", "val"):
        imgs = sorted((monet / "images" / split).glob("*.jpg"))
        for img in imgs:
            shutil.copy2(img, data_dir / "images" / split / img.name)
            shutil.copy2(monet / "labels" / split / f"{img.stem}.txt", data_dir / "labels" / split / f"{img.stem}.txt")
        added[split] = len(imgs)
    return added


def run_name():
    tag = "" if RUN.get("data", "hit") == "hit" else f"_{RUN['data']}"
    return f"{RUN['model']}{tag}_s{RUN['seed']}"


def save(result):
    result.update(RUN, imgsz=IMGSZ, data_commit=COMMIT)
    (OUT / f"{run_name()}_test_metrics.json").write_text(json.dumps(result, indent=2, default=float))
    print(json.dumps(result, indent=2, default=float))


def train_yolo(n_gpu):
    import ultralytics
    from ultralytics import YOLO

    YOLO(f"{RUN['model']}.pt").train(
        data=str(DATA / "data.yaml"), imgsz=IMGSZ, epochs=RUN["epochs"], patience=50, batch=32,
        seed=RUN["seed"], deterministic=True, cache="ram", device=list(range(n_gpu)) if n_gpu > 1 else 0,
        project=str(OUT), name=run_name(), exist_ok=True,
    )
    # DDP trains in a subprocess, so reload the best weights here rather than reuse the model object
    m = YOLO(OUT / run_name() / "weights" / "best.pt").val(
        data=str(DATA / "data.yaml"), split="test", imgsz=IMGSZ, batch=32, device=0,
        project=str(OUT), name=f"{run_name()}_test", exist_ok=True,
    )
    save({
        "library": f"ultralytics {ultralytics.__version__}", "gpus": n_gpu,
        "test_mAP50": m.box.map50, "test_mAP50_95": m.box.map,
        "test_AP50_per_class": {CLASSES[i]: float(a) for i, a in zip(m.box.ap_class_index, m.box.ap50)},
        "speed_ms_per_image": m.speed,
    })


def rfdetr_class():
    import rfdetr

    return {"rfdetr-n": rfdetr.RFDETRNano, "rfdetr-s": rfdetr.RFDETRSmall, "rfdetr-m": rfdetr.RFDETRMedium}[RUN["model"]]


def train_rfdetr(n_gpu):
    """Training step only. Under torchrun every rank runs this; otherwise it runs in-process on one GPU."""
    rfdetr_class()().train(
        dataset_dir=str(DATA), output_dir=str(OUT / run_name()), resolution=IMGSZ, epochs=RUN["epochs"],
        batch_size=4, grad_accum_steps=max(1, 4 // n_gpu), lr=1e-4,  # effective batch 16, as RF-DETR advises for T4
        early_stopping=True, early_stopping_patience=15, seed=RUN["seed"], devices=n_gpu, run_test=False,
    )


def test_rfdetr(n_gpu):
    from importlib.metadata import version

    # trusted: this run wrote the file minutes ago; avoids failing after hours of training on a safe-load quirk
    model = rfdetr_class().from_checkpoint(str(OUT / run_name() / "checkpoint_best_total.pth"), trust_checkpoint=True)
    metrics = model.evaluate(split="test", dataset_dir=str(DATA), resolution=IMGSZ, batch_size=4,
                             devices=1, log_per_class_metrics=True)
    assert metrics, "RF-DETR returned no test metrics"
    save({"library": f"rfdetr {version('rfdetr')}", "gpus": n_gpu, "test_metrics": metrics})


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
        yaml = (out / "data.yaml").read_text()
        assert "  3: OtherVehicle\n" in yaml and "DontCare" not in yaml and "test: images/test" in yaml
        assert "path:" not in yaml
        inp = Path(t) / "input" / "notebooks" / "u" / "thermal-extra-data" / "monet"
        for split in ("train", "val"):
            (inp / "images" / split).mkdir(parents=True)
            (inp / "labels" / split).mkdir(parents=True)
            (inp / "images" / split / "monet_x.jpg").write_bytes(b"x")
            (inp / "labels" / split / "monet_x.txt").write_text("1 0.5 0.5 0.1 0.1\n")
        (inp / "data.yaml").write_text("")
        assert add_monet(out, Path(t) / "input") == {"train": 1, "val": 1}
        assert (out / "labels/train/monet_x.txt").read_text() == "1 0.5 0.5 0.1 0.1\n"
        assert not (out / "images/test/monet_x.jpg").exists()
    print("selfcheck ok")


def main():
    if os.environ.get("LOCAL_RANK") is not None:  # we are a torchrun worker: data is ready, just train
        import torch

        train_rfdetr(torch.cuda.device_count())
        return

    family = "rfdetr" if RUN["model"].startswith("rfdetr") else "yolo"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", PINS[family]], check=True)
    fetch(Path("/tmp/hituav_src"), ["normal_json/train", "normal_json/val", "normal_json/test", "yolo_labels"])
    counts = build_layout(Path("/tmp/hituav_src"), DATA)
    assert counts == EXPECTED, f"split sizes {counts} != official {EXPECTED}"
    if "monet" in RUN.get("data", "hit"):
        print("MONET added:", add_monet(DATA))
    OUT.mkdir(parents=True, exist_ok=True)

    import torch

    n_gpu = torch.cuda.device_count()
    print(f"run {run_name()}: {n_gpu} GPU(s), argv0={sys.argv[0] if sys.argv else None}")
    if family == "yolo":
        train_yolo(n_gpu)
        return
    script = Path(sys.argv[0]) if sys.argv and sys.argv[0].endswith(".py") else None
    if n_gpu > 1 and script and script.exists():
        # RF-DETR multi-GPU needs torchrun; workers re-enter this file and take the LOCAL_RANK branch
        subprocess.run([sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={n_gpu}", str(script)],
                       check=True)
    else:
        n_gpu = 1  # shortcut: no script path to relaunch (e.g. notebook executor), so train on one GPU
        train_rfdetr(1)
    test_rfdetr(n_gpu)


if __name__ == "__main__":
    if "--selfcheck" in sys.argv:
        selfcheck()
    else:
        main()
