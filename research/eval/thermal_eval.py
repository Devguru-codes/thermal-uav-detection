"""Kaggle notebook (CPU by default, GPU if given one): dump predictions of the attached trained model(s).

Inputs (kernel_sources): thermal-extra-data (MONET + BIRDSAI) and the training notebook(s) whose weights to dump.
kaggle/make_kernels.py makes one CPU notebook per trained model (eval-<training slug>), so dumps run in parallel
CPU sessions and never take one of the 2 GPU slots.
Sets:
  monet_test     MONET test sequences: new scenery for HIT-only models, in-domain for HIT+MONET models
  birdsai_dev    BIRDSAI TrainReal, never trained on: the out-of-domain set used for decisions
  birdsai_dev@<variant>  the same frames with a test-time intensity change (plan run 2): p1-p99 stretch, CLAHE,
                 or polarity inversion (white-hot <-> black-hot), to see how much the models depend on it
  birdsai_test   BIRDSAI TestReal: the hold-out, dumped only when FINAL = True (score it once, at the end).
                 A FINAL run dumps TestReal alone: every other set was dumped by the model's earlier eval run
Writes /kaggle/working/<run>_preds_<set>.json. eval/score.py turns these (and the training runs' own
<run>_preds_hit_*.json) into every metric, on CPU.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
IMGSZ = 640  # YOLO: replaced by each model's training size in load()
FINAL = False  # True only for the single, final TestReal scoring
VARIANTS = ["stretch", "clahe", "invert"]  # test-time intensity A/B on birdsai_dev; [] to skip


def find_dir(name):
    found = sorted(INPUT.rglob(f"{name}/data.yaml"))
    assert found, f"{name}/data.yaml not found under {INPUT}"
    return found[0].parent


def sequence(stem):
    """'monet_dirtroad_02_000123' -> 'dirtroad_02'; 'birdsai_<seq>_000010' -> '<seq>' (bootstrap cluster)."""
    return "_".join(stem.split("_")[1:-1])


def read_boxes(path):
    """YOLO label file -> [[cls, x0, y0, x1, y1]] in 0-1 coordinates ([] if missing)."""
    out = []
    if path is not None and path.exists():
        for ln in path.read_text().splitlines():
            if ln.strip():
                c, xc, yc, w, h = map(float, ln.split()[:5])
                out.append([int(c), xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2])
    return out


def dump_set(model, family, img_dir, lab_dir, cluster, flags_dir=None, animals_dir=None, conf=0.001):
    """Predictions at a low threshold plus ground truth for one image set, self-contained for eval/score.py.

    Boxes are [class, x0, y0, x1, y1] in 0-1 coordinates. Predictions add a score; ground truth adds an ignore
    flag (BIRDSAI "noisy" = interpolated box). Kept identical in train/hituav_train.py and eval/thermal_eval.py.
    """
    import torch
    from PIL import Image

    paths = sorted(Path(img_dir).glob("*.jpg"))
    preds = {}
    if family == "yolo":
        # a folder source streams 16 images per batch; a Python list would be loaded as ONE batch (out of memory)
        for r in model.predict(str(img_dir), imgsz=IMGSZ, conf=conf, max_det=300, batch=16, stream=True,
                               verbose=False, device=0 if torch.cuda.is_available() else "cpu"):
            preds[Path(r.path).stem] = [[int(c), *b, float(s)] for b, c, s in
                                        zip(r.boxes.xyxyn.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
    images = {}
    for p in paths:
        w, h = Image.open(p).size
        if family != "yolo":
            d = model.predict(str(p), threshold=conf)
            preds[p.stem] = [[int(c), x0 / w, y0 / h, x1 / w, y1 / h, float(s)] for (x0, y0, x1, y1), c, s in
                             zip(d.xyxy.tolist(), d.class_id.tolist(), d.confidence.tolist())]
        gt = read_boxes(Path(lab_dir) / f"{p.stem}.txt")
        flags = (Path(flags_dir) / f"{p.stem}.txt").read_text().split() if flags_dir else []
        noisy = [int(f) for f in flags[1::2]] if flags else [0] * len(gt)
        assert len(noisy) == len(gt), f"{p.stem}: {len(gt)} boxes but {len(noisy)} flag lines"
        images[p.stem] = {"w": w, "h": h, "cluster": cluster(p.stem), "pred": preds.get(p.stem, []),
                          "gt": [b + [n] for b, n in zip(gt, noisy)],
                          "animals": read_boxes(Path(animals_dir) / f"{p.stem}.txt") if animals_dir else []}
    return {"images": images, "conf": conf, "imgsz": IMGSZ}


def sets():
    """Name -> (folder with images/test + labels/test, has BIRDSAI flags/animals). FINAL: TestReal only."""
    if FINAL:
        return {"birdsai_test": (find_dir("birdsai"), True)}
    return {"monet_test": (find_dir("monet"), False), "birdsai_dev": (find_dir("birdsai_dev"), True)}


def transform(a, variant):
    """8-bit grey image array -> the same frame with a test-time intensity change."""
    if variant == "stretch":  # per-image p1-p99 stretch, the candidate harmonisation step
        lo, hi = np.percentile(a, (1, 99))
        return np.clip((a.astype(np.float32) - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    if variant == "invert":  # white-hot <-> black-hot, as fielded imagers can switch
        return 255 - a
    if variant == "clahe":
        import cv2

        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(a)
    raise ValueError(variant)


def variant_images(src, variant):
    """Transformed copies of src/images/test under /tmp; labels, flags and animals are read from src as before."""
    dst = Path("/tmp/variants") / src.name / variant
    if not dst.exists():
        dst.mkdir(parents=True)
        for p in sorted((src / "images/test").glob("*.jpg")):
            Image.fromarray(transform(np.asarray(Image.open(p).convert("L")), variant)).save(dst / p.name, quality=95)
    return dst


def load(weights):
    """Trained weights file -> (model, family, run name)."""
    global IMGSZ
    if weights.name == "best.pt":
        from ultralytics import YOLO

        model = YOLO(weights)
        IMGSZ = int(model.overrides.get("imgsz", 640))  # dump_set predicts at the training size
        return model, "yolo", weights.parent.parent.name
    from rfdetr import RFDETR

    return RFDETR.from_checkpoint(str(weights), trust_checkpoint=True), "rfdetr", weights.parent.name  # our own file


def main():
    weights = sorted(INPUT.rglob("weights/best.pt")) + sorted(INPUT.rglob("checkpoint_best_total.pth"))
    assert weights, "no trained weights attached"
    pkgs = (["ultralytics==8.4.221"] if any(w.name == "best.pt" for w in weights) else []) + \
           (["rfdetr[train]==1.12.1"] if any(w.name != "best.pt" for w in weights) else [])  # = training pins
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    jobs = [(name, d, birdsai, d / "images/test") for name, (d, birdsai) in sets().items()]
    if not FINAL:  # the intensity variants are a dev-set study; the final run measures the plain frames only
        dev = find_dir("birdsai_dev")
        jobs += [(f"birdsai_dev@{v}", dev, True, variant_images(dev, v)) for v in VARIANTS]
    for w in weights:
        model, family, run = load(w)
        for name, d, birdsai, img_dir in jobs:
            dumped = dump_set(model, family, img_dir, d / "labels/test", sequence,
                              d / "flags/test" if birdsai else None, d / "animals/test" if birdsai else None)
            dumped["run"], dumped["set"] = run, name
            (OUT / f"{run}_preds_{name}.json").write_text(json.dumps(dumped))
            print(run, name, len(dumped["images"]), "images", flush=True)


def selfcheck():
    assert sequence("monet_dirtroad_02_000123") == "dirtroad_02" and sequence("birdsai_0001_000010") == "0001"
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "l.txt"
        p.write_text("1 0.5 0.5 0.2 0.4\n\n")
        assert [[round(v, 6) for v in b] for b in read_boxes(p)] == [[1, 0.4, 0.3, 0.6, 0.7]]
        assert read_boxes(Path(t) / "missing.txt") == []
    a = np.array([[10, 20], [30, 250]], dtype=np.uint8)
    assert transform(a, "invert").tolist() == [[245, 235], [225, 5]]
    s = transform(a, "stretch")
    assert s.dtype == np.uint8 and s.min() == 0 and s.max() == 255  # p1/p99 of 4 pixels sit near the extremes
    print("selfcheck ok")


if __name__ == "__main__":
    selfcheck()  # cheap; runs before every Kaggle dump too
    if "--selfcheck" not in sys.argv:
        main()
