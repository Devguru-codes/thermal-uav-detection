"""Kaggle GPU notebook (T4): export the trained HIT-UAV detectors, time them, and measure the accuracy cost of export.

Inputs (kernel_sources): hituav-yolo26n-s0 and hituav-yolo26s-baseline (weights/best.pt), hituav-rfdetr-s-s0
(checkpoint_best_total.pth), all trained on HIT-UAV's official split at 640 px.
YOLO: PyTorch FP32 and FP16, ONNX Runtime CUDA and CPU (FP32), TensorRT FP16. Each is validated with YOLO(path).val()
on the official test split (579 images, batch 1) and timed end to end (pre + inference + post, wall clock, batch 1,
one test image per call), with Ultralytics' own model-only inference time alongside.
RF-DETR-S: ONNX export with rfdetr's own export(); PyTorch timed end to end with predict(), ONNX Runtime model-only
(sess.run on a preprocessed tensor). No accuracy check of the RF-DETR ONNX.
Writes /kaggle/working/export_latency.json and export_latency.md, plus the YOLO ONNX files (onnx/<run>.onnx).
Engines and the RF-DETR ONNX stay in /tmp (engines are tied to the T4 + TensorRT version; RF-DETR's is large).
Local check, no GPU or downloads:  python export/export_latency.py --selfcheck
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
WORK = Path("/tmp/export")  # exported files; only the YOLO ONNX files are copied to OUT
DATA = Path("/tmp/hituav")
IMGSZ = 640
WARMUP, RUNS_GPU, RUNS_CPU = 20, 200, 100
REPO = "https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset.git"
COMMIT = "c5ce70a049d38036fe767b68692c3411ef04e900"  # = train/hituav_train.py
CLASSES = ["Person", "Car", "Bicycle", "OtherVehicle"]  # source class 4 (DontCare) is dropped
TEST_IMAGES = 579  # official test split
PINS = ["ultralytics==8.4.221", "rfdetr[train]==1.12.1"]  # = training pins
ORT = "1.30.0"  # the onnxruntime-gpu that Ultralytics' TensorRT export (ModelOpt) installs; see main()
E2E, MODEL_ONLY = "end-to-end", "model-only"


def git(*args):
    subprocess.run(["git", *args], check=True)


def fetch(dst, paths):
    """Sparse, shallow fetch of the pinned commit (copied from train/hituav_train.py)."""
    git("init", "-q", str(dst))
    git("-C", str(dst), "remote", "add", "origin", REPO)
    git("-C", str(dst), "sparse-checkout", "set", *paths)
    git("-C", str(dst), "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", COMMIT)
    git("-C", str(dst), "checkout", "-q", "FETCH_HEAD")


def layout(src, out):
    """Official test split -> out/images/test, out/labels/test (DontCare dropped, as build_layout), out/data.yaml."""
    for sub in ("images/test", "labels/test"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    n = 0
    for img in sorted((src / "normal_json/test").glob("*.jpg")):
        lab = src / "yolo_labels/test" / f"{img.stem}.txt"
        lines = lab.read_text().splitlines() if lab.exists() else []
        shutil.copy2(img, out / "images/test" / img.name)
        kept = [ln for ln in lines if ln.strip() and int(ln.split()[0]) < len(CLASSES)]
        (out / "labels/test" / lab.name).write_text("".join(f"{ln}\n" for ln in kept))
        n += 1
    names = "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES))
    # only the test split is fetched; train/val point at it so the dataset check passes (val runs split="test")
    (out / "data.yaml").write_text(f"train: images/test\nval: images/test\ntest: images/test\nnc: {len(CLASSES)}\nnames:\n{names}")
    return n


def pct(xs, q):
    """q-th percentile with linear interpolation (numpy's default)."""
    s = sorted(xs)
    k = (len(s) - 1) * q / 100
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summary(ms):
    return {"median_ms": round(pct(ms, 50), 2), "p90_ms": round(pct(ms, 90), 2), "runs": len(ms)}


def timed(fn, n, warmup=WARMUP):
    """fn(i) called warmup + n times; returns (wall ms of the n timed calls, their return values)."""
    for i in range(warmup):
        fn(i)
    wall, out = [], []
    for i in range(n):
        t = time.perf_counter()
        out.append(fn(i))
        wall.append((time.perf_counter() - t) * 1000)
    return wall, out


def record(model, runtime, precision, device, **kw):
    return {"model": model, "runtime": runtime, "precision": precision, "device": device, "scope": None,
            "median_ms": None, "p90_ms": None, "runs": 0, "model_only_median_ms": None,
            "mAP50": None, "mAP50_95": None, "file": None, "size_mb": None, "error": None, **kw}


def size_mb(path):
    p = Path(path)
    return round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 2**20, 1) if p.is_dir() else round(p.stat().st_size / 2**20, 1)


def err(e):
    return f"{type(e).__name__}: {e}"[:300]


def table(records, env):
    f = lambda v, d: "-" if v is None else f"{v:.{d}f}"
    rows = ["| model | runtime | precision | device | latency scope | median ms | p90 ms | model-only median ms "
            "| mAP50 | mAP50-95 | size MB | note |", "|" + "---|" * 12]
    for r in records:
        rows.append(f"| {r['model']} | {r['runtime']} | {r['precision']} | {r['device']} | {r['scope']} "
                    f"| {f(r['median_ms'], 1)} | {f(r['p90_ms'], 1)} | {f(r['model_only_median_ms'], 1)} "
                    f"| {f(r['mAP50'], 3)} | {f(r['mAP50_95'], 3)} | {f(r['size_mb'], 1)} | {r['error'] or ''} |")
    head = [
        "# Export and latency, HIT-UAV official test split", "",
        f"GPU: {env['gpu']}. CPU: {env['cpu']} ({env['cpu_count']} logical cores). Batch 1, {IMGSZ} px.", "",
        "- end-to-end: wall clock per image around the library's predict call (pre + inference + post), one HIT-UAV "
        "test image per call (YOLO: Ultralytics predict, conf 0.25; RF-DETR: rfdetr predict, threshold 0.5).",
        "- model-only: the forward pass alone. For YOLO rows it is Ultralytics' own inference time from the same calls; "
        "for RF-DETR ONNX rows it is sess.run on a preprocessed tensor (no pre/post).",
        f"- median and p90 over the timed runs after {WARMUP} warm-up calls ({RUNS_GPU} on GPU, {RUNS_CPU} on CPU).",
        "- mAP from YOLO(path).val(split='test', batch=1); '-' = not measured. Size: the weights/export file.", "",
        f"Versions: {json.dumps(env['versions'])}", "",
    ]
    return "\n".join(head + rows) + "\n"


def environment():
    import torch
    from importlib.metadata import PackageNotFoundError, version

    versions = {}
    for dist in ("ultralytics", "rfdetr", "torch", "torchvision", "onnx", "onnxruntime", "onnxruntime-gpu",
                 "tensorrt", "tensorrt-cu12", "tensorrt-cu13"):
        try:
            versions[dist] = version(dist)
        except PackageNotFoundError:
            pass
    versions["cuda"] = torch.version.cuda
    cpuinfo = Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""
    cpu = next((ln.split(":", 1)[1].strip() for ln in cpuinfo.splitlines() if ln.startswith("model name")), None)
    return {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "cpu": cpu,
            "cpu_count": os.cpu_count(), "imgsz": IMGSZ, "batch": 1, "warmup": WARMUP, "versions": versions}


def yolo_records(weights, run, imgs):
    """Export one YOLO model, then validate and time every runtime. Yields one record per runtime."""
    from ultralytics import YOLO

    d = WORK / run
    d.mkdir(parents=True, exist_ok=True)
    files = {"pt": d / "best.pt"}
    shutil.copy2(weights, files["pt"])  # /kaggle/input is read-only and export writes next to the weights
    for fmt, kw in (("engine", {"half": True}), ("onnx", {})):  # engine first: it writes its own best.onnx on the way
        try:
            files[fmt] = Path(YOLO(files["pt"]).export(format=fmt, imgsz=IMGSZ, device=0, **kw))
        except Exception as e:
            files[fmt] = e
            print(run, fmt, "export failed:", err(e), flush=True)
    for runtime, key, precision, device, half in [("pytorch", "pt", "fp32", 0, False), ("pytorch", "pt", "fp16", 0, True),
                                                  ("onnxruntime", "onnx", "fp32", 0, False),
                                                  ("onnxruntime", "onnx", "fp32", "cpu", False),
                                                  ("tensorrt", "engine", "fp16", 0, True)]:
        rec = record(run, runtime, precision, "cuda" if device == 0 else "cpu", scope=E2E)
        try:
            f = files[key]
            if isinstance(f, Exception):
                raise f
            rec.update(file=f.name, size_mb=size_mb(f))
            m = YOLO(str(f), task="detect")
            v = m.val(data=str(DATA / "data.yaml"), split="test", imgsz=IMGSZ, batch=1, device=device, half=half,
                      plots=False, verbose=False, project="/tmp/val", name=f"{run}_{runtime}_{precision}_{device}", exist_ok=True)
            rec.update(mAP50=round(float(v.box.map50), 4), mAP50_95=round(float(v.box.map), 4))

            def once(i):
                r = m.predict(imgs[i % len(imgs)], imgsz=IMGSZ, device=device, half=half, verbose=False)[0]
                r.boxes.data.cpu()  # results fully on the host before the clock stops
                return r.speed["inference"]

            wall, inference = timed(once, RUNS_GPU if device == 0 else RUNS_CPU)
            rec.update(summary(wall), model_only_median_ms=round(pct(inference, 50), 2))
            sess = getattr(getattr(m.predictor, "model", None), "session", None)
            if runtime == "onnxruntime" and sess is not None:
                rec["providers"] = sess.get_providers()
                if device == 0 and rec["providers"][0] != "CUDAExecutionProvider":
                    rec["error"] = f"CUDA provider not active, ran on {rec['providers']}"
        except Exception as e:
            rec["error"] = err(e)
        yield rec


def preprocess(im, w, h):
    """PIL RGB image -> 1x3xHxW float32, ImageNet-normalised (RF-DETR's input)."""
    import numpy as np
    from PIL import Image

    a = np.asarray(im.resize((w, h), Image.BILINEAR), dtype=np.float32) / 255
    a = (a - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return np.ascontiguousarray(a.transpose(2, 0, 1)[None])


def rfdetr_records(weights, run, paths):
    """RF-DETR: PyTorch end to end on GPU and CPU, ONNX export, ONNX Runtime model-only on GPU and CPU."""
    import onnxruntime as ort
    from PIL import Image
    from rfdetr import RFDETR

    pil = [Image.open(p).convert("RGB") for p in paths]
    load = lambda **kw: RFDETR.from_checkpoint(str(weights), trust_checkpoint=True, **kw)  # our own file
    for device in ("cuda", "cpu"):
        rec = record(run, "pytorch", "fp32", device, scope=E2E, file=weights.name, size_mb=size_mb(weights))
        try:
            model = load(device=device)
            wall, _ = timed(lambda i: model.predict(pil[i % len(pil)], threshold=0.5), RUNS_GPU if device == "cuda" else RUNS_CPU)
            rec.update(summary(wall))
        except Exception as e:
            rec["error"] = err(e)
        yield rec
    try:
        out_dir = WORK / run
        r = load().export(output_dir=str(out_dir), format="onnx")
        onnx_path = Path(r) if r else sorted(out_dir.rglob("*.onnx"))[0]
        print(run, "exported", onnx_path, flush=True)
    except Exception as e:
        onnx_path = e
        print(run, "onnx export failed:", err(e), flush=True)
    for device, providers in (("cuda", ["CUDAExecutionProvider", "CPUExecutionProvider"]), ("cpu", ["CPUExecutionProvider"])):
        rec = record(run, "onnxruntime", "fp32", device, scope=MODEL_ONLY)
        try:
            if isinstance(onnx_path, Exception):
                raise onnx_path
            rec.update(file=onnx_path.name, size_mb=size_mb(onnx_path))
            sess = ort.InferenceSession(str(onnx_path), providers=providers)
            rec["providers"] = sess.get_providers()
            if rec["providers"][0] != providers[0]:
                raise RuntimeError(f"{providers[0]} not active, got {rec['providers']}")
            inp = sess.get_inputs()[0]
            n, c, h, w = [d if isinstance(d, int) else dflt for d, dflt in zip(inp.shape, (1, 3, IMGSZ, IMGSZ))]
            rec["input_shape"] = [n, c, h, w]
            x = [preprocess(im, w, h) for im in pil[:20]]
            wall, _ = timed(lambda i: sess.run(None, {inp.name: x[i % len(x)]}), RUNS_GPU if device == "cuda" else RUNS_CPU)
            rec.update(summary(wall), model_only_median_ms=round(pct(wall, 50), 2))
        except Exception as e:
            rec["error"] = err(e)
        yield rec


def main():
    os.chdir("/tmp")  # libraries drop downloads in the working directory; keep them out of the notebook output
    yolo_w = {w.parent.parent.name: w for w in sorted(INPUT.rglob("weights/best.pt"))}
    detr_w = {w.parent.name: w for w in sorted(INPUT.rglob("checkpoint_best_total.pth"))}
    print("YOLO:", yolo_w, "RF-DETR:", detr_w, flush=True)
    assert yolo_w or detr_w, "no trained weights attached"
    pip = [sys.executable, "-m", "pip", "install", "-q"]
    subprocess.run(pip + PINS + ["onnx", "onnxslim", f"onnxruntime=={ORT}"], check=True)
    # Ultralytics checks for the 'onnxruntime' (CPU) or 'onnxruntime-gpu' distribution by device and installs a missing
    # one mid-run. With both present and the GPU one installed last, its files win and neither check reinstalls.
    # Same version as the TensorRT export installs (it swapped 1.32 for 1.30 mid-run on 7 Dec, and the next ONNX
    # Runtime CUDA session loaded a 1.30 provider into the 1.32 module already imported: segfault).
    subprocess.run(pip + ["--force-reinstall", "--no-deps", f"onnxruntime-gpu=={ORT}"], check=True)
    import onnxruntime as ort
    import torch  # noqa: F401  (loads CUDA first)

    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()  # cuDNN/cuBLAS from the pip CUDA libs that torch ships
    print("onnxruntime providers:", ort.get_available_providers(), flush=True)

    fetch(Path("/tmp/hituav_src"), ["normal_json/test", "yolo_labels/test"])
    n = layout(Path("/tmp/hituav_src"), DATA)
    assert n == TEST_IMAGES, f"{n} test images, expected {TEST_IMAGES}"
    paths = sorted((DATA / "images/test").glob("*.jpg"))[:RUNS_GPU]
    records = []

    def save():
        env = environment()
        recs = [{**r, "gpu": env["gpu"], "cpu": env["cpu"], "versions": env["versions"]} for r in records]
        (OUT / "export_latency.json").write_text(json.dumps({"env": env, "records": recs}, indent=2))
        (OUT / "export_latency.md").write_text(table(records, env))

    if yolo_w:
        import cv2

        imgs = [cv2.imread(str(p)) for p in paths]
        for run, w in yolo_w.items():
            for rec in yolo_records(w, run, imgs):
                records.append(rec)
                print(json.dumps(rec), flush=True)
                save()  # after every record, so a crash or time-out keeps what was measured
            onnx = WORK / run / "best.onnx"
            if onnx.exists():
                (OUT / "onnx").mkdir(exist_ok=True)
                shutil.copy2(onnx, OUT / "onnx" / f"{run}.onnx")
    for run, w in detr_w.items():
        for rec in rfdetr_records(w, run, paths):
            records.append(rec)
            print(json.dumps(rec), flush=True)
            save()
    print((OUT / "export_latency.md").read_text())


def selfcheck():
    assert pct([1, 2, 3, 4], 50) == 2.5 and pct([5], 90) == 5
    assert abs(pct(list(range(1, 11)), 90) - 9.1) < 1e-9  # numpy.percentile(range(1, 11), 90) == 9.1
    assert summary([3, 1, 2]) == {"median_ms": 2, "p90_ms": 2.8, "runs": 3}
    calls = []
    wall, out = timed(lambda i: calls.append(i) or i * 2, 3, warmup=2)
    assert calls == [0, 1, 0, 1, 2] and out == [0, 2, 4] and len(wall) == 3 and min(wall) >= 0
    env = {"gpu": "T4", "cpu": "x", "cpu_count": 4, "versions": {"ultralytics": "8.4.221"}}
    recs = [record("yolo26n_s0", "tensorrt", "fp16", "cuda", scope=E2E, median_ms=1.234, p90_ms=2.0, mAP50=0.91234),
            record("rfdetr", "onnxruntime", "fp32", "cpu", scope=MODEL_ONLY, error="ValueError: boom")]
    md = table(recs, env)
    assert "| yolo26n_s0 | tensorrt | fp16 | cuda | end-to-end | 1.2 | 2.0 | - | 0.912 | - | - |  |" in md, md
    assert md.rstrip().endswith("| ValueError: boom |") and md.count("\n| ") == 3  # header + 2 records
    assert err(ValueError("x" * 400)).startswith("ValueError: x") and len(err(ValueError("x" * 400))) == 300
    with tempfile.TemporaryDirectory() as t:
        src, out = Path(t) / "src", Path(t) / "out"
        (src / "normal_json/test").mkdir(parents=True)
        (src / "yolo_labels/test").mkdir(parents=True)
        for stem in ("a", "b"):
            (src / "normal_json/test" / f"{stem}.jpg").write_bytes(b"x")
        (src / "yolo_labels/test/a.txt").write_text("0 0.5 0.5 0.1 0.1\n4 0.2 0.2 0.1 0.1\n3 0.7 0.7 0.1 0.1\n\n")
        assert layout(src, out) == 2
        assert (out / "labels/test/a.txt").read_text() == "0 0.5 0.5 0.1 0.1\n3 0.7 0.7 0.1 0.1\n"
        assert (out / "labels/test/b.txt").read_text() == ""  # background image keeps an empty label
        yaml = (out / "data.yaml").read_text()
        assert "test: images/test" in yaml and "  3: OtherVehicle\n" in yaml and "DontCare" not in yaml
        assert size_mb(out / "data.yaml") == 0.0 and size_mb(out) == 0.0
    print("selfcheck ok")


if __name__ == "__main__":
    selfcheck()  # cheap; runs before every Kaggle run too
    if "--selfcheck" not in sys.argv:
        main()
