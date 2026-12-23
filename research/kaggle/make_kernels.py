"""Write Kaggle kernel folders, so several runs can go out as parallel notebooks.

Usage:  python make_kernels.py yolo26n:0 yolo26s:0:hitmonet yolo26s:0:hit:date1   training runs (GPU)
        python make_kernels.py eval:hituav-rfdetr-s-s0                               cross-domain dumps (CPU)
        python make_kernels.py score:hituav-yolo26s-date0-s0,eval-hituav-rfdetr-s-s0  scorer inputs (CPU)
        python make_kernels.py thermal-score-res:a,b                                 a second scorer notebook
Training runs get kaggle/<slug>/ with a copy of train/hituav_train.py (RUN line rewritten). Eval and score folders
hold only kernel-metadata.json; it points at eval/thermal_eval.py or eval/score.py, so there is no copy.
Push a folder with:  kaggle kernels push -p <folder>, or add it to kaggle/queue.txt for queue_runner.py.
"""
import json
import re
import sys
from pathlib import Path

USER = "devgurucodes"
EPOCHS = {"yolo": 150, "rfdetr": 100}  # caps; both families early-stop
HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "train" / "hituav_train.py"


def write_meta(folder, slug, code_file, gpu, internet, sources):
    folder.mkdir(exist_ok=True)
    meta = {
        "id": f"{USER}/{slug}", "title": slug, "code_file": code_file, "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_internet": internet,
        **({"machine_shape": "NvidiaTeslaT4"} if gpu else {}),
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [f"{USER}/{s}" for s in sources],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return folder


def make(model, seed, data="hit", split="official", imgsz=640, epochs=None, opts=()):
    """epochs given = a fixed-length run (e.g. a smoke test); its slug gets an e<epochs> tag. opts: see RUN in hituav_train.py."""
    family = "rfdetr" if model.startswith("rfdetr") else "yolo"
    tag = [f"e{epochs}"] if epochs else []
    epochs = epochs or (EPOCHS[family] if data == "hit" else EPOCHS[family] * 2 // 3)  # ~3x more images per epoch with MONET
    if "lowcon" in opts and not tag:
        epochs //= 2  # twice the images per epoch: same number of training steps
    run = {"model": model, "seed": seed, "epochs": epochs, "data": data, "split": split, "imgsz": imgsz, "opts": sorted(opts)}
    code, n = re.subn(r"^RUN = \{.*$", f"RUN = {json.dumps(run)}", SRC.read_text(), flags=re.M)
    assert n == 1, "RUN line not found exactly once in hituav_train.py"
    parts = ["hituav" if data == "hit" else "thermal", model] + ([data] if data != "hit" else [])
    slug = "-".join(parts + ([split] if split != "official" else []) + ([str(imgsz)] if imgsz != 640 else []) + tag + sorted(opts) + [f"s{seed}"])
    folder = write_meta(HERE / slug, slug, "hituav_train.py", True, True,
                        ["thermal-extra-data"] if "monet" in data or "animalneg" in opts else [])
    (folder / "hituav_train.py").write_text(code)
    return folder


def make_eval(train_slug, gpu=False):
    """One notebook per trained model for its cross-domain prediction dumps; CPU by default, so it runs beside the GPU runs.
    gpu: for big models (RF-DETR-M at 960 px needs over 12 h on CPU, Kaggle's session limit)."""
    slug = f"eval-{train_slug}"
    return write_meta(HERE / slug, slug, "../../eval/thermal_eval.py", gpu, True, ["thermal-extra-data", train_slug])


def make_score(sources, slug="thermal-score"):
    """The CPU scorer, reading the dumps of the given training and eval notebooks."""
    return write_meta(HERE / slug, slug, "../../eval/score.py", False, False, sources)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg.startswith("eval:"):
            slug, *flag = arg.removeprefix("eval:").split("+")  # eval:<slug>[+gpu]
            assert flag in ([], ["gpu"]), flag
            print(make_eval(slug, gpu=flag == ["gpu"]))
        elif arg.startswith("thermal-score") and ":" in arg:  # thermal-score[-name]:a,b,... (score: = thermal-score:)
            slug, sources = arg.split(":", 1)
            print(make_score(sources.split(","), slug))
        elif arg.startswith("score:"):
            print(make_score(arg.removeprefix("score:").split(",")))
        else:
            # model:seed[:data[:split[:imgsz[:epochs]]]][+opt...], e.g. yolo26s:0:hit:date1+ignore+flipud
            spec, *opts = arg.split("+")
            assert set(opts) <= {"ignore", "flipud", "animalneg", "lowcon"}, opts
            model, seed, *rest = spec.split(":")
            print(make(model, int(seed), *rest[:2], *map(int, rest[2:]), opts=opts))
