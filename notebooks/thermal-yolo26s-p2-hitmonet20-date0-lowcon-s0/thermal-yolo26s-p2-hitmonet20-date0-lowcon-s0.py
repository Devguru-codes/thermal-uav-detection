"""HIT-UAV training run: fetch the official data, train one model, evaluate on the official test split.

One file for both families (Ultralytics YOLO and RF-DETR) so every run shares the same data prep.
Runs as a Kaggle script kernel (GPU + internet on); results land in /kaggle/working/runs.
kaggle/make_kernels.py copies this file into one kernel folder per run and rewrites the RUN line.
Local check of the data-prep logic, no GPU needed:  python hituav_train.py --selfcheck
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

RUN = {"model": "yolo26s-p2", "seed": 0, "epochs": 50, "data": "hitmonet20", "split": "date0", "imgsz": 640, "opts": ["lowcon"]}
# split: official | date0-2.  opts (reports/replication_review.md): "ignore" greys out DontCare regions in every split;
# "flipud" = YOLO augmentation for grey top-down frames (vertical flips; hue/saturation jitter off, a no-op on grey);
# "animalneg" adds BIRDSAI animal frames (no people) to train as hard negatives; score on birdsai_devB, not birdsai_dev;
# "lowcon" adds a low-contrast copy of every train image; halve the epochs to keep the number of training steps

REPO = "https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset.git"
COMMIT = "c5ce70a049d38036fe767b68692c3411ef04e900"  # pinned so reruns see the same labels
CLASSES = ["Person", "Car", "Bicycle", "OtherVehicle"]  # source class 4 (DontCare) is dropped
EXPECTED = {"train": 2029, "val": 290, "test": 579}  # official split
DONTCARE_TOTAL = 148  # DATA.md; only the COCO files have these boxes, the YOLO labels leave them out
# Date-disjoint folds from eval/analyze_hituav.py date_folds() (Kaggle run 30 Nov 2026, reports/data_analysis.md).
# Fold k: its 3 capture dates are the test set, VAL_DATE[k] is the validation set, all other dates train.
DATE_FOLDS = [["20201217", "20210121", "20210123"], ["20210114", "20210116", "20210119"], ["20210115", "20210118", "20210120"]]
VAL_DATE = ["20210116", "20210123", "20210123"]
IMGSZ = RUN.get("imgsz", 640)  # 640 = native width; RF-DETR needs a multiple of 32
assert IMGSZ % 32 == 0, IMGSZ
DATA = Path("/tmp/hituav")  # /tmp keeps the data out of saved outputs
OUT = Path("/kaggle/working/runs")
PINS = {"yolo": "ultralytics==8.4.221", "rfdetr": "rfdetr[train]==1.12.1"}  # 8.4.221 = what the YOLO26s baseline ran
LOWCON = (0.3, 0.8)  # contrast factor range; 0.54 (HIT-UAV) and 0.31 (MONET) give BIRDSAI dev's frame std
EXTRA = {}  # facts about this run's inputs, saved with the metrics (e.g. which MONET build was used)
DATES = {}  # HIT image file name -> capture date, filled in main(); clusters for the scorer's bootstrap


def git(*args):
    subprocess.run(["git", *args], check=True)


def fetch(dst, paths):
    """Sparse, shallow fetch of the pinned commit: only the folders we use, not the XML/rotated duplicates."""
    git("init", "-q", str(dst))
    git("-C", str(dst), "remote", "add", "origin", REPO)
    git("-C", str(dst), "sparse-checkout", "set", *paths)
    git("-C", str(dst), "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", COMMIT)
    git("-C", str(dst), "checkout", "-q", "FETCH_HEAD")


def image_dates(src):
    """Image file name -> capture date, from the COCO annotation files."""
    return {i["filename"]: i["date_captured"]
            for s in EXPECTED for i in json.load(open(src / "normal_json/annotations" / f"{s}.json"))["images"]}


def assign(src, split):
    """Map each source image (and its official split) to the split it lands in for this run."""
    imgs = [(img, s) for s in EXPECTED for img in sorted((src / "normal_json" / s).glob("*.jpg"))]
    if split == "official":
        return [(img, s, s) for img, s in imgs]
    k = int(split.removeprefix("date"))
    dates = image_dates(src)
    where = lambda d: "test" if d in DATE_FOLDS[k] else "val" if d == VAL_DATE[k] else "train"
    return [(img, s, where(dates[img.name])) for img, s in imgs]


def dontcare_boxes(src):
    """(official split, image file name) -> DontCare boxes [x, y, w, h] in pixels, read from the COCO files."""
    boxes = defaultdict(list)
    for s in EXPECTED:
        coco = json.load(open(src / "normal_json/annotations" / f"{s}.json"))
        dc = {c["id"] for c in coco["categories"] if re.sub("[^a-z]", "", c["name"].lower()) == "dontcare"}
        images = {i["id"]: i for i in coco["images"]}
        for a in coco["annotation"]:  # HIT-UAV's key (standard COCO says "annotations"); checked on Kaggle 1 Dec
            if a["category_id"] in dc:
                im, (x, y, w, h) = images[a["image_id"]], a["bbox"]
                # catches a non-[x, y, w, h] box format before any GPU time is spent
                assert w > 0 and h > 0 and x >= 0 and y >= 0 and x + w <= im["width"] + 1 and y + h <= im["height"] + 1, (im, a)
                boxes[s, im.get("filename") or im["file_name"]].append(a["bbox"])
    return boxes


def build_layout(src, out, split="official", grey_dontcare=False):
    """Copy images to out/images/<split> and labels, minus DontCare boxes, to out/labels/<split>.

    Images with no boxes keep an empty label file, so they stay in the split as background.
    Writes out/data.yaml, readable by both Ultralytics and RF-DETR. Returns the image count per split.
    grey_dontcare: paint DontCare boxes with the image median (as MONET's exclude regions), so they are neither
    objects nor background in training, and predictions there are rare in scoring.
    """
    counts = Counter()
    dontcare = dontcare_boxes(src) if grey_dontcare else {}
    for name in EXPECTED:
        (out / "images" / name).mkdir(parents=True, exist_ok=True)
        (out / "labels" / name).mkdir(parents=True, exist_ok=True)
    for img, source_split, dest in assign(src, split):
        lab = src / "yolo_labels" / source_split / f"{img.stem}.txt"
        lines = lab.read_text().splitlines() if lab.exists() else []
        if (source_split, img.name) in dontcare:
            grey_out(img, out / "images" / dest / img.name, dontcare[source_split, img.name])
            counts["dontcare_greyed"] += len(dontcare[source_split, img.name])
        else:
            shutil.copy2(img, out / "images" / dest / img.name)
        kept = [ln for ln in lines if ln.strip() and int(ln.split()[0]) < len(CLASSES)]
        (out / "labels" / dest / lab.name).write_text("".join(f"{ln}\n" for ln in kept))
        counts[dest] += 1
    counts = {k: v for k, v in counts.items() if k in EXPECTED or v}  # keep the per-split counts exact
    # no `path:` key: both libraries then resolve splits relative to this file's folder
    names = "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES))
    (out / "data.yaml").write_text(
        f"train: images/train\nval: images/val\ntest: images/test\nnc: {len(CLASSES)}\nnames:\n{names}"
    )
    return dict(counts)


def grey_out(src, dst, boxes):
    """Copy an image with the pixel boxes [x, y, w, h] painted with the image's median grey."""
    import numpy as np
    from PIL import Image

    im = Image.open(src)
    a = np.asarray(im).copy()
    h, w = a.shape[:2]
    fill = np.median(a.reshape(h * w, -1), axis=0).astype(a.dtype)
    for x, y, bw, bh in boxes:
        a[max(0, int(y)):int(np.ceil(y + bh)), max(0, int(x)):int(np.ceil(x + bw))] = fill
    Image.fromarray(a).save(dst, quality=95)


def add_monet(data_dir, input_root=Path("/kaggle/input"), stride=1):
    """Merge MONET train/val (from the thermal-extra-data notebook output) into the HIT-UAV layout.

    The HIT-UAV test split stays untouched, so official-split scores remain comparable.
    Returns counts added plus the prep notebook's stats.json, so each run records which MONET build it trained on.
    stride > 1 (data "hitmonet20"): every stride-th train frame (names sort by sequence, then frame) and no MONET val,
    so the mix is about 1:1 with HIT and checkpoint selection stays on HIT val (review run 4).
    """
    found = sorted(input_root.rglob("monet/data.yaml"))
    assert found, f"MONET not found under {input_root}: attach the thermal-extra-data notebook output"
    monet = found[0].parent
    stats = monet / "stats.json"
    added = {"prep_stats": json.loads(stats.read_text()) if stats.exists() else None}
    for split in ("train", "val") if stride == 1 else ("train",):
        imgs = sorted((monet / "images" / split).glob("*.jpg"))[::stride]
        for img in imgs:
            shutil.copy2(img, data_dir / "images" / split / img.name)
            shutil.copy2(monet / "labels" / split / f"{img.stem}.txt", data_dir / "labels" / split / f"{img.stem}.txt")
        added[split] = len(imgs)
    return added


def negative_sequences(persons_by_seq):
    """BIRDSAI TrainReal sequences given to training as animal hard negatives: every other sequence, in name order,
    among those with no person box. The rest stay in the dev set (birdsai_devB). Identical in hituav_train.py and score.py."""
    return set(sorted(s for s, n in persons_by_seq.items() if n == 0)[::2])


def add_animal_negatives(data_dir, input_root=Path("/kaggle/input"), stride=2):
    """Every stride-th animal frame of the negative BIRDSAI TrainReal sequences, added to train with an empty label."""
    found = sorted(input_root.rglob("birdsai_dev/data.yaml"))
    assert found, f"birdsai_dev not found under {input_root}: attach the thermal-extra-data notebook output"
    dev = found[0].parent
    persons, animal_frames = Counter(), defaultdict(list)
    for lab in sorted((dev / "labels/test").glob("*.txt")):
        seq = "_".join(lab.stem.split("_")[1:-1])  # birdsai_<seq>_<frame>, as sequence() in thermal_eval.py
        persons[seq] += sum(1 for ln in lab.read_text().splitlines() if ln.strip())
        animals = dev / "animals/test" / lab.name
        if animals.exists() and animals.read_text().strip():
            animal_frames[seq].append(lab.stem)
    neg = negative_sequences(persons)
    picked = [s for seq in sorted(neg) for s in animal_frames[seq]][::stride]
    assert picked, f"no animal frames in negative sequences {sorted(neg)}"
    for stem in picked:
        shutil.copy2(dev / "images/test" / f"{stem}.jpg", data_dir / "images/train" / f"{stem}.jpg")
        (data_dir / "labels/train" / f"{stem}.txt").write_text("")
    return {"sequences": sorted(neg), "frames": len(picked), "dev_sequences": len(persons) - len(neg)}


def add_low_contrast(data_dir, seed):
    """A copy of every train image with its contrast cut by a random LOWCON factor around the image mean, same labels."""
    import numpy as np
    from PIL import Image

    rng, imgs = np.random.default_rng(seed), sorted((data_dir / "images/train").glob("*.jpg"))
    for img in imgs:
        a = np.asarray(Image.open(img), dtype=np.float32)
        a = a.mean() + (a - a.mean()) * rng.uniform(*LOWCON)
        Image.fromarray(a.round().astype(np.uint8)).save(img.with_name(f"{img.stem}_lowcon.jpg"), quality=95)
        shutil.copy2(data_dir / "labels/train" / f"{img.stem}.txt", data_dir / "labels/train" / f"{img.stem}_lowcon.txt")
    return {"frames": len(imgs), "factor": LOWCON}


def run_name():
    tag = "" if RUN.get("data", "hit") == "hit" else f"_{RUN['data']}"
    split = "" if RUN.get("split", "official") == "official" else f"_{RUN['split']}"
    size = "" if IMGSZ == 640 else f"_{IMGSZ}"
    opts = "".join(f"_{o}" for o in sorted(RUN.get("opts", [])))
    return f"{RUN['model']}{tag}{split}{size}{opts}_s{RUN['seed']}"


def save(result):
    result.update(RUN, imgsz=IMGSZ, data_commit=COMMIT, **EXTRA)
    (OUT / f"{run_name()}_test_metrics.json").write_text(json.dumps(result, indent=2, default=float))
    print(json.dumps(result, indent=2, default=float))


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


def dump_hit(model, family):
    """HIT val and test predictions of this run, for the shared scorer (eval/score.py). Cluster = capture date."""
    for split in ("val", "test"):
        d = dump_set(model, family, DATA / "images" / split, DATA / "labels" / split,
                     cluster=lambda stem: DATES.get(f"{stem}.jpg", "unknown"))
        d["images"] = {k: v for k, v in d["images"].items() if not k.startswith("monet_")}  # add_monet merged MONET val here
        d["run"], d["set"] = run_name(), f"hit_{split}"
        (OUT / f"{run_name()}_preds_hit_{split}.json").write_text(json.dumps(d))


def train_yolo(n_gpu):
    import ultralytics
    from ultralytics import YOLO

    m = RUN["model"]  # "-p2": stride-4 head built from the yaml; it has no checkpoint, so load the matching base weights
    model = YOLO(f"{m}.yaml").load(f"{m.removesuffix('-p2')}.pt") if m.endswith("-p2") else YOLO(f"{m}.pt")
    big = IMGSZ > 960  # 2x T4 (16 GB each) and 29 GB RAM: halve the batch and skip the RAM image cache
    model.train(
        data=str(DATA / "data.yaml"), imgsz=IMGSZ, epochs=RUN["epochs"], patience=50, batch=16 if big else 32,
        seed=RUN["seed"], deterministic=True, cache=False if big else "ram", device=list(range(n_gpu)) if n_gpu > 1 else 0,
        project=str(OUT), name=run_name(), exist_ok=True,
        **(dict(flipud=0.5, hsv_h=0.0, hsv_s=0.0) if "flipud" in RUN.get("opts", []) else {}),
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
    dump_hit(YOLO(OUT / run_name() / "weights" / "best.pt"), "yolo")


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
    dump_hit(model, "rfdetr")


def selfcheck():
    with tempfile.TemporaryDirectory() as t:
        src, out = Path(t) / "src", Path(t) / "out"
        for split in EXPECTED:
            (src / "normal_json" / split).mkdir(parents=True)
            (src / "yolo_labels" / split).mkdir(parents=True)
            (src / "normal_json" / split / "a.jpg").write_bytes(b"x")
            (src / "normal_json" / split / "b.jpg").write_bytes(b"x")  # no label file: background image
            (src / "yolo_labels" / split / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n4 0.2 0.2 0.1 0.1\n3 0.7 0.7 0.1 0.1\n\n")
        (src / "normal_json/annotations").mkdir()
        for s in EXPECTED:  # a.jpg dated in fold 0 (test) with one DontCare box, b.jpg on fold 0's val date
            (src / "normal_json/annotations" / f"{s}.json").write_text(json.dumps({
                "images": [{"id": 1, "filename": "a.jpg", "width": 100, "height": 100, "date_captured": DATE_FOLDS[0][0]},
                           {"id": 2, "filename": "b.jpg", "width": 100, "height": 100, "date_captured": VAL_DATE[0]}],
                "categories": [{"id": 0, "name": "Person"}, {"id": 4, "name": "DontCare"}],
                "annotation": [{"image_id": 1, "category_id": 0, "bbox": [45, 45, 10, 10]},
                                {"image_id": 1, "category_id": 4, "bbox": [15, 15, 10, 10]}]}))
        counts = build_layout(src, out)
        assert counts == {s: 2 for s in EXPECTED}, counts
        from PIL import Image

        for s in EXPECTED:  # a real image for the grey-out path: white with a black DontCare patch at (0.2, 0.2)
            im = Image.new("L", (100, 100), 255)
            im.paste(0, (15, 15, 25, 25))
            im.save(src / "normal_json" / s / "a.jpg")
        grey = build_layout(src, Path(t) / "grey", grey_dontcare=True)
        assert grey == {**{s: 2 for s in EXPECTED}, "dontcare_greyed": 3}, grey
        g = Image.open(Path(t) / "grey/images/train/a.jpg")
        assert g.getpixel((20, 20)) > 200 and g.getpixel((50, 50)) > 200, "DontCare patch not greyed to the median"
        assert (Path(t) / "grey/labels/train/a.txt").read_text() == "0 0.5 0.5 0.1 0.1\n3 0.7 0.7 0.1 0.1\n"
        dated = assign(src, "date0")
        assert {(img.name, dest) for img, _, dest in dated} == {("a.jpg", "test"), ("b.jpg", "val")}, dated
        assert all(VAL_DATE[k] not in DATE_FOLDS[k] for k in range(3))
        # dump_set with a stand-in RF-DETR model: one prediction per image, flags and animals read alongside

        class _Arr(list):
            def tolist(self):
                return list(self)

        class _Det:
            xyxy, class_id, confidence = _Arr([[10.0, 5.0, 30.0, 25.0]]), _Arr([0]), _Arr([0.9])

        class _Model:
            def predict(self, path, threshold):
                return _Det()

        d = Path(t) / "dump"
        for sub in ("img", "lab", "flags", "animals"):
            (d / sub).mkdir(parents=True)
        Image.new("L", (100, 50)).save(d / "img/f1.jpg")
        (d / "lab/f1.txt").write_text("0 0.5 0.5 0.2 0.2\n")
        (d / "flags/f1.txt").write_text("0 1\n")
        (d / "animals/f1.txt").write_text("0 0.1 0.1 0.2 0.2\n")
        dumped = dump_set(_Model(), "rfdetr", d / "img", d / "lab", lambda s: "c1", d / "flags", d / "animals")
        im = dumped["images"]["f1"]
        assert im["w"] == 100 and im["h"] == 50 and im["cluster"] == "c1", im
        assert im["pred"] == [[0, 0.1, 0.1, 0.3, 0.5, 0.9]], im["pred"]
        assert [round(v, 6) for v in im["gt"][0]] == [0, 0.4, 0.4, 0.6, 0.6, 1], im["gt"]  # noisy -> ignore flag 1
        assert len(im["animals"]) == 1
        assert sorted(d for f in DATE_FOLDS for d in f) == sorted(set(d for f in DATE_FOLDS for d in f))  # no date twice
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
        assert add_monet(out, Path(t) / "input") == {"prep_stats": None, "train": 1, "val": 1}
        (inp / "stats.json").write_text('{"train_images": 1}')
        assert add_monet(out, Path(t) / "input")["prep_stats"] == {"train_images": 1}
        assert (out / "labels/train/monet_x.txt").read_text() == "1 0.5 0.5 0.1 0.1\n"
        assert not (out / "images/test/monet_x.jpg").exists()
        for i in range(3):  # stride 2 over monet_a0..a2 + monet_x: a0, a2 taken; no val
            (inp / "images/train" / f"monet_a{i}.jpg").write_bytes(b"x")
            (inp / "labels/train" / f"monet_a{i}.txt").write_text("")
        thin = Path(t) / "thin"
        for s in EXPECTED:
            (thin / "images" / s).mkdir(parents=True)
            (thin / "labels" / s).mkdir(parents=True)
        assert {k: v for k, v in add_monet(thin, Path(t) / "input", stride=2).items() if k != "prep_stats"} == {"train": 2}
        assert sorted(f.name for f in (thin / "images/train").iterdir()) == ["monet_a0.jpg", "monet_a2.jpg"]
        bd = Path(t) / "input" / "notebooks" / "u" / "thermal-extra-data" / "birdsai_dev"
        for sub in ("images/test", "labels/test", "animals/test"):
            (bd / sub).mkdir(parents=True)
        (bd / "data.yaml").write_text("")
        for stem, person, animal in [("birdsai_s1_000000", 1, 0), ("birdsai_s1_000010", 0, 1), ("birdsai_s2_000000", 0, 1),
                                     ("birdsai_s2_000010", 0, 1), ("birdsai_s2_000020", 0, 0), ("birdsai_s3_000000", 0, 1)]:
            (bd / "images/test" / f"{stem}.jpg").write_bytes(b"x")
            (bd / "labels/test" / f"{stem}.txt").write_text("0 0.5 0.5 0.1 0.1\n" if person else "")
            (bd / "animals/test" / f"{stem}.txt").write_text("0 0.2 0.2 0.1 0.1\n" if animal else "")
        assert negative_sequences({"s1": 1, "s2": 0, "s3": 0}) == {"s2"}
        neg = add_animal_negatives(thin, Path(t) / "input", stride=1)
        assert neg == {"sequences": ["s2"], "frames": 2, "dev_sequences": 2}, neg
        assert (thin / "labels/train/birdsai_s2_000010.txt").read_text() == ""
        assert not (thin / "images/train/birdsai_s2_000020.jpg").exists() and not (thin / "images/train/birdsai_s3_000000.jpg").exists()
        import numpy as np

        low = Path(t) / "low"
        for sub in ("images/train", "labels/train"):
            (low / sub).mkdir(parents=True)
        Image.fromarray(np.tile(np.array([[60, 180]], np.uint8).repeat(16, 1), (32, 1))).save(low / "images/train/a.jpg")
        (low / "labels/train/a.txt").write_text("0 0.5 0.5 0.1 0.1\n")
        assert add_low_contrast(low, 0)["frames"] == 1
        a, b = (np.asarray(Image.open(low / f"images/train/{n}.jpg"), dtype=float) for n in ("a", "a_lowcon"))
        assert LOWCON[0] - 0.03 < b.std() / a.std() < LOWCON[1] + 0.03 and abs(b.mean() - a.mean()) < 2, (a.std(), b.std())
        assert (low / "labels/train/a_lowcon.txt").read_text() == (low / "labels/train/a.txt").read_text()
    print("selfcheck ok")


def check_copies():
    """Kaggle uploads one file per notebook, so a few constants are copied. Fail if any copy drifts (local only)."""
    here = Path(__file__).resolve().parents[1]
    analysis = (here / "eval/analyze_hituav.py").read_text()
    prep = (here / "kaggle/thermal-extra-data/prep_extra_data.py").read_text()
    evals = (here / "eval/thermal_eval.py").read_text()
    score = (here / "eval/score.py").read_text()
    this = (here / "train/hituav_train.py").read_text()
    classes = f"CLASSES = {CLASSES!r}".replace("'", '"')
    assert f'COMMIT = "{COMMIT}"' in analysis and f'REPO = "{REPO}"' in analysis, "analysis data pin differs"
    assert classes in analysis, "analysis class list differs"
    assert classes in score, "scorer class list differs"
    assert "".join(f"  {i}: {n}\\n" for i, n in enumerate(CLASSES)) in prep, "prep class list differs"
    assert all(pin in evals for pin in PINS.values()), "eval library pins differ"
    src = lambda fn, text: re.search(rf"^def {fn}\(.*?(?=^def |\Z)", text, re.S | re.M).group(0)
    for fn in ("read_boxes", "dump_set"):  # the prediction dump must be byte-identical in training and eval
        assert src(fn, this) == src(fn, evals), f"{fn} differs between hituav_train.py and thermal_eval.py"
    assert src("negative_sequences", this) == src("negative_sequences", score), "negative_sequences differs in score.py"
    print("copies ok")


def main():
    selfcheck()  # cheap, temp files only: stops a broken data layout before it costs a GPU slot
    if os.environ.get("LOCAL_RANK") is not None:  # we are a torchrun worker: data is ready, just train
        import torch

        train_rfdetr(torch.cuda.device_count())
        return

    family = "rfdetr" if RUN["model"].startswith("rfdetr") else "yolo"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", PINS[family]], check=True)
    fetch(Path("/tmp/hituav_src"), ["normal_json/train", "normal_json/val", "normal_json/test",
                                    "normal_json/annotations", "yolo_labels"])
    split = RUN.get("split", "official")
    counts = build_layout(Path("/tmp/hituav_src"), DATA, split, grey_dontcare="ignore" in RUN.get("opts", []))
    EXTRA["dontcare_greyed"] = counts.pop("dontcare_greyed", 0)
    if "ignore" in RUN.get("opts", []):  # the first version greyed nothing: the YOLO labels have no DontCare lines
        assert EXTRA["dontcare_greyed"] == DONTCARE_TOTAL, EXTRA["dontcare_greyed"]
    if split == "official":
        assert counts == EXPECTED, f"split sizes {counts} != official {EXPECTED}"
    else:
        assert sum(counts.values()) == sum(EXPECTED.values()) and min(counts.values()) > 0, counts
    EXTRA["split_counts"] = counts
    DATES.update(image_dates(Path("/tmp/hituav_src")))
    if "monet" in RUN.get("data", "hit"):
        EXTRA["monet"] = add_monet(DATA, stride=int(RUN["data"].removeprefix("hitmonet") or 1))
        print("MONET added:", EXTRA["monet"])
    if "animalneg" in RUN.get("opts", []):
        EXTRA["animal_negatives"] = add_animal_negatives(DATA)
        print("animal negatives added:", EXTRA["animal_negatives"])
    if "lowcon" in RUN.get("opts", []):  # last, so it copies every image added above
        EXTRA["low_contrast"] = add_low_contrast(DATA, RUN["seed"])
        print("low-contrast copies added:", EXTRA["low_contrast"])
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
        check_copies()
    else:
        main()
