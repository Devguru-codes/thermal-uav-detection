"""Kaggle notebook: why does every model fail on BIRDSAI people? Uses BIRDSAI dev only; TestReal is never opened.

Inputs (kernel_sources): thermal-extra-data (images), and for each model in RUNS its training notebook (weights,
<run>_preds_hit_test.json) and eval notebook (<run>_preds_monet_test.json, <run>_preds_birdsai_dev.json).
HIT-UAV images are fetched from GitHub at the pinned commit. BIRDSAI scores use animal-free frames only: every
dev person is in one, and animals are a separate, known problem.

1. people   no model: size, shape and contrast of labelled people, and how well each label fits the warm blob in it
2. boxes    saved predictions near each person: size ratio and offset to the label; AP when only the place counts,
            and when predicted boxes are resized by one constant (an oracle: the constant comes from the same data)
3. inputs   new predictions with changed input (contrast matched to HIT-UAV, background removed, blurred, 2x zoom)
Writes study.json, study.md, people.png (green = label, yellow = warm blob, red = best prediction).
BOXES_ONLY = True runs part 2 alone, on the saved predictions of any RUNS (CPU, no weights needed).
Self-check (offline):  python birdsai_study.py --selfcheck
"""
import json
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

INPUT, OUT = Path("/kaggle/input"), Path("/kaggle/working")
HIT_DIR = Path("/tmp/hituav")
REPO = "https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset.git"
COMMIT = "c5ce70a049d38036fe767b68692c3411ef04e900"
RUNS = ["yolo26s-p2_hitmonet20_date0_lowcon_s0", *(f"yolo26s-p2_hitmonet20_date0_s{i}" for i in range(3))]
BOXES_ONLY = True
SETS = ["hit_test", "monet_test", "birdsai_dev"]
VARIANTS = ["plain", "match", "flat", "blur", "zoom2", "zoom2+match", "zoom2+flat"]
CLASSES = ["Person", "Car", "Bicycle", "OtherVehicle"]
PERSON, MAX_DETS = 0, 100
LOW = 0.05  # a prediction at or above this score counts as "the model saw something"
HIT_MEAN, HIT_STD = 0.50, 0.15  # HIT-UAV frame statistics (reports/data_analysis/stats.json)
BOX_COLS = ["run", "data", "frames", "AP50", "AP25", "AP_centre", "AP50_resized", "good box", "seen, box off",
            "called another class", "nothing there", "pred_w", "pred_h", "pred_dx", "pred_dy", "pred_iou", "pred_score"]
COPIED = ("iou", "prepare", "match_image", "ap_from", "px_size")


# ---- copied unchanged from eval/score.py (selfcheck compares them when score.py is next to this file) ----
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-12)


def prepare(images, remap=None):
    """Top MAX_DETS predictions per image, optional class remap (e.g. the vehicle view)."""
    out = {}
    for stem, im in images.items():
        # RF-DETR can return its extra "no class" slot (id = len(CLASSES)) on low-score boxes; drop it
        pred = sorted((p for p in im["pred"] if p[0] < len(CLASSES)), key=lambda p: -p[5])[:MAX_DETS]
        gt = im["gt"]
        if remap:
            pred = [[remap[p[0]], *p[1:]] for p in pred]
            gt = [[remap[g[0]], *g[1:]] for g in gt]
        out[stem] = {**im, "pred": pred, "gt": gt}
    return out


def match_image(pred, gt, cls, thr, min_score=0.0):
    """Greedy matching for one image and class, highest score first.

    Returns [(score, is_tp)] for kept detections and the set of matched ground-truth indices. A detection matched
    to an ignore box is dropped (neither true nor false positive).
    """
    dets = sorted((p for p in pred if p[0] == cls and p[5] >= min_score), key=lambda p: -p[5])
    cand = [(j, g) for j, g in enumerate(gt) if g[0] == cls]
    taken, out = set(), []
    for p in dets:
        best, bj = thr, None
        for j, g in cand:
            if j not in taken:
                o = iou(p[1:5], g[1:5])
                if o >= best:
                    best, bj = o, j
        if bj is None:
            out.append((p[5], 0))
        else:
            taken.add(bj)
            if not gt[bj][5]:
                out.append((p[5], 1))
    return out, taken


def ap_from(scores, tps, npos):
    """COCO 101-point interpolated AP from detection scores, true-positive flags and the number of positives."""
    if npos == 0:
        return None
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-np.asarray(scores), kind="stable")
    tp = np.asarray(tps, dtype=float)[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec, prec = ctp / npos, ctp / np.maximum(ctp + cfp, 1e-12)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    idx = np.searchsorted(rec, np.linspace(0, 1, 101), side="left")
    return float(np.mean([prec[i] if i < len(prec) else 0.0 for i in idx]))


def px_size(g, im):
    return ((g[3] - g[1]) * im["w"] * (g[4] - g[2]) * im["h"]) ** 0.5


# ---- 1. people: labels against pixels ----
def person_stats(a, box):
    """Contrast of one label (pixel box) and its fit to the warm blob in it. a: grey float array. None if too small
    or at the frame edge. The blob is the connected region brighter than halfway between the surroundings' median
    and the label's 95th percentile that holds the label's brightest pixel."""
    from scipy.ndimage import label

    x0, y0, x1, y1 = (int(round(v)) for v in box)
    w, h = x1 - x0, y1 - y0
    X0, Y0, X1, Y1 = x0 - w, y0 - h, x1 + w, y1 + h
    if w < 3 or h < 3 or X0 < 0 or Y0 < 0 or X1 > a.shape[1] or Y1 > a.shape[0]:
        return None
    win = a[Y0:Y1, X0:X1]
    inner = win[h:2 * h, w:2 * w]
    ring = np.ones(win.shape, bool)
    ring[h:2 * h, w:2 * w] = False
    bg, sd, hot = np.median(win[ring]), win[ring].std() + 1.0, np.percentile(inner, 95)
    out = {"w": w, "h": h, "contrast": float(hot - bg), "snr": float((hot - bg) / sd),
           "cold": float(bg - np.percentile(inner, 5)) > float(hot - bg)}
    if hot - bg < 5:  # no warm blob to speak of (5 of 255 grey levels)
        return out
    lab, _ = label(win > (bg + hot) / 2)
    py, px = np.unravel_index(np.argmax(inner), inner.shape)
    ys, xs = np.nonzero(lab == lab[py + h, px + w])
    b = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
    out.update(blob_w=float((b[2] - b[0]) / w), blob_h=float((b[3] - b[1]) / h),
               blob_dx=float(((b[0] + b[2]) / 2 - 1.5 * w) / w), blob_dy=float(((b[1] + b[3]) / 2 - 1.5 * h) / h),
               blob_iou=float(iou(b, [w, h, 2 * w, 2 * h])), blob=[int(b[0] + X0), int(b[1] + Y0), int(b[2] + X0), int(b[3] + Y0)])
    return out


def med(rows, k):
    v = [r[k] for r in rows if r.get(k) is not None]
    return round(float(np.median(v)), 3) if v else None


def summarise_people(rows):
    blobs = [r for r in rows if "blob_iou" in r]
    return {"people": len(rows), "median_w": med(rows, "w"), "median_h": med(rows, "h"),
            "median_contrast": med(rows, "contrast"), "median_snr": med(rows, "snr"),
            "share_contrast_under_20": round(float(np.mean([r["contrast"] < 20 for r in rows])), 3) if rows else None,
            "share_colder_than_surroundings": round(float(np.mean([r["cold"] for r in rows])), 3) if rows else None,
            **{k: med(blobs, k) for k in ("blob_w", "blob_h", "blob_dx", "blob_dy", "blob_iou")},
            "share_blob_iou_50": round(float(np.mean([r["blob_iou"] >= 0.5 for r in blobs])), 3) if blobs else None}


# ---- 2. boxes: predictions against labels ----
def scale(p, sx, sy):
    """Prediction row with its box resized about its centre."""
    cx, cy, w, h = (p[1] + p[3]) / 2, (p[2] + p[4]) / 2, (p[3] - p[1]) * sx, (p[4] - p[2]) * sy
    return [p[0], cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, p[5]]


def match_centre(pred, gt):
    """Like match_image for Person, but a detection matches a label when its centre lies inside it (nearest first)."""
    taken, out = set(), []
    for p in sorted((p for p in pred if p[0] == PERSON), key=lambda p: -p[5]):
        cx, cy = (p[1] + p[3]) / 2, (p[2] + p[4]) / 2
        c = [(abs(cx - (g[1] + g[3]) / 2) + abs(cy - (g[2] + g[4]) / 2), j) for j, g in enumerate(gt)
             if g[0] == PERSON and j not in taken and g[1] <= cx <= g[3] and g[2] <= cy <= g[4]]
        if not c:
            out.append((p[5], 0))
        else:
            j = min(c)[1]
            taken.add(j)
            if not gt[j][5]:
                out.append((p[5], 1))
    return out


def person_ap(images, how=0.5, sx=1.0, sy=1.0):
    dets, npos = [], 0
    for im in images.values():
        pred = [scale(p, sx, sy) for p in im["pred"]] if (sx, sy) != (1.0, 1.0) else im["pred"]
        dets += match_centre(pred, im["gt"]) if how == "centre" else match_image(pred, im["gt"], PERSON, how)[0]
        npos += sum(g[0] == PERSON and not g[5] for g in im["gt"])
    return ap_from([d[0] for d in dets], [d[1] for d in dets], npos)


def best_on(im, g):
    """The highest-scoring Person prediction (score >= LOW) centred within one label size of the label's centre."""
    w, h, cx, cy = g[3] - g[1], g[4] - g[2], (g[1] + g[3]) / 2, (g[2] + g[4]) / 2
    near = [p for p in im["pred"] if p[0] == PERSON and p[5] >= LOW and
            abs((p[1] + p[3]) / 2 - cx) <= w and abs((p[2] + p[4]) / 2 - cy) <= h]
    return max(near, key=lambda p: p[5], default=None)


def fates(images):
    """What happened to each labelled person, and the shape of the best prediction near it."""
    out, rows = defaultdict(int), []
    for im in images.values():
        for g in im["gt"]:
            if g[0] != PERSON or g[5]:
                continue
            p = best_on(im, g)
            o = iou(p[1:5], g[1:5]) if p else 0.0
            if p:
                w, h = g[3] - g[1], g[4] - g[2]
                rows.append({"w": (p[3] - p[1]) / w, "h": (p[4] - p[2]) / h, "iou": o, "score": p[5],
                             "dx": ((p[1] + p[3]) - (g[1] + g[3])) / 2 / w, "dy": ((p[2] + p[4]) - (g[2] + g[4])) / 2 / h})
            other = any(q[0] != PERSON and q[5] >= LOW and iou(q[1:5], g[1:5]) >= 0.25 for q in im["pred"])
            out["good box" if o >= 0.5 else "seen, box off" if p else "called another class" if other else "nothing there"] += 1
    n = max(sum(out.values()), 1)
    return {**{k: round(out[k] / n, 3) for k in ("good box", "seen, box off", "called another class", "nothing there")},
            **{f"pred_{k}": med(rows, k) for k in ("w", "h", "dx", "dy", "iou", "score")}}


def scores(images):
    f = fates(images)
    sx, sy = (1 / f["pred_w"], 1 / f["pred_h"]) if f["pred_w"] and f["pred_h"] else (1.0, 1.0)
    r = lambda v: None if v is None else round(v, 4)
    return {"frames": len(images), "AP50": r(person_ap(images)), "AP25": r(person_ap(images, 0.25)),
            "AP_centre": r(person_ap(images, "centre")), "AP50_resized": r(person_ap(images, 0.5, sx, sy)), **f}


# ---- 3. inputs ----
def change(a, variant):
    """Grey uint8 frame -> changed frame. match: HIT-UAV's mean and std. flat: slow background removed, then match."""
    from scipy.ndimage import gaussian_filter

    f = a.astype(np.float32)
    if variant == "blur":
        return gaussian_filter(f, 1.0).round().astype(np.uint8)
    if variant == "flat":
        f = f - gaussian_filter(f, 20.0)
    if variant in ("flat", "match"):
        f = ((f - f.mean()) / max(f.std(), 1.0) * HIT_STD + HIT_MEAN) * 255
    return np.clip(f, 0, 255).round().astype(np.uint8)


def tiles(w, h):
    """Four windows of 60% of each side (20% overlap)."""
    tw, th = round(w * 0.6), round(h * 0.6)
    return [(x, y, x + tw, y + th) for y in (0, h - th) for x in (0, w - tw)]


def nms(pred, thr=0.6):
    keep = []
    for p in sorted(pred, key=lambda p: -p[5]):
        if all(q[0] != p[0] or iou(p[1:5], q[1:5]) < thr for q in keep):
            keep.append(p)
    return keep


def predictor(weights):
    """-> function(list of grey frames) -> per frame [[class, x0, y0, x1, y1 (0-1), score]]."""
    if weights.name == "best.pt":
        from ultralytics import YOLO

        m = YOLO(weights)

        def run(frames):
            rs = m.predict([np.repeat(f[..., None], 3, 2) for f in frames], imgsz=640, conf=0.001, max_det=300, verbose=False)
            return [[[int(c), *b, float(s)] for b, c, s in zip(r.boxes.xyxyn.tolist(), r.boxes.cls.tolist(),
                                                              r.boxes.conf.tolist())] for r in rs]
        return run
    from rfdetr import RFDETR

    m = RFDETR.from_checkpoint(str(weights), trust_checkpoint=True)  # our own file

    def run(frames):
        out = []
        for f in frames:
            d = m.predict(Image.fromarray(f).convert("RGB"), threshold=0.001)
            wh = np.array([f.shape[1], f.shape[0]] * 2)
            out.append([[int(c), *(b / wh).tolist(), float(s)] for b, c, s in zip(d.xyxy, d.class_id, d.confidence)])
        return out
    return run


def predict_set(run, images, paths, variant):
    """images with their predictions replaced by new ones on the changed input."""
    zoom, _, tone = variant.partition("+") if variant.startswith("zoom2") else ("", "", variant)
    out, items = {}, list(images.items())
    for i in range(0, len(items), 16):
        frames, where = [], []
        for stem, im in items[i:i + 16]:
            a = change(np.asarray(Image.open(paths[stem]).convert("L")), tone)
            H, W = a.shape
            for t in tiles(W, H) if zoom else [(0, 0, W, H)]:
                frames.append(a[t[1]:t[3], t[0]:t[2]])
                where.append((stem, t, W, H))
        got = defaultdict(list)
        for (stem, (x0, y0, x1, y1), W, H), ps in zip(where, run(frames)):
            tw, th = (x1 - x0) / W, (y1 - y0) / H
            got[stem] += [[p[0], x0 / W + p[1] * tw, y0 / H + p[2] * th, x0 / W + p[3] * tw, y0 / H + p[4] * th, p[5]] for p in ps]
        for stem, im in items[i:i + 16]:
            out[stem] = {**im, "pred": nms(got[stem]) if zoom else got[stem]}
    return prepare(out)


# ---- Kaggle ----
def git(*args):
    subprocess.run(["git", *args], check=True)


def hit_paths():
    git("init", "-q", str(HIT_DIR))
    git("-C", str(HIT_DIR), "remote", "add", "origin", REPO)
    git("-C", str(HIT_DIR), "sparse-checkout", "set", "normal_json")
    git("-C", str(HIT_DIR), "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", COMMIT)
    git("-C", str(HIT_DIR), "checkout", "-q", "FETCH_HEAD")
    return {p.stem: p for p in HIT_DIR.rglob("*.jpg")}


def load(run, name):
    d = json.loads(next(INPUT.rglob(f"{run}_preds_{name}.json")).read_text())
    images = prepare(d["images"])
    return {k: v for k, v in images.items() if not v["animals"]}  # HIT-UAV and MONET have no animal lists


def sheet(rows, paths, path, cols=12, side=150):
    """rows: [(title, [(stem, im, gt, stats)])]. One strip of person crops per row."""
    img = Image.new("RGB", (cols * side, len(rows) * (side + 16)))
    for r, (title, items) in enumerate(rows):
        ImageDraw.Draw(img).text((4, r * (side + 16) + 2), title, fill=(255, 255, 255))
        for c, (stem, im, g, st) in enumerate(items[:cols]):
            pic = Image.open(paths[stem]).convert("L")
            W, H = pic.size
            cx, cy = (g[1] + g[3]) / 2 * W, (g[2] + g[4]) / 2 * H
            half = max(24, 1.5 * max((g[3] - g[1]) * W, (g[4] - g[2]) * H))
            k = side / (2 * half)
            crop = pic.crop((round(cx - half), round(cy - half), round(cx + half), round(cy + half))).resize((side, side)).convert("RGB")
            d = ImageDraw.Draw(crop)

            def rect(b, col):
                d.rectangle([(b[0] - cx + half) * k, (b[1] - cy + half) * k, (b[2] - cx + half) * k, (b[3] - cy + half) * k], outline=col)

            if st and "blob" in st:
                rect(st["blob"], (255, 220, 0))
            p = best_on(im, g)
            if p:
                rect([p[1] * W, p[2] * H, p[3] * W, p[4] * H], (255, 40, 40))
            rect([g[1] * W, g[2] * H, g[3] * W, g[4] * H], (0, 230, 0))
            img.paste(crop, (c * side, r * (side + 16) + 16))
    img.save(path)


def md_table(rows, cols):
    f = lambda v: "-" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)
    return ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + \
           ["| " + " | ".join(f(r.get(c)) for c in cols) + " |" for r in rows] + [""]


def main():
    t0, res, md = time.time(), {}, ["# Why BIRDSAI people are missed: tables", ""]
    data = {r: {s: load(r, s) for s in SETS} for r in RUNS}
    dev0 = data[RUNS[0]]["birdsai_dev"]
    seqs = sorted({im["cluster"] for im in dev0.values() if any(g[0] == PERSON and not g[5] for g in im["gt"])})

    def report(title, rows, cols):
        res[title] = rows
        md.extend([f"## {title}", "", *md_table(rows, cols)])
        (OUT / "study.json").write_text(json.dumps(res, indent=1, default=float))
        (OUT / "study.md").write_text("\n".join(md))
        print("\n".join(md[-len(rows) - 5:]), f"\n{(time.time() - t0) / 60:.0f} min", flush=True)

    def boxes():
        report("2. Saved predictions against labels", [{"run": r, "data": s, **scores(data[r][s])} for r in RUNS for s in SETS] +
               [{"run": r, "data": f"birdsai {q}", **scores({k: v for k, v in data[r]["birdsai_dev"].items() if v["cluster"] == q})}
                for r in RUNS for q in seqs], BOX_COLS)

    if BOXES_ONLY:
        boxes()
        return
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.221", "rfdetr[train]==1.12.1"], check=True)
    dev = next(INPUT.rglob("birdsai_dev/data.yaml")).parent
    monet = next(INPUT.rglob("monet/data.yaml")).parent
    paths = {"hit_test": hit_paths(), "monet_test": {p.stem: p for p in (monet / "images/test").glob("*.jpg")},
             "birdsai_dev": {p.stem: p for p in (dev / "images/test").glob("*.jpg")}}
    people, strips, all_paths = {}, [], {}
    for s in SETS:
        all_paths.update(paths[s])
        rows = []
        for stem, im in data[RUNS[0]][s].items():
            gts = [g for g in im["gt"] if g[0] == PERSON and not g[5]]
            if gts:
                a = np.asarray(Image.open(paths[s][stem]).convert("L"), dtype=np.float32)
                for g in gts:
                    st = person_stats(a, [g[1] * im["w"], g[2] * im["h"], g[3] * im["w"], g[4] * im["h"]])
                    rows.append((stem, im, g, st))
        people[s] = rows
        pick = np.random.default_rng(0).permutation(len(rows))[:12]
        strips.append((s, [rows[i] for i in pick]))
    strips += [(f"birdsai_dev {q}", [r for r in people["birdsai_dev"] if r[1]["cluster"] == q][::max(1, sum(
        r[1]["cluster"] == q for r in people["birdsai_dev"]) // 12)]) for q in seqs]
    sheet(strips, all_paths, OUT / "people.png")
    cols = ["data", "people", "median_w", "median_h", "median_contrast", "median_snr", "share_contrast_under_20",
            "share_colder_than_surroundings", "blob_w", "blob_h", "blob_dx", "blob_dy", "blob_iou", "share_blob_iou_50"]
    report("1. Labelled people (no model)", [{"data": s, **summarise_people([r[3] for r in people[s] if r[3]])} for s in SETS] +
           [{"data": f"birdsai {q}", **summarise_people([r[3] for r in people["birdsai_dev"] if r[3] and r[1]["cluster"] == q])}
            for q in seqs], cols)

    boxes()

    rows = []
    for r in RUNS:
        w = [p for p in [*INPUT.rglob("weights/best.pt"), *INPUT.rglob("checkpoint_best_total.pth")] if r in str(p)]
        assert len(w) == 1, (r, w)
        run = predictor(w[0])
        for v in VARIANTS:
            for s in ("birdsai_dev", "monet_test"):
                rows.append({"run": r, "input": v, "data": s, **scores(predict_set(run, data[r][s], paths[s], v))})
                print(rows[-1], f"{(time.time() - t0) / 60:.0f} min", flush=True)
            res["3 (partial)"] = rows
            (OUT / "study.json").write_text(json.dumps(res, indent=1, default=float))
    res.pop("3 (partial)")
    report("3. Changed inputs", rows, ["run", "input", *BOX_COLS[1:]])


def selfcheck():
    # a warm 6x12 person in a label twice as wide, shifted right by a quarter of the label
    a = np.full((100, 100), 100, np.float32)
    a[40:52, 40:46] = 200
    s = person_stats(a, [37, 40, 49, 52])
    assert (s["blob_w"], s["blob_h"], s["blob_dx"], s["blob_dy"], s["blob_iou"]) == (0.5, 1.0, 0.0, 0.0, 0.5) or abs(s["blob_iou"] - 0.5) < 1e-6, s
    assert s["contrast"] == 100 and not s["cold"] and s["blob"] == [40, 40, 46, 52]
    assert person_stats(a, [0, 0, 10, 10]) is None and "blob_iou" not in person_stats(a, [70, 70, 80, 80])
    assert person_stats(300 - a, [37, 40, 49, 52])["cold"]
    # predictions half as wide as the label: right place, wrong shape
    g = [0, 0.4, 0.4, 0.6, 0.6, 0]
    im = {"w": 100, "h": 100, "gt": [g], "animals": [], "pred": [[0, 0.46, 0.4, 0.54, 0.6, 0.9], [1, 0.4, 0.4, 0.6, 0.6, 0.8]]}
    r = scores({"x": im})
    assert r["AP50"] == 0.0 and r["AP25"] == r["AP_centre"] == r["AP50_resized"] == 1.0 and r["seen, box off"] == 1.0, r
    assert abs(r["pred_w"] - 0.4) < 1e-6 and r["pred_h"] == 1.0 and r["pred_dx"] == 0.0
    f = fates({"x": {**im, "pred": im["pred"][1:]}})
    assert f["called another class"] == 1.0 and f["pred_w"] is None
    assert fates({"x": {**im, "pred": []}})["nothing there"] == 1.0
    assert match_centre([[0, 0, 0, 1, 1, 0.5]], [[0, 0.4, 0.4, 0.6, 0.6, 1]]) == []  # on an ignore box: dropped
    m = change(np.arange(100, 164, dtype=np.uint8).reshape(8, 8), "match")
    assert abs(m.mean() / 255 - HIT_MEAN) < 0.01 and abs(m.std() / 255 - HIT_STD) < 0.01
    assert tiles(100, 50) == [(0, 0, 60, 30), (40, 0, 100, 30), (0, 20, 60, 50), (40, 20, 100, 50)]
    # zoom: a box found in the last tile maps back to the frame, and duplicates from overlaps merge
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "x.png"
        Image.new("L", (100, 50)).save(p)
        ims = {"x": {"w": 100, "h": 50, "gt": [], "animals": [], "pred": []}}
        out = predict_set(lambda fr: [[] for _ in fr[:-1]] + [[[0, 0.5, 0.5, 1, 1, 0.9], [0, 0.5, 0.5, 1, 1, 0.8]]], ims, {"x": p}, "zoom2")
        assert [[round(v, 6) for v in q] for q in out["x"]["pred"]] == [[0, 0.7, 0.7, 1.0, 1.0, 0.9]]
    ref = Path(__file__).with_name("score.py") if "__file__" in globals() else Path("missing")
    if ref.exists():
        src = lambda fn, t: re.search(rf"^def {fn}\(.*?(?=^\S|\Z)", t[t.index(f"def {fn}("):], re.S | re.M).group(0).strip()
        for fn in COPIED:
            assert src(fn, Path(__file__).read_text(encoding="utf-8")) == src(fn, ref.read_text(encoding="utf-8")), f"{fn} differs"
    print("selfcheck ok")


if __name__ == "__main__":
    selfcheck()  # cheap; runs before the Kaggle run too
    if "--selfcheck" not in sys.argv:
        main()
