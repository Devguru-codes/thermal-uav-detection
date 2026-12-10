"""Kaggle CPU notebook: error gallery for the best held-out-date model (YOLO26s + P2 head, HIT-UAV + MONET 1/20, date0).

Inputs (kernel_sources): the training notebook (<run>_preds_hit_val/test.json), its eval notebook
(<run>_preds_birdsai_dev.json, <run>_preds_monet_test.json) and thermal-extra-data (BIRDSAI dev and MONET test
images). HIT-UAV images are fetched from GitHub at the pinned commit (internet on).
Operating threshold: as eval/score.py, the lowest score whose HIT val precision (all classes, IoU 0.5) is >= 0.9.
At that threshold, per class at IoU 0.5: misses = unmatched non-ignore ground truth, false alarms = unmatched
predictions. Writes /kaggle/working/error_gallery/*.png contact sheets, summary.json (counts) and error_gallery.md.
In the sheets green = ground truth, red = prediction at or above the threshold; the thick box is the tile's error.
"""
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/error_gallery")
HIT_DIR = Path("/tmp/hituav")  # /tmp keeps the images out of saved outputs
REPO = "https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset.git"
COMMIT = "c5ce70a049d38036fe767b68692c3411ef04e900"  # pinned so reruns see the same labels
CLASSES = ["Person", "Car", "Bicycle", "OtherVehicle"]
PERSON = 0
MAX_DETS = 100
TARGET_PRECISION = 0.9
HIT_NAME = re.compile(r"^(\d)_(\d+)_(\d+)_(\d)_(\d+)$")  # daynight_altitude_angle_weather_frame
BINS = [(0, 8), (8, 12), (12, 16), (16, 1e9)]  # person size bins, sqrt(box area) in pixels
TILE = 168  # tile side in the sheet, pixels
MIN_SIDE = 48  # smallest crop window in source pixels: a 10 px object fills ~1/5 of a tile
COLS = 6
GREEN, RED = (0, 230, 0), (255, 40, 40)
SCORE_FNS = ("iou", "prepare", "match_image", "operating_threshold", "px_size", "on_animal", "alt_band")  # copied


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


def operating_threshold(val_images):
    """Lowest score whose cumulative precision (all classes pooled, IoU 0.5) is still >= TARGET_PRECISION."""
    dets = []
    for im in val_images.values():
        for c in {p[0] for p in im["pred"]}:
            dets += match_image(im["pred"], im["gt"], c, 0.5)[0]
    dets.sort(key=lambda d: -d[0])
    best, tp = None, 0
    for i, (s, t) in enumerate(dets, 1):
        tp += t
        if tp / i >= TARGET_PRECISION:
            best = s
    return best


def px_size(g, im):
    return ((g[3] - g[1]) * im["w"] * (g[4] - g[2]) * im["h"]) ** 0.5


def on_animal(p, a):
    """Prediction centre inside the animal box, or at least half the prediction's area inside it."""
    cx, cy = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
    if a[0] <= cx <= a[2] and a[1] <= cy <= a[3]:
        return True
    ix = max(0.0, min(p[2], a[2]) - max(p[0], a[0]))
    iy = max(0.0, min(p[3], a[3]) - max(p[1], a[1]))
    return ix * iy >= 0.5 * (p[2] - p[0]) * (p[3] - p[1])


def alt_band(m):
    return "alt60-80" if m <= 80 else "alt90-110" if m <= 110 else "alt120-130"


# ---- copied from train/hituav_train.py ----
def git(*args):
    subprocess.run(["git", *args], check=True)


def fetch(dst, paths):
    """Sparse, shallow fetch of the pinned commit: only the folders we use, not the XML/rotated duplicates."""
    git("init", "-q", str(dst))
    git("-C", str(dst), "remote", "add", "origin", REPO)
    git("-C", str(dst), "sparse-checkout", "set", *paths)
    git("-C", str(dst), "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", COMMIT)
    git("-C", str(dst), "checkout", "-q", "FETCH_HEAD")


# ---- error records ----
def size_bin(px):
    lo, hi = next(b for b in BINS if b[0] <= px < b[1])
    return "<8px" if lo == 0 else f"{lo}-{hi}px" if hi < 1e9 else f"{lo}+px"


def conditions(stem):
    """HIT file name daynight_altitude_angle_weather_frame -> ('night' | 'day', altitude in m); (None, None) otherwise."""
    m = HIT_NAME.match(stem)
    return ("night" if m.group(1) == "1" else "day", int(m.group(2))) if m else (None, None)


def unmatched(pred, gt, cls, thr, min_score):
    """match_image's greedy matching, returning the unmatched predictions themselves (false alarms) and matched GT."""
    dets = sorted((p for p in pred if p[0] == cls and p[5] >= min_score), key=lambda p: -p[5])
    cand = [(j, g) for j, g in enumerate(gt) if g[0] == cls]
    taken, fps = set(), []
    for p in dets:
        best, bj = thr, None
        for j, g in cand:
            if j not in taken:
                o = iou(p[1:5], g[1:5])
                if o >= best:
                    best, bj = o, j
        if bj is None:
            fps.append(p)
        else:
            taken.add(bj)
    return fps, taken


def errors(name, images, t):
    """Misses and false alarms at score >= t, IoU 0.5, with the facts the sheets and summary need."""
    out = []
    for stem, im in sorted(images.items()):
        dn, alt = conditions(stem)
        base = {"set": name, "stem": stem, "daynight": dn, "alt": alt}
        gt = im["gt"]
        for c in sorted({g[0] for g in gt} | {p[0] for p in im["pred"]}):
            fps, taken = unmatched(im["pred"], gt, c, 0.5, t)
            dets, taken_ref = match_image(im["pred"], gt, c, 0.5, min_score=t)
            assert taken == taken_ref and len(fps) == sum(1 for _, tp in dets if not tp), (stem, c)
            for j, g in enumerate(gt):
                if g[0] == c and not g[5] and j not in taken:
                    # best same-class score on this object, below threshold or taken by a neighbour: a near miss?
                    near = max((p[5] for p in im["pred"] if p[0] == c and iou(p[1:5], g[1:5]) >= 0.5), default=None)
                    out.append({**base, "kind": "miss", "cls": c, "box": g[1:5], "px": px_size(g, im), "score": near})
            for p in fps:
                kind = ("other class" if any(g[0] != c and iou(p[1:5], g[1:5]) >= 0.5 for g in gt) else
                        "loc/dup" if any(g[0] == c and iou(p[1:5], g[1:5]) >= 0.1 for g in gt) else "background")
                out.append({**base, "kind": "fa", "cls": c, "box": p[1:5], "px": px_size(p, im), "score": p[5],
                            "fa_type": kind, "on_animal": any(on_animal(p[1:5], a[1:5]) for a in im["animals"])})
    return out


def objects(name, images):
    """Every non-ignore ground-truth box as a record, for the denominators of the miss counts."""
    return [{"set": name, "cls": g[0], "px": px_size(g, im), **dict(zip(("daynight", "alt"), conditions(stem)))}
            for stem, im in images.items() for g in im["gt"] if not g[5]]


KEYS = {"by_class": lambda r: CLASSES[r["cls"]],
        "person_by_size": lambda r: size_bin(r["px"]) if r["cls"] == PERSON else None,
        "by_daynight": lambda r: r["daynight"],
        "person_by_daynight": lambda r: r["daynight"] if r["cls"] == PERSON else None,
        "by_altitude": lambda r: alt_band(r["alt"]) if r["alt"] else None,
        "person_by_altitude": lambda r: alt_band(r["alt"]) if r["alt"] and r["cls"] == PERSON else None}


def tally(recs, keys=KEYS):
    out = {}
    for k, fn in keys.items():
        c = Counter(v for v in map(fn, recs) if v is not None)
        if c:
            out[k] = dict(sorted(c.items()))
    return out


# ---- drawing ----
def crop_box(box, w, h):
    """Square window in pixels around a 0-1 box: 3x its longer side, at least MIN_SIDE, shifted (not cut) to fit."""
    x0, y0, x1, y1 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    side = int(min(max(MIN_SIDE, 3 * max(x1 - x0, y1 - y0)), w, h))
    left = int(min(max(round((x0 + x1 - side) / 2), 0), w - side))
    top = int(min(max(round((y0 + y1 - side) / 2), 0), h - side))
    return left, top, left + side, top + side


def pick(recs, k):
    """k records evenly spaced after sorting by class, size and file name: deterministic and size-spread."""
    recs = sorted(recs, key=lambda r: (r["cls"], r["px"], r["stem"]))
    idx = sorted({int(i) for i in np.linspace(0, len(recs) - 1, k).round()}) if recs else []
    return [recs[i] for i in idx]


def tile(img, rec, im, t, font):
    w, h = img.size
    x0, y0, x1, y1 = crop_box(rec["box"], w, h)
    k = TILE / (x1 - x0)
    out = img.crop((x0, y0, x1, y1)).convert("RGB").resize((TILE, TILE), Image.BICUBIC)
    d = ImageDraw.Draw(out)
    to = lambda b: [(b[0] * w - x0) * k, (b[1] * h - y0) * k, (b[2] * w - x0) * k, (b[3] * h - y0) * k]
    focal = lambda b: [round(v, 6) for v in b] == [round(v, 6) for v in rec["box"]]
    for g in im["gt"]:
        d.rectangle(to(g[1:5]), outline=GREEN, width=3 if rec["kind"] == "miss" and focal(g[1:5]) else 1)
    for p in im["pred"]:
        if p[5] >= t:
            d.rectangle(to(p[1:5]), outline=RED, width=3 if rec["kind"] == "fa" and focal(p[1:5]) else 1)
    s = "-" if rec["score"] is None else f"{rec['score']:.2f}"
    line1 = f"{CLASSES[rec['cls']]} {rec['px']:.0f}px s={s}" + (f" {rec['fa_type']}" if rec["kind"] == "fa" else "")
    line2 = f"{rec['daynight']} {rec['alt']}m {rec['stem']}" if rec["alt"] else rec["stem"][-30:]
    lab = Image.new("RGB", (TILE, 30), "white")
    ImageDraw.Draw(lab).multiline_text((2, 1), f"{line1}\n{line2}", fill="black", font=font, spacing=2)
    both = Image.new("RGB", (TILE, TILE + 30), "white")
    both.paste(out, (0, 0))
    both.paste(lab, (0, TILE))
    return both


def sheet(path, title, rows, load, images, t):
    """rows: [(label, records, k)]; k evenly picked tiles per row label, wrapped at COLS per line -> (label, n, shown)."""
    font = ImageFont.load_default(size=11)
    blocks, counts = [], []
    for label, recs, k in rows:
        chosen = pick(recs, k)
        counts.append((label, len(recs), len(chosen)))
        blocks.append((f"{label}: {len(recs)} (showing {len(chosen)})",
                       [tile(load(r["set"], r["stem"]), r, images[r["set"]][r["stem"]], t, font) for r in chosen]))
    gap, head = 4, 18
    lines = sum(head + max(1, -(-len(ts) // COLS)) * (TILE + 30 + gap) for _, ts in blocks)
    canvas = Image.new("RGB", (COLS * (TILE + gap) + gap, 26 + lines), "white")
    d = ImageDraw.Draw(canvas)
    d.text((gap, 4), title, fill="black", font=ImageFont.load_default(size=14))
    y = 26
    for label, ts in blocks:
        d.text((gap, y + 2), label, fill="black", font=font)
        y += head
        for i, ti in enumerate(ts):
            canvas.paste(ti, (gap + (i % COLS) * (TILE + gap), y + (i // COLS) * (TILE + 30 + gap)))
        y += max(1, -(-len(ts) // COLS)) * (TILE + 30 + gap)
    canvas.save(path, optimize=True)
    return counts


# ---- Kaggle run ----
def find_dir(name):
    found = sorted(INPUT.rglob(f"{name}/data.yaml"))
    assert found, f"{name}/data.yaml not found under {INPUT}"
    return found[0].parent


def load_dumps():
    want = {"hit_val", "hit_test", "birdsai_dev", "monet_test"}
    dumps, runs = {}, set()
    for p in sorted(INPUT.rglob("*_preds_*.json")):
        d = json.loads(p.read_text())
        if d["set"] in want and d["set"] not in dumps:
            dumps[d["set"]], runs = prepare(d["images"]), runs | {d["run"]}
    assert set(dumps) == want and len(runs) == 1, (sorted(dumps), runs)
    return dumps, runs.pop()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dumps, run = load_dumps()
    t = operating_threshold(dumps["hit_val"])
    print(run, "threshold", t, flush=True)
    fetch(HIT_DIR, ["normal_json/train", "normal_json/val", "normal_json/test"])
    hit_paths = {p.stem: p for p in HIT_DIR.glob("normal_json/*/*.jpg")}
    dirs = {"birdsai_dev": find_dir("birdsai_dev") / "images/test", "monet_test": find_dir("monet") / "images/test"}
    load = lambda s, stem: Image.open(hit_paths[stem] if s == "hit_test" else dirs[s] / f"{stem}.jpg")

    err = {s: errors(s, dumps[s], t) for s in ("hit_test", "birdsai_dev", "monet_test")}
    miss = {s: [r for r in e if r["kind"] == "miss"] for s, e in err.items()}
    fa = {s: [r for r in e if r["kind"] == "fa"] for s, e in err.items()}
    hm, hf = miss["hit_test"], fa["hit_test"]
    person = lambda recs: [r for r in recs if r["cls"] == PERSON]
    cls = lambda recs, c: [r for r in recs if r["cls"] == c]
    sheets = {
        "hit_missed_people_by_size": ("HIT test (held-out dates): missed people by size", [
            (f"Person {lab}", [r for r in person(hm) if size_bin(r["px"]) == lab], 6)
            for lab in map(size_bin, (lo for lo, _ in BINS))]),
        "hit_missed_people_day_night": ("HIT test: missed people, day vs night", [
            (dn, [r for r in person(hm) if r["daynight"] == dn], 12) for dn in ("day", "night")]),
        "hit_missed_bicycles": ("HIT test: missed bicycles", [("Bicycle", cls(hm, 2), 18)]),
        "hit_missed_vehicles": ("HIT test: missed cars and other vehicles", [
            ("Car", cls(hm, 1), 6), ("OtherVehicle", cls(hm, 3), 6)]),
        "hit_false_alarms_by_class": ("HIT test: false alarms by predicted class", [
            (c, cls(hf, i), 6) for i, c in enumerate(CLASSES) if cls(hf, i)]),
        "birdsai_person_on_animal": ("BIRDSAI dev: Person false alarms on animals", [
            ("Person on animal", [r for r in person(fa["birdsai_dev"]) if r["on_animal"]], 18)]),
        "birdsai_missed_people": ("BIRDSAI dev: missed people", [("Person", person(miss["birdsai_dev"]), 18)]),
        "monet_missed": ("MONET test: misses (all classes)", [("all classes", miss["monet_test"], 18)]),
    }
    md = [f"# Error gallery: {run}", "",
          f"Operating threshold {t:.3f} (HIT val precision >= 0.9, all classes, IoU 0.5); errors at IoU 0.5. "
          "Green = ground truth, red = prediction at or above the threshold, thick box = the error. "
          "Tile label: class, size (sqrt area, px), s = score (for a miss: best same-class score on it, - if none), "
          "false-alarm type, then day/night, altitude and file name.", ""]
    for name, (title, rows) in sheets.items():
        shown = sheet(OUT / f"{name}.png", title, rows, load, dumps, t)
        md += [f"## {title}", "", f"![{name}]({name}.png)", ""] + \
              [f"- {label}: {n} ({k} shown)" for label, n, k in shown] + [""]
        print("wrote", name, shown, flush=True)

    animal_frames = sum(1 for im in dumps["birdsai_dev"].values() if im["animals"])
    summary = {"run": run, "threshold": t, "iou": 0.5}
    for s in err:
        summary[s] = {"images": len(dumps[s]), "misses": tally(miss[s]), "ground_truth": tally(objects(s, dumps[s])),
                      "false_alarms": tally(fa[s], {"by_class": KEYS["by_class"], "by_type": lambda r: r["fa_type"],
                                                    "by_daynight": KEYS["by_daynight"]})}
    summary["birdsai_dev"].update(person_false_alarms_on_animals=sum(r["on_animal"] for r in person(fa["birdsai_dev"])),
                                  frames_with_animals=animal_frames)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    (OUT / "error_gallery.md").write_text("\n".join(md))
    print(json.dumps(summary, indent=2))


def selfcheck():
    box = lambda c, x, s=None, ign=0: [c, x, 0.1, x + 0.1, 0.2] + ([s] if s is not None else [ign])
    # two people (one found, one missed); false alarms on background (on an animal), beside a person, on a person
    # (as Car); a prediction below threshold and one on an ignore box, which count for nothing
    im = {"w": 100, "h": 100, "cluster": "c", "animals": [[0, 0.65, 0.05, 0.85, 0.25]],
          "gt": [box(0, 0.1), box(0, 0.4), box(1, 0.1), box(0, 0.8, ign=1)],
          "pred": [box(0, 0.1, 0.9), box(0, 0.7, 0.8), box(0, 0.15, 0.7), box(0, 0.4, 0.2), box(1, 0.12, 0.85),
                   box(1, 0.4, 0.6), box(0, 0.8, 0.95)]}
    e = errors("x", prepare({"1_130_90_0_04077": im}), 0.5)
    m = [r for r in e if r["kind"] == "miss"]
    f = [r for r in e if r["kind"] == "fa"]
    assert [(r["cls"], r["box"][0], r["score"]) for r in m] == [(0, 0.4, 0.2)], m  # near miss scored 0.2
    assert [(r["cls"], r["box"][0], r["fa_type"], r["on_animal"]) for r in f] ==         [(0, 0.7, "background", True), (0, 0.15, "loc/dup", False), (1, 0.4, "other class", False)], f
    assert m[0]["daynight"] == "night" and m[0]["alt"] == 130 and round(m[0]["px"]) == 10
    # the ignore box is neither a miss nor counted as ground truth
    assert tally(objects("x", {"1_130_90_0_04077": im}))["by_class"] == {"Car": 1, "Person": 2}
    assert tally(m) == {"by_class": {"Person": 1}, "person_by_size": {"8-12px": 1}, "by_daynight": {"night": 1},
                        "person_by_daynight": {"night": 1}, "by_altitude": {"alt120-130": 1},
                        "person_by_altitude": {"alt120-130": 1}}
    assert conditions("0_60_30_0_00001") == ("day", 60) and conditions("monet_x_000001") == (None, None)
    assert [size_bin(v) for v in (3, 8, 12.5, 40)] == ["<8px", "8-12px", "12-16px", "16+px"]
    # crop windows stay inside the image, keep their size and grow with the box
    assert crop_box([0, 0, 0.01, 0.01], 640, 512) == (0, 0, 48, 48)
    assert crop_box([0.99, 0.99, 1, 1], 640, 512) == (592, 464, 640, 512)
    assert crop_box([0.4, 0.4, 0.6, 0.6], 640, 512) == (128, 64, 512, 448)  # 3 x 128 px, centred
    assert crop_box([0, 0, 1, 1], 640, 512) == (64, 0, 576, 512)  # capped at the short side, centred
    assert [r["px"] for r in pick([{"cls": 0, "px": v, "stem": str(v)} for v in range(10, 0, -1)], 3)] == [1, 5, 10]
    assert pick([], 5) == []
    # a tiny sheet renders offline
    with tempfile.TemporaryDirectory() as tmp:
        img = Image.fromarray((np.arange(100 * 100) % 256).astype(np.uint8).reshape(100, 100))
        shown = sheet(Path(tmp) / "s.png", "test", [("miss", m, 6), ("fa", f, 6), ("none", [], 6)],
                      lambda s, stem: img, {"x": {"1_130_90_0_04077": im}}, 0.5)
        assert shown == [("miss", 1, 1), ("fa", 3, 3), ("none", 0, 0)], shown
        with Image.open(Path(tmp) / "s.png") as png:
            assert png.width == COLS * (TILE + 4) + 4, png.size
    # the copies from score.py are unchanged (checked only where score.py sits next to this file)
    score = Path(__file__).resolve().parent / "score.py"
    if score.exists():
        src = lambda fn, text: re.search(rf"^def {fn}\(.*?(?=^def |\Z)", text, re.S | re.M).group(0).rstrip()
        here, ref = Path(__file__).read_text(), score.read_text()
        for fn in SCORE_FNS:
            assert src(fn, here).split("\n\n\n")[0] == src(fn, ref).split("\n\n\n")[0], f"{fn} differs from score.py"
    print("selfcheck ok")


if __name__ == "__main__":
    selfcheck()  # cheap; runs before every Kaggle run too
    if "--selfcheck" not in sys.argv:
        main()
