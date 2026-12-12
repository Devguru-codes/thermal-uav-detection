"""Statistics and preprocessing analysis of HIT-UAV (CPU only).

Runs as the Kaggle CPU notebook `hituav-data-analysis` (kaggle/hituav-data-analysis/kernel-metadata.json points here).
It fetches the pinned data itself and writes stats.json plus figures to /kaggle/working/data_analysis.
reports/data_analysis.md interprets them.
"""
import json
import sys
import random
import subprocess
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

CLASSES = ["Person", "Car", "Bicycle", "OtherVehicle"]
SPLITS = ("train", "val", "test")
REPO = "https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset.git"
COMMIT = "c5ce70a049d38036fe767b68692c3411ef04e900"  # same pin as train/hituav_train.py
SRC = Path("/tmp/hituav_src")
OUT = Path("/kaggle/working/data_analysis")  # Kaggle runs scripts as notebooks: no __file__ or usable argv
W, H = 640, 512


def fetch():
    """Sparse, shallow fetch of the pinned commit (as in train/hituav_train.py, plus the COCO annotations for dates)."""
    if (SRC / "yolo_labels").exists():
        return
    paths = ["normal_json/train", "normal_json/val", "normal_json/test", "normal_json/annotations", "yolo_labels"]
    for args in (["init", "-q", str(SRC)], ["-C", str(SRC), "remote", "add", "origin", REPO],
                 ["-C", str(SRC), "sparse-checkout", "set", *paths],
                 ["-C", str(SRC), "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", COMMIT],
                 ["-C", str(SRC), "checkout", "-q", "FETCH_HEAD"]):
        subprocess.run(["git", *args], check=True)


def parse_name(stem):
    """`T_ALT_ANGLE_WEATHER_FRAME`: field meanings inferred from the repo's tools/info/{scenario,weather}.txt order."""
    t, alt, ang, wx, frame = stem.split("_")
    return {"night": t == "1", "altitude": int(alt), "angle": int(ang), "rainy": wx == "1", "frame": int(frame)}


def load():
    rows = []  # one per image
    for split in SPLITS:
        dates = {i["filename"]: i["date_captured"] for i in json.load(open(SRC / "normal_json/annotations" / f"{split}.json"))["images"]}
        for img in sorted((SRC / "normal_json" / split).glob("*.jpg")):
            lab = SRC / "yolo_labels" / split / f"{img.stem}.txt"
            boxes = [list(map(float, ln.split())) for ln in lab.read_text().splitlines() if ln.strip()]
            rows.append({"split": split, "path": img, "date": dates[img.name], "boxes": boxes, **parse_name(img.stem)})
    return rows


def size_bucket(area):  # COCO buckets, plus "tiny" inside small
    return "tiny(<16^2)" if area < 16**2 else "small(16^2-32^2)" if area < 32**2 else "medium(32^2-96^2)" if area < 96**2 else "large(>96^2)"


def box_stats(rows):
    per_split_class = {s: Counter() for s in SPLITS}
    buckets = defaultdict(Counter)
    sizes = defaultdict(list)  # class -> sqrt(area) in px (train+val+test)
    aspect = defaultdict(list)
    alt_size = defaultdict(list)  # (class, altitude) -> sqrt area
    centres = []
    per_image = []
    for r in rows:
        per_image.append(len(r["boxes"]))
        for c, xc, yc, w, h in r["boxes"]:
            cls = CLASSES[int(c)]
            pw, ph = w * W, h * H
            per_split_class[r["split"]][cls] += 1
            buckets[cls][size_bucket(pw * ph)] += 1
            sizes[cls].append((pw * ph) ** 0.5)
            aspect[cls].append(pw / ph)
            alt_size[(cls, r["altitude"])].append((pw * ph) ** 0.5)
            centres.append((xc, yc))
    pct = lambda v, q: float(np.percentile(v, q))
    return {
        "boxes_per_split_class": {s: dict(per_split_class[s]) for s in SPLITS},
        "size_buckets_per_class": {c: dict(buckets[c]) for c in CLASSES},
        "sqrt_area_px_per_class": {c: {"p10": pct(sizes[c], 10), "median": pct(sizes[c], 50), "p90": pct(sizes[c], 90)} for c in CLASSES},
        "aspect_w_over_h_median": {c: pct(aspect[c], 50) for c in CLASSES},
        "median_sqrt_area_by_altitude": {c: {a: pct(v, 50) for (cc, a), v in sorted(alt_size.items()) if cc == c} for c in CLASSES},
        "boxes_per_image": {"mean": float(np.mean(per_image)), "median": pct(per_image, 50), "max": int(max(per_image)),
                            "empty_images": int(sum(n == 0 for n in per_image))},
    }, sizes, np.array(centres)


def condition_stats(rows):
    out = {}
    for key, fn in [("night", lambda r: "night" if r["night"] else "day"), ("rainy", lambda r: "rainy" if r["rainy"] else "sunny"),
                    ("altitude", lambda r: r["altitude"]), ("angle", lambda r: r["angle"])]:
        out[key] = {s: dict(sorted(Counter(fn(r) for r in rows if r["split"] == s).items())) for s in SPLITS}
    out["capture_dates"] = {s: len({r["date"] for r in rows if r["split"] == s}) for s in SPLITS}
    out["dates_shared_train_test"] = len({r["date"] for r in rows if r["split"] == "train"} & {r["date"] for r in rows if r["split"] == "test"})
    return out


def thumb(path):
    a = np.asarray(Image.open(path).convert("L").resize((80, 64)), dtype=np.float32).ravel()
    return (a - a.mean()) / (a.std() + 1e-6)


def leakage(rows):
    """For each val/test image, the nearest training frame from the same flight setting and how alike they look."""
    groups = defaultdict(list)  # (date, night, altitude, angle, rainy) -> train rows
    for r in rows:
        if r["split"] == "train":
            groups[(r["date"], r["night"], r["altitude"], r["angle"], r["rainy"])].append(r)
    train_rows = [r for r in rows if r["split"] == "train"]
    rng = random.Random(0)
    out = {}
    for split in ("val", "test"):
        gaps, near_corr, rand_corr = [], [], []
        for r in (r for r in rows if r["split"] == split):
            cands = groups.get((r["date"], r["night"], r["altitude"], r["angle"], r["rainy"]), [])
            if not cands:
                gaps.append(None)
                continue
            nearest = min(cands, key=lambda c: abs(c["frame"] - r["frame"]))
            gaps.append(abs(nearest["frame"] - r["frame"]))
            t = thumb(r["path"])
            near_corr.append(float(np.mean(t * thumb(nearest["path"]))))
            other = rng.choice([c for c in train_rows if c["date"] != r["date"]] or train_rows)
            rand_corr.append(float(np.mean(t * thumb(other["path"]))))
        g = [x for x in gaps if x is not None]
        out[split] = {
            "images": len(gaps), "with_same_setting_train_frames": len(g),
            "nearest_frame_gap_median": float(np.median(g)) if g else None,
            "share_gap_le_15_frames": sum(x <= 15 for x in g) / len(gaps),
            "share_gap_le_50_frames": sum(x <= 50 for x in g) / len(gaps),
            "thumb_corr_nearest_train_median": float(np.median(near_corr)) if near_corr else None,
            "thumb_corr_random_other_date_median": float(np.median(rand_corr)) if rand_corr else None,
            "share_corr_gt_0_9": sum(c > 0.9 for c in near_corr) / len(gaps),
        }
    return out


def pixel_stats(rows):
    means, stds, gray, sat = defaultdict(list), defaultdict(list), 0, []
    hist = {"day": np.zeros(256), "night": np.zeros(256)}
    sizes = Counter()
    for r in rows:
        im = Image.open(r["path"])
        sizes[f"{im.size[0]}x{im.size[1]} {im.mode}"] += 1
        a = np.asarray(im.convert("RGB"), dtype=np.int16)
        gray += bool(np.abs(a[..., 0] - a[..., 1]).max() <= 2 and np.abs(a[..., 1] - a[..., 2]).max() <= 2)
        g = a.mean(axis=2)
        key = "night" if r["night"] else "day"
        means[key].append(g.mean() / 255)
        stds[key].append(g.std() / 255)
        sat.append(float(((g <= 1) | (g >= 254)).mean()))
        hist[key] += np.bincount(g.astype(np.uint8).ravel(), minlength=256)
    allm = means["day"] + means["night"]
    return {
        "image_size_mode": dict(sizes),
        "share_grayscale_rgb(R=G=B within 2)": gray / len(rows),
        "mean_intensity_0_1": {k: float(np.mean(v)) for k, v in means.items()} | {"all": float(np.mean(allm))},
        "std_intensity_0_1": {k: float(np.mean(v)) for k, v in stds.items()},
        "per_image_mean_spread(p5,p95)": [float(np.percentile(allm, 5)), float(np.percentile(allm, 95))],
        "share_saturated_pixels_median": float(np.median(sat)),
    }, hist


def figures(sizes, centres, hist, stats):
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    for c in CLASSES:
        ax.hist(sizes[c], bins=np.arange(0, 130, 4), histtype="step", linewidth=1.5, label=f"{c} (n={len(sizes[c])})")
    for v, lbl in [(16, "16 px"), (32, "32 px (COCO small)")]:
        ax.axvline(v, color="grey", linestyle="--", linewidth=1)
        ax.text(v + 1, ax.get_ylim()[1] * 0.9, lbl, fontsize=8, color="grey")
    ax.set(xlabel="object size: sqrt(box area) in pixels", ylabel="boxes", title="HIT-UAV object sizes (all splits)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "object_sizes.png", dpi=130)

    fig, ax = plt.subplots(figsize=(7, 4))
    for c in CLASSES:
        d = stats["boxes"]["median_sqrt_area_by_altitude"][c]
        ax.plot(list(d), list(d.values()), marker="o", label=c)
    ax.set(xlabel="flight altitude (m), from filename", ylabel="median sqrt(area) px", title="Object size shrinks with altitude")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "size_vs_altitude.png", dpi=130)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist2d(centres[:, 0], centres[:, 1], bins=[32, 26], cmap="magma")
    ax.invert_yaxis()
    ax.set(xlabel="x (normalised)", ylabel="y (normalised)", title="Where objects sit in the frame")
    fig.tight_layout()
    fig.savefig(OUT / "box_centres.png", dpi=130)

    fig, ax = plt.subplots(figsize=(7, 4))
    for k, h in hist.items():
        ax.plot(h / h.sum(), label=k)
    ax.set(xlabel="pixel intensity (0-255)", ylabel="share of pixels", title="Thermal intensity: day vs night")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "intensity_day_night.png", dpi=130)
    plt.close("all")


def date_folds(rows):
    """Split the capture dates into 3 folds of equal date count, balanced on Person boxes and night share.

    Also picks, for each test fold, one validation date from the other folds (image count closest to 10% of all
    images), so checkpoint selection never sees the test dates. Returns per-date facts, folds and val dates.
    """
    dates = sorted({r["date"] for r in rows})
    assert len(dates) % 3 == 0, f"{len(dates)} dates do not split into 3 equal folds"
    per = {d: {"images": 0, "night_images": 0, "boxes": Counter(), "altitudes": Counter(), "angles": Counter()} for d in dates}
    for r in rows:
        p = per[r["date"]]
        p["images"] += 1
        p["night_images"] += r["night"]
        p["altitudes"][r["altitude"]] += 1
        p["angles"][r["angle"]] += 1
        for b in r["boxes"]:
            p["boxes"][CLASSES[int(b[0])]] += 1
    total_person = sum(p["boxes"]["Person"] for p in per.values())
    night_share = sum(p["night_images"] for p in per.values()) / len(rows)

    def cost(folds):
        person = [sum(per[d]["boxes"]["Person"] for d in f) / total_person for f in folds]
        night = [sum(per[d]["night_images"] for d in f) / sum(per[d]["images"] for d in f) for f in folds]
        return max(abs(x - 1 / 3) for x in person) + max(abs(x - night_share) for x in night)

    k = len(dates) // 3
    best = None
    for a in combinations(dates, k):  # brute force: 280 partitions for 9 dates
        rest = [d for d in dates if d not in a]
        for b in combinations(rest, k):
            c = tuple(d for d in rest if d not in b)
            if not a[0] < b[0] < c[0]:  # each partition once
                continue
            if best is None or cost((a, b, c)) < cost(best):
                best = (a, b, c)
    target = 0.10 * len(rows)
    val = [min((d for d in dates if d not in f), key=lambda d: (abs(per[d]["images"] - target), d)) for f in best]
    summary = [{
        "test_dates": list(f), "val_date": v,
        "test_images": sum(per[d]["images"] for d in f),
        "test_boxes": dict(sum((per[d]["boxes"] for d in f), Counter())),
        "test_night_share": round(sum(per[d]["night_images"] for d in f) / sum(per[d]["images"] for d in f), 3),
    } for f, v in zip(best, val)]
    return {"per_date": per, "folds": [list(f) for f in best], "val_date": val, "summary": summary}


def main():
    fetch()
    rows = load()
    assert Counter(r["split"] for r in rows) == {"train": 2029, "val": 290, "test": 579}
    boxes, sizes, centres = box_stats(rows)
    pixels, hist = pixel_stats(rows)
    stats = {"boxes": boxes, "conditions": condition_stats(rows), "leakage": leakage(rows), "pixels": pixels}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2, default=str))
    folds = date_folds(rows)
    (OUT / "folds.json").write_text(json.dumps(folds, indent=2, default=str))
    figures(sizes, centres, hist, stats)
    print(json.dumps(stats, indent=1, default=str))
    print(json.dumps(folds, indent=1, default=str))


def selfcheck():
    assert size_bucket(15 * 15) == "tiny(<16^2)" and size_bucket(20 * 20) == "small(16^2-32^2)" and size_bucket(100 * 100) == "large(>96^2)"
    assert parse_name("1_130_90_0_04077") == {"night": True, "altitude": 130, "angle": 90, "rainy": False, "frame": 4077}
    # 9 dates: dates 0-2 hold most people, so a balanced split must put one of them in each fold
    rows = [{"date": f"d{i}", "night": i % 2 == 0, "altitude": 60, "angle": 30,
             "boxes": [[0, 0, 0, 0, 0]] * (30 if i < 3 else 3)} for i in range(9) for _ in range(10)]
    f = date_folds(rows)
    assert sorted(d for fold in f["folds"] for d in fold) == [f"d{i}" for i in range(9)]
    assert all(sum(d in ("d0", "d1", "d2") for d in fold) == 1 for fold in f["folds"]), f["folds"]
    assert all(v not in fold for v, fold in zip(f["val_date"], f["folds"]))


if __name__ == "__main__":
    selfcheck()  # cheap and offline; runs before every Kaggle run too
    if "--selfcheck" not in sys.argv:  # without this check a local self-check downloaded and analysed the data
        main()
