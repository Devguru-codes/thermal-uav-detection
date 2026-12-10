"""Kaggle CPU notebook: intensity and person-size statistics of MONET and BIRDSAI, to compare with HIT-UAV.

Input (kernel_sources): thermal-extra-data. HIT-UAV's own numbers are in reports/data_analysis/stats.json
(mean intensity 0.50, std 0.13-0.17, median person 14.9 px). Writes /kaggle/working/domain_stats.json and
person_sizes.png. BIRDSAI frames are padded to 5:4 with their median grey, so their std is slightly understated.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
SETS = {"monet_train": ("monet", "train"), "monet_test": ("monet", "test"),
        "birdsai_dev": ("birdsai_dev", "test"), "birdsai_test": ("birdsai", "test")}


def person_sizes(lab_dir, img_dir):
    """sqrt(box area) in pixels of every Person (class 0) box."""
    out = []
    for lab in sorted(Path(lab_dir).glob("*.txt")):
        lines = [ln.split() for ln in lab.read_text().splitlines() if ln.strip()]
        if not lines:
            continue
        w, h = Image.open(Path(img_dir) / f"{lab.stem}.jpg").size
        out += [(float(l[3]) * w * float(l[4]) * h) ** 0.5 for l in lines if l[0] == "0"]
    return out


def intensity(img_dir, every=5):
    means, stds, sat = [], [], []
    for p in sorted(Path(img_dir).glob("*.jpg"))[::every]:
        a = np.asarray(Image.open(p).convert("L"), dtype=np.float32) / 255
        means.append(a.mean())
        stds.append(a.std())
        sat.append(float(((a <= 1 / 255) | (a >= 254 / 255)).mean()))
    return {"mean": round(float(np.mean(means)), 3), "std": round(float(np.mean(stds)), 3),
            "per_image_mean_p5_p95": [round(float(np.percentile(means, q)), 3) for q in (5, 95)],
            "saturated_share_median": round(float(np.median(sat)), 4)}


def summary(sizes):
    if not sizes:
        return None
    s = np.asarray(sizes)
    return {"boxes": len(s), "p10": round(float(np.percentile(s, 10)), 1), "median": round(float(np.median(s)), 1),
            "p90": round(float(np.percentile(s, 90)), 1), "share_under_16px": round(float((s < 16).mean()), 3),
            "share_under_8px": round(float((s < 8).mean()), 3)}


def main():
    roots = {name: next(INPUT.rglob(f"{name}/data.yaml")).parent for name in ("monet", "birdsai", "birdsai_dev")}
    stats, sizes = {}, {}
    for name, (root, split) in SETS.items():
        d = roots[root]
        sizes[name] = person_sizes(d / "labels" / split, d / "images" / split)
        stats[name] = {"person_px": summary(sizes[name]), "intensity": intensity(d / "images" / split)}
        print(name, json.dumps(stats[name]), flush=True)
    (OUT / "domain_stats.json").write_text(json.dumps(stats, indent=2))
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, s in sizes.items():
        if s:
            ax.hist(s, bins=np.arange(0, 80, 2), histtype="step", density=True, linewidth=1.5, label=f"{name} (n={len(s)})")
    ax.axvline(14.9, color="grey", linestyle="--", linewidth=1)
    ax.text(15.5, ax.get_ylim()[1] * 0.9, "HIT-UAV median 14.9 px", fontsize=8, color="grey")
    ax.set(xlabel="person size: sqrt(box area) in pixels", ylabel="share of boxes", title="Person sizes by dataset")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "person_sizes.png", dpi=130)


def selfcheck():
    import tempfile

    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        Image.new("L", (100, 50), 128).save(t / "a.jpg")
        (t / "a.txt").write_text("0 0.5 0.5 0.1 0.2\n1 0.5 0.5 0.5 0.5\n")
        assert [round(v, 6) for v in person_sizes(t, t)] == [10.0]  # 10 px x 10 px person; the car is skipped
        i = intensity(t, every=1)
        assert abs(i["mean"] - 128 / 255) < 0.01 and i["std"] == 0.0 and i["saturated_share_median"] == 0.0
    assert summary([4, 10, 20, 30])["share_under_8px"] == 0.25 and summary([]) is None
    print("selfcheck ok")


if __name__ == "__main__":
    selfcheck()
    if "--selfcheck" not in sys.argv:
        main()
