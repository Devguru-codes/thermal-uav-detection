"""One-off: are BIRDSAI labels aligned with their frames, and where do the models' predictions land?"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

INPUT, OUT = Path("/kaggle/input"), Path("/kaggle/working")
find = lambda n: sorted(INPUT.rglob(f"{n}/data.yaml"))[0].parent


def boxes(p):
    return [[float(v) for v in l.split()[1:5]] for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def contrast(name, n=400):
    """Mean |box interior - ring around it| / image std, for labelled boxes vs the same boxes shifted away."""
    d = find(name)
    real, shifted = [], []
    for lab in sorted((d / "labels/test").glob("*.txt"))[:n * 3]:
        bs = boxes(lab)
        if not bs:
            continue
        a = np.asarray(Image.open(d / "images/test" / f"{lab.stem}.jpg").convert("L"), dtype=np.float32)
        H, W = a.shape
        sd = a.std() + 1e-6
        for xc, yc, w, h in bs[:5]:
            for dx, out in ((0, real), (0.25, shifted)):
                cx = (xc + dx) % 1
                x0, x1 = int((cx - w / 2) * W), int((cx + w / 2) * W)
                y0, y1 = int((yc - h / 2) * H), int((yc + h / 2) * H)
                if x1 - x0 < 2 or y1 - y0 < 2 or x0 < 3 or y0 < 3 or x1 > W - 3 or y1 > H - 3:
                    continue
                pw, ph = max(2, (x1 - x0) // 2), max(2, (y1 - y0) // 2)
                ring = a[max(0, y0 - ph):y1 + ph, max(0, x0 - pw):x1 + pw]
                inner = a[y0:y1, x0:x1]
                rs = (ring.sum() - inner.sum()) / max(1, ring.size - inner.size)
                out.append((inner.mean() - rs) / sd)
        if len(real) >= n:
            break
    print(f"{name}: box-vs-ring (signed, in image std) labelled {np.mean(real):+.2f} (|.| {np.mean(np.abs(real)):.2f}), "
          f"shifted {np.mean(shifted):+.2f} (|.| {np.mean(np.abs(shifted)):.2f}), n={len(real)}", flush=True)


for s in ("monet", "birdsai_dev", "birdsai"):
    contrast(s)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-12)


for f in sorted(INPUT.rglob("*_preds_birdsai_dev.json")):
    d = json.loads(f.read_text())
    best, near, sizes = [], 0, []
    for im in d["images"].values():
        for g in im["gt"]:
            ps = [p for p in im["pred"] if p[5] >= 0.05]
            best.append(max((iou(p[1:5], g[1:5]) for p in ps), default=0))
            gw = g[3] - g[1]
            near += any(abs((p[1] + p[3]) / 2 - (g[1] + g[3]) / 2) < 2 * gw and abs((p[2] + p[4]) / 2 - (g[2] + g[4]) / 2) < 2 * gw for p in ps)
            sizes.append(((g[3] - g[1]) * im["w"], (g[4] - g[2]) * im["h"]))
    b = np.array(best)
    print(f"{d['run']}: gt persons {len(b)}, best IoU with any pred (score>=0.05): median {np.median(b):.2f}, "
          f">=0.25 {np.mean(b >= .25):.1%}, >=0.5 {np.mean(b >= .5):.1%}; a pred centre within 2 box widths {near / len(b):.1%}; "
          f"gt median w x h px {np.median([s[0] for s in sizes]):.0f} x {np.median([s[1] for s in sizes]):.0f}", flush=True)

# picture: 12 frames with people; green = label, red = HIT+MONET YOLO26s pred >= 0.25, yellow = animal label
f = sorted(INPUT.rglob("yolo26s_hitmonet_s0_preds_birdsai_dev.json"))[0]
d, dev = json.loads(f.read_text()), find("birdsai_dev")
stems = [s for s, im in sorted(d["images"].items()) if im["gt"]][::60][:12]
tiles = []
for s in stems:
    im = d["images"][s]
    pic = Image.open(dev / "images/test" / f"{s}.jpg").convert("RGB")
    W, H = pic.size
    dr = ImageDraw.Draw(pic)
    for a in im["animals"]:
        dr.rectangle([a[1] * W, a[2] * H, a[3] * W, a[4] * H], outline=(255, 220, 0))
    for g in im["gt"]:
        dr.rectangle([g[1] * W, g[2] * H, g[3] * W, g[4] * H], outline=(0, 255, 0), width=2)
    for p in im["pred"]:
        if p[5] >= 0.25:
            dr.rectangle([p[1] * W, p[2] * H, p[3] * W, p[4] * H], outline=(255, 0, 0))
    dr.text((4, 4), s, fill=(255, 255, 255))
    tiles.append(pic.resize((640, 512)))
grid = Image.new("RGB", (640 * 3, 512 * 4))
for i, t in enumerate(tiles):
    grid.paste(t, ((i % 3) * 640, (i // 3) * 512))
grid.save(OUT / "birdsai_dev_boxes.jpg", quality=90)
print("saved grid", stems, flush=True)
