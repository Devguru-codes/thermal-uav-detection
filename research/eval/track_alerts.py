"""Kaggle GPU notebook: ByteTrack on consecutive thermal video frames, and how much an N-of-M track-confirmation
rule cuts Person false alarms (and what recall it costs).

Model (kernel source): devgurucodes/thermal-yolo26s-p2-hitmonet20-date0-s0. It saw 219 MONET *train* frames only,
so the MONET test sequences are unseen. The thermal-extra-data build keeps every 10th frame, so this notebook
downloads raw consecutive frames itself:
  monet    the 2 MONET test sequences (SharePoint, same method as kaggle/thermal-extra-data/prep_extra_data.py),
           first MAX_FRAMES["monet"] frames of each; exclude regions greyed out as in that build
  birdsai  BIRDSAI TrainReal (LILA, the birdsai_dev source): the BIRDSAI_PEOPLE sequences with the most human labels
           and the BIRDSAI_ANIMALS animal-only sequences with the most animal labels, first MAX_FRAMES["birdsai"]
           frames of each, padded to 5:4 like the eval build. Interpolated ("noisy") person boxes are ignored.
Each frame: model.track(tracker="bytetrack.yaml", persist=True, conf=CONF, imgsz=640), one fresh tracker per
sequence. Person tracks and the raw Person detections (before the tracker) go to frames.json.gz, so the alert
analysis can be re-run offline:  python track_alerts.py --analyze frames.json.gz
Alert rule: a track raises a Person alert once its score was >= t in at least N of its last M frames (M = 2N;
N=1 = no confirmation beyond ByteTrack's own). Once raised, the alert stays on while the track lives.
"raw" rows: every Person detection with score >= t, no tracker (the detector alone).
Writes /kaggle/working/tracking.json, tracking.md, tracking.png. Other studies: see MODE.
Self-check (offline, numpy only):  python track_alerts.py --selfcheck
"""
import csv
import gzip
import io
import json
import subprocess
import sys
import time
import urllib.parse
import zipfile
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

INPUT, OUT, TMP = Path("/kaggle/input"), Path("/kaggle/working"), Path("/tmp/track")
CONF, IMGSZ, IOU_THR = 0.1, 640, 0.5
# shortcut: neither dataset documents its thermal frame rate (MONET's paper gives 30 Hz for its RGB camera only);
# 30 fps assumed for both. Per-100-frame numbers do not depend on it; rescale FA/min if the real rate is found.
FPS = {"monet": 30.0, "birdsai": 30.0}
MAX_FRAMES = {"monet": 4000, "birdsai": 1500}  # contiguous window from the first frame of each sequence
BIRDSAI_PEOPLE, BIRDSAI_ANIMALS = 3, 3
MODE = "track"  # "clips": demo videos for the backend (thermal-demo-clips); "merge": the alert-merge study; "pi": low frame rates
MERGE_GRID = [(0, 0.0)] + [(g, d) for g in (15, 30, 60, 90) for d in (1.0, 2.0, 3.0)]  # (frames, box sizes)
CLIPS = {"monet": (2, 900), "birdsai": (2, 450)}  # (videos, frames each) at the assumed 30 fps
# MODE = "pi": tracker (track_buffer, match_thresh, fuse_score) and rule (n, m, t) settings at the frame rates of a
# Raspberry Pi. Stride 4 = 7.5 fps, close to the estimated 8; 3 and 6 (10 and 5 fps) only check the choice.
PI_STRIDES, PI_PICK = (3, 4, 6), 4
PI_TRACKERS = [(b, mt, fs) for b in (8, 15, 30) for mt in (0.8, 0.9, 0.95) for fs in (True, False)]
PI_RULES = [(n, m, t) for n, m in ((1, 1), (2, 2), (2, 3), (2, 4), (3, 4), (3, 5), (3, 6), (4, 8), (5, 10))
            for t in (0.25, 0.4, 0.5, 0.6)]
PI_DEFAULT, PI_MERGE_S = ((30, 0.8, True), (5, 10, 0.4)), 2.0  # backend defaults; its 60 merge frames are 2 s at 30 fps
PI_QUIET = ((30, 0.95, False), (3, 6, 0.5))  # chosen by the user after the first run: about a third of the pick's false alerts
BUDGET_S = 110 * 60  # whole-session wall time; after it no new frames are taken and results cover what was done
NS, TS = [1, 3, 5, 10], [0.25, 0.4, 0.5, 0.6]  # ByteTrack starts tracks only at score >= 0.25 (new_track_thresh)
START = time.time()

# same sources as kaggle/thermal-extra-data/prep_extra_data.py
MONET_SITE = "https://fbk-my.sharepoint.com/personal/poiesi_fbk_eu"
MONET_TEST = "https://fbk-my.sharepoint.com/:f:/g/personal/poiesi_fbk_eu/EpDYrUNh-QJEpFWU7GE_BGYBDixyG85Q3Fj4AKlwtZHCIw"
BIRDSAI_DEV_URL = "https://storage.googleapis.com/public-datasets-lila/conservationdrones/v01/conservation_drones_train_real.zip"


# ---------- pure logic (self-checked) ----------

def iou(a, b):  # as eval/score.py
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-12)


def near_group(groups, present, box, f, merge_frames, merge_dist):
    """Alert group a newly confirmed track continues: one whose tracks are all gone this frame, last seen at most
    merge_frames ago, with its last box centre within merge_dist x that box's larger side. None if there is none."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    best, best_d = None, None
    for g, (gbox, gf) in groups.items():
        if g in present or f - gf > merge_frames:
            continue
        d = ((cx - (gbox[0] + gbox[2]) / 2) ** 2 + (cy - (gbox[1] + gbox[3]) / 2) ** 2) ** 0.5
        if d <= merge_dist * max(gbox[2] - gbox[0], gbox[3] - gbox[1]) and (best_d is None or d < best_d):
            best, best_d = g, d
    return best


def alerts(frames, n, m, t, merge_frames=0, merge_dist=0.0):
    """N-of-M confirmation. Per frame, the alerting Person tracks as [(score, box, newly_confirmed)].

    merge_frames > 0: a track confirmed close to where an alerted track was lost (see near_group) continues that
    alert instead of raising a new one, so a tracker ID switch does not alert the operator twice."""
    hits, confirmed, out = defaultdict(deque), set(), []
    group_of, groups = {}, {}  # track -> alert group; group -> (last box, last frame seen)
    for f, fr in enumerate(frames):
        cur = []
        present = {group_of[tr[0]] for tr in fr["tracks"] if tr[0] in group_of}
        for tid, s, *box in fr["tracks"]:
            h = hits[tid]
            if s >= t:
                h.append(f)
            while h and h[0] <= f - m:
                h.popleft()
            new = tid not in confirmed and len(h) >= n
            if new:
                confirmed.add(tid)
                g = near_group(groups, present, box, f, merge_frames, merge_dist) if merge_frames else None
                new = g is None
                group_of[tid] = len(groups) if new else g
            if tid in confirmed:
                groups[group_of[tid]] = (box, f)
                cur.append((s, box, new))
        out.append(cur)
    return out


def raw_alerts(frames, t):
    """No tracker: every Person detection with score >= t. Alert events are not defined (new=None)."""
    return [[(d[0], d[1:5], None) for d in fr["raw"] if d[0] >= t] for fr in frames]


def match(boxes, gt):
    """Greedy IoU >= IOU_THR matching, highest score first, as eval/score.py. -> matched gt index or None per box."""
    taken, res = set(), [None] * len(boxes)
    for i in sorted(range(len(boxes)), key=lambda i: -boxes[i][0]):
        best, bj = IOU_THR, None
        for j, g in enumerate(gt):
            if j not in taken:
                o = iou(boxes[i][1], g[1:5])
                if o >= best:
                    best, bj = o, j
        if bj is not None:
            taken.add(bj)
            res[i] = bj
    return res


def inside(box, a):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return a[0] <= cx <= a[2] and a[1] <= cy <= a[3]


def evaluate(frames, per_frame):
    """Counts for one sequence. gt rows are [gid, x0, y0, x1, y1, ignore]; a box matched to an ignore box is neither
    a hit nor a false alarm. An alert event is a track's confirmation; it is false if its box matches no person."""
    c = dict(frames=len(frames), npos=0, tp=0, fp=0, fp_animal=0, ev_true=0, ev_false=0, ev_false_animal=0, tta=[],
             gt_tracks=0, gt_with_event=0)
    with_event = set()  # GT people that got their own alert event (a merge must not take this away)
    first_seen, first_alert = {}, {}
    for f, (fr, cur) in enumerate(zip(frames, per_frame)):
        gt = fr["gt"]
        for g in gt:
            if not g[5]:
                c["npos"] += 1
                if g[0] is not None:
                    first_seen.setdefault(g[0], f)
        for (s, box, new), j in zip(cur, match(cur, gt)):
            if j is None:
                on_animal = any(inside(box, a) for a in fr["animals"])
                c["fp"] += 1
                c["fp_animal"] += on_animal
                c["ev_false"] += bool(new)
                c["ev_false_animal"] += bool(new) and on_animal
            elif not gt[j][5]:
                c["tp"] += 1
                c["ev_true"] += bool(new)
                if gt[j][0] is not None:
                    first_alert.setdefault(gt[j][0], f)
                    if new:
                        with_event.add(gt[j][0])
    c["tta"] = [first_alert[g] - first_seen[g] for g in first_seen if g in first_alert]
    c["gt_tracks"] = len(first_seen)
    c["gt_with_event"] = len(with_event & set(first_seen))
    return c


def rates(c, fps):
    mins = c["frames"] / fps / 60
    per100, permin = (lambda k: 100 * c[k] / c["frames"] if c["frames"] else None), \
                     (lambda k: c[k] / mins if mins else None)
    return {"frames": c["frames"], "minutes": round(mins, 2), "gt_person_boxes": c["npos"],
            "recall": c["tp"] / c["npos"] if c["npos"] else None,
            "fp_boxes_per_100f": per100("fp"), "fp_boxes_on_animals_per_100f": per100("fp_animal"),
            "false_alerts": c["ev_false"], "false_alerts_per_min": permin("ev_false"),
            "false_alerts_per_100f": per100("ev_false"), "false_alerts_on_animals_per_min": permin("ev_false_animal"),
            "true_alerts": c["ev_true"], "gt_tracks": c["gt_tracks"], "gt_tracks_alerted": len(c["tta"]),
            "gt_tracks_with_alert_event": c["gt_with_event"], "alert_events": c["ev_true"] + c["ev_false"],
            "tta_median_frames": float(np.median(c["tta"])) if c["tta"] else None,
            "tta_median_s": float(np.median(c["tta"])) / fps if c["tta"] else None}


def configs():
    for t in TS:
        yield f"raw_t{t:.2f}", None, None, t
        for n in NS:
            yield f"N{n}_M{2 * n}_t{t:.2f}", n, 2 * n, t


def analyze(data):
    """{dataset: {seq: frames}} -> {dataset: {"overall": {cfg: rates}, "sequences": {seq: {cfg: rates}}}}."""
    res = {}
    for ds, seqs in data.items():
        if not seqs:
            continue
        r = res[ds] = {"overall": {}, "sequences": {s: {} for s in seqs}}
        for name, n, m, t in configs():
            tot = None
            for seq, frames in seqs.items():
                c = evaluate(frames, raw_alerts(frames, t) if n is None else alerts(frames, n, m, t))
                r["sequences"][seq][name] = rates(c, FPS[ds])
                tot = c if tot is None else {k: tot[k] + c[k] for k in c}
            r["overall"][name] = rates(tot, FPS[ds])
    return res


# ---------- reports ----------

def fmt(v, d=2):
    return "-" if v is None else f"{v:.{d}f}" if isinstance(v, float) else str(v)


def table(rows, birdsai):
    head = "| rule | t | recall | FP boxes/100f | false alerts/min | false alerts/100f |" + \
           (" false alerts on animals/min |" if birdsai else "") + " GT tracks alerted | median time-to-alert (frames) |"
    out = [head, "|" + "---|" * (head.count("|") - 1)]
    for name, r in rows.items():
        raw = name.startswith("raw")
        rule = "detector only" if raw else name.rsplit("_t", 1)[0].replace("_", " of ").replace("N", "").replace("M", "")
        cells = [rule, name.rsplit("_t", 1)[1], fmt(r["recall"], 3), fmt(r["fp_boxes_per_100f"], 1),
                 "-" if raw else fmt(r["false_alerts_per_min"]), "-" if raw else fmt(r["false_alerts_per_100f"], 3)]
        if birdsai:
            cells.append("-" if raw else fmt(r["false_alerts_on_animals_per_min"]))
        cells += ["-" if raw else f"{r['gt_tracks_alerted']}/{r['gt_tracks']}",
                  "-" if raw else fmt(r["tta_median_frames"], 1)]
        out.append("| " + " | ".join(cells) + " |")
    return out


def write(data, meta, out):
    res = analyze(data)
    (out / "tracking.json").write_text(json.dumps({"meta": meta, "results": res}, indent=1, default=float))
    md = ["# Track confirmation vs Person false alarms", "",
          f"Model `{meta.get('weights', '?')}`, ByteTrack (bytetrack.yaml defaults), detector conf {CONF}, "
          f"imgsz {IMGSZ}, IoU {IOU_THR}. Rule `N of M`: alert once a track scored >= t in N of its last M frames, "
          "then stays on while the track lives. `detector only` = every Person detection >= t, no tracker.",
          f"FA/min assumes {FPS} fps (not documented by either dataset). A false alert is a track confirmation "
          "whose box matches no GT person; FP boxes count every unmatched alert box per frame.", ""]
    for ds, r in res.items():
        md += [f"## {ds} (all sequences)", "", "Frames used per sequence (used / available): " +
               ", ".join(f"{s} {m['frames']}/{m['available']}" for s, m in meta["sequences"][ds].items()), ""]
        md += table(r["overall"], ds == "birdsai") + [""]
        t = f"{TS[1]:.2f}"
        md += [f"### {ds} per sequence, t = {t}", ""]
        for seq, rows in r["sequences"].items():
            md += [f"**{seq}**", ""] + table({k: v for k, v in rows.items() if k.endswith(t)}, ds == "birdsai") + [""]
    md += [f"Budget hit: {meta.get('budget_hit')}. Elapsed {meta.get('elapsed_min', 0):.0f} min on {meta.get('device')}."]
    (out / "tracking.md").write_text("\n".join(md))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, len(res), figsize=(5.5 * len(res), 4), squeeze=False)
        for ax, (ds, r) in zip(axes[0], res.items()):
            for n in NS:
                pts = [r["overall"][f"N{n}_M{2 * n}_t{t:.2f}"] for t in TS]
                ax.plot([p["false_alerts_per_min"] for p in pts], [p["recall"] or 0 for p in pts], "o-",
                        label=f"N={n}, M={2 * n}")
            ax.set(title=f"{ds}: points are t = {TS}", xlabel=f"false alerts per minute ({FPS[ds]:.0f} fps assumed)",
                   ylabel="frame-level Person recall (IoU 0.5)")
            ax.grid(alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(out / "tracking.png", dpi=120)
    except ImportError:
        print("matplotlib missing: no plot")
    return md


# ---------- Kaggle: data and tracking ----------

def frame_number(name):  # as prep_extra_data.py
    stem = Path(name).stem
    return int("".join(ch for ch in stem.rsplit("_", 1)[-1] if ch.isdigit()))


def monet_class(name):  # as prep_extra_data.py
    n = name.lower()
    if any(k in n for k in ("person", "human", "pedestrian")):
        return 0
    if any(k in n for k in ("vehicle", "car")):
        return 1
    return None


def to_8bit(im):  # as prep_extra_data.py
    from PIL import Image

    if not im.mode.startswith("I"):
        return im.convert("L")
    a = np.asarray(im, dtype=np.float32)
    lo, hi = np.percentile(a, (1, 99))
    return Image.fromarray(np.clip((a - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8))


def pad_to_aspect(im, aspect=640 / 512):  # as prep_extra_data.py
    from PIL import Image

    w, h = im.size
    nw, nh = (w, round(w / aspect)) if w / h > aspect else (round(h * aspect), h)
    g = im.convert("L")
    if (nw, nh) == (w, h):
        return g
    canvas = Image.new("L", (nw, nh), int(np.median(np.asarray(g))))
    canvas.paste(g, (0, 0))
    return canvas


def track_id(a):
    """MONET track id; the key name is not documented, so try the usual ones (None -> no time-to-alert)."""
    a = {**(a.get("attributes") or {}), **a}
    return next((a[k] for k in ("track_id", "trackId", "track", "instance_id", "object_id") if a.get(k) is not None),
                None)


def over_budget():
    return time.time() - START > BUDGET_S


def monet_sequences():
    """Yield (name, n_available, frame iterator) per MONET test sequence; frames are (grey array, gt, animals)."""
    import requests
    from PIL import Image

    s = requests.Session()
    s.headers["User-Agent"] = "Mozilla/5.0"
    r = s.get(MONET_TEST, timeout=60)  # sets the anonymous-guest FedAuth cookie
    folder = urllib.parse.parse_qs(urllib.parse.urlparse(r.url).query)["id"][0]
    api = f"{MONET_SITE}/_api/web"
    files = s.get(f"{api}/GetFolderByServerRelativeUrl('{urllib.parse.quote(folder)}')/Files",
                  headers={"Accept": "application/json;odata=nometadata"}, timeout=60).json()["value"]
    for f in sorted(files, key=lambda f: f["Name"]):
        if over_budget():
            return
        zpath = TMP / f["Name"]
        zpath.parent.mkdir(parents=True, exist_ok=True)
        url = f"{api}/GetFileByServerRelativeUrl('{urllib.parse.quote(f['ServerRelativeUrl'])}')/$value"
        t0 = time.time()
        with s.get(url, stream=True, timeout=600) as resp, open(zpath, "wb") as fh:
            resp.raise_for_status()
            for chunk in resp.iter_content(1 << 24):
                fh.write(chunk)
        assert zpath.stat().st_size == int(f["Length"]), f"{f['Name']}: truncated download"
        print(f"downloaded {f['Name']} {zpath.stat().st_size / 1e9:.2f} GB in {time.time() - t0:.0f} s", flush=True)
        with zipfile.ZipFile(zpath) as z:
            by_name = {Path(n).name: n for n in z.namelist() if Path(n).suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff")}
            for ann in sorted(n for n in z.namelist() if n.endswith(".json")):
                coco = json.loads(z.read(ann))
                if "images" not in coco:
                    continue
                cats = {c["id"]: c["name"] for c in coco["categories"]}
                print(ann, "categories", cats, "\n first image", coco["images"][:2],
                      "\n first annotation", coco.get("annotations", [])[:1], flush=True)
                boxes = defaultdict(list)
                for a in coco.get("annotations", []):
                    boxes[a["image_id"]].append(a)
                images = sorted(coco["images"], key=lambda i: frame_number(i["file_name"]))
                nums = [frame_number(i["file_name"]) for i in images]
                print(f" {len(images)} frames, {sum(b - a != 1 for a, b in zip(nums, nums[1:]))} gaps in numbering")

                def frames(images=images[:MAX_FRAMES["monet"]], boxes=boxes, cats=cats):
                    for info in images:
                        src = by_name.get(Path(info["file_name"]).name)
                        if src is None:
                            print("missing image", info["file_name"])
                            continue
                        a = np.asarray(to_8bit(Image.open(io.BytesIO(z.read(src))))).copy()
                        gt = []
                        for b in boxes.get(info["id"], []):
                            x, y, w, h = b["bbox"]
                            cls = monet_class(cats[b["category_id"]])
                            if cls is None:  # exclude region greyed out, as in the eval build
                                a[int(max(0, y)):int(y + h), int(max(0, x)):int(x + w)] = int(np.median(a))
                            elif cls == 0:
                                gt.append([track_id(b), x, y, x + w, y + h, 0])
                        yield a, gt, []

                yield f"{Path(f['Name']).stem}:{Path(ann).stem}", len(images), frames()
        zpath.unlink()


def birdsai_sequences():
    """Yield (name, n_available, frame iterator) for the chosen BIRDSAI TrainReal sequences."""
    from PIL import Image

    zpath = TMP / "birdsai_train_real.zip"
    zpath.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["wget", "-q", "-O", str(zpath), BIRDSAI_DEV_URL], check=True)
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
        rows = {}
        for n in sorted(n for n in names if n.endswith(".csv") and Path(n).parent.name == "annotations"):
            rows[Path(n).stem] = [[float(v) for v in r[:10]] + [0.0] * (10 - len(r[:10]))
                                  for r in csv.reader(io.TextIOWrapper(z.open(n))) if r and r[0].strip().lstrip("-").isdigit()]
        humans = {s: sum(int(r[6]) == 1 for r in rs) for s, rs in rows.items()}
        animals = {s: sum(int(r[6]) == 0 for r in rs) for s, rs in rows.items()}
        people = sorted((s for s in rows if humans[s]), key=lambda s: -humans[s])[:BIRDSAI_PEOPLE]
        only_animals = sorted((s for s in rows if not humans[s] and animals[s]), key=lambda s: -animals[s])[:BIRDSAI_ANIMALS]
        print("BIRDSAI people", {s: humans[s] for s in people}, "animals only", {s: animals[s] for s in only_animals})
        for seq in people + only_animals:
            files = sorted((n for n in names if n.endswith(".jpg") and Path(n).parent.name == seq), key=frame_number)
            nums = [frame_number(n) for n in files]
            if not files or nums != list(range(nums[0], nums[0] + len(nums))):  # CSV frame k = k-th file
                print(seq, "skipped: frame numbers have gaps")
                continue
            per = defaultdict(list)
            for r in rows[seq]:
                per[int(r[0])].append(r)

            def frames(files=files[:MAX_FRAMES["birdsai"]], per=per):
                for k, n in enumerate(files):
                    a = np.asarray(pad_to_aspect(Image.open(io.BytesIO(z.read(n)))))
                    rs = per.get(k, [])
                    gt = [[int(r[1]), r[2], r[3], r[2] + r[4], r[3] + r[5], int(r[9])] for r in rs if int(r[6]) == 1]
                    an = [[r[2], r[3], r[2] + r[4], r[3] + r[5]] for r in rs if int(r[6]) == 0]
                    yield a, gt, an

            yield f"{seq} ({'people' if seq in people else 'animals only'})", len(files), frames()
    zpath.unlink()


def track_sequence(weights, frames, name, device):
    """One fresh model + ByteTrack per sequence. Returns per-frame records (Person class only, pixel xyxy)."""
    from ultralytics import YOLO

    model = YOLO(weights)
    raw = {}

    def keep_raw(predictor):  # added before track() registers its tracker callback, so it sees the detections first
        b = predictor.results[0].boxes
        raw["d"] = [[round(s, 4), *(round(v, 1) for v in xy)]
                    for xy, c, s in zip(b.xyxy.tolist(), b.cls.tolist(), b.conf.tolist()) if int(c) == 0]

    model.add_callback("on_predict_postprocess_end", keep_raw)
    out, t0 = [], time.time()
    for k, (a, gt, animals) in enumerate(frames):
        if over_budget():
            print(f"{name}: time budget hit at frame {k}", flush=True)
            break
        r = model.track(np.repeat(a[..., None], 3, axis=2), tracker="bytetrack.yaml", persist=True, conf=CONF,
                        imgsz=IMGSZ, device=device, verbose=False)[0]
        b = r.boxes
        tracks = [] if b.id is None else [[int(i), round(s, 4), *(round(v, 1) for v in xy)] for xy, i, c, s in
                                          zip(b.xyxy.tolist(), b.id.tolist(), b.cls.tolist(), b.conf.tolist()) if int(c) == 0]
        out.append({"tracks": tracks, "raw": raw.pop("d", []), "gt": gt, "animals": animals})
        if k % 500 == 0:
            print(f"{name} frame {k}: {len(tracks)} person tracks, {len(gt)} GT, {k / max(time.time() - t0, 1e-6):.1f} fps, "
                  f"{(time.time() - START) / 60:.0f} min elapsed", flush=True)
    return out


def main():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.221", "lap>=0.5.12"], check=True)
    import torch

    weights = sorted(INPUT.rglob("weights/best.pt"))
    assert weights, "no trained weights attached"
    device = 0 if torch.cuda.is_available() else "cpu"
    meta = {"weights": str(weights[0]), "device": str(device), "fps_assumed": FPS, "conf": CONF, "imgsz": IMGSZ,
            "max_frames": MAX_FRAMES, "budget_min": BUDGET_S / 60, "budget_hit": False,
            "sequences": {"monet": {}, "birdsai": {}}}
    print(meta, flush=True)
    data = {"monet": {}, "birdsai": {}}
    for ds, source in (("monet", monet_sequences), ("birdsai", birdsai_sequences)):
        if over_budget():
            break
        for name, available, frames in source():
            data[ds][name] = track_sequence(weights[0], frames, name, device)
            meta["sequences"][ds][name] = {"frames": len(data[ds][name]), "available": available}
            meta["budget_hit"], meta["elapsed_min"] = over_budget(), (time.time() - START) / 60
            with gzip.open(OUT / "frames.json.gz", "wt") as fh:
                json.dump({"meta": meta, "data": data}, fh)
            md = write(data, meta, OUT)  # after every sequence, so a later failure keeps what was done
            if over_budget():
                break
    print("\n".join(md))


def clips():
    """Demo videos for the backend: the first frames of MONET test sequences that contain people, one BIRDSAI
    sequence with people and one with animals only. Grey 640x512 frames, mp4 (mp4v), with a JSON index."""
    import cv2

    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    index, done = [], {"monet": 0, "birdsai": 0}
    for ds, source in (("monet", monet_sequences), ("birdsai", birdsai_sequences)):
        n_videos, n_frames = CLIPS[ds]
        kinds = set()
        for name, _, frames in source():
            kind = "animals" if "animals only" in name else "people"
            if ds == "birdsai" and kind in kinds:
                continue
            buf, people = [], 0
            for a, gt, _ in frames:
                buf.append(a)
                people += len(gt)
                if len(buf) == n_frames:
                    break
            if ds == "monet" and people == 0:
                continue
            safe = "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")[:60]
            path = OUT / "clips" / f"{ds}_{safe}.mp4"
            h, w = buf[0].shape[:2]
            vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS[ds], (w, h))
            for a in buf:
                vw.write(cv2.cvtColor(a, cv2.COLOR_GRAY2BGR) if a.ndim == 2 else a)
            vw.release()
            index.append({"file": path.name, "dataset": ds, "sequence": name, "kind": kind, "frames": len(buf),
                          "fps": FPS[ds], "width": w, "height": h, "person_boxes": people})
            print("clip", index[-1], flush=True)
            kinds.add(kind)
            done[ds] += 1
            if done[ds] >= n_videos:
                break
    (OUT / "clips" / "clips.json").write_text(json.dumps(index, indent=2))


def merge_study():
    """MODE = "merge" (CPU notebook thermal-track-merge): re-score the tracks saved by thermal-track (frames.json.gz,
    a kernel source) at the default alert rule (5 of 10 at 0.40), with and without merging alerts across tracker
    ID switches. The harm check is gt_tracks_with_alert_event: a merge must not take a person's own alert away."""
    src = sorted(INPUT.rglob("frames.json.gz"))
    assert src, "attach the thermal-track notebook output"
    data = json.load(gzip.open(src[0], "rt"))["data"]
    rows = []
    for ds, seqs in data.items():
        for gap, dist in MERGE_GRID:
            tot = None
            for frames in seqs.values():
                c = evaluate(frames, alerts(frames, 5, 10, 0.40, gap, dist))
                tot = c if tot is None else {k: tot[k] + c[k] for k in c}
            rows.append({"dataset": ds, "merge_frames": gap, "merge_dist": dist, **rates(tot, FPS[ds])})
    (OUT / "merge.json").write_text(json.dumps(rows, indent=1, default=float))
    md = ["# Merging alerts across tracker ID switches (5 of 10 at 0.40)", "",
          "merge_frames 0 = no merging. People alerted = GT people inside an alerting box at least once; with own "
          "alert = GT people that got their own alert event (a merge that hides a different person lowers it).", "",
          "| data | merge frames | merge dist (box sizes) | alert events | events/min | false alerts/min | true alerts "
          "| GT people | people alerted | with own alert | true alerts per person |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        per = r["true_alerts"] / r["gt_tracks_with_alert_event"] if r["gt_tracks_with_alert_event"] else None
        md.append(f"| {r['dataset']} | {r['merge_frames']} | {r['merge_dist']} | {r['alert_events']} | "
                  f"{fmt(r['alert_events'] / r['minutes'] if r['minutes'] else None)} | {fmt(r['false_alerts_per_min'])} | "
                  f"{r['true_alerts']} | {r['gt_tracks']} | {r['gt_tracks_alerted']} | {r['gt_tracks_with_alert_event']} | "
                  f"{fmt(per)} |")
    (OUT / "merge.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def pi_track(dets, tracker_cfg):
    """ByteTrack over saved detections ([x0, y0, x1, y1, score, class] per frame), as backend/app/tracking/tracker.py.
    -> per frame the Person tracks [id, score, x0, y0, x1, y1]."""
    from types import SimpleNamespace

    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker

    buffer, match_thresh, fuse = tracker_cfg
    bt = BYTETracker(SimpleNamespace(tracker_type="bytetrack", track_high_thresh=0.25, track_low_thresh=0.1,
                                     new_track_thresh=0.25, track_buffer=buffer, match_thresh=match_thresh,
                                     fuse_score=fuse))
    out = []
    for d in dets:
        rows = bt.update(Boxes(np.array(d, np.float32).reshape(-1, 6), (512, 640)))
        out.append([[int(r[4]), float(r[5]), *map(float, r[:4])] for r in rows if int(r[6]) == 0])
    return out


def pi_job(job):
    """One sequence at one stride, start offset and tracker setting -> [(key, counts)] for each rule."""
    seq, stride, offset, tracker_cfg, rules = job
    part = PI_DATA[seq][offset::stride]
    frames = [{"tracks": tr, "gt": fr["gt"], "animals": []}
              for tr, fr in zip(pi_track([fr["dets"] for fr in part], tracker_cfg), part)]
    merge = round(PI_MERGE_S * FPS["monet"] / stride)
    return [((seq, stride, tracker_cfg, r), evaluate(frames, alerts(frames, *r, merge, 1.0))) for r in rules]


def pi_pick(rows, budget):
    """The setting that alerts on the most people with at most `budget` false alerts per minute; ties: more people
    with their own alert, then the faster one. rows: {setting: rates}. Fixed before any result was seen."""
    ok = {k: r for k, r in rows.items() if r["false_alerts_per_min"] <= budget}
    return max(ok, key=lambda k: (ok[k]["gt_tracks_alerted"] / ok[k]["gt_tracks"],
                                  ok[k]["gt_tracks_with_alert_event"] / ok[k]["gt_tracks"],
                                  -(ok[k]["tta_median_s"] or 1e9))) if ok else None


def pi_study():
    """MODE = "pi" (notebook thermal-track-pi; kernel source: the small YOLO26n model of backend/raspberry-pi.env).
    Detect once on every MONET test frame, then replay the tracker and the rule on every stride-th frame, from each
    start offset. The false-alert budget is what the same model gives at 30 fps with the backend defaults. Cross-check:
    pick on one sequence, score on the other."""
    global PI_DATA
    import multiprocessing as mp

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.221", "lap>=0.5.12"], check=True)
    weights = sorted(INPUT.rglob("weights/best.pt"))
    assert len(weights) == 1, weights
    from ultralytics import YOLO

    model, PI_DATA = YOLO(weights[0]), {}
    for name, available, frames in monet_sequences():
        PI_DATA[name] = []
        for a, gt, _ in frames:  # rect=False: the backend's fixed 640x640 input
            b = model.predict(np.repeat(a[..., None], 3, axis=2), conf=CONF, imgsz=IMGSZ, rect=False, verbose=False)[0].boxes
            PI_DATA[name].append({"dets": np.round(b.data.cpu().numpy(), 4).tolist(), "gt": gt})
        print(f"{name}: {len(PI_DATA[name])}/{available} frames, {(time.time() - START) / 60:.0f} min", flush=True)
    with gzip.open(OUT / "detections.json.gz", "wt") as fh:
        json.dump(PI_DATA, fh, default=float)

    jobs = [(s, 1, 0, PI_DEFAULT[0], [PI_DEFAULT[1]]) for s in PI_DATA]
    jobs += [(s, PI_PICK, o, tc, PI_RULES) for s in PI_DATA for o in range(PI_PICK) for tc in PI_TRACKERS]
    res = {}

    def run(jobs):
        tot = {}
        with mp.get_context("fork").Pool() as pool:
            for i, part in enumerate(pool.imap_unordered(pi_job, jobs)):
                for (seq, stride, tc, rule), c in part:
                    for s in (seq, "all"):
                        k = (s, stride, tc, rule)
                        tot[k] = {x: tot[k][x] + c[x] for x in c} if k in tot else c
                if i % 20 == 0:
                    print(f"job {i}/{len(jobs)}, {(time.time() - START) / 60:.0f} min", flush=True)
        res.update({k: rates(c, FPS["monet"] / k[1]) for k, c in tot.items()})

    run(jobs)

    def at(seq, stride):
        return {k[2:]: r for k, r in res.items() if k[:2] == (seq, stride)}

    base = {s: res[(s, 1, *PI_DEFAULT)] for s in (*PI_DATA, "all")}
    pick = pi_pick(at("all", PI_PICK), base["all"]["false_alerts_per_min"])
    shown = {PI_DEFAULT, PI_QUIET, *([pick, (PI_DEFAULT[0], pick[1])] if pick else [])}
    run([(s, k, o, tc, [r]) for s in PI_DATA for k in PI_STRIDES if k != PI_PICK for o in range(k) for tc, r in shown])
    lines = ["| data | fps | track_buffer, match_thresh, fuse_score | rule, t | false alerts/min | people alerted | "
             "with own alert | median time to alert (s) | recall |", "|---|---|---|---|---|---|---|---|---|"]

    def row(seq, stride, cfg, note=""):
        r = res[(seq, stride, *cfg)]
        pct = [f"{r[k] / r['gt_tracks']:.1%}" for k in ("gt_tracks_alerted", "gt_tracks_with_alert_event")]
        lines.append(f"| {seq}{note} | {FPS['monet'] / stride:g} | {cfg[0]} | {cfg[1][0]} of {cfg[1][1]}, {cfg[1][2]} | "
                     f"{r['false_alerts_per_min']:.2f} | {pct[0]} | {pct[1]} | {fmt(r['tta_median_s'])} | {r['recall']:.3f} |")

    row("all", 1, PI_DEFAULT, " (reference)")
    for k in PI_STRIDES:
        row("all", k, PI_DEFAULT, " (defaults)")
        row("all", k, PI_QUIET, " (quieter, in raspberry-pi.env)")
        if pick:
            row("all", k, pick, " (**pick**)")
            row("all", k, (PI_DEFAULT[0], pick[1]), " (picked rule, default tracker)")
    for a in PI_DATA:  # cross-check
        p = pi_pick(at(a, PI_PICK), base[a]["false_alerts_per_min"])
        for b in PI_DATA:
            if b != a:
                row(b, 1, PI_DEFAULT, " (reference)")
                row(b, PI_PICK, PI_DEFAULT, " (defaults)")
                row(b, PI_PICK, PI_QUIET, " (quieter, in raspberry-pi.env)")
                if p:
                    row(b, PI_PICK, p, f" (picked on {a})")
    lines += ["", "Best setting per tracker setting, or per rule, within the budget at the pick's frame rate:", "", *lines[:2]]
    now = at("all", PI_PICK)
    for group in [[k for k in now if k[0] == tc] for tc in PI_TRACKERS] + [[k for k in now if k[1] == r] for r in PI_RULES]:
        p = pi_pick({k: now[k] for k in group}, base["all"]["false_alerts_per_min"])
        if p:
            row("all", PI_PICK, p)
    (OUT / "pi.json").write_text(json.dumps({"weights": str(weights[0]), "pick": pick, "merge_s": PI_MERGE_S, "rows": [
        {"data": k[0], "stride": k[1], "tracker": k[2], "rule": k[3], **r} for k, r in res.items()]}, default=float))
    (OUT / "pi.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def selfcheck():
    box, far = [10, 10, 20, 30], [50, 50, 60, 60]
    frames = []
    for f in range(60):  # 60 frames at 1 fps = 1 minute
        tracks = [[1, 0.9, *box], [3, 0.2, 80, 80, 90, 90]]  # track 1 on GT person 7; track 3 low score on ignore box
        if f in (0, 3, 6):
            tracks.append([2, 0.9, *far])  # flickering false track on an animal
        frames.append({"tracks": tracks, "raw": [[0.9, *box], [0.2, 80, 80, 90, 90]],
                       "gt": [[7, *box, 0], [9, 80, 80, 90, 90, 1]], "animals": [[45, 45, 65, 65]]})

    def run(n, m, t):
        return evaluate(frames, alerts(frames, n, m, t))

    c = run(1, 1, 0.25)
    assert (c["tp"], c["npos"], c["fp"], c["fp_animal"], c["ev_true"], c["ev_false"], c["tta"]) == (60, 60, 3, 3, 1, 1, [0]), c
    r = rates(c, fps=1.0)
    assert r["minutes"] == 1.0 and r["false_alerts_per_min"] == 1.0 and abs(r["false_alerts_per_100f"] - 100 / 60) < 1e-9
    assert r["false_alerts_on_animals_per_min"] == 1.0 and r["recall"] == 1.0 and r["tta_median_s"] == 0.0
    assert rates(dict(c, frames=1800), fps=30.0)["false_alerts_per_min"] == 1.0  # 1800 frames at 30 fps = 1 min
    c = run(3, 6, 0.25)  # track 1 confirmed at frame 2; track 2 has 2 hits in any 6-frame window -> never
    assert (c["tp"], c["fp"], c["ev_false"], c["tta"], c["gt_tracks"]) == (58, 0, 0, [2], 1), c
    c = run(3, 7, 0.25)  # window of 7 holds frames 0, 3, 6 -> track 2 confirmed at frame 6, one box, one event
    assert (c["fp"], c["ev_false"], c["ev_false_animal"]) == (1, 1, 1), c
    c = run(1, 2, 0.1)  # track 3 now alerts, but sits on an ignore box: neither hit nor false alarm
    assert (c["tp"], c["fp"], c["ev_false"], c["npos"]) == (60, 3, 1, 60), c
    c = run(10, 20, 0.95)  # nothing passes t: recall 0, time-to-alert undefined
    assert c["tp"] == 0 and c["tta"] == [] and rates(c, 1.0)["tta_median_frames"] is None
    c = evaluate(frames, raw_alerts(frames, 0.25))
    assert (c["tp"], c["fp"], c["ev_false"]) == (60, 0, 0), c
    res = analyze({"monet": {"s": frames}})["monet"]["overall"]
    assert res["N3_M6_t0.25"]["recall"] == 58 / 60 and len(res) == len(TS) * (len(NS) + 1)
    assert inside(far, [45, 45, 65, 65]) and not inside(box, [45, 45, 65, 65])
    assert match([(0.5, box), (0.9, box)], [[7, *box, 0]]) == [None, 0]  # higher score takes the GT box
    # merging: an ID switch (track 1 lost at frame 29, track 4 on the same person from 31) alerts once, not twice
    sw = [{"tracks": [] if f == 30 else [[1 if f < 30 else 4, 0.9, *box]], "raw": [], "gt": [[7, *box, 0]],
           "animals": []} for f in range(60)]
    base, merged = evaluate(sw, alerts(sw, 3, 6, 0.25)), evaluate(sw, alerts(sw, 3, 6, 0.25, 30, 1.0))
    assert (base["ev_true"], merged["ev_true"], base["gt_with_event"], merged["gt_with_event"]) == (2, 1, 1, 1)
    assert evaluate(sw, alerts(sw, 3, 6, 0.25, 1, 1.0))["ev_true"] == 2  # gap longer than merge_frames
    far_sw = [dict(fr, tracks=[[4, 0.9, *far]] if f > 30 else fr["tracks"]) for f, fr in enumerate(sw)]
    assert sum(new for cur in alerts(far_sw, 3, 6, 0.25, 30, 1.0) for *_, new in cur) == 2  # too far: new alert
    # a second person beside a still-visible alerted track is never merged into it
    side = [12, 10, 22, 30]
    two = [{"tracks": [[1, 0.9, *box]] + ([[2, 0.9, *side]] if f >= 10 else []), "raw": [],
            "gt": [[7, *box, 0], [8, *side, 0]], "animals": []} for f in range(30)]
    assert evaluate(two, alerts(two, 3, 6, 0.25, 30, 3.0))["gt_with_event"] == 2
    # the Raspberry Pi pick: most people alerted within the false-alert budget
    r = {"gt_tracks": 10, "gt_tracks_with_alert_event": 5, "tta_median_s": 1.0}
    rows = {"many": {**r, "gt_tracks_alerted": 9, "false_alerts_per_min": 9.0},
            "ok": {**r, "gt_tracks_alerted": 8, "false_alerts_per_min": 4.0},
            "slow": {**r, "gt_tracks_alerted": 8, "false_alerts_per_min": 1.0, "tta_median_s": 2.0}}
    assert pi_pick(rows, 5.0) == "ok" and pi_pick(rows, 0.5) is None
    assert PI_DEFAULT[0] in PI_TRACKERS and PI_DEFAULT[1] in PI_RULES
    print("selfcheck ok")


if __name__ == "__main__":
    selfcheck()  # cheap and offline; runs before every Kaggle run too
    if "--analyze" in sys.argv:  # re-run the alert analysis on a downloaded frames.json.gz, next to it
        p = Path(sys.argv[sys.argv.index("--analyze") + 1])
        d = json.load(gzip.open(p, "rt"))
        print("\n".join(write(d["data"], d["meta"], p.parent)))
    elif "--selfcheck" not in sys.argv:
        {"clips": clips, "merge": merge_study, "pi": pi_study}.get(MODE, main)()
