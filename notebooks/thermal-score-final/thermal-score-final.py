"""Kaggle CPU notebook: one evaluator for every model family, computed from prediction dumps.

Inputs (kernel_sources): training notebooks (<run>_preds_hit_val/test.json) and the thermal-eval notebook
(<run>_preds_<set>.json). Each dump holds predictions at confidence 0.001 plus ground truth, so YOLO and RF-DETR
are scored by the same code. Writes /kaggle/working/scores.json and scores.md.

Per run and set:
  AP50, AP50-95, AP25 per class and mean (classes with ground truth only), COCO-style 101-point AP, top 100
  detections per image; ignore boxes (BIRDSAI interpolated labels) neither count as misses nor as false alarms.
  Vehicle view: Car and OtherVehicle merged into one class before scoring.
  Operating threshold: the lowest score at which this run's own HIT val precision is >= 0.9 (all classes).
  At that threshold: recall overall, by person size bin, by altitude band and day/night (HIT sets);
  false alarms per 100 frames; on BIRDSAI, Person detections on animals per 100 frames that contain animals.
  Person recall at 0.1 and 1 false positives per image. 95% cluster-bootstrap CI (clusters = capture date or
  video sequence, 200 resamples) for Person AP50 and mean AP50.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
CLASSES = ["Person", "Car", "Bicycle", "OtherVehicle"]
PERSON, CAR, OTHER = 0, 1, 3
VEHICLE_VIEW = {0: 0, 1: 1, 2: 2, 3: 1}  # OtherVehicle -> Car ("Vehicle")
MAX_DETS = 100
TARGET_PRECISION = 0.9
MIN_CLUSTERS = 5  # bootstrap CIs need at least this many capture dates / sequences
SIZE_BINS = [(0, 8), (8, 12), (12, 16), (16, 24), (24, 32), (32, 1e9)]  # sqrt(box area) in pixels
HIT_NAME = re.compile(r"^(\d)_(\d+)_(\d+)_(\d)_(\d+)$")  # daynight_altitude_angle_weather_frame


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


def class_dets(images, cls, thr):
    """All detections of one class: per cluster, the (score, tp) list and the positives count."""
    by_cluster = defaultdict(lambda: ([], 0))
    for im in images.values():
        dets, _ = match_image(im["pred"], im["gt"], cls, thr)
        npos = sum(1 for g in im["gt"] if g[0] == cls and not g[5])
        d, n = by_cluster[im["cluster"]]
        by_cluster[im["cluster"]] = (d + dets, n + npos)
    return dict(by_cluster)


def ap(images, cls, thr):
    by = class_dets(images, cls, thr)
    dets = [x for d, _ in by.values() for x in d]
    npos = sum(n for _, n in by.values())
    return ap_from([s for s, _ in dets], [t for _, t in dets], npos)


def present(images):
    return sorted({g[0] for im in images.values() for g in im["gt"] if not g[5]})


def ap_table(images):
    """Per-class AP25 / AP50 / AP50-95 and their means over classes that have ground truth."""
    classes = present(images)
    per = {}
    for c in classes:
        by = {thr: class_dets(images, c, thr) for thr in [0.25] + [round(0.5 + 0.05 * i, 2) for i in range(10)]}
        pool = lambda b: ([s for d, _ in b.values() for s, _ in d], [t for d, _ in b.values() for _, t in d],
                          sum(n for _, n in b.values()))
        a = {thr: ap_from(*pool(b)) for thr, b in by.items()}
        per[CLASSES[c]] = {"AP25": a[0.25], "AP50": a[0.5], "AP50_95": float(np.mean([a[t] for t in a if t >= 0.5]))}
    mean = lambda k: float(np.mean([v[k] for v in per.values()])) if per else None
    return {"per_class": per, "mAP25": mean("AP25"), "mAP50": mean("AP50"), "mAP50_95": mean("AP50_95")}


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


def at_threshold(images, t, animal_set):
    """Recall, size-bin and condition recall, and false alarms with detections at score >= t, IoU 0.5."""
    found, total = defaultdict(int), defaultdict(int)
    fp_all = frames_with_animals = person_on_animal = 0
    for stem, im in images.items():
        hit = HIT_NAME.match(stem)
        conds = [f"{'night' if hit.group(1) == '1' else 'day'}", alt_band(int(hit.group(2)))] if hit else []
        for c in {g[0] for g in im["gt"]} | {p[0] for p in im["pred"]}:
            dets, taken = match_image(im["pred"], im["gt"], c, 0.5, min_score=t)
            fp_all += sum(1 for _, tp in dets if not tp)
            for j, g in enumerate(im["gt"]):
                if g[0] != c or g[5]:
                    continue
                keys = ["all", f"{CLASSES[c]}"] + ([f"Person_{size_label(px_size(g, im))}"] if c == PERSON else []) \
                    + [f"{CLASSES[c]}_{k}" for k in conds]
                for k in keys:
                    total[k] += 1
                    found[k] += j in taken
        if animal_set and im["animals"]:
            frames_with_animals += 1
            dets, taken = match_image(im["pred"], im["gt"], PERSON, 0.5, min_score=t)
            person_fp = [p for p in im["pred"] if p[0] == PERSON and p[5] >= t]
            matched_boxes = {tuple(im["gt"][j][1:5]) for j in taken}
            for p in person_fp:
                if any(on_animal(p[1:5], a[1:5]) for a in im["animals"]) and \
                        not any(iou(p[1:5], list(b)) >= 0.5 for b in matched_boxes):
                    person_on_animal += 1
    out = {"recall": {k: round(found[k] / total[k], 4) for k in sorted(total)}, "support": dict(total),
           "false_alarms_per_100_frames": round(100 * fp_all / max(len(images), 1), 2)}
    if animal_set:
        out["person_on_animal_per_100_animal_frames"] = round(100 * person_on_animal / max(frames_with_animals, 1), 2)
        out["frames_with_animals"] = frames_with_animals
    return out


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


def size_label(px):
    lo, hi = next((lo, hi) for lo, hi in SIZE_BINS if lo <= px < hi)
    return f"{lo}-{int(hi)}px" if hi < 1e9 else f">{lo}px"


def recall_at_fppi(images, cls, levels=(0.1, 1.0)):
    by = class_dets(images, cls, 0.5)
    dets = sorted((x for d, _ in by.values() for x in d), key=lambda d: -d[0])
    npos = sum(n for _, n in by.values())
    out, tp, fp = {}, 0, 0
    best = {lv: 0.0 for lv in levels}
    for s, t in dets:
        tp, fp = tp + t, fp + (1 - t)
        for lv in levels:
            if fp / len(images) <= lv:
                best[lv] = tp / npos if npos else 0.0
    for lv in levels:
        out[f"Person_recall_at_{lv}_fppi"] = round(best[lv], 4)
    return out


def bootstrap(images, n=200, seed=0):
    """95% CI over clusters for Person AP50 (if present) and mean AP50."""
    clusters = sorted({im["cluster"] for im in images.values()})
    classes = present(images)
    by = {c: class_dets(images, c, 0.5) for c in classes}
    rng = np.random.default_rng(seed)
    person, mean = [], []
    for _ in range(n):
        pick = rng.choice(clusters, size=len(clusters), replace=True)
        aps = {}
        for c in classes:
            dets = [x for k in pick for x in by[c].get(k, ([], 0))[0]]
            npos = sum(by[c].get(k, ([], 0))[1] for k in pick)
            aps[c] = ap_from([s for s, _ in dets], [t for _, t in dets], npos)
        valid = [v for v in aps.values() if v is not None]
        mean.append(np.mean(valid) if valid else np.nan)
        if aps.get(PERSON) is not None:
            person.append(aps[PERSON])
    # fewer than MIN_CLUSTERS groups (e.g. a fold's 3 test dates) gives no usable interval
    ci = lambda v: [round(float(np.nanpercentile(v, 2.5)), 4), round(float(np.nanpercentile(v, 97.5)), 4)]         if v and len(clusters) >= MIN_CLUSTERS else None
    return {"clusters": len(clusters), "Person_AP50_CI95": ci(person), "mAP50_CI95": ci(mean)}


def animal_split(images):
    """BIRDSAI Person AP50 with and without animals: are animal confusions what sinks the score?

    no_animal_frames: only frames with no animal box. animal_frames: the rest. animals_masked: every frame, with
    Person predictions on an animal removed (an oracle mask, as if a perfect animal filter ran first).
    """
    free = {k: v for k, v in images.items() if not v["animals"]}
    withn = {k: v for k, v in images.items() if v["animals"]}
    masked = {k: {**v, "pred": [p for p in v["pred"] if not (p[0] == PERSON and any(on_animal(p[1:5], a[1:5]) for a in v["animals"]))]}
              for k, v in images.items()}
    npos = lambda ims: sum(1 for v in ims.values() for g in v["gt"] if g[0] == PERSON and not g[5])
    r = lambda x: None if x is None else round(x, 4)
    return {"all": r(ap(images, PERSON, 0.5)), "no_animal_frames": r(ap(free, PERSON, 0.5)),
            "animal_frames": r(ap(withn, PERSON, 0.5)), "animals_masked": r(ap(masked, PERSON, 0.5)),
            "frames": {"no_animal": len(free), "animal": len(withn)}, "persons": {"no_animal": npos(free), "animal": npos(withn)}}


def negative_sequences(persons_by_seq):
    """BIRDSAI TrainReal sequences given to training as animal hard negatives: every other sequence, in name order,
    among those with no person box. The rest stay in the dev set (birdsai_devB). Identical in hituav_train.py and score.py."""
    return set(sorted(s for s, n in persons_by_seq.items() if n == 0)[::2])


def dev_b(images):
    """birdsai_dev without the sequences that animalneg runs train on, so every model is scored on the same frames."""
    persons = Counter()
    for im in images.values():
        persons[im["cluster"]] += sum(1 for g in im["gt"] if g[0] == PERSON)
    neg = negative_sequences(persons)
    return {k: v for k, v in images.items() if v["cluster"] not in neg}


def add_dump(dumps, d):
    """File one prediction dump under its run; birdsai_dev also gives birdsai_devB."""
    if d["set"] == "birdsai_dev":
        dumps[d["run"]]["birdsai_devB"] = dev_b(d["images"])
    if "_animalneg" in d["run"] and d["set"].startswith("birdsai_dev"):
        return  # these runs trained on some birdsai_dev sequences: only birdsai_devB is a fair score
    dumps[d["run"]][d["set"]] = d["images"]


def score_set(raw, t, animal_set):
    images = prepare(raw)
    vehicle = ap_table(prepare(raw, VEHICLE_VIEW))
    return {"images": len(images), "aps": ap_table(images),
            "vehicle_view": {"mAP50": vehicle["mAP50"], "per_class_AP50": {k: v["AP50"] for k, v in vehicle["per_class"].items()}},
            "threshold": t, "at_threshold": at_threshold(images, t, animal_set) if t is not None else None,
            **(recall_at_fppi(images, PERSON) if PERSON in present(images) else {}),
            "bootstrap": bootstrap(images),
            **({"person_ap50_animal_split": animal_split(images)} if animal_set else {})}


def main():
    dumps = defaultdict(dict)
    for p in sorted(INPUT.rglob("*_preds_*.json")):
        add_dump(dumps, json.loads(p.read_text()))
    assert dumps, "no prediction dumps attached"
    scores = {}
    for run, sets in dumps.items():
        t = operating_threshold(prepare(sets["hit_val"])) if "hit_val" in sets else None
        scores[run] = {name: score_set(images, t, name.startswith("birdsai"))
                       for name, images in sorted(sets.items()) if name != "hit_val"}
        print(run, "threshold", t, flush=True)
    (OUT / "scores.json").write_text(json.dumps(scores, indent=2))
    (OUT / "scores.md").write_text(table(scores))
    print(table(scores))


def table(scores):
    rows = ["| run | set | mAP50 [95% CI] | mAP50-95 | mAP25 | Person AP50 [95% CI] | Vehicle AP50 | threshold | "
            "Person recall | Person <12 px recall | false alarms /100 frames | person-on-animal /100 |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda v: "n/a" if v is None else f"{v:.3f}"
    for run, sets in scores.items():
        for name, s in sets.items():
            a, b, at = s["aps"], s["bootstrap"], s["at_threshold"] or {}
            rec = at.get("recall", {})
            small = [rec.get(k) for k in ("Person_0-8px", "Person_8-12px")]
            sup = [at.get("support", {}).get(k, 0) for k in ("Person_0-8px", "Person_8-12px")]
            small_rec = (sum(r * n for r, n in zip(small, sup) if r is not None) / sum(sup)) if sum(sup) else None
            person = a["per_class"].get("Person", {}).get("AP50")
            ci = lambda c: f" [{c[0]:.3f}-{c[1]:.3f}]" if c else ""
            rows.append(f"| {run} | {name} | {f(a['mAP50'])}{ci(b['mAP50_CI95'])} | {f(a['mAP50_95'])} | {f(a['mAP25'])} | "
                        f"{f(person)}{ci(b['Person_AP50_CI95'])} | {f(s['vehicle_view']['per_class_AP50'].get('Car'))} | "
                        f"{f(s['threshold'])} | {f(rec.get('Person'))} | {f(small_rec)} | "
                        f"{at.get('false_alarms_per_100_frames', 'n/a')} | {at.get('person_on_animal_per_100_animal_frames', 'n/a')} |")
    return "\n".join(rows) + "\n"


def selfcheck():
    assert prepare({"a": {"pred": [[4, 0, 0, .1, .1, .9], [0, 0, 0, .1, .1, .5]], "gt": []}})["a"]["pred"] == [[0, 0, 0, .1, .1, .5]]
    box = lambda c, x, s=None, ign=0: [c, x, 0.1, x + 0.1, 0.2] + ([s] if s is not None else [ign])
    # perfect detector on two images -> AP 1 at every IoU
    imgs = {"a": {"w": 100, "h": 100, "cluster": "c1", "animals": [], "gt": [box(0, 0.1)], "pred": [box(0, 0.1, 0.9)]},
            "b": {"w": 100, "h": 100, "cluster": "c2", "animals": [], "gt": [box(0, 0.5)], "pred": [box(0, 0.5, 0.8)]}}
    t = ap_table(prepare(imgs))
    assert t["mAP50"] == 1.0 and t["mAP50_95"] == 1.0 and t["mAP25"] == 1.0, t
    # a higher-scored false positive first: precision 0, 1/2, 2/3 -> envelope 2/3 at every recall point -> AP 0.667
    imgs["a"]["pred"].append(box(0, 0.7, 0.95))
    assert abs(ap(prepare(imgs), 0, 0.5) - 2 / 3) < 1e-6
    # an ignore box: a detection on it is neither TP nor FP, and the box is not a miss
    imgs["b"]["gt"].append(box(0, 0.7, ign=1))
    imgs["b"]["pred"].append(box(0, 0.7, 0.99))
    assert abs(ap(prepare(imgs), 0, 0.5) - 2 / 3) < 1e-6
    # vehicle view merges OtherVehicle into Car
    v = {"a": {"w": 100, "h": 100, "cluster": "c", "animals": [], "gt": [box(3, 0.1)], "pred": [box(1, 0.1, 0.9)]}}
    assert ap_table(prepare(v))["mAP50"] == 0.0 and ap_table(prepare(v, VEHICLE_VIEW))["mAP50"] == 1.0
    # operating threshold: scores 0.9 TP, 0.8 FP, 0.7 TP, 0.6 FP -> precision 1, .5, .67, .5 -> lowest >= .9 is 0.9
    val = {"a": {"w": 100, "h": 100, "cluster": "c", "animals": [],
                 "gt": [box(0, 0.1), box(0, 0.5)], "pred": [box(0, 0.1, 0.9), box(0, 0.3, 0.8), box(0, 0.5, 0.7), box(0, 0.7, 0.6)]}}
    assert operating_threshold(val) == 0.9
    # at threshold 0.75: recall 1/2, one false alarm in one frame; 10x10 px person lands in the 8-12 px bin
    at = at_threshold(prepare(val), 0.75, animal_set=True)
    assert at["recall"]["Person"] == 0.5 and at["false_alarms_per_100_frames"] == 100.0, at
    assert at["support"]["Person_8-12px"] == 2, at
    # person-on-animal: an unmatched person box centred on an animal counts once
    val["a"]["animals"] = [[0, 0.25, 0.05, 0.45, 0.25]]
    assert at_threshold(prepare(val), 0.75, animal_set=True)["person_on_animal_per_100_animal_frames"] == 100.0
    # animal split: the 0.8 false positive sits on the animal; masking it lifts AP from 0.833 to 1.0
    seqs = {f"{c}{i}": {"cluster": c, "gt": [box(0, 0.1)] if c == "s1" else []} for i, c in enumerate(["s1", "s2", "s3", "s2"])}
    assert sorted(dev_b(seqs)) == ["s10", "s32"]  # s2 (first animal-only sequence by name) goes to training
    filed = defaultdict(dict)
    for run in ("m_s0", "m_animalneg_s0"):
        for st in ("birdsai_dev", "birdsai_dev@invert", "monet_test"):
            add_dump(filed, {"run": run, "set": st, "images": seqs})
    assert sorted(filed["m_s0"]) == ["birdsai_dev", "birdsai_dev@invert", "birdsai_devB", "monet_test"]
    assert sorted(filed["m_animalneg_s0"]) == ["birdsai_devB", "monet_test"]
    sp = animal_split(prepare(val))
    assert sp["frames"] == {"no_animal": 0, "animal": 1} and sp["no_animal_frames"] is None, sp
    assert sp["animals_masked"] > sp["all"], sp
    # HIT file names give condition keys
    hit = {"1_130_90_0_04077": {"w": 640, "h": 512, "cluster": "d", "animals": [], "gt": [box(0, 0.1)], "pred": [box(0, 0.1, 0.9)]}}
    assert at_threshold(prepare(hit), 0.5, False)["recall"]["Person_night"] == 1.0
    assert "Person_alt120-130" in at_threshold(prepare(hit), 0.5, False)["recall"]
    assert recall_at_fppi(prepare(imgs), PERSON)["Person_recall_at_1.0_fppi"] == 1.0
    b = bootstrap(prepare(imgs), n=20)
    assert b["clusters"] == 2 and b["mAP50_CI95"] is None  # too few clusters for an interval
    print("selfcheck ok")


if __name__ == "__main__":
    selfcheck()  # cheap; runs before every Kaggle scoring too
    if "--selfcheck" not in sys.argv:
        main()
