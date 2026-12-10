"""Kaggle CPU notebook: fetch extra thermal datasets and convert them to the project's YOLO layout.

Output (/kaggle/working, attached to later notebooks via kernel_sources):
  monet/images/{train,val,test}, monet/labels/...   MONET (CC BY 4.0): person -> Person, vehicle -> Car, exclude -> greyed out
  monet/stats.json
  birdsai/images/test, birdsai/labels/test   held-out test set (TestReal): night thermal video, humans -> Person (0)
  birdsai/flags/test/<stem>.txt              "occluded noisy" per person box (noisy = interpolated label)
  birdsai/animals/test/<stem>.txt            animal boxes, kept apart for false-alarm counting
  birdsai/stats.json
  birdsai_dev/...                            same layout from TrainReal: out-of-domain dev set, never trained on
BIRDSAI frames are padded (median grey, right/bottom) to HIT-UAV's 5:4 shape so no model squashes them.
Classes follow HIT-UAV: 0 Person, 1 Car, 2 Bicycle, 3 OtherVehicle.
Self-check without network:  python prep_extra_data.py --selfcheck
"""
import csv
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import requests
from PIL import Image

OUT = Path("/kaggle/working")
TMP = Path("/tmp/extra")
NAMES = "nc: 4\nnames:\n  0: Person\n  1: Car\n  2: Bicycle\n  3: OtherVehicle\n"

MONET_SITE = "https://fbk-my.sharepoint.com/personal/poiesi_fbk_eu"
MONET_LINKS = {  # public share links from github.com/fabiopoiesi/monet_dataset
    "train": "https://fbk-my.sharepoint.com/:f:/g/personal/poiesi_fbk_eu/Ep7luptKPA1Po6cp4EKLrm4BsgbZGrZjDnynPwvrv3NGOA?e=bcPyYu",
    "val": "https://fbk-my.sharepoint.com/:f:/g/personal/poiesi_fbk_eu/EllAoY1Kp0dGrJMaPEp9sQwBMlf7VUJ3eOooQ_u5W3b4QQ",
    "test": "https://fbk-my.sharepoint.com/:f:/g/personal/poiesi_fbk_eu/EpDYrUNh-QJEpFWU7GE_BGYBDixyG85Q3Fj4AKlwtZHCIw",
}
MONET_STEP = 10  # keep every 10th frame per sequence (about 5k of 53k images)
BIRDSAI_URL = "https://storage.googleapis.com/public-datasets-lila/conservationdrones/v01/conservation_drones_test_real.zip"
BIRDSAI_DEV_URL = BIRDSAI_URL.replace("_test_real.zip", "_train_real.zip")  # TrainReal, 2.1 GB, same mirror
BIRDSAI_STEP = 10  # keep every 10th video frame: neighbouring frames are near-duplicates
TRAIN_ASPECT = 640 / 512  # HIT-UAV frame shape; BIRDSAI is padded to it


def download(url, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["wget", "-q", "-O", str(dst), url], check=True)
    return dst


def yolo_line(cls, x, y, w, h, iw, ih):
    """Pixel box (min-x, min-y, w, h) -> YOLO line, clipped to the image."""
    x0, y0, x1, y1 = max(0.0, x), max(0.0, y), min(float(iw), x + w), min(float(ih), y + h)
    if x1 <= x0 or y1 <= y0:
        return None
    return f"{cls} {(x0 + x1) / 2 / iw:.6f} {(y0 + y1) / 2 / ih:.6f} {(x1 - x0) / iw:.6f} {(y1 - y0) / ih:.6f}"


def frame_number(name):
    """Digits in a file name, as an int: 'image5159.png' -> 5159, 'seq1_00000000001.jpg' -> 1 (last number)."""
    stem = Path(name).stem
    return int("".join(ch for ch in stem.rsplit("_", 1)[-1] if ch.isdigit()))


def monet_class(name):
    """MONET category name -> HIT-UAV class id, or None for regions to grey out."""
    n = name.lower()
    if any(k in n for k in ("person", "human", "pedestrian")):
        return 0
    if any(k in n for k in ("vehicle", "car")):
        return 1  # shortcut: MONET has one vehicle class; mapped to Car. Upgrade if its vehicles prove mixed.
    return None


def to_8bit(im):
    """MONET may store raw thermal; scale 16-bit frames to 8-bit with a 1-99 percentile stretch."""
    if not im.mode.startswith("I"):
        return im.convert("L")
    a = np.asarray(im, dtype=np.float32)
    lo, hi = np.percentile(a, (1, 99))
    return Image.fromarray(np.clip((a - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8))


def convert_monet_seq(root, seq, split, out, stats):
    """One extracted MONET sequence (root/<seq>/annotations/*.json + frames) -> every MONET_STEP-th frame in YOLO form."""
    by_name = {p.name: p for p in root.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff")}
    for ann in sorted(root.rglob("*.json")):
        coco = json.load(open(ann))
        if "images" not in coco:
            continue
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        if not stats["_cats"]:
            print("MONET categories:", cats)
            stats["_cats"] += 1
        boxes = defaultdict(list)
        for a in coco.get("annotations", []):
            boxes[a["image_id"]].append(a)
        images = sorted(coco["images"], key=lambda i: frame_number(i["file_name"]))  # names are not zero-padded
        for info in images[::MONET_STEP]:
            src = by_name.get(Path(info["file_name"]).name)
            if src is None:
                stats["missing_image"] += 1
                continue
            im = Image.open(src)
            stats[f"mode_{im.mode}"] += 1
            im = to_8bit(im)
            iw, ih = im.size
            lines, a_img = [], np.asarray(im).copy()
            for a in boxes.get(info["id"], []):
                x, y, w, h = a["bbox"]
                cls = monet_class(cats[a["category_id"]])
                if cls is None:  # exclude region: grey it out so it is neither object nor background
                    a_img[int(max(0, y)):int(y + h), int(max(0, x)):int(x + w)] = int(np.median(a_img))
                    stats["ignore_regions"] += 1
                    continue
                ln = yolo_line(cls, x, y, w, h, iw, ih)
                if ln:
                    lines.append(ln)
                    stats[f"{split}_boxes_cls{cls}"] += 1
            stem = f"monet_{seq}_{frame_number(info['file_name']):06d}"
            Image.fromarray(a_img).save(out / "images" / split / f"{stem}.jpg", quality=95)
            (out / "labels" / split / f"{stem}.txt").write_text("".join(f"{ln}\n" for ln in lines))
            stats[f"{split}_images"] += 1
            stats[f"size_{iw}x{ih}"] += 1
    stats[f"{split}_sequences"] += 1


def monet():
    out = OUT / "monet"
    stats = Counter()
    for split, link in MONET_LINKS.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        s = requests.Session()
        s.headers["User-Agent"] = "Mozilla/5.0"
        r = s.get(link, timeout=60)  # sets the anonymous-guest FedAuth cookie
        folder = urllib.parse.parse_qs(urllib.parse.urlparse(r.url).query)["id"][0]
        api = f"{MONET_SITE}/_api/web"
        files = s.get(f"{api}/GetFolderByServerRelativeUrl('{urllib.parse.quote(folder)}')/Files",
                      headers={"Accept": "application/json;odata=nometadata"}, timeout=60).json()["value"]
        for f in sorted(files, key=lambda f: f["Name"]):
            seq = Path(f["Name"]).stem
            zpath = TMP / f["Name"]
            zpath.parent.mkdir(parents=True, exist_ok=True)
            url = f"{api}/GetFileByServerRelativeUrl('{urllib.parse.quote(f['ServerRelativeUrl'])}')/$value"
            with s.get(url, stream=True, timeout=600) as resp, open(zpath, "wb") as fh:
                resp.raise_for_status()
                for chunk in resp.iter_content(1 << 24):
                    fh.write(chunk)
            assert zpath.stat().st_size == int(f["Length"]), f"{f['Name']}: truncated download"
            root = TMP / seq
            with zipfile.ZipFile(zpath) as z:
                z.extractall(root)
            zpath.unlink()
            convert_monet_seq(root, seq, split, out, stats)
            shutil.rmtree(root)
            print(split, seq, dict(stats), flush=True)
    assert stats["train_images"] > 0 and stats["test_images"] > 0, "MONET conversion produced no images"
    (out / "data.yaml").write_text(f"train: images/train\nval: images/val\ntest: images/test\n{NAMES}")
    (out / "stats.json").write_text(json.dumps({k: v for k, v in stats.items() if not k.startswith("_")}, indent=2))


def pad_to_aspect(im, aspect=TRAIN_ASPECT):
    """Pad right or bottom with the median grey so width/height == aspect. Boxes keep their pixel coordinates."""
    w, h = im.size
    nw, nh = (w, round(w / aspect)) if w / h > aspect else (round(h * aspect), h)
    if (nw, nh) == (w, h):
        return im
    g = im.convert("L")
    canvas = Image.new("L", (nw, nh), int(np.median(np.asarray(g))))
    canvas.paste(g, (0, 0))
    return canvas


def convert_birdsai(root, out, strict=True):
    """Extracted BIRDSAI split -> every BIRDSAI_STEP-th frame in YOLO form, padded to the training aspect.

    CSV rows: frame (0-indexed), id, x, y, w, h, class (0 animal, 1 human), species, occluded, noisy.
    flags/test/<stem>.txt has "occluded noisy" (0/1) for each line of labels/test/<stem>.txt, so the evaluator can
    ignore interpolated ("noisy") boxes. Frames are padded rather than squashed: BIRDSAI frames run up to ~2:1 wide.
    """
    for sub in ("images/test", "labels/test", "animals/test", "flags/test"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    stats = defaultdict(int)
    csvs = sorted(root.rglob("annotations/*.csv"))
    assert csvs, f"no annotation CSVs under {root}"
    for ann in csvs:
        seq = ann.stem
        frames = sorted(next(root.rglob(f"images/{seq}")).glob("*.jpg"), key=lambda p: frame_number(p.name))
        nums = [frame_number(p.name) for p in frames]
        # CSV frame k is the k-th file, which is only true if no file is missing
        if nums != list(range(nums[0], nums[0] + len(nums))):
            assert not strict, f"{seq}: frame numbers have gaps"
            stats["skipped_sequences_with_gaps"] += 1  # dev set only: drop the sequence rather than shift labels
            continue
        rows = defaultdict(list)
        for r in csv.reader(open(ann)):
            if r and r[0].strip().lstrip("-").isdigit():
                vals = [float(v) for v in r[:10]] + [0.0] * (10 - len(r[:10]))  # occluded, noisy default to 0
                rows[int(r[0])].append(vals)
        assert max(rows, default=0) < len(frames), f"{seq}: CSV frame {max(rows)} beyond {len(frames)} files"
        stats["sequences"] += 1
        stats["frames_total"] += len(frames)
        for k in range(0, len(frames), BIRDSAI_STEP):
            src = Image.open(frames[k])
            stats[f"size_{src.size[0]}x{src.size[1]}"] += 1
            im = pad_to_aspect(src)
            iw, ih = im.size
            stem = f"birdsai_{seq}_{k:06d}"
            people, flags, animals = [], [], []
            for _, _, x, y, w, h, cls, _species, occluded, noisy in rows.get(k, []):
                ln = yolo_line(0, x, y, w, h, iw, ih)
                if ln and int(cls) == 1:
                    people.append(ln)
                    flags.append(f"{int(occluded)} {int(noisy)}")
                    stats["person_boxes_noisy"] += int(noisy)
                elif ln:
                    animals.append(ln)
            im.convert("L").save(out / "images/test" / f"{stem}.jpg", quality=95)
            (out / "labels/test" / f"{stem}.txt").write_text("".join(f"{ln}\n" for ln in people))
            (out / "flags/test" / f"{stem}.txt").write_text("".join(f"{ln}\n" for ln in flags))
            (out / "animals/test" / f"{stem}.txt").write_text("".join(f"{ln}\n" for ln in animals))
            stats["images_kept"] += 1
            stats["person_boxes"] += len(people)
            stats["animal_boxes"] += len(animals)
            stats["images_with_person"] += bool(people)
    (out / "data.yaml").write_text(f"train: images/test\nval: images/test\ntest: images/test\n{NAMES}")
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def birdsai():
    """BIRDSAI (CDLA-Permissive-1.0) from the official LILA mirror.

    TestReal -> birdsai/ (the hold-out, scored once at the end). TrainReal -> birdsai_dev/ (never trained on; the
    out-of-domain set used for decisions, so TestReal stays a true hold-out).
    """
    for name, url in (("birdsai", BIRDSAI_URL), ("birdsai_dev", BIRDSAI_DEV_URL)):
        root = TMP / name
        with zipfile.ZipFile(download(url, TMP / f"{name}.zip")) as z:
            z.extractall(root)
        (TMP / f"{name}.zip").unlink()
        print(name, json.dumps(convert_birdsai(root, OUT / name, strict=name == "birdsai")))
        shutil.rmtree(root)


def selfcheck():
    assert yolo_line(0, -5, 10, 20, 10, 100, 100) == "0 0.075000 0.150000 0.150000 0.100000"
    assert yolo_line(0, 120, 10, 20, 10, 100, 100) is None
    assert monet_class("person") == 0 and monet_class("vehicle") == 1 and monet_class("exclude") is None
    assert frame_number("image5159.png") == 5159 and frame_number("seq1_00000000011.jpg") == 11
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        # BIRDSAI: 11 frames named from 1, CSV frame 0 has a human, frame 10 an animal
        imgs = t / "b/TestReal/images/seq1"
        imgs.mkdir(parents=True)
        for i in range(1, 12):
            Image.new("L", (100, 50)).save(imgs / f"seq1_{i:011d}.jpg")
        (t / "b/TestReal/annotations").mkdir()
        (t / "b/TestReal/annotations/seq1.csv").write_text("0,1,10,10,20,10,1,0,0,1\n10,2,50,20,10,10,0,1,0,0\n")
        st = convert_birdsai(t / "b", t / "bo")
        assert st["images_kept"] == 2 and st["person_boxes"] == 1 and st["animal_boxes"] == 1, dict(st)
        assert st["person_boxes_noisy"] == 1 and st["size_100x50"] == 2, dict(st)
        # 100x50 is wider than 5:4, so it is padded to 100x80 at the bottom; y is now divided by 80
        assert Image.open(t / "bo/images/test/birdsai_seq1_000000.jpg").size == (100, 80)
        assert (t / "bo/labels/test/birdsai_seq1_000000.txt").read_text() == "0 0.200000 0.187500 0.200000 0.125000\n"
        assert (t / "bo/flags/test/birdsai_seq1_000000.txt").read_text() == "0 1\n"  # occluded=0, noisy=1
        assert (t / "bo/labels/test/birdsai_seq1_000010.txt").read_text() == ""
        assert (t / "bo/animals/test/birdsai_seq1_000010.txt").read_text() == "0 0.550000 0.312500 0.100000 0.125000\n"
        assert pad_to_aspect(Image.new("L", (40, 64))).size == (80, 64)  # too tall: pad width instead
        (imgs / "seq1_00000000005.jpg").unlink()  # a gap must stop the test set, not shift labels
        assert convert_birdsai(t / "b", t / "bo3", strict=False)["skipped_sequences_with_gaps"] == 1  # dev: skip it
        try:
            convert_birdsai(t / "b", t / "bo2")
            raise SystemExit("gap not detected")
        except AssertionError as e:
            assert "gaps" in str(e)
        # MONET: 12 frames image1..image12 (text sort would put image10-12 before image2), one exclude box
        seq = t / "m/seqA"
        (seq / "annotations").mkdir(parents=True)
        (seq / "lwir").mkdir()
        names = [f"image{i}.png" for i in range(1, 13)]
        for n in names:
            Image.new("RGB", (40, 20), (200, 200, 200)).save(seq / "lwir" / n)
        coco = {
            "images": [{"id": i, "file_name": f"lwir/{n}"} for i, n in enumerate(names)],
            "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "vehicle"}, {"id": 3, "name": "exclude"}],
            "annotations": [{"image_id": 0, "category_id": 1, "bbox": [4, 2, 4, 4]},
                            {"image_id": 0, "category_id": 3, "bbox": [20, 0, 10, 10]},
                            {"image_id": 10, "category_id": 2, "bbox": [0, 0, 8, 10]}],
        }
        (seq / "annotations/labels.json").write_text(json.dumps(coco))
        mo = t / "mo"
        for split in ("train",):
            (mo / "images" / split).mkdir(parents=True)
            (mo / "labels" / split).mkdir(parents=True)
        stats = Counter()
        convert_monet_seq(t / "m", "seqA", "train", mo, stats)
        assert sorted(p.name for p in (mo / "labels/train").iterdir()) == ["monet_seqA_000001.txt", "monet_seqA_000011.txt"]
        assert (mo / "labels/train/monet_seqA_000001.txt").read_text() == "0 0.150000 0.200000 0.100000 0.200000\n"
        assert (mo / "labels/train/monet_seqA_000011.txt").read_text() == "1 0.100000 0.250000 0.200000 0.500000\n"
        assert stats["ignore_regions"] == 1 and stats["train_images"] == 2
    print("selfcheck ok")


if __name__ == "__main__":
    selfcheck()  # cheap and offline; runs before every Kaggle prep too
    if "--selfcheck" not in sys.argv:
        birdsai()  # smaller and simpler: if it fails we learn fast
        monet()
