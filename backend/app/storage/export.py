"""Operator decisions -> a YOLO-format dataset for review and retraining (GET /sessions/{id}/training-export.zip)."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

README = """Alerts an operator decided, as a YOLO dataset (images/, labels/, data.yaml) plus decisions.csv.

Labels: the decided alert's own box is ground truth from the operator: kept as its class when confirmed, removed
when dismissed (so the frame teaches the model what is NOT a person there). Every other box is the model's own
prediction on that frame: REVIEW THEM (for example in CVAT or Label Studio) before training, or they teach the
model its own mistakes. decisions.csv says what each dismissed alert really was (reason).
Frames are white-hot, as the model sees them: sessions run with polarity black_hot are exported inverted.
"""


def yolo_line(class_id: int, box, w: int, h: int) -> str:
    x1, y1, x2, y2 = box
    return f"{class_id} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


def write_training_zip(rows: list[dict], classes: list[str], out: Path) -> int:
    """Decided alerts with a saved frame -> zip at `out`. Returns the number of images written."""
    n = 0
    table = io.StringIO()
    w = csv.writer(table)
    w.writerow(["image", "alert_id", "session_id", "decision", "reason", "class_name", "score", "x1", "y1", "x2", "y2",
                "frame_time_s", "operator", "note"])
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:  # JPEGs do not compress further
        for r in rows:
            if r["status"] == "pending" or not r["frame"] or not Path(r["frame"]).is_file() \
                    or r["class_name"] not in classes:  # an alert from a model with other class names
                continue
            fb = json.loads(r["frame_boxes"])
            lines = [yolo_line(c, b, fb["w"], fb["h"]) for c, *b, tid in fb["boxes"] if tid != r["track_id"]]
            if r["decision"] == "confirm":
                lines.append(yolo_line(classes.index(r["class_name"]), (r["x1"], r["y1"], r["x2"], r["y2"]),
                                       fb["w"], fb["h"]))
            name = r["id"]
            z.write(r["frame"], f"images/{name}.jpg")
            z.writestr(f"labels/{name}.txt", "".join(f"{ln}\n" for ln in lines))
            w.writerow([f"images/{name}.jpg", r["id"], r["session_id"], r["decision"], r["reason"], r["class_name"],
                        r["score"], r["x1"], r["y1"], r["x2"], r["y2"], r["frame_time_s"], r["operator"], r["note"]])
            n += 1
        z.writestr("decisions.csv", table.getvalue())
        z.writestr("data.yaml", "path: .\ntrain: images\nval: images\nnames:\n"
                   + "".join(f"  {i}: {c}\n" for i, c in enumerate(classes)))
        z.writestr("README.txt", README)
    return n
