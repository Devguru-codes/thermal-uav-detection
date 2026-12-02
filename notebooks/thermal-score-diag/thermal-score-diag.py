"""One-off: class-id histograms of confident predictions vs ground truth, per run and set."""
import json
from collections import Counter
from pathlib import Path
for p in sorted(Path("/kaggle/input").rglob("*_preds_*.json")):
    d = json.loads(p.read_text())
    if "@" in d["set"]:
        continue
    pred = Counter(b[0] for im in d["images"].values() for b in im["pred"] if b[5] >= 0.3)
    gt = Counter(b[0] for im in d["images"].values() for b in im["gt"])
    print(d["run"], d["set"], "pred>=0.3", dict(sorted(pred.items())), "gt", dict(sorted(gt.items())), flush=True)
