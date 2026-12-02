"""One-off: print the structure of HIT-UAV's COCO files (pinned commit), to read DontCare boxes correctly."""
import json, subprocess
from pathlib import Path
d = Path("/tmp/h"); R = "https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset.git"
for a in (["init", "-q", str(d)], ["-C", str(d), "remote", "add", "origin", R], ["-C", str(d), "sparse-checkout", "set", "normal_json/annotations"],
          ["-C", str(d), "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", "c5ce70a049d38036fe767b68692c3411ef04e900"], ["-C", str(d), "checkout", "-q", "FETCH_HEAD"]):
    subprocess.run(["git", *a], check=True)
for f in sorted((d / "normal_json/annotations").glob("*")):
    j = json.load(open(f)); print("==", f.name, type(j).__name__, list(j) if isinstance(j, dict) else len(j))
    for k, v in (j.items() if isinstance(j, dict) else []):
        print(" ", k, type(v).__name__, len(v) if hasattr(v, "__len__") else v, json.dumps(v[:2] if isinstance(v, list) else v)[:600])
