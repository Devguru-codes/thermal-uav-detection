"""Download model files listed in manifest.json into models/weights/ and check their SHA-256.

    python models/download.py                 # the backend's serving model (ONNX + its .pt)
    python models/download.py hituav-yolo26n-s0.pt thermal-yolo26s-p2-hitmonet20-s0.pt
    python models/download.py --list

Standard library only. An existing file with the right checksum is not downloaded again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "weights"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def entries() -> dict[str, dict]:
    m = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    files = {c["file"]: c for c in m.get("checkpoints", [])}
    files.update({c["file"]: c for c in m.get("serving", {}).get("files", [])})
    return files


def fetch(entry: dict) -> Path:
    dest = OUT / entry["file"]
    if dest.is_file() and sha256(dest) == entry["sha256"]:
        print(f"ok (already here) {dest.name}")
        return dest
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {entry['url']}")
    with urllib.request.urlopen(entry["url"], timeout=60) as r, tmp.open("wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    got = sha256(tmp)
    if got != entry["sha256"]:
        tmp.unlink()
        raise SystemExit(f"checksum mismatch for {dest.name}: got {got}, expected {entry['sha256']}")
    tmp.replace(dest)
    print(f"ok {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="file names from manifest.json (default: the serving model)")
    ap.add_argument("--list", action="store_true", help="list downloadable files")
    a = ap.parse_args()
    files = entries()
    if a.list:
        for name, e in sorted(files.items()):
            print(f"{name:50s} {e.get('size_mb', '?'):>7} MB  {e.get('role', '')}")
        return
    m = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    wanted = a.files or [f["file"] for f in m.get("serving", {}).get("files", [])]
    unknown = [w for w in wanted if w not in files]
    if unknown or not wanted:
        sys.exit(f"not in manifest.json: {unknown or 'no serving model listed'} (see --list)")
    for w in wanted:
        fetch(files[w])


if __name__ == "__main__":
    main()
