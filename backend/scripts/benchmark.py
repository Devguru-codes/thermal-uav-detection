"""Backend benchmarks. Writes Markdown tables to stdout (and --out if given).

    python scripts/benchmark.py model --frames clip.mp4 --providers cpu cuda tensorrt:fp16 tensorrt:fp32
    python scripts/benchmark.py load --url http://127.0.0.1:8000/api/v1 --image frame.png --concurrency 1 4 16
    python scripts/benchmark.py pipeline --url http://127.0.0.1:8000/api/v1 --video clip.mp4

model:    in-process Detector: pre + forward + post per frame, per provider (no HTTP).
load:     concurrent POST /detect from async clients against a running server.
pipeline: uploads a clip, runs one session as fast as possible (realtime=false) and one in real time,
          and reports the server's own stats (fps, inference p50, end-to-end latency p95, drops).
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def pct(a: list[float], q: float) -> float:
    return float(np.percentile(a, q)) if a else float("nan")


def read_frames(path: Path, limit: int) -> list[np.ndarray]:
    import cv2

    cap, out = cv2.VideoCapture(str(path)), []
    while len(out) < limit:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    if not out:
        raise SystemExit(f"no frames read from {path}")
    return out


def bench_model(a) -> list[str]:
    from app.config import get_settings
    from app.inference.engine import Detector

    s = get_settings()
    noise = np.random.default_rng(0).integers(0, 255, (512, 640), np.uint8)
    frames = read_frames(a.frames, a.n) if a.frames else [noise]
    rows = ["| provider | precision | frames | pre+forward+post median ms | p95 ms | forward median ms "
            "| fps (serial) |", "|---|---|---|---|---|---|---|"]
    for spec in a.providers:
        prov, _, prec = spec.partition(":")
        try:
            det = Detector.from_settings(s.model_copy(update={"provider": prov, "precision": prec or "fp32",
                                                              "provider_fallback": False}))
        except Exception as e:  # noqa: BLE001
            rows.append(f"| {prov} | {prec or 'fp32'} | – | unavailable: {str(e)[:80]} | | | |")
            continue
        det.warmup(20)
        total, fwd = [], []
        for k in range(a.n):
            t = time.perf_counter()
            _, ms = det.detect(frames[k % len(frames)], s.session_conf_threshold)
            total.append((time.perf_counter() - t) * 1000)
            fwd.append(ms)
        rows.append(f"| {det.provider_in_use} | {det.precision} | {a.n} | {statistics.median(total):.2f} | "
                    f"{pct(total, 95):.2f} | {statistics.median(fwd):.2f} | {1000 / statistics.mean(total):.0f} |")
    return rows


async def _load(url: str, image: bytes, conc: int, n: int, key: str | None):
    import httpx

    lat, errors = [], 0
    headers = {"X-API-Key": key} if key else {}
    async with httpx.AsyncClient(base_url=url, timeout=60, headers=headers) as c:
        sem = asyncio.Semaphore(conc)

        async def one():
            nonlocal errors
            async with sem:
                t = time.perf_counter()
                r = await c.post("/detect", files={"file": ("f.png", image, "image/png")})
                lat.append((time.perf_counter() - t) * 1000)
                errors += r.status_code != 200

        t0 = time.perf_counter()
        await asyncio.gather(*(one() for _ in range(n)))
        wall = time.perf_counter() - t0
    return lat, errors, wall


def bench_load(a) -> list[str]:
    image = a.image.read_bytes()
    rows = ["| concurrency | requests | errors | throughput req/s | p50 ms | p95 ms | p99 ms |",
            "|---|---|---|---|---|---|---|"]
    for conc in a.concurrency:
        lat, errors, wall = asyncio.run(_load(a.url, image, conc, a.n, a.key))
        rows.append(f"| {conc} | {a.n} | {errors} | {a.n / wall:.1f} | {pct(lat, 50):.1f} | {pct(lat, 95):.1f} | "
                    f"{pct(lat, 99):.1f} |")
    return rows


def bench_pipeline(a) -> list[str]:
    import httpx

    headers = {"X-API-Key": a.key} if a.key else {}
    rows = ["| mode | frames read | processed | dropped | fps | inference p50 ms | latency p95 ms | alerts |",
            "|---|---|---|---|---|---|---|---|"]
    with httpx.Client(base_url=a.url, timeout=300, headers=headers) as c:
        with a.video.open("rb") as f:
            vid = c.post("/videos", files={"file": (a.video.name, f, "video/mp4")}).raise_for_status().json()
        for realtime in (False, True):
            sid = c.post("/sessions", json={"source": {"type": "video", "video_id": vid["video_id"]},
                                            "realtime": realtime}).raise_for_status().json()["id"]
            peak_fps = 0.0
            while (s := c.get(f"/sessions/{sid}").json())["status"] in ("starting", "running", "stopping"):
                peak_fps = max(peak_fps, s["stats"]["fps"])
                time.sleep(0.5)
            st, summ = s["stats"], c.get(f"/sessions/{sid}/summary").json()
            rows.append(f"| {'real time' if realtime else 'as fast as possible'} | {st['frames_read']} | "
                        f"{st['frames_processed']} | {st['frames_dropped']} | {summ['fps_mean']} (peak {peak_fps}) | "
                        f"{st['inference_ms_p50']} | {st['latency_ms_p95']} | {st['alerts_total']} |")
        c.delete(f"/videos/{vid['video_id']}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("model")
    m.add_argument("--frames", type=Path, help="video whose frames are used (default: one random frame)")
    m.add_argument("--providers", nargs="+", default=["cpu", "cuda", "tensorrt:fp16"])
    m.add_argument("-n", type=int, default=300)
    ld = sub.add_parser("load")
    ld.add_argument("--url", default="http://127.0.0.1:8000/api/v1")
    ld.add_argument("--image", type=Path, required=True)
    ld.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16])
    ld.add_argument("-n", type=int, default=200)
    ld.add_argument("--key")
    p = sub.add_parser("pipeline")
    p.add_argument("--url", default="http://127.0.0.1:8000/api/v1")
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--key")
    for sp in (m, ld, p):
        sp.add_argument("--out", type=Path, help="append the table to this Markdown file")
    a = ap.parse_args()
    rows = {"model": bench_model, "load": bench_load, "pipeline": bench_pipeline}[a.cmd](a)
    text = "\n".join(rows)
    print(text)
    if a.out:
        with a.out.open("a", encoding="utf-8") as f:
            f.write(f"\n{text}\n")


if __name__ == "__main__":
    main()
