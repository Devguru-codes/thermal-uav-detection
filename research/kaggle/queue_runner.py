"""Keep pushing Kaggle notebooks from kaggle/queue.txt as GPU and CPU slots free up.

queue.txt, one notebook per line, top = highest priority:
    <folder> [after=<slug>[,<slug>...]]
  folder  a kernel folder under kaggle/; its kernel-metadata.json says whether it needs a GPU
  after   push only when these notebooks have finished (COMPLETE). For a notebook this runner pushed itself, it
          also waits until it has seen it queued or running, so a COMPLETE left over from an older version
          does not count. If a dependency ends in ERROR or CANCEL, the waiting line is marked failed.
Edit queue.txt at any time; it is re-read every pass. Pushed lines become "# pushed <time> <line>", failed ones
"# failed <time> <line>: <reason>". Kaggle allows 2 GPU batch sessions per account; when a push is refused for
that, other GPU lines wait for the next pass while CPU lines still go out.
Run:  python queue_runner.py [hours]   with KAGGLE_API_TOKEN set to the path of your Kaggle access token file
Log:  kaggle/queue.log
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_kernels import USER  # noqa: E402 - one place to set the Kaggle username

QUEUE, LOG = HERE / "queue.txt", HERE / "queue.log"
# on PATH, else the Windows per-user pip install location
KAGGLE = shutil.which("kaggle") or str(Path(os.environ.get("APPDATA", "")) / "Python/Python311/Scripts/kaggle.exe")
CALL_TIMEOUT_S = 300  # a hung CLI call fails one pass instead of stalling the queue
PASS_SECONDS = 120
MAX_TRIES = 3  # unexpected push errors before a line is marked failed


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def kaggle(*args):
    r = subprocess.run([KAGGLE, *args], capture_output=True, text=True, timeout=CALL_TIMEOUT_S)
    return (r.stdout + r.stderr).strip()


def parse(line):
    """'folder after=a,b' -> ('folder', ['a', 'b'])."""
    parts = line.split()
    deps = [d for p in parts[1:] if p.startswith("after=") for d in p.removeprefix("after=").split(",") if d]
    return parts[0], deps


def status(slug):
    out = kaggle("kernels", "status", f"{USER}/{slug}")
    return out.rsplit("KernelWorkerStatus.", 1)[-1].strip('"\n ') if "KernelWorkerStatus." in out else "UNKNOWN"


def readiness(deps, status_of, pushed, started, pending=()):
    """'go', 'wait' or 'failed: <why>' for a line with these dependencies.

    A dependency still waiting in the queue, or pushed by us but not yet seen running, is 'wait' even if Kaggle
    still shows the ERROR of its previous version, so a retry does not fail its dependants.
    """
    for d in deps:
        if d in pending:
            return "wait"
        s = status_of(d)
        if d in pushed and not started.get(d) and s in ("QUEUED", "RUNNING"):
            started[d] = True
        if d in pushed and not started.get(d):
            return "wait"
        if s in ("ERROR", "CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED"):
            return f"failed: dependency {d} ended {s}"
        if s != "COMPLETE":
            return "wait"
    return "go"


def write_back(path, orig, lines):
    """Apply this pass's changes (orig[i] -> lines[i]) to the file as it is now, so lines added mid-pass survive."""
    cur = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    for o, n in zip(orig, lines):
        if o != n and o in cur:  # a line deleted by hand mid-pass stays deleted
            cur[cur.index(o)] = n
    path.write_text("\n".join(cur) + "\n", encoding="utf-8")


def mark(lines, i, prefix, extra=""):
    lines[i] = f"# {prefix} {time.strftime('%Y-%m-%d %H:%M')} {lines[i]}{extra}"


def one_pass(pushed, started, tries):
    lines = QUEUE.read_text(encoding="utf-8").splitlines() if QUEUE.exists() else []
    orig = list(lines)
    full = set()  # slot types refused this pass: "gpu" / "cpu"
    cache = {}
    status_of = lambda s: cache.setdefault(s, status(s))
    slug_of = lambda folder: json.loads((HERE / folder / "kernel-metadata.json").read_text())["id"].split("/", 1)[1]
    for i, line in enumerate(lines):  # a missing folder fails its own line instead of every pass
        if line.strip() and not line.lstrip().startswith("#") and not (HERE / parse(line)[0] / "kernel-metadata.json").exists():
            mark(lines, i, "failed", ": no such kernel folder")
            log(f"{parse(line)[0]}: no such kernel folder")
    pending = {slug_of(parse(l)[0]) for l in lines if l.strip() and not l.lstrip().startswith("#")}
    for i, line in enumerate(lines):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        folder, deps = parse(line)
        meta = json.loads((HERE / folder / "kernel-metadata.json").read_text())
        kind = "gpu" if meta.get("enable_gpu") else "cpu"
        if kind in full:
            continue
        ready = readiness(deps, status_of, pushed, started, pending)
        if ready.startswith("failed"):
            mark(lines, i, "failed", f": {ready}")
            log(f"{folder}: {ready}")
            continue
        if ready == "wait":
            continue
        out = kaggle("kernels", "push", "-p", str(HERE / folder))
        if "successfully" in out:
            slug = meta["id"].split("/", 1)[1]
            pushed[slug], started[slug] = time.time(), False
            pending.discard(slug)
            mark(lines, i, "pushed")
            write_back(QUEUE, orig, lines)  # record each push at once
            orig = list(lines)
            log(f"pushed {folder} ({kind})")
        elif "session count" in out or "quota" in out.lower():  # slots full or weekly GPU hours used up: retry later
            full.add(kind)
        else:
            tries[folder] = tries.get(folder, 0) + 1
            log(f"push {folder} failed ({tries[folder]}/{MAX_TRIES}): {out[:300]}")
            if tries[folder] >= MAX_TRIES:
                mark(lines, i, "failed", f": {out[:120]}")
    write_back(QUEUE, orig, lines)
    for slug in pushed:  # learn when our own pushes start, for later "after=" checks
        s = status_of(slug)  # a run can start and end between two passes; trust a final state after 30 min
        if not started.get(slug) and s in ("QUEUED", "RUNNING", "COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"):
            started[slug] = s in ("QUEUED", "RUNNING") or time.time() - pushed[slug] > 1800
    active = [l for l in lines if l.strip() and not l.lstrip().startswith("#")]
    return len(active)


def selfcheck():
    st = {"a": "COMPLETE", "b": "RUNNING", "c": "ERROR"}
    get = st.get
    assert parse("x after=a,b") == ("x", ["a", "b"]) and parse("x") == ("x", [])
    assert readiness(["a"], get, {}, {}) == "go"
    assert readiness(["b"], get, {}, {}) == "wait"
    assert readiness(["c"], get, {}, {}).startswith("failed")
    started = {}
    assert readiness(["a"], get, {"a": 0}, started) == "wait"  # pushed by us, COMPLETE is from an old version
    st["a"] = "RUNNING"
    assert readiness(["a"], get, {"a": 0}, started) == "wait" and started["a"]
    st["a"] = "COMPLETE"
    assert readiness(["a"], get, {"a": 0}, started) == "go"
    # a retry: the dependency still shows its old ERROR but is queued again, or pushed and not yet seen running
    assert readiness(["c"], get, {}, {}, pending={"c"}) == "wait"
    assert readiness(["c"], get, {"c": 0}, {}) == "wait"
    with tempfile.TemporaryDirectory() as d:  # a line appended during a pass must survive the runner's write
        q = Path(d) / "queue.txt"
        q.write_text("a\nb\nnew\n", encoding="utf-8")
        write_back(q, ["a", "b"], ["# pushed a", "b"])
        assert q.read_text(encoding="utf-8") == "# pushed a\nb\nnew\n"
    print("selfcheck ok")


if __name__ == "__main__":
    selfcheck()
    if "--selfcheck" in sys.argv:
        sys.exit()
    hours = float(sys.argv[1]) if len(sys.argv) > 1 else 72
    assert os.environ.get("KAGGLE_API_TOKEN"), "set KAGGLE_API_TOKEN to the chat token file"
    pushed, started, tries = {}, {}, {}
    log(f"queue runner started for {hours} h")
    end = time.time() + hours * 3600
    while time.time() < end:
        try:
            left = one_pass(pushed, started, tries)
        except Exception as e:  # keep the queue alive through a flaky API call
            log(f"pass error: {e!r}")
        time.sleep(PASS_SECONDS)
    log("queue runner stopped (time limit)")
