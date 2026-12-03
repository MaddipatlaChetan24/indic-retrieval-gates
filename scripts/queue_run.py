"""Run GPU jobs from runs/queue.yaml, one at a time, holding results/.gpu.lock.

    .venv/bin/python -m scripts.queue_run                # run all queued jobs (picks up jobs appended while running)
    .venv/bin/python -m scripts.queue_run --only pilot-  # only job ids starting with "pilot-"
    .venv/bin/python -m scripts.queue_run --dry-run      # show what would run, in order
    .venv/bin/python -m scripts.queue_run --retry-failed # also re-run failed jobs

Other agents: append jobs with `append_jobs([...])` (takes the queue-file lock) or by editing the
file directly (then keep it short and valid YAML). Status fields are written only here.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import yaml
from filelock import FileLock, Timeout

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "runs" / "queue.yaml"
QUEUE_LOCK = ROOT / "runs" / ".queue.lock"
GPU_LOCK = ROOT / "results" / ".gpu.lock"
LOGS = ROOT / "logs"


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _split_header(text: str) -> tuple[str, str]:
    lines = text.splitlines(keepends=True)
    i = 0
    while i < len(lines) and (lines[i].startswith("#") or not lines[i].strip()):
        i += 1
    return "".join(lines[:i]), "".join(lines[i:])


def read_queue(path: Path | None = None) -> tuple[str, list[dict]]:
    path = path or QUEUE
    text = path.read_text() if path.exists() else ""
    header, body = _split_header(text)
    data = yaml.safe_load(body) or {}
    return header, list(data.get("jobs") or [])


def _write_queue(header: str, jobs: list[dict], path: Path | None = None):
    path = path or QUEUE
    body = yaml.safe_dump({"jobs": jobs}, sort_keys=False, allow_unicode=True, width=120)
    tmp = path.with_suffix(".yaml.tmp")
    tmp.write_text(header + body)
    tmp.replace(path)


def update_job(job_id: str, **fields):
    """Re-read the queue under the queue lock and set fields on one job (preserves others' edits)."""
    with FileLock(str(QUEUE_LOCK), timeout=60):
        header, jobs = read_queue()
        for j in jobs:
            if j.get("id") == job_id:
                j.update(fields)
                break
        else:
            raise KeyError(job_id)
        _write_queue(header, jobs)


def append_jobs(new_jobs: list[dict]):
    """Append jobs (status forced to queued). Duplicate ids are rejected."""
    with FileLock(str(QUEUE_LOCK), timeout=60):
        header, jobs = read_queue()
        have = {j.get("id") for j in jobs}
        for j in new_jobs:
            if j["id"] in have:
                raise ValueError(f"duplicate job id {j['id']}")
            jobs.append({**j, "status": "queued"})
            have.add(j["id"])
        _write_queue(header, jobs)


def runnable(jobs, only=None, retry_failed=False, hold_gpu=True):
    ok = {"queued", None}
    if retry_failed:
        ok.add("failed")
    if hold_gpu:  # if we hold the GPU lock, a "running" job is stale from a crash: resume it
        ok.add("running")
    sel = [(j.get("priority", 100), i, j) for i, j in enumerate(jobs)
           if j.get("status") in ok and (not only or str(j.get("id", "")).startswith(tuple(only)))]
    return [j for _, _, j in sorted(sel, key=lambda t: (t[0], t[1]))]


def validate(job):
    for k in ("id", "model", "lang", "pass"):
        if not job.get(k):
            raise ValueError(f"job missing {k}: {job}")


class Logger:
    def __init__(self, job_id):
        LOGS.mkdir(exist_ok=True)
        self.f = (LOGS / f"{job_id}.log").open("a")

    def __call__(self, msg):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def run_cmd(cmd: str, log) -> int:
    import shlex
    import subprocess

    proc = subprocess.Popen(shlex.split(cmd), cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        log(line.rstrip())
    return proc.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", help="run only jobs whose id starts with one of these prefixes")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--wait", type=float, default=0, help="seconds to wait for the GPU lock (0 = fail fast)")
    args = ap.parse_args()

    if args.dry_run:
        _, jobs = read_queue()
        todo = runnable(jobs, args.only, args.retry_failed, hold_gpu=False)
        print(f"{len(todo)} runnable job(s) of {len(jobs)}:")
        for j in todo:
            print(f"  [{j.get('priority', 100):>4}] {j['id']:<45} {j['model']:<13} {j['lang']:<3} "
                  f"{j['pass']:<22} n={j.get('n')} split={j.get('split', 'all')} subset={j.get('subset', 'all')}"
                  f"{'  root=' + j['results_root'] if j.get('results_root') else ''}")
        return

    gpu = FileLock(str(GPU_LOCK), timeout=args.wait if args.wait > 0 else 0.01)
    try:
        gpu.acquire()
    except Timeout:
        sys.exit(f"GPU busy: {GPU_LOCK} is held by another process")

    sys.path.insert(0, str(ROOT))
    from src import generate as G

    loaded_name, model, tok = None, None, None
    seen = set()
    try:
        while True:
            _, jobs = read_queue()
            todo = [j for j in runnable(jobs, args.only, args.retry_failed) if j["id"] not in seen]
            if not todo:
                print("queue empty")
                break
            job = todo[0]
            seen.add(job["id"])
            log = Logger(job["id"])
            try:
                validate(job)
                update_job(job["id"], status="running", started=_now(), finished=None, error=None)
                log(f"START {job['id']} {job['model']} {job['lang']} {job['pass']} n={job.get('n')}")
                if job.get("cmd"):  # non-LLM GPU job (e.g. NLLB translation): run the command under the lock
                    model = tok = loaded_name = None  # free MLX memory first
                    rc = run_cmd(job["cmd"], log)
                    if rc != 0:
                        raise RuntimeError(f"cmd exited with code {rc}")
                    update_job(job["id"], status="done", finished=_now())
                    log(f"DONE {job['id']}")
                    continue
                if job["model"] != loaded_name:
                    model = tok = None
                    t0 = time.perf_counter()
                    model, tok = G.load_model(job["model"])
                    loaded_name = job["model"]
                    log(f"loaded {G.MODELS.get(job['model'], job['model'])} in {time.perf_counter() - t0:.1f}s")
                res = G.run_job(job, log, model, tok)
                spq = res["sec_per_q"]
                update_job(job["id"], status="done", finished=_now(), n_done=res["n_done"],
                           sec_per_q=None if spq is None else round(spq, 3))
                log(f"DONE {job['id']} {res}")
            except Exception as e:  # noqa: BLE001 — job failures are recorded, queue continues
                log(f"FAILED {job['id']}: {e!r}\n{traceback.format_exc()}")
                update_job(job["id"], status="failed", finished=_now(), error=f"{type(e).__name__}: {e}"[:500])
    finally:
        gpu.release()


if __name__ == "__main__":
    rc = 0
    try:
        main()
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        if not isinstance(e.code, int) and e.code is not None:
            print(e.code, file=sys.stderr)
    # torch (bge-m3 reranker) + the Pyserini JVM leave non-daemon threads that keep the interpreter
    # alive after the queue empties; the GPU lock is already released, so flush and exit hard.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
