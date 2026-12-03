"""Build the data/results release archive (for Zenodo) with a SHA-256 manifest.

    .venv/bin/python -m scripts.package_release [--out release]

Includes data/processed/{en,hi,te,bn}.jsonl and gold-flag CSVs, every results/{model}/{lang}/ file for the
three paper models (generations with token log-probabilities, hidden states, configs), results/coverage.csv,
the cached BM25 and BGE-M3-reranked hits, the human
judge labels, analysis/tables and analysis/strict/tables. Excludes pilot/smoke runs, caches and raw downloads.
"""
from __future__ import annotations

import argparse
import hashlib
import tarfile
from pathlib import Path

MODELS = ["qwen2.5-7b", "llama3.1-8b", "qwen2.5-1.5b", "qwen2.5-14b"]  # 14B: 313 cal+test rows only
LANGS = ["en", "hi", "te", "bn"]


def files() -> list[Path]:
    out = [Path(f"data/processed/{l}.jsonl") for l in LANGS]
    out += sorted(Path("data/processed").glob("gold_*.csv"))
    out += [p for p in [Path("results/coverage.csv"), Path("results/bm25_answer_recall.csv")] if p.exists()]
    for m in MODELS:
        for l in LANGS:
            out += sorted(p for p in Path(f"results/{m}/{l}").glob("*") if p.is_file() and p.suffix != ".lock")
    out += sorted(Path("results/cache/bm25").glob("*.jsonl"))  # BM25 hits: needed to recompute gate features offline
    out += sorted(Path("results/cache/bge_m3_rerank").glob("*.jsonl"))  # reranked passages (robustness check)
    out += [p for p in [Path("results/bge_m3_recall.csv"), Path("analysis/judge_check.csv"),
                        Path("analysis/judge_labels_human.csv")] if p.exists()]
    out += sorted(Path("analysis/tables").glob("*"))
    out += sorted(Path("analysis/strict/tables").glob("*"))
    out += [Path("runs/queue.yaml"), Path("src/INTERFACES.md")]
    return [p for p in out if p.is_file()]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="release")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    fs = files()
    manifest = out / "MANIFEST.sha256"
    manifest.write_text("".join(f"{sha256(p)}  {p}\n" for p in fs))
    tar = out / "indic-retrieval-gates-data-v1.tar.gz"
    with tarfile.open(tar, "w:gz") as t:
        for p in fs:
            t.add(p)
        t.add(manifest, arcname="MANIFEST.sha256")
    print(f"{len(fs)} files -> {tar} ({tar.stat().st_size / 1e6:.1f} MB); manifest {manifest}")


if __name__ == "__main__":
    main()
