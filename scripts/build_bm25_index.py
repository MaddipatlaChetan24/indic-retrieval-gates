"""Build the BM25 Lucene indexes from the MIRACL v1.0 corpora (HF miracl/miracl-corpus, ungated).

Same corpus and document count as Pyserini's prebuilt miracl-v1.0-{lang} indexes, built with the same
collection class (MrTyDiCollection: contents = title + text) and language-specific Lucene analyzer.
Built locally because the prebuilt tarballs (rgw.cs.uwaterloo.ca) download at ~25-300 KB/s here
(en = 17.7 GB) while the corpus comes from HF in minutes (en = 5.1 GB).

    .venv/bin/python -m scripts.build_bm25_index --langs hi te bn en
Input data/raw/miracl_corpus/{lang}/docs-*.jsonl.gz -> output data/indexes/miracl-v1.0-{lang}
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JAVA_HOME = "/opt/homebrew/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home"
HF = "https://huggingface.co/datasets/miracl/miracl-corpus"


def download(lang):
    import json
    import urllib.request
    d = ROOT / "data" / "raw" / "miracl_corpus" / lang
    d.mkdir(parents=True, exist_ok=True)
    files = json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/miracl/miracl-corpus/tree/main/miracl-corpus-v1.0-{lang}"))
    for f in files:
        dst = d / f["path"].split("/")[-1]
        if dst.exists() and dst.stat().st_size == f["size"]:
            continue
        subprocess.run(["curl", "-sL", "-C", "-", "--retry", "10", "--retry-all-errors", "-o", str(dst),
                        f"{HF}/resolve/main/{f['path']}"], check=True)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=["hi", "te", "bn", "en"])
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    env = {**os.environ, "JAVA_HOME": os.environ.get("JAVA_HOME", JAVA_HOME)}
    for lang in a.langs:
        out = ROOT / "data" / "indexes" / f"miracl-v1.0-{lang}"
        if out.exists():
            print(f"{lang}: {out} exists, skipping")
            continue
        src = download(lang)
        subprocess.run([sys.executable, "-m", "pyserini.index.lucene", "--collection", "MrTyDiCollection",
                        "--input", str(src), "--index", str(out), "--generator", "DefaultLuceneDocumentGenerator",
                        "--threads", str(a.threads), "--storeRaw", "--language", lang], check=True, env=env)


if __name__ == "__main__":
    main()
