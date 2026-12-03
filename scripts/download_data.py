"""Download every raw file used by check_coverage.py / build_data.py into data/raw/ (ungated sources only).

    .venv/bin/python -m scripts.download_data
"""
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
HF = "https://huggingface.co/datasets"
XOR = "https://nlp.cs.washington.edu/xorqa/XORQA_site/data"

FILES = {
    "mkqa/mkqa.jsonl.gz": "https://github.com/apple/ml-mkqa/raw/main/dataset/mkqa.jsonl.gz",
    "nq_open/validation.parquet": f"{HF}/google-research-datasets/nq_open/resolve/main/nq_open/validation-00000-of-00001.parquet",
    "tydiqa_goldp/train.parquet": f"{HF}/google-research-datasets/tydiqa/resolve/main/secondary_task/train-00000-of-00001.parquet",
    "tydiqa_goldp/validation.parquet": f"{HF}/google-research-datasets/tydiqa/resolve/main/secondary_task/validation-00000-of-00001.parquet",
}
for f in ["xor_train_retrieve_eng_span.jsonl", "xor_dev_retrieve_eng_span_v1_1.jsonl",
          "xor_train_full.jsonl", "xor_dev_full_v1_1.jsonl", "bn-en.zip", "te-en.zip"]:
    FILES[f"xor_tydi/{f}"] = f"{XOR}/{f}"
for l in ["hi", "te", "ta", "bn"]:
    FILES[f"indicqa/indicqa.{l}.json"] = f"{HF}/ai4bharat/IndicQA/resolve/main/data/indicqa.{l}.json"
for l in ["en", "hi", "te", "ta", "bn"]:
    for s in ["train", "dev", "test"]:
        FILES[f"indicgenbench_xorqa/xorqa_{l}_{s}.json"] = \
            f"{HF}/google/IndicGenBench_xorqa_in/resolve/main/xorqa_{l}_{s}.json"
for l in ["en", "hi", "te", "bn"]:
    for s in ["train", "dev"]:
        for kind in ["topics", "qrels"]:
            FILES[f"miracl/{l}/{kind}.{s}.tsv"] = \
                f"{HF}/miracl/miracl/resolve/main/miracl-v1.0-{l}/{kind}/{kind}.miracl-v1.0-{l}-{s}.tsv"


def main():
    for rel, url in FILES.items():
        dst = RAW / rel
        if dst.exists() and dst.stat().st_size > 0:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        print("GET", url)
        urllib.request.urlretrieve(url, dst)
    for l in ["bn", "te"]:
        out = RAW / "xor_tydi" / f"trans_{l}"
        if not out.exists():
            zipfile.ZipFile(RAW / "xor_tydi" / f"{l}-en.zip").extractall(out)
    print("raw data ready in", RAW)


if __name__ == "__main__":
    main()
