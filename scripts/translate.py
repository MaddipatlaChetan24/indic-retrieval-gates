"""Machine-translate Indic questions to English (GPU job: run ONLY via the queue by experiment-runner).

    .venv/bin/python -m scripts.translate --lang hi [--model facebook/nllb-200-distilled-1.3B]

Input : data/processed/to_translate/{lang}.jsonl  (written by scripts/build_data.py; every Indic row)
Output: data/processed/translations/{lang}.jsonl  id, lang, question, question_en, mt_model
Resumable (skips ids already written). Greedy decoding (num_beams=4, no sampling) -> deterministic.
After all languages finish: `.venv/bin/python -m scripts.build_data` merges question_en into
data/processed/{lang}.jsonl for native rows (parallel rows keep the human translation; their MT
output is kept only to measure MT quality against the human reference).
"""
import argparse
import json
import time
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data" / "processed"
NLLB = {"hi": "hin_Deva", "te": "tel_Telu", "ta": "tam_Taml", "bn": "ben_Beng"}
DEFAULT_MODEL = "facebook/nllb-200-distilled-1.3B"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=sorted(NLLB))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch_size", type=int, default=16)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    rows = [json.loads(x) for x in open(DATA / "to_translate" / f"{a.lang}.jsonl", encoding="utf-8")]
    out_p = DATA / "translations" / f"{a.lang}.jsonl"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_p.exists():
        done = {json.loads(x)["id"] for x in open(out_p, encoding="utf-8")}
    todo = [r for r in rows if r["id"] not in done]
    print(f"{a.lang}: {len(rows)} rows, {len(done)} done, {len(todo)} to translate with {a.model}", flush=True)
    if not todo:
        return

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model, src_lang=NLLB[a.lang])
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model, torch_dtype=torch.float16 if device == "mps"
                                                  else torch.float32).to(device).eval()
    eng = tok.convert_tokens_to_ids("eng_Latn")
    t0 = time.time()
    with open(out_p, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), a.batch_size):
            batch = todo[i:i + a.batch_size]
            enc = tok([r["question"] for r in batch], return_tensors="pt", padding=True,
                      truncation=True, max_length=256).to(device)
            with torch.no_grad():
                gen = model.generate(**enc, forced_bos_token_id=eng, num_beams=4, do_sample=False,
                                     max_new_tokens=128)
            for r, t in zip(batch, tok.batch_decode(gen, skip_special_tokens=True)):
                f.write(json.dumps({"id": r["id"], "lang": a.lang, "question": r["question"],
                                    "question_en": t.strip(), "mt_model": a.model},
                                   ensure_ascii=False) + "\n")
            f.flush()
            n = i + len(batch)
            eta = (time.time() - t0) / n * (len(todo) - n)
            print(f"{a.lang}: {n}/{len(todo)} ETA {eta:.0f}s", flush=True)


if __name__ == "__main__":
    main()
