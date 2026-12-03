"""MT of native gold answers to English -> answers_en_mt (GPU job: run ONLY via the queue).

    HF_HUB_OFFLINE=1 .venv/bin/python -m scripts.translate_answers --langs hi te bn

Input : native rows of data/processed/{lang}.jsonl (each gold alias translated separately)
Output: data/processed/translations/{lang}_answers.jsonl  id, lang, answers, answers_en_mt, mt_model
Same model/settings as scripts/translate.py (NLLB-200 1.3B, beam 4, no sampling). Answers made only of
digits/punctuation/spaces are not translated: digits in any script are mapped to ASCII. Resumable by id.
Merge afterwards with `.venv/bin/python -m scripts.build_data` (adds answers_en_mt to native rows).
"""
import argparse
import json
import time
import unicodedata
from pathlib import Path

from scripts.translate import DEFAULT_MODEL, NLLB

DATA = Path(__file__).resolve().parent.parent / "data" / "processed"


def numeric_passthrough(a: str):
    """ASCII form if `a` is only digits/punctuation/space (e.g. '১৯৭১', '2,838'), else None."""
    if not any(unicodedata.category(c) == "Nd" for c in a):
        return None
    if all(unicodedata.category(c)[0] in "NPZS" for c in a):
        return "".join(str(unicodedata.digit(c)) if unicodedata.category(c) == "Nd" else c for c in a)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=["hi", "te", "bn"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch_size", type=int, default=32)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForSeq2SeqLM.from_pretrained(
        a.model, torch_dtype=torch.float16 if device == "mps" else torch.float32).to(device).eval()

    for lang in a.langs:
        rows = [r for r in map(json.loads, open(DATA / f"{lang}.jsonl", encoding="utf-8")) if r["subset"] == "native"]
        out_p = DATA / "translations" / f"{lang}_answers.jsonl"
        done = {json.loads(x)["id"] for x in open(out_p, encoding="utf-8")} if out_p.exists() else set()
        todo = [r for r in rows if r["id"] not in done]
        print(f"{lang}: {len(rows)} native rows, {len(done)} done, {len(todo)} to translate", flush=True)
        if not todo:
            continue
        tok = AutoTokenizer.from_pretrained(a.model, src_lang=NLLB[lang])
        eng = tok.convert_tokens_to_ids("eng_Latn")
        # unique aliases that need MT
        need = sorted({x for r in todo for x in r["answers"] if numeric_passthrough(x) is None})
        mt, t0 = {}, time.time()
        for i in range(0, len(need), a.batch_size):
            batch = need[i:i + a.batch_size]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=64).to(device)
            with torch.no_grad():
                gen = model.generate(**enc, forced_bos_token_id=eng, num_beams=4, do_sample=False, max_new_tokens=48)
            mt.update(zip(batch, (t.strip() for t in tok.batch_decode(gen, skip_special_tokens=True))))
            print(f"{lang}: {min(i + a.batch_size, len(need))}/{len(need)} aliases ({time.time() - t0:.0f}s)", flush=True)
        with open(out_p, "a", encoding="utf-8") as f:
            for r in todo:
                en = []
                for x in r["answers"]:
                    y = numeric_passthrough(x) or mt[x]
                    if y and y not in en:
                        en.append(y)
                f.write(json.dumps({"id": r["id"], "lang": lang, "answers": r["answers"], "answers_en_mt": en,
                                    "mt_model": a.model}, ensure_ascii=False) + "\n")
        print(f"{lang}: wrote {len(todo)} rows -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
