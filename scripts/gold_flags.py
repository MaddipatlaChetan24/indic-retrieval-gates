"""Write gold-answer flags for the 500 parallel items (judgments in data/annotations/).

    .venv/bin/python -m scripts.gold_flags   (after build_data; then rerun build_data to merge)

-> data/processed/gold_flags_parallel.csv  (parallel_id, question_en, answers_en, gold_flag, gold_note)
-> data/processed/gold_flags_spotcheck.csv (10 per flag, seed 13, for human verification)
Flags are AI-agent judgments from general knowledge, not source-verified.
"""
import csv
import importlib.util
import random
from pathlib import Path

from src.loaders import load_lang

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "processed"


def judgments():
    spec = importlib.util.spec_from_file_location("j", ROOT / "data" / "annotations" / "gold_flags_parallel_judgments.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.WRONG, m.AMBIGUOUS


def main():
    wrong, amb = judgments()
    rows = load_lang("en", subset="parallel")
    out = []
    for r in rows:
        k = r["parallel_id"].split("-")[1]
        flag, note = ("wrong", wrong[k]) if k in wrong else ("ambiguous", amb[k]) if k in amb else ("ok", "")
        out.append(dict(parallel_id=r["parallel_id"], question_en=r["question_en"],
                        answers_en=" || ".join(r["answers_en"]), gold_flag=flag, gold_note=note))
    assert len(out) == 500 and not (set(wrong) | set(amb)) - {o["parallel_id"][4:] for o in out}
    cols = list(out[0])
    with open(OUT / "gold_flags_parallel.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(out)
    rng = random.Random(13)
    spot = []
    for flag in ["ok", "wrong", "ambiguous"]:
        spot += rng.sample([o for o in out if o["gold_flag"] == flag], 10)
    with open(OUT / "gold_flags_spotcheck.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols + ["user_verdict"]); w.writeheader()
        w.writerows({**o, "user_verdict": ""} for o in spot)
    from collections import Counter
    print(Counter(o["gold_flag"] for o in out))


if __name__ == "__main__":
    main()
