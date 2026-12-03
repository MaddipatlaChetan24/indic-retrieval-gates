"""Read results/{model}/{lang}/{pass}.jsonl (+hidden.npy) into one analysis frame per model.

Missing passes / languages / models are tolerated: columns are NaN and downstream steps skip what they cannot compute.
"""
from __future__ import annotations

import hashlib
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import gain_label, score_row, score_row_strict, script_of
from src.signals import consistency_signals, logit_signals, question_features, xling_disagreement

LANG_ORDER = ["en", "hi", "te", "ta", "bn"]
MODEL_ORDER = ["qwen2.5-7b", "llama3.1-8b", "qwen2.5-1.5b"]
MT_PAD_WORDS = 3
PASSES = ["closed_book", "translated", "rag", "consistency"]
# Models run only on a subset of rows (qwen2.5-14b: the 313 gold-ok cal+test rows per language). Excluded from the
# full-pipeline discovery; analysed only by analysis/size14b.py on matched ids (DECISIONS.md #22).
PARTIAL_MODELS = ("qwen2.5-14b",)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    warnings.warn(f"skipping malformed line in {path}")
    return rows


def _dedupe(rows: list[dict]) -> list[dict]:
    """Keep the last row per id (resumed runs may append)."""
    seen = {}
    for r in rows:
        seen[r["id"]] = r
    return list(seen.values())


def _order(xs, ref):
    return sorted(xs, key=lambda x: (ref.index(x) if x in ref else len(ref), x))


def discover(results_dir: Path, include_partial: bool = False) -> dict:
    """{model: {lang: [files]}} for every model/lang dir with a closed_book.jsonl (PARTIAL_MODELS only if asked)."""
    out = {}
    for mdir in sorted(Path(results_dir).iterdir()) if Path(results_dir).exists() else []:
        if not mdir.is_dir() or mdir.name.startswith((".", "_")) or mdir.name in ("smoke", "cache", "pilot") \
                or (mdir.name in PARTIAL_MODELS and not include_partial):
            continue
        langs = {l.name: sorted(p.name for p in l.iterdir()) for l in mdir.iterdir()
                 if l.is_dir() and (l / "closed_book.jsonl").exists()}
        if langs:
            out[mdir.name] = {k: langs[k] for k in _order(langs, LANG_ORDER)}
    return {k: out[k] for k in _order(out, MODEL_ORDER)}


def hash_split(qid: str) -> str:
    # TODO(analyst): fallback only, used when data/processed/{lang}.jsonl lacks the id.
    h = int(hashlib.sha1(str(qid).encode()).hexdigest(), 16) % 100
    return "train" if h < 60 else "cal" if h < 80 else "test"


def load_meta(data_dir: Path, lang: str) -> dict:
    p = Path(data_dir) / f"{lang}.jsonl"
    return {r["id"]: r for r in read_jsonl(p)} if p.exists() else {}


def _max_tokens(ldir: Path, default: int = 64) -> int:
    try:
        import yaml
        cfg = yaml.safe_load((ldir / "config.yaml").read_text())
        for v in (cfg or {}).values():
            if isinstance(v, dict) and "max_tokens" in v:
                return int(v["max_tokens"])
        return int((cfg or {}).get("max_tokens", default))
    except Exception:
        return default


def _nan():
    return math.nan


def load_hits(hits_dir: Path | None, lang: str) -> dict:
    """Cached BM25 hits {id: [{docid,title,text,score}, ...]} from {hits_dir}/{lang}.jsonl ({} if absent)."""
    p = Path(hits_dir) / f"{lang}.jsonl" if hits_dir else None
    if not p or not p.exists():
        return {}
    return {r["id"]: r.get("hits") for r in read_jsonl(p)}


def answer_in_hits(hits: list[dict] | None, answers: list[str]) -> float:
    """1 if a gold answer string occurs in the top-5 BM25 passages (strict shared normaliser, title + text), NaN
    without cached hits. A training TARGET only (uses gold), never a gate feature (two-part gate, DECISIONS.md #12)."""
    if hits is None:
        return math.nan
    from src.evaluate import in_accuracy
    body = " ".join(f"{h.get('title', '')} {h.get('text', '')}" for h in hits)
    return float(in_accuracy(body, list(answers or []), robust=False))


def build_frame(results_dir: Path, data_dir: Path, model: str, label_metric: str = "in_acc",
                hits_dir: Path | None = None, use_consistency: bool = True):
    """Returns (df, hidden) where hidden = {lang: (row_index_in_df, float32 array)}."""
    mdir = Path(results_dir) / model
    frames, hidden = [], {}
    for lang in discover(results_dir, include_partial=True).get(model, {}):
        ldir = mdir / lang
        cb_rows = read_jsonl(ldir / "closed_book.jsonl")
        meta = load_meta(data_dir, lang)
        hits = load_hits(hits_dir, lang)
        if hits_dir and not hits:
            warnings.warn(f"no cached BM25 hits for {lang} in {hits_dir}; entity_coverage is NaN")
        passes = {p: {r["id"]: r for r in _dedupe(read_jsonl(ldir / f"{p}.jsonl"))}
                  for p in ("translated", "rag") if (ldir / f"{p}.jsonl").exists()}
        cons = {}
        if use_consistency and (ldir / "consistency.jsonl").exists():
            for r in read_jsonl(ldir / "consistency.jsonl"):
                samples = r["samples"] if "samples" in r else [r.get("answer", "")]
                # generate.py writes samples as dicts {answer, tokens, ...}; older/synthetic files as strings
                cons.setdefault(r["id"], []).extend(s.get("answer", "") if isinstance(s, dict) else s for s in samples)
        recs = []
        for i, r in enumerate(cb_rows):
            m = meta.get(r["id"], {})
            rec = {"model": model, "lang": lang, "id": r["id"], "cb_pos": i,
                   "split": m.get("split") or hash_split(r["id"]), "split_fallback": "split" not in m,
                   "subset": m.get("subset", "unknown"), "gold_flag": m.get("gold_flag"), "question": r.get("question", m.get("question", "")),
                   "question_en": m.get("question_en", r.get("question_en", "")),
                   "answers": r.get("answers", m.get("answers", [])), "answers_en": m.get("answers_en") or [],
                   "cb_answer": r.get("answer", "")}
            rec.update({f"cb_{k}": v for k, v in score_row({**r, "answers": rec["answers"]}, rec["answers_en"]).items()})
            rec["cb_in_acc_strict"] = score_row_strict({**r, "answers": rec["answers"]})["in_acc"]
            rec["cb_script"] = script_of(rec["cb_answer"])
            rec["cb_n_tokens"] = len(r.get("tokens") or [])
            rec["cb_latency"] = r.get("latency_s", _nan())
            rec.update(logit_signals(r))
            rec.update(question_features(rec["question"], rec["question_en"], lang, hits.get(r["id"])))
            rec["ans_in_top5"] = answer_in_hits(hits.get(r["id"]), rec["answers"])
            rag = passes.get("rag", {}).get(r["id"])
            if rag is not None:
                rec.update({f"rag_{k}": v for k, v in score_row({**rag, "answers": rec["answers"]}, rec["answers_en"]).items()})
                rec["rag_in_acc_strict"] = score_row_strict({**rag, "answers": rec["answers"]})["in_acc"]
                rec["rag_script"] = script_of(rag.get("answer", ""))
                rec["rag_n_tokens"] = len(rag.get("tokens") or [])
                rec["rag_answer"], rec["rag_latency"] = rag.get("answer", ""), rag.get("latency_s", _nan())
                rec["label"] = gain_label(rec[f"cb_{label_metric}"] >= 0.5 if label_metric == "f1" else rec[f"cb_{label_metric}"],
                                          rec[f"rag_{label_metric}"] >= 0.5 if label_metric == "f1" else rec[f"rag_{label_metric}"])
            tr = passes.get("translated", {}).get(r["id"])
            if tr is not None:
                rec["tr_answer"], rec["tr_latency"] = tr.get("answer", ""), tr.get("latency_s", _nan())
                # translated pass answers the English question: gold = answers + answers_en
                # gold for the English-question answer: answers + answers_en + answers_en_mt (MT of native gold)
                mt = [a for a in (m.get("answers_en_mt") or []) if a]
                no_mt = score_row({**tr, "answers": rec["answers"]}, rec["answers_en"], accept_en=True)["in_acc"]
                rec["tr_in_acc"] = score_row({**tr, "answers": rec["answers"]}, rec["answers_en"] + mt, accept_en=True)["in_acc"]
                rec["tr_in_acc_no_mt"] = no_mt
                rec["tr_has_mt_gold"] = bool(mt)
                # MT gold padded: MT alias >= 3 words longer than the native gold (data-engineer spot check)
                rec["tr_mt_padded"] = bool(mt) and any(len(e.split()) - len(g.split()) >= MT_PAD_WORDS
                                                       for e, g in zip(mt, rec["answers"]))
                rec["tr_correct_via_mt_only"] = bool(rec["tr_in_acc"] and not no_mt)
                rec["tr_in_acc_strict"] = score_row_strict({**tr, "answers": rec["answers"] + rec["answers_en"]})["in_acc"]
                rec["tr_script"] = script_of(rec["tr_answer"])
                rec["tr_n_tokens"] = len(tr.get("tokens") or [])
                # DECISIONS.md #3: undefined for English (question_en == question) -> NaN
                rec["xling_disagree"] = math.nan if lang == "en" else xling_disagreement(rec["cb_answer"], rec["tr_answer"])
            if r["id"] in cons:
                rec.update(consistency_signals([rec["cb_answer"]] + cons[r["id"]]))
            recs.append(rec)
        df = pd.DataFrame(recs).drop_duplicates("id", keep="last")
        df["max_tokens"] = _max_tokens(ldir)
        if (ldir / "hidden.npy").exists():
            H = np.load(ldir / "hidden.npy")
            if len(H) == len(cb_rows):
                hidden[lang] = H[df["cb_pos"].to_numpy()].astype(np.float32)
            else:
                warnings.warn(f"{ldir}/hidden.npy has {len(H)} rows, closed_book.jsonl has {len(cb_rows)}; probe skipped")
        frames.append(df)
    if not frames:
        return pd.DataFrame(), {}
    df = pd.concat(frames, ignore_index=True)
    if "label" in df:
        df["helps"] = (df["label"] == "helps").astype(float).where(df["label"].notna())
    df["cb_wrong"] = 1.0 - df[f"cb_{label_metric}"].ge(0.5).astype(float) if label_metric == "f1" else 1.0 - df[f"cb_{label_metric}"]
    df["correct_metric"] = label_metric
    df["is_english"] = (df["lang"] == "en").astype(float)
    return df, hidden


GOLD_FILTERS = ("ok", "all")


def gold_keep(df: pd.DataFrame, mode: str = "ok") -> np.ndarray:
    """DECISIONS.md #6. 'ok': rows with gold_flag == ok, native rows not yet reviewed, and rows without the
    field (warned); 'all': every row."""
    if mode == "all" or df.empty:
        return np.ones(len(df), bool)
    if mode != "ok":
        raise ValueError(mode)
    flag = df["gold_flag"] if "gold_flag" in df else pd.Series(None, index=df.index, dtype=object)
    absent = flag.isna()
    if absent.any():
        warnings.warn(f"gold_flag absent for {int(absent.sum())} rows "
                      f"({sorted(df.loc[absent, 'lang'].unique())}); those rows are kept")
    return (absent | (flag == "ok") | ((df["subset"] == "native") & (flag == "unreviewed"))).to_numpy()


def filter_gold(df: pd.DataFrame, hidden: dict, mode: str = "ok"):
    """Filter rows and keep hidden-state arrays aligned (hidden[lang] follows df's row order within lang)."""
    keep = gold_keep(df, mode)
    new_hidden = {l: H[keep[df["lang"].to_numpy() == l]] for l, H in hidden.items()}
    return df[keep].reset_index(drop=True), new_hidden


def gold_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Per language x subset x gold_flag: rows, and rows kept under each gold filter."""
    if df.empty:
        return pd.DataFrame()
    d = df.assign(kept_ok=gold_keep(df, "ok"), gold_flag=df["gold_flag"].fillna("absent"))
    g = d.groupby(["lang", "subset", "gold_flag"], sort=False)
    return g.agg(n=("id", "size"), kept_ok=("kept_ok", "sum")).reset_index().assign(kept_all=lambda t: t.n)
