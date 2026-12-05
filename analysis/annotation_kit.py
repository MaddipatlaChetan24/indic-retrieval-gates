"""Human-annotation kit for the open validation items (audit items 5 and 7). No LLM is loaded.

    .venv/bin/python -m analysis.annotation_kit build    # writes annotation/*.csv (blind sheets)
    .venv/bin/python -m analysis.annotation_kit score    # once sheets are filled -> analysis/tables/annotation_*.csv

Sheets (fill the `label` column; leave empty if unsure):
  answers_qwen_second.csv   the 400 Qwen2.5-7B answers already labelled by MC, for a second, independent annotator
                            (label 1 = correct, 0 = wrong). Gives inter-annotator agreement (Cohen's kappa).
  answers_llama.csv         400 new Llama-3.1-8B answers, 100 per language, sampled exactly as the Qwen sample
                            (analysis/judge.export, seed 13). Gives the matcher's error rates for Llama.
  gold_flags_check.csv      120 parallel items (40 per flag class, excluding the 30 already spot-checked) to check
                            against a source (Wikipedia or the XOR-TyDi passage): label ok / ambiguous / wrong, and
                            paste the URL used in `source_url`. Gives agreement by flag category.
Automatic scores and the first annotator's labels are not in the sheets, so the labels stay blind.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import judge as J
from analysis.stats import cohen_kappa

OUT = Path("annotation")
BLIND = ["uid", "lang", "pass", "question", "gold_answers", "gold_answers_en", "answer"]
SEED = 13


def build(args):
    OUT.mkdir(exist_ok=True)
    q = pd.read_csv("analysis/judge_check.csv")
    q[BLIND].assign(label="", annotator="").to_csv(OUT / "answers_qwen_second.csv", index=False)
    from analysis import panel as PN
    df = PN.load_frames(args, ["llama3.1-8b"])["llama3.1-8b"][0]
    full = OUT / "_llama_key.csv"          # with automatic scores; not for annotators
    full.unlink(missing_ok=True)
    print(J.export(df, full, per_lang=100, seed=SEED))
    pd.read_csv(full)[BLIND].assign(label="", annotator="").to_csv(OUT / "answers_llama.csv", index=False)
    flags = pd.read_csv("data/processed/gold_flags_parallel.csv")
    done = set(pd.read_csv("data/processed/gold_flags_spotcheck.csv").parallel_id)
    rng = np.random.default_rng(SEED)
    parts = []
    for c in ("ok", "ambiguous", "wrong"):
        pool = flags[(flags.gold_flag == c) & ~flags.parallel_id.isin(done)]
        parts.append(pool.iloc[rng.choice(len(pool), min(40, len(pool)), replace=False)])
    g = pd.concat(parts).sample(frac=1, random_state=SEED)
    g[["parallel_id"]].merge(flags, on="parallel_id").to_csv(OUT / "_gold_key.csv", index=False)
    g[["parallel_id", "question_en", "answers_en"]].assign(label="", source_url="", note="", annotator="").to_csv(
        OUT / "gold_flags_check.csv", index=False)
    print(f"wrote {OUT}/answers_qwen_second.csv, answers_llama.csv, gold_flags_check.csv")
    tools()


def tools():
    """Offline click-through pages (keys 1 / 0 / u) for the two answer sheets; 'Download CSV' saves uid,label."""
    import json
    from analysis.make_judge_tool import PAGE
    for name in ("answers_qwen_second", "answers_llama"):
        df = pd.read_csv(OUT / f"{name}.csv", dtype=str).fillna("").assign(model="")
        data = json.dumps(df.to_dict("records"), ensure_ascii=False).replace("</", "<\\/")
        page = (PAGE.replace("__DATA__", data).replace('"judge_labels_v1"', f'"{name}_v1"')
                .replace('[["uid","human_correct"]]', '[["uid","label"]]')
                .replace('a.download="judge_labels.csv"', f'a.download="{name}_labels.csv"'))
        (OUT / f"{name}.html").write_text(page, encoding="utf-8")
        (OUT / "web").mkdir(exist_ok=True)
        (OUT / "web" / f"{name}.html").write_text(_web(page), encoding="utf-8")
    print(f"wrote {OUT}/answers_qwen_second.html, answers_llama.html (+ web/ versions)")


def _web(page):
    """Hosted variant: downloads and localStorage may be blocked there, so labels are copied as CSV text."""
    head, rest = page.split("function dl(){", 1)
    tail = rest[rest.index("document.addEventListener"):]
    dl = """function csv(){return [["uid","label"]].concat(R.map(r=>[r.uid,L[r.uid]==="u"?"":(L[r.uid]??"")]))
  .map(x=>x.map(c=>`"${String(c).replace(/"/g,'""')}"`).join(",")).join("\\n")}
function dl(){const t=document.getElementById("out");t.value=csv();t.hidden=false;t.select();
  const m=document.getElementById("msg");
  (navigator.clipboard?navigator.clipboard.writeText(t.value):Promise.reject()).then(
    ()=>{m.textContent="Copied. Paste it into a message and send it back."},
    ()=>{m.textContent="Select all the text in the box, copy it and send it back."});}
"""
    page = head + dl + tail
    page = page.replace('let L = JSON.parse(localStorage.getItem(KEY) || "{}")',
                        'let L = {}; try{L = JSON.parse(localStorage.getItem(KEY) || "{}")}catch(e){}')
    page = page.replace("localStorage.setItem(KEY,JSON.stringify(L));", "try{localStorage.setItem(KEY,JSON.stringify(L))}catch(e){}")
    page = page.replace(">Download CSV</button></p>",
                        '>Copy labels</button></p><p class="meta" id="msg">Keep this tab open until you finish: '
                        'progress may not be saved if you close it. When done, click Copy labels and send the text '
                        'back.</p><textarea id="out" hidden rows="8" style="width:100%;font:13px monospace"></textarea>')
    page = page.replace("<head>", '<head><meta name="viewport" content="width=device-width,initial-scale=1">', 1)
    page = page.replace("\ufffd", "\\ufffd")   # broken bytes in some model answers: keep as a JSON escape
    assert "a.download" not in page and "Copy labels" in page
    return page


def _sheet(name):
    """Labels from the downloaded <name>_labels.csv (tool) if present, else the label column of <name>.csv."""
    for p in (OUT / f"{name}_labels.csv", Path.home() / "Downloads" / f"{name}_labels.csv", OUT / f"{name}.csv"):
        if p.exists():
            return pd.read_csv(p, dtype=str)[["uid", "label"]]
    return None


def _lab(s):
    return pd.to_numeric(s, errors="coerce")


def score(args):
    tdir = Path("analysis/tables")
    rows = []
    q = pd.read_csv("analysis/judge_check.csv")
    s2 = _sheet("answers_qwen_second")
    if s2 is not None:
        b = s2.merge(q[["uid", "lang", "human_correct", "auto_in_acc", "weight"]], on="uid")
        b["label"] = _lab(b.label)
        b = b.dropna(subset=["label", "human_correct"])
        for lang, g in list(b.groupby("lang")) + [("all", b)]:
            if len(g):
                rows.append(dict(check="qwen inter-annotator", lang=lang, n=len(g),
                                 agreement=float((g.label == g.human_correct).mean()),
                                 kappa=cohen_kappa(g.label.astype(int), g.human_correct.astype(int))))
    ll = _sheet("answers_llama")
    if ll is not None:
        k = pd.read_csv(OUT / "_llama_key.csv")
        b = ll.merge(k, on="uid")
        b["human_correct"] = _lab(b.label)
        b = b.dropna(subset=["human_correct"])
        for lang, g in list(b.groupby("lang")) + [("all", b)]:
            if not len(g):
                continue
            a, h = g.auto_in_acc.astype(int), g.human_correct.astype(int)
            rag = g["pass"].eq("rag")
            rows.append(dict(check="llama matcher vs human", lang=lang, n=len(g), agreement=float((a == h).mean()),
                             agreement_weighted=float(np.average(a == h, weights=g.weight)), kappa=cohen_kappa(a, h),
                             missed_correct_rag=float(((a == 0) & (h == 1) & rag).sum() / max(1, ((h == 1) & rag).sum())),
                             missed_correct_cb=float(((a == 0) & (h == 1) & ~rag).sum() / max(1, ((h == 1) & ~rag).sum()))))
    gf = OUT / "gold_flags_check.csv"
    if gf.exists():
        k = pd.read_csv(OUT / "_gold_key.csv")
        b = pd.read_csv(gf)[["parallel_id", "label"]].merge(k, on="parallel_id")
        b = b[b.label.astype(str).str.strip().isin(["ok", "ambiguous", "wrong"])]
        for c, g in list(b.groupby("gold_flag")) + [("all", b)]:
            if len(g):
                rows.append(dict(check="gold flag vs source", lang=c, n=len(g),
                                 agreement=float((g.label.str.strip() == g.gold_flag).mean())))
    out = pd.DataFrame(rows)
    out.to_csv(tdir / "annotation_agreement.csv", index=False)
    print(out.to_string() if len(out) else "no labels yet")


def main(argv=None):
    from analysis.frames import add_common_args
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("cmd", choices=["build", "tools", "score"])
    args = ap.parse_args(argv)
    {"build": build, "tools": lambda a: tools(), "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
