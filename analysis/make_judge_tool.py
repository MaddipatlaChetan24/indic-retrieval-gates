"""Build analysis/judge_tool.html, an offline page for hand-labelling analysis/judge_check.csv.

    .venv/bin/python -m analysis.make_judge_tool
    open analysis/judge_tool.html            # label with keys 1 / 0 / u, then "Download CSV"
    .venv/bin/python -m analysis.make_judge_tool --merge ~/Downloads/judge_labels.csv

The page hides the automatic scores (auto_in_acc etc.) so labels are blind. Progress is kept in the
browser's localStorage. --merge writes human_correct back into analysis/judge_check.csv by uid
(1 = correct, 0 = wrong, empty = unsure/unlabelled).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

CSV = Path("analysis/judge_check.csv")
HTML = Path("analysis/judge_tool.html")
SHOW = ["uid", "model", "lang", "pass", "question", "gold_answers", "gold_answers_en", "answer"]

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Judge check</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;color:#222}
.meta{color:#666;font-size:14px}.box{border:1px solid #ddd;border-radius:8px;padding:1rem;margin:.6rem 0}
.lab{font-size:13px;color:#888;text-transform:uppercase;letter-spacing:.05em}.big{font-size:22px}
button{font-size:16px;padding:.5rem 1rem;margin-right:.5rem;border-radius:6px;border:1px solid #aaa;cursor:pointer}
.ok{background:#e6f4ea}.no{background:#fce8e6}.cur{outline:3px solid #333}
#bar{height:8px;background:#eee;border-radius:4px}#fill{height:8px;background:#4a7;border-radius:4px}
</style></head><body>
<h2>Judge check: is the model's answer correct?</h2>
<p class="meta">Mark <b>1 = correct</b> if the answer gives the same entity/value as a gold answer (any script,
spelling or language; extra words are fine if the answer is clearly stated). <b>0 = wrong</b> if it names something
else, hedges between options, or does not answer. <b>u = unsure</b>. Keys: 1, 0, u, &larr; / &rarr; to move.</p>
<div id="bar"><div id="fill"></div></div><p class="meta" id="prog"></p>
<div id="card"></div>
<p><button onclick="go(-1)">&larr; Back</button><button onclick="go(1)">Next &rarr;</button>
<button onclick="nextEmpty()">Next unlabelled</button><button onclick="dl()">Download CSV</button></p>
<script>
const R = __DATA__;
const KEY = "judge_labels_v1";
let L = JSON.parse(localStorage.getItem(KEY) || "{}"), i = 0;
function esc(s){return String(s??"").replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]))}
function gold(s){try{return JSON.parse(s).join("  |  ")}catch(e){return s}}
function show(){
  const r = R[i], v = L[r.uid];
  document.getElementById("card").innerHTML =
   `<p class="meta">#${i+1} of ${R.length} &middot; ${esc(r.model)} &middot; ${esc(r.lang)} &middot; ${esc(r.pass)}</p>
    <div class="box"><div class="lab">Question</div><div class="big">${esc(r.question)}</div></div>
    <div class="box"><div class="lab">Gold answer(s)</div><div class="big">${esc(gold(r.gold_answers))}</div>
      <div class="meta">English gold: ${esc(gold(r.gold_answers_en))}</div></div>
    <div class="box ${v==="1"?"ok":v==="0"?"no":""}"><div class="lab">Model answer</div><div class="big">${esc(r.answer)}</div></div>
    <p><button class="${v==="1"?"cur":""}" onclick="set('1')">1 &middot; correct</button>
       <button class="${v==="0"?"cur":""}" onclick="set('0')">0 &middot; wrong</button>
       <button class="${v==="u"?"cur":""}" onclick="set('u')">u &middot; unsure</button></p>`;
  const n = Object.keys(L).length;
  document.getElementById("prog").textContent = `${n} / ${R.length} labelled`;
  document.getElementById("fill").style.width = (100*n/R.length)+"%";
}
function set(v){L[R[i].uid]=v;localStorage.setItem(KEY,JSON.stringify(L));if(i<R.length-1)i++;show()}
function go(d){i=Math.max(0,Math.min(R.length-1,i+d));show()}
function nextEmpty(){const j=R.findIndex(r=>!(r.uid in L));if(j>=0){i=j;show()}}
function dl(){
  const rows=[["uid","human_correct"]].concat(R.map(r=>[r.uid,L[r.uid]==="u"?"":(L[r.uid]??"")]));
  const csv=rows.map(x=>x.map(c=>`"${String(c).replace(/"/g,'""')}"`).join(",")).join("\\n");
  const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([csv],{type:"text/csv"}));
  a.download="judge_labels.csv";a.click();
}
document.addEventListener("keydown",e=>{if(e.key==="1")set("1");else if(e.key==="0")set("0");
  else if(e.key==="u")set("u");else if(e.key==="ArrowRight")go(1);else if(e.key==="ArrowLeft")go(-1)});
nextEmpty();show();
</script></body></html>"""


def build():
    df = pd.read_csv(CSV, dtype=str).fillna("")
    data = json.dumps(df[SHOW].to_dict("records"), ensure_ascii=False).replace("</", "<\\/")
    HTML.write_text(PAGE.replace("__DATA__", data), encoding="utf-8")
    print(f"wrote {HTML} ({len(df)} rows)")


def merge(path: str):
    df = pd.read_csv(CSV, dtype=str)
    lab = pd.read_csv(path, dtype=str).fillna("")
    m = dict(zip(lab.uid, lab.human_correct))
    unknown = set(m) - set(df.uid)
    assert not unknown, f"uids not in judge_check.csv: {sorted(unknown)[:3]}"
    df["human_correct"] = df.uid.map(m).fillna("")
    df.to_csv(CSV, index=False)
    print(f"merged: {(df.human_correct != '').sum()} labelled, {(df.human_correct == '').sum()} empty")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge")
    a = ap.parse_args()
    merge(a.merge) if a.merge else build()
