import sys; sys.path.insert(0,'.')
from scripts.queue_run import append_jobs
jobs=[]
def mk(pref,p,lang,pri,smoke=False,**kw):
    j=dict(id=f"{pref}-q14b-{lang}-{p}",owner="experiment-runner",model="qwen2.5-14b",lang=lang,**{"pass":p},
      n=3 if smoke else None,split="cal,test",subset="all",gold_filter="ok",priority=pri,
      note=("Smoke 3q " if smoke else "Size trend: ")+"Qwen2.5-14B-Instruct-4bit, gold-ok cal+test rows (313/lang), same prompt/decoding as 7B")
    if smoke: j["results_root"]="results/smoke_14b"
    return j
L=["en","hi","te","bn"]
for p in ["closed_book","rag"]:
    for l in L: jobs.append(mk("smoke14b",p,l,70,True))
for p in ["closed_book","rag"]:
    for l in L: jobs.append(mk("size14b",p,l,71 if p=="closed_book" else 72))
for l in L[1:]: jobs.append(mk("size14b","translated",l,73))
append_jobs(jobs)
