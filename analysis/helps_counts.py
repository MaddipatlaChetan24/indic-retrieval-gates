"""Number of questions and of helps questions per model, language and population (review E5: n and positives in
every caption). No LLM.   .venv/bin/python -m analysis.helps_counts   -> analysis/tables/helps_counts.csv
Populations: all (802 gold-filtered questions, cross-fitted comparisons), test (151, fixed split), cal+test (313)."""
from __future__ import annotations

import argparse

import pandas as pd

from analysis import panel as PN
from analysis.experiments import labelled


def main(argv=None):
    from analysis.frames import add_common_args
    args = add_common_args(argparse.ArgumentParser(description=__doc__)).parse_args(argv)
    rows = []
    for m, (df, *_rest) in PN.load_frames(args, args.models or ["qwen2.5-7b", "llama3.1-8b"]).items():
        d = labelled(df)
        for pop, sel in (("all", d), ("test", d[d.split == "test"]), ("cal+test", d[d.split.isin(["cal", "test"])])):
            for l, g in sel.groupby("lang"):
                rows.append(dict(model=m, population=pop, lang=l, n=len(g), n_helps=int(g.helps.sum()),
                                 n_hurts=int((g.label == "hurts").sum()), n_cb_wrong=int(g.cb_wrong.sum())))
    out = pd.DataFrame(rows)
    out.to_csv("analysis/tables/helps_counts.csv", index=False)
    print(out.pivot_table(index=["model", "population"], columns="lang", values="n_helps").to_string())


if __name__ == "__main__":
    main()
