"""Write tables as CSV (full precision) and booktabs LaTeX (rounded)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _fmt(v, digits):
    if isinstance(v, (float, np.floating)):
        return "--" if np.isnan(v) else f"{v:.{digits}f}"
    return str(v).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def to_tex(df: pd.DataFrame, caption: str = "", label: str = "", digits: int = 3) -> str:
    cols = [str(c).replace("_", r"\_") for c in df.columns]
    lines = [r"\begin{table}[t]", r"\centering", r"\small"]
    if caption:
        lines.append(rf"\caption{{{caption}}}")
    if label:
        lines.append(rf"\label{{{label}}}")
    lines += [r"\begin{tabular}{" + "l" * min(2, len(cols)) + "r" * max(0, len(cols) - 2) + "}", r"\toprule",
              " & ".join(cols) + r" \\", r"\midrule"]
    lines += [" & ".join(_fmt(v, digits) for v in row) + r" \\" for row in df.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def write(df: pd.DataFrame, out_dir: Path, name: str, caption: str = "", digits: int = 3, tex_df: pd.DataFrame | None = None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=False)
    (out_dir / f"{name}.tex").write_text(to_tex(df if tex_df is None else tex_df, caption, f"tab:{name}", digits))
    return out_dir / f"{name}.csv"


def ci_str(pt, lo, hi, d=3):
    if pt is None or (isinstance(pt, float) and np.isnan(pt)):
        return "--"
    if lo is None or np.isnan(lo):
        return f"{pt:.{d}f}"
    return f"{pt:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"
