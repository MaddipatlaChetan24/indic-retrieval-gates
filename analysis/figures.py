"""Publication figures: vector PDF, Okabe-Ito colours (validated CVD-safe with secondary encoding:
every series also differs by line style and marker), readable at column width."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis.scoring import label  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.5,
                     "lines.linewidth": 1.5, "lines.markersize": 4})
COL_W, FULL_W = 3.5, 7.0
# fixed method -> (colour, linestyle, marker); colour follows the entity, never its rank
STYLE = {
    "oracle": ("#000000", (0, (4, 2)), None),
    "gate_lang": ("#0072B2", "-", "o"),
    "gate_en": ("#D55E00", "-", "s"),
    "gate_pooled": ("#009E73", "-", "^"),
    "max_entropy": ("#CC79A7", "-.", "D"),
    "probe_en": ("#E69F00", ":", "v"),
    "xling_disagree": ("#56B4E9", (0, (1, 1)), "P"),
    "eigval_laplacian": ("#555555", (0, (3, 1, 1, 1)), "x"),
    "random": ("#999999", (0, (2, 2)), None),
}
LANG_STYLE = {"en": ("#000000", "o"), "hi": ("#D55E00", "s"), "te": ("#0072B2", "^"), "ta": ("#009E73", "D"),
              "bn": ("#CC79A7", "v")}
# operating points take the colour of the gate whose score they threshold; marker = threshold type
# (X = one English/global threshold, * = per-language Mondrian threshold); line style repeats it
SETTING_STYLE = {"en_only": ("#D55E00", "X"), "en_gate+lang_thr": ("#D55E00", "*"), "full_lang": ("#0072B2", "*"),
                 "pooled+mondrian": ("#009E73", "*"), "pooled+global": ("#009E73", "X")}
SETTING_LABEL = {"en_only": "English gate + English threshold",
                 "en_gate+lang_thr": "English gate + per-language threshold",
                 "full_lang": "per-language gate + threshold", "pooled+mondrian": "pooled gate + Mondrian",
                 "pooled+global": "pooled gate + global threshold"}


LANG_NAME = {"en": "English", "hi": "Hindi", "te": "Telugu", "ta": "Tamil", "bn": "Bengali"}


def _ln(l):
    return LANG_NAME.get(l, l)


def _grid(n, width=FULL_W, h_per=2.0):
    cols = min(n, 4) if width == FULL_W else min(n, 2)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(width, h_per * rows), squeeze=False, sharey=True)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes.flat


def _handles(axes):
    """Legend entries from every panel (a series may be absent in some languages, e.g. xling in en)."""
    seen = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    return list(seen.values()), list(seen)


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# Figure 3 (budget curves): only the methods the paper discusses, plain-language labels (REVIEW round 2, N5)
BUDGET_METHODS = {"oracle": "Oracle (retrieve iff it helps)", "gate_lang": "LAG, per-language gate",
                  "gate_en": "LAG, English-trained gate", "max_entropy": "Max entropy",
                  "xling_disagree": "Cross-lingual disagreement", "eigval_laplacian": "5-sample consistency (ref.)",
                  "random": "Random"}


def budget_curves(curves: pd.DataFrame, settings: pd.DataFrame, path: Path, alpha=0.2, show_settings: bool = False,
                  bands: pd.DataFrame | None = None, panel_start: int | None = None):
    """Accuracy vs budget per language. Calibrated operating points are in tables/settings.csv; they are drawn only
    with show_settings=True (off for the paper figure: they overlapped and duplicated the table)."""
    if curves.empty:
        return
    langs = list(dict.fromkeys(curves.lang))
    # taller panels and a 9-pt legend so the figure stays legible at text width (referee round 2, minor 11)
    fig, axes = _grid(len(langs), h_per=2.6)
    for ax, l in zip(axes, langs):
        c = curves[curves.lang == l]
        for m, name in BUDGET_METHODS.items():
            col, ls, mk = STYLE[m]
            g = c[c.method == m]
            if not g.empty:
                ax.plot(g.budget, g.acc_in, color=col, ls=ls, marker=mk, markevery=5, label=name)
            if bands is not None:
                b = bands[(bands.lang == l) & (bands.method == m)]
                if not b.empty:
                    ax.fill_between(b.budget, b.lo, b.hi, color=col, alpha=0.15, lw=0)
        if show_settings and not settings.empty:
            for s, (col, mk) in SETTING_STYLE.items():
                p = settings[(settings.lang == l) & (settings.setting == s) & (settings.alpha == alpha)]
                if not p.empty:
                    ax.scatter(p.budget, p.acc_in, color=col, marker=mk, s=70, edgecolor="black", linewidth=0.6, zorder=5,
                               label=f"{SETTING_LABEL[s]} (α={alpha})")
        pl = "" if panel_start is None else f"({chr(ord('a') + panel_start + langs.index(l))}) "
        ax.set_title(pl + _ln(l), fontsize=9)
        ax.set_xlabel("passage-injection rate", fontsize=9)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("accuracy (In-Acc)", fontsize=9)
    h, lab = _handles(axes[:len(langs)])
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=9)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def rq1_auc(tab: pd.DataFrame, path: Path, target="helps"):
    t = tab[(tab.target == target) & ~tab.method.str.contains("_no_|_cbw|_gbt")]
    if t.empty:
        return
    ms = list(dict.fromkeys(t.method))
    langs = list(dict.fromkeys(t.lang))
    fig, ax = plt.subplots(figsize=(COL_W, 0.28 * len(ms) + 0.8))
    off = np.linspace(-0.25, 0.25, len(langs)) if len(langs) > 1 else [0]
    for j, l in enumerate(langs):
        col, mk = LANG_STYLE.get(l, ("#666666", "o"))
        g = t[t.lang == l].set_index("method").reindex(ms)
        y = np.arange(len(ms)) + off[j]
        ax.errorbar(g.auc, y, xerr=[g.auc - g.lo, g.hi - g.auc], fmt=mk, color=col, ms=4, lw=0.8, capsize=0, label=_ln(l))
    ax.axvline(0.5, color="#666666", lw=0.8, ls=":")
    ax.set_yticks(range(len(ms)), [label(m) for m in ms])
    ax.invert_yaxis()
    ax.set_xlabel(f"ROC-AUC for '{'retrieval helps' if target == 'helps' else 'closed-book wrong'}' (95% CI)")
    ax.legend(frameon=False, ncol=len(langs), loc="lower center", bbox_to_anchor=(0.5, 1.0))
    _save(fig, path)


def conformal(settings: pd.DataFrame, path: Path):
    s = settings[settings.setting.isin(SETTING_STYLE)]
    if s.empty:
        return
    langs = list(dict.fromkeys(s.lang))
    fig, axes = _grid(len(langs))
    for ax, l in zip(axes, langs):
        alphas = sorted(s.alpha.unique())
        ax.plot([0, max(alphas) + .05], [0, max(alphas) + .05], color="#999999", ls=":", lw=1, label="realised = α")
        for k, (st, (col, mk)) in enumerate(SETTING_STYLE.items()):
            g = s[(s.lang == l) & (s.setting == st)].sort_values("alpha")
            if not g.empty:
                ax.plot(g.alpha + (k - 2) * 0.006, g.fnr, color=col, marker=mk, ms=6, lw=1,
                        ls="--" if mk == "X" else "-", label=SETTING_LABEL[st])
        ax.set_title(_ln(l))
    fig.supxlabel("target α", fontsize=8)
    axes[0].set_ylabel("realised missed-gain rate (test)")
    h, lab = _handles(axes[:len(langs)])
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.24))
    _save(fig, path)


def label_sweep(sw: pd.DataFrame, path: Path, alpha=0.2, panel_start: int | None = None):
    """x axis is categorical (equally spaced label budgets); legend outside the panels (REVIEW round 2, N6)."""
    s = sw[(sw.alpha == alpha) & (sw.reps > 0)] if not sw.empty else sw
    if s.empty:
        return
    ks = sorted(s.k.unique())
    pos = {k: i for i, k in enumerate(ks)}
    langs = list(dict.fromkeys(s.lang))
    off = dict(zip(langs, np.linspace(-0.12, 0.12, len(langs)) if len(langs) > 1 else [0]))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, 2.2))
    for l, g in s.groupby("lang", sort=False):
        col, mk = LANG_STYLE.get(l, ("#666666", "o"))
        x = g.k.map(pos) + off[l]
        a1.errorbar(x, g.fnr_mean, yerr=g.fnr_sd, color=col, marker=mk, lw=1, capsize=2, label=_ln(l))
        a2.errorbar(x, g.budget_mean, yerr=g.budget_sd, color=col, marker=mk, lw=1, capsize=2, label=_ln(l))
    a1.axhline(alpha, color="#999999", ls=":", lw=1, label=f"α = {alpha}")
    for a, yl in ((a1, "realised missed-gain rate"), (a2, "passage-injection rate")):
        lab = dict(zip(s.k, s.k_label)) if "k_label" in s else {}
        a.set_xticks(range(len(ks)), [str(lab.get(k, k)) for k in ks])
        a.set_xlim(-0.4, len(ks) - 0.6)
        a.set_xlabel("labelled questions per language (calibration)")
        a.set_ylabel(yl)
    if panel_start is not None:
        for j, a in enumerate((a1, a2)):
            a.set_title(f"({chr(ord('a') + panel_start + j)})", fontsize=8, loc="left")
    fig.suptitle(f"English-trained gate, per-language threshold, α={alpha} (mean ± sd over resamples)", fontsize=8)
    h, lab = a1.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def classes(ct: pd.DataFrame, path: Path):
    c = ct[ct.subset == "all"] if not ct.empty else ct
    if c.empty:
        return
    cols = {"helps": "#0072B2", "hurts": "#D55E00", "wasted": "#56B4E9", "useless": "#BBBBBB"}
    hatch = {"helps": "", "hurts": "////", "wasted": "", "useless": ".."}
    fig, ax = plt.subplots(figsize=(COL_W, 0.3 * len(c) + 0.8))
    left = np.zeros(len(c))
    for k, col in cols.items():
        ax.barh([_ln(x) for x in c.lang], c[k], left=left, color=col, edgecolor="white", linewidth=1.5, hatch=hatch[k], label=k)
        left += c[k].to_numpy()
    ax.invert_yaxis()
    ax.set_xlabel("fraction of questions")
    ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.grid(False)
    _save(fig, path)
