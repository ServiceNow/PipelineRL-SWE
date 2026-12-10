"""Harder vs. longer: per-problem difficulty against output length, from the released per-call data.
x = share of a problem's calls that fail (all five routes, all draws; jittered by +-0.01 for display),
y = output tokens averaged over the five routes (geometric mean of each route's mean over its draws).
Line = median length in ten difficulty bins; R2 = log length regressed on difficulty and its square, all problems.
Top row: length tracks difficulty (code, math). Bottom row: knowledge sets, where it barely does.
(AIME R2 .66, BBEH .24 with the same measure; not plotted.)
Pooled figure (difficulty_length_pooled.*): all math / coding sets in one panel, all mixed-subject sets in the other. Each problem's
length is divided by its set's typical length (geometric mean over the set's problems), so the panels compare harder with easier
problems within a set, not one set's length with another's (raw pooling: R2 .27 vs .30, from set-level differences such as
BigCodeBench being hard but short). Band = interquartile range per bin; R2 on the normalised log length.
Usage: python make_difficulty_length_fig.py [release repo]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REL = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/toolkit/scout-before-you-route")
sys.path.insert(0, str(REL))
from scoutroute.data import calls                                                       # noqa: E402

INK, MUTED, GRID, DOT, LINE = "#263240", "#5B6676", "#E6EBF0", "#2166AC", "#0B2E59"
ROWS = [[("LCB", "LiveCodeBench"), ("Omni", "Omni-MATH")], [("MMLU-Pro", "MMLU-Pro"), ("SuperGPQA", "SuperGPQA")]]


def points(pool):
    t = calls(pool); v = t["valid"].astype(bool); n = v.sum(2); ok = (n > 0).all(1)
    succ = np.where(v, t["final_outcome"], 0).sum(2)
    L = np.where(v, t["completion_tokens"], 0).sum(2) / np.maximum(n, 1)
    diff = 1 - succ[ok].sum(1) / n[ok].sum(1)
    return diff, np.exp(np.log(np.maximum(L[ok], 1)).mean(1))


def r2(x, y):
    A = np.c_[np.ones_like(x), x, x ** 2]; b = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(1 - ((y - A @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum())


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "pdf.fonttype": 42, "ps.fonttype": 42})
fig, axes = plt.subplots(2, 2, figsize=(4.8, 3.6), sharex=True, sharey=True,
                         gridspec_kw=dict(left=.11, right=.99, bottom=.11, top=.93, hspace=.32, wspace=.08))
rng = np.random.default_rng(0); report = {}
for row, ax_row in zip(ROWS, axes):
    for (pool, title), ax in zip(row, ax_row):
        x, y = points(pool); xj = np.clip(x + rng.uniform(-.01, .01, len(x)), 0, 1)
        ax.scatter(xj, y, s=2.5, color=DOT, alpha=min(.5, 150 / len(x) ** .9 * 4), lw=0, rasterized=True)
        edges = np.linspace(0, 1, 11); mid, med = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (x >= lo) & ((x < hi) | (hi == 1))
            if m.sum() >= 10:
                mid.append(x[m].mean()); med.append(np.median(y[m]))
        ax.plot(mid, med, color="white", lw=3.2, solid_capstyle="round")
        ax.plot(mid, med, color=LINE, lw=1.6, solid_capstyle="round")
        rr = r2(x, np.log(y)); report[title] = dict(n=int(len(x)), r2=round(rr, 2))
        ax.set_title(title, loc="left", fontsize=7.5, fontweight="bold", pad=3)
        ax.text(.03, .95, f"$R^2$ = {rr:.2f}   n = {len(x):,}", transform=ax.transAxes, va="top", fontsize=6.4, color=MUTED,
                bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=1.2))
        ax.set_yscale("log"); ax.set_ylim(80, 4e4); ax.set_xlim(-.03, 1.03)
        ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
for ax in axes[:, 0]:
    ax.set_ylabel("Output tokens per call")
for ax in axes[1]:
    ax.set_xlabel("Share of calls that fail (all routes)")
for sfx in ("pdf", "png"):
    fig.savefig(HERE / "figures" / f"difficulty_length.{sfx}", dpi=250, bbox_inches="tight", pad_inches=.04)
print(json.dumps(report))


# ---- pooled, head to head: every math / coding set against every mixed-subject set (difficulty_length_pooled.*)
GROUPS = [("Math and coding", ["LCB", "APPS", "BCB", "CC", "Omni", "AIME"]), ("Mixed subjects", ["MMLU-Pro", "SuperGPQA", "BBEH"])]
fig, axes = plt.subplots(1, 2, figsize=(4.8, 2.1), sharey=True, gridspec_kw=dict(left=.11, right=.99, bottom=.2, top=.88, wspace=.08))
pooled = {}
for (title, pools), ax in zip(GROUPS, axes):
    xs, ys, raw = [], [], []
    for p in pools:                                              # each set's mean log length removed
        x_, y_ = points(p); xs.append(x_); raw.append(np.log(y_)); ys.append(np.log(y_) - np.log(y_).mean())
    x, ly = np.concatenate(xs), np.concatenate(ys); y = np.exp(ly)
    pooled[title] = dict(sets=pools, n=int(len(x)), r2=round(r2(x, ly), 2), r2_raw_pooled=round(r2(x, np.concatenate(raw)), 2))
    xj = np.clip(x + rng.uniform(-.01, .01, len(x)), 0, 1)
    ax.scatter(xj, y, s=1.5, color=DOT, alpha=.18, lw=0, rasterized=True)
    edges = np.linspace(0, 1, 11); mid, med, q1, q3 = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & ((x < hi) | (hi == 1))
        if m.sum() >= 10:
            mid.append(x[m].mean()); med.append(np.median(y[m])); q1.append(np.percentile(y[m], 25)); q3.append(np.percentile(y[m], 75))
    ax.fill_between(mid, q1, q3, color=LINE, alpha=.18, lw=0)
    ax.plot(mid, med, color="white", lw=3.2, solid_capstyle="round"); ax.plot(mid, med, color=LINE, lw=1.6, solid_capstyle="round")
    ax.set_title(title, loc="left", fontsize=7.5, fontweight="bold", pad=3)
    ax.text(.03, .95, f"$R^2$ = {pooled[title]['r2']:.2f}   n = {len(x):,}", transform=ax.transAxes, va="top", fontsize=6.4, color=MUTED,
            bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=1.2))
    ax.set_yscale("log"); ax.set_ylim(1 / 60, 30); ax.set_xlim(-.03, 1.03)
    ax.set_yticks([.03, .1, .3, 1, 3, 10]); ax.set_yticklabels(["0.03×", "0.1×", "0.3×", "1×", "3×", "10×"]); ax.minorticks_off()
    ax.axhline(1, color=MUTED, lw=.6, ls=(0, (2, 2)))
    ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("Share of calls that fail (all routes)")
axes[0].set_ylabel("Output length vs. the set's typical")
for sfx in ("pdf", "png"):
    fig.savefig(HERE / "figures" / f"difficulty_length_pooled.{sfx}", dpi=250, bbox_inches="tight", pad_inches=.04)
print(json.dumps(pooled))
