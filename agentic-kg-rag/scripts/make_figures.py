"""
Generate every data figure of the thesis as vector PDF in thesis/figures/.

Inputs are the per-question result files and thesis/generated/results.json
(from scripts/thesis_data.py). Colours are the Okabe-Ito palette, which stays
distinguishable under the common forms of colour-vision deficiency; series are
also told apart by marker or hatch. Figures carry no title (the LaTeX caption
is the title); every comparison shows a 95% interval.

    python -m scripts.make_figures
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from scripts.thesis_data import FILES, load

ROOT = Path(__file__).resolve().parent.parent
D = json.loads((ROOT / "thesis" / "generated" / "results.json").read_text())
S, C = D["results"]["summary"], D["results"]["cmp"]
OUT = ROOT / "thesis" / "figures"
OK = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442", "blue": "#0072B2",
      "red": "#D55E00", "purple": "#CC79A7", "grey": "#666666"}
COL = {"A": OK["grey"], "B": OK["blue"], "C": OK["orange"], "PCC": OK["red"], "Cnotrav": OK["sky"]}
MARK = {"A": "s", "B": "o", "C": "^", "PCC": "D", "Cnotrav": "v"}
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#dddddd", "grid.linewidth": 0.5, "figure.dpi": 150})
W = 6.3  # inches, full text width at 0.8in margins on A4


def boot_mean(x: np.ndarray, seed: int = 42, nb: int = 10_000) -> tuple[float, float, float]:
    idx = np.random.default_rng(seed).integers(0, len(x), (nb, len(x)))
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def em_ci(ds: str, qs: str, cfg: str, mask=None) -> tuple[float, float, float]:
    d = load(ds, qs, cfg)
    x = d.em.values.astype(float) if mask is None else d.em.values[mask].astype(float)
    return boot_mean(x)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def fig_frontier() -> None:
    fig, ax = plt.subplots(figsize=(W, 3.4))
    series = {"A": [f"A_k{k}" for k in (1, 2, 3, 5)], "B": [f"B_t{t}" for t in (1, 2, 3, 4)],
              "C": [f"C_t{t}" for t in (1, 2, 3, 4)], "PCC": ["C_t1", "PCCrepeat", "PCCt3", "PCCt4"]}
    labels = {"A": "A (k = 1, 2, 3, 5)", "B": "B (budget 1-4)", "C": "C (budget 1-4)", "PCC": "PC-C (budget 1-4)"}
    for s, cfgs in series.items():
        xs = [S[f"2w.s.{c}"]["tokens"] for c in cfgs]
        e = [em_ci("2w", "s", c) for c in cfgs]
        ax.errorbar(xs, [v[0] for v in e], yerr=[[v[0] - v[1] for v in e], [v[2] - v[0] for v in e]], color=COL[s], marker=MARK[s],
                    ms=5, lw=1.4, capsize=2, label=labels[s])
    for cfg, lab, mk in (("PCCmask", "PC-C, own-only edges masked", "x"), ("PCCtrain", "PC-C, training-split graph", "P")):
        e = em_ci("2w", "s", cfg)
        ax.errorbar([S[f"2w.s.{cfg}"]["tokens"]], [e[0]], yerr=[[e[0] - e[1]], [e[2] - e[0]]], color=OK["purple"] if cfg == "PCCmask" else OK["green"],
                    marker=mk, ms=7, ls="none", capsize=2, label=lab)
    ax.set_xlabel("Mean tokens per question (prompt + completion)")
    ax.set_ylabel("Exact match")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False, ncol=3)
    save(fig, "frontier")


def fig_types() -> None:
    types = ["compositional", "inference", "comparison", "bridge_comparison"]
    names = ["Compo-\nsitional", "Inference", "Compa-\nrison", "Bridge-\ncomparison"]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.9), sharey=True)
    systems = [("A", "A", OK["grey"], ""), ("B", "B", OK["blue"], ""), ("Ctrain", "C (training-split graph)", OK["orange"], "//"),
               ("PCCtrain", "PC-C (training-split graph)", OK["red"], "")]
    for ax, qs, title in ((axes[0], "s", "Evaluation sample"), (axes[1], "h", "Held-out set")):
        x = np.arange(len(types))
        w = 0.2
        for i, (cfg, lab, col, hatch) in enumerate(systems):
            d = load("2w", qs, cfg)
            vals = [boot_mean(d.em.values[(d.question_type == t).values].astype(float)) for t in types]
            ax.bar(x + (i - 1.5) * w, [v[0] for v in vals], w, color=col, hatch=hatch, edgecolor="white", linewidth=0.5,
                   yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]], error_kw={"elinewidth": 0.8, "capsize": 1.5}, label=lab)
        ax.set_xticks(x, names, fontsize=8)
        ax.set_title(title, fontsize=9, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Exact match")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2, frameon=False)
    save(fig, "types")


def fig_settings() -> None:
    fig, ax = plt.subplots(figsize=(W, 3.0))
    rows = []
    for qs, qn in (("s", "evaluation"), ("h", "held-out")):
        for st, cc, pc in (("training split", "Ctrain", "PCCtrain"), ("masked", "Cmask", "PCCmask"), ("unmasked", "C", "PCC")):
            rows.append((f"{st}, {qn}", C[f"2w.{qs}.{cc}-B"]["all.em"], C[f"2w.{qs}.{pc}-B"]["all.em"]))
    y = np.arange(len(rows))[::-1]
    for yy, (lab, c, p) in zip(y, rows):
        ax.errorbar(c["d"], yy + 0.13, xerr=[[c["d"] - c["lo"]], [c["hi"] - c["d"]]], color=COL["C"], marker=MARK["C"], ms=5, capsize=2)
        ax.errorbar(p["d"], yy - 0.13, xerr=[[p["d"] - p["lo"]], [p["hi"] - p["d"]]], color=COL["PCC"], marker=MARK["PCC"], ms=5, capsize=2)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlabel("Exact-match difference from System B (paired, 95% interval)")
    ax.plot([], [], color=COL["C"], marker=MARK["C"], label="C $-$ B")
    ax.plot([], [], color=COL["PCC"], marker=MARK["PCC"], label="PC-C $-$ B")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(axis="y", visible=False)
    save(fig, "settings")


def fig_hops() -> None:
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.8))
    T = [1, 2, 3, 4]
    curves = {"B": [f"B_t{t}" for t in T], "Cnotrav": [f"Cnotrav_t{t}" for t in T], "C": [f"C_t{t}" for t in T],
              "PCC": ["C_t1", "PCCrepeat", "PCCt3", "PCCt4"]}
    lab = {"B": "B", "Cnotrav": "C without traversal", "C": "C", "PCC": "PC-C"}
    for s, cfgs in curves.items():
        e = [em_ci("2w", "s", c) for c in cfgs]
        ax.errorbar(T, [v[0] for v in e], yerr=[[v[0] - v[1] for v in e], [v[2] - v[0] for v in e]], color=COL[s], marker=MARK[s], ms=4,
                    lw=1.3, capsize=2, label=lab[s])
    ax.set_xticks(T)
    ax.set_xlabel("Hop budget $T$")
    ax.set_ylabel("Exact match")
    ax.legend(frameon=False, loc="upper left", fontsize=7)
    save(fig, "hops")


def fig_theta() -> None:
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.8))
    th = ["0.35", "0.40", "0.45", "0.50", "0.55"]
    for s in ("C", "PCC"):
        e = [em_ci("2w", "s", f"{s}_th{t}") for t in th]
        x = [float(t) for t in th]
        ax.plot(x, [v[0] for v in e], color=COL[s], marker=MARK[s], ms=4, label={"C": "C", "PCC": "PC-C"}[s])
        ax.fill_between(x, [v[1] for v in e], [v[2] for v in e], color=COL[s], alpha=0.18, lw=0)
    ax.axvline(0.45, color="black", lw=0.7, ls="--")
    ax.text(0.452, 0.98, "reported $\\theta$", transform=ax.get_xaxis_transform(), fontsize=7, va="top")
    ax.set_xticks([float(t) for t in th], th)
    ax.set_xlabel("Dead-end threshold $\\theta$ (cosine similarity)")
    ax.set_ylabel("Exact match")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "theta")


def fig_hop2() -> None:
    pq = pd.read_csv(ROOT / "review/repro/hop2_per_question.csv")
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6), sharey=True)
    bins = np.linspace(-0.1, 1.0, 34)
    for ax, (st, title) in zip(axes, (("sample", "Evaluation sample"), ("held-out", "Held-out set"))):
        for mode, col, lab in (("question", OK["orange"], "scored against the question"), ("conditioned", OK["red"], "scored against question + path")):
            g = pq[(pq.set == st) & (pq["mode"] == mode)].gold_score.dropna()
            ax.hist(g, bins=bins, color=col, alpha=0.55 if mode == "question" else 0.75, histtype="stepfilled" if mode == "question" else "step",
                    lw=1.5, label=lab)
        ax.axvline(0.45, color="black", lw=0.8, ls="--")
        ax.text(0.47, 0.80, "$\\theta = 0.45$", transform=ax.get_xaxis_transform(), fontsize=7, va="top")
        ax.set_title(title, fontsize=9, loc="left")
    axes[0].set_ylabel("Questions")
    fig.supxlabel("Cosine similarity of the correct second edge to the scoring query", fontsize=9, y=-0.06)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    save(fig, "hop2_scores")


def fig_amortization() -> None:
    a = D["costs"]["amort"]["C-B"]
    T = D["costs"]["extract"]["tokens"]
    tb, tc = S["hq.s.B"]["tokens"], S["hq.s.C"]["tokens"]
    q = np.linspace(0, 40_000, 400)
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.8))
    ax.plot(q, q * tb / 1e6, color=COL["B"], label="B (no graph)")
    ax.plot(q, (T + q * tc) / 1e6, color=COL["C"], label="C (extraction + queries)")
    ax.axvline(a["q_tokens"], color="black", lw=0.7, ls="--")
    ax.text(a["q_tokens"] * 1.03, 2, "break-even", fontsize=7)
    ax.set_xlabel("Number of HotpotQA queries (thousands)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}"))
    ax.set_ylabel("Cumulative tokens (millions)")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "amortization")


def fig_coverage() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.7), sharey=True)
    groups = [("full", "Full chain"), ("partial", "Partly"), ("none", "None")]
    for ax, qs, title in ((axes[0], "s", "Evaluation sample"), (axes[1], "h", "Held-out set")):
        cov = pd.read_csv(ROOT / f"review/train_graph_coverage_{'sample' if qs == 's' else 'heldout'}.csv").set_index("qid")
        masks = {"full": cov.full.values, "partial": ((cov.present > 0) & ~cov.full).values, "none": (cov.present == 0).values}
        x = np.arange(3)
        for i, (cfg, lab, col, h) in enumerate((("A", "A", OK["grey"], ""), ("B", "B", OK["blue"], ""), ("Ctrain", "C", OK["orange"], "//"), ("PCCtrain", "PC-C", OK["red"], ""))):
            d = load("2w", qs, cfg).loc[cov.index]
            vals = [boot_mean(d.em.values[masks[g]].astype(float)) for g, _ in groups]
            ax.bar(x + (i - 1.5) * 0.2, [v[0] for v in vals], 0.2, color=col, hatch=h, edgecolor="white", lw=0.5,
                   yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]], error_kw={"elinewidth": 0.8, "capsize": 1.5}, label=lab)
        ax.set_xticks(x, [f"{gl}\n(n = {int(masks[g].sum())})" for g, gl in groups])
        ax.set_title(title, fontsize=9, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Exact match")
    fig.supxlabel("Share of the question's gold chain present in the training-split graph", fontsize=9, y=-0.12)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, frameon=False)
    save(fig, "coverage")


def main() -> None:
    for f in (fig_frontier, fig_types, fig_settings, fig_hops, fig_theta, fig_hop2, fig_amortization, fig_coverage):
        f()
    print(f"figures -> {OUT}: {sorted(p.name for p in OUT.glob('*.pdf'))}")


if __name__ == "__main__":
    main()
