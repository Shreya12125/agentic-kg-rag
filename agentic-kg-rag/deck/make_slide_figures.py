"""
Slide versions of the thesis figures: one panel each, larger type for projection.

Data, intervals and colours are those of scripts/make_figures.py (the same
loaders, bootstrap and Okabe-Ito palette); only the layout differs. Held-out
panels that the thesis figures show side by side are given on backup slides
through the thesis figures themselves.

    python -m deck.make_slide_figures     # from the repository root
"""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import scripts.make_figures as mf

OUT = Path(__file__).resolve().parent / "figures"
plt.rcParams.update({"font.size": 15, "axes.labelsize": 15, "legend.fontsize": 14, "xtick.labelsize": 14,
                     "ytick.labelsize": 14})
OK, COL, MARK, S, C = mf.OK, mf.COL, mf.MARK, mf.S, mf.C


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def hop2() -> None:
    pq = pd.read_csv(mf.ROOT / "review/repro/hop2_per_question.csv")
    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    bins = np.linspace(-0.1, 1.0, 34)
    for mode, col, lab in (("question", OK["orange"], "vs question"),
                           ("conditioned", OK["red"], "vs question + path")):
        g = pq[(pq.set == "sample") & (pq["mode"] == mode)].gold_score.dropna()
        ax.hist(g, bins=bins, color=col, alpha=0.55 if mode == "question" else 0.85,
                histtype="stepfilled" if mode == "question" else "step", lw=2, label=lab)
    ax.axvline(0.45, color="black", lw=1.2, ls="--")
    ax.text(0.80, 0.95, r"$\theta = 0.45$ (dashed)", transform=ax.get_xaxis_transform(), va="top")
    ax.set_xlabel("Cosine of correct second edge to query")
    ax.set_ylabel("Questions")
    ax.set_ylim(0, 85)
    ax.legend(frameon=False, loc="upper left", fontsize=13)
    save(fig, "hop2_slide")


def settings() -> None:
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    rows = []
    for qs, qn in (("s", "evaluation"), ("h", "held-out")):
        for st, cc, pc in (("training split", "Ctrain", "PCCtrain"), ("masked", "Cmask", "PCCmask"), ("unmasked", "C", "PCC")):
            rows.append((f"{st}, {qn}", C[f"2w.{qs}.{cc}-B"]["all.em"], C[f"2w.{qs}.{pc}-B"]["all.em"]))
    rows = [(r[0].replace("training split", "train split").replace("evaluation", "eval."), r[1], r[2]) for r in rows]
    y = np.arange(len(rows))[::-1]
    for yy, (lab, c, p) in zip(y, rows):
        ax.errorbar(c["d"], yy + 0.15, xerr=[[c["d"] - c["lo"]], [c["hi"] - c["d"]]], color=COL["C"], marker=MARK["C"], ms=8, capsize=3, lw=1.8)
        ax.errorbar(p["d"], yy - 0.15, xerr=[[p["d"] - p["lo"]], [p["hi"] - p["d"]]], color=COL["PCC"], marker=MARK["PCC"], ms=8, capsize=3, lw=1.8)
    ax.axvline(0, color="black", lw=1)
    ax.axhline(2.5, color="#bbbbbb", lw=0.8)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlabel("EM difference from B (95% CI)")
    ax.plot([], [], color=COL["C"], marker=MARK["C"], ms=8, label="C $-$ B")
    ax.plot([], [], color=COL["PCC"], marker=MARK["PCC"], ms=8, label="PC-C $-$ B")
    ax.legend(loc="upper right", frameon=False)
    ax.grid(axis="y", visible=False)
    save(fig, "settings_slide")


def bars(groups, masks, cfgs, qs, name, xlabel=None, ylim=None):
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    x = np.arange(len(groups))
    w = 0.2
    for i, (cfg, lab, col, hatch) in enumerate(cfgs):
        d = mf.load("2w", qs, cfg).loc[masks.index] if isinstance(masks, pd.DataFrame) else mf.load("2w", qs, cfg)
        vals = []
        for g in groups:
            m = masks[g].values if isinstance(masks, pd.DataFrame) else (d.question_type == g).values
            vals.append(mf.boot_mean(d.em.values[m].astype(float)))
        ax.bar(x + (i - 1.5) * w, [v[0] for v in vals], w, color=col, hatch=hatch, edgecolor="white", linewidth=0.6,
               yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]], error_kw={"elinewidth": 1.1, "capsize": 2.5}, label=lab)
    return fig, ax, x


SYS = [("A", "A", OK["grey"], ""), ("B", "B", OK["blue"], ""), ("Ctrain", "C", OK["orange"], "//"), ("PCCtrain", "PC-C", OK["red"], "")]


def types() -> None:
    t = ["compositional", "inference", "comparison", "bridge_comparison"]
    fig, ax, x = bars(t, None, SYS, "s", "types")
    ax.set_xticks(x, ["Compositional", "Inference", "Comparison", "Bridge-comp."])
    ax.set_ylabel("Exact match")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0.0, 1.16))
    save(fig, "types_slide")


def coverage() -> None:
    cov = pd.read_csv(mf.ROOT / "review/train_graph_coverage_sample.csv").set_index("qid")
    masks = pd.DataFrame({"full": cov.full.values, "partial": ((cov.present > 0) & ~cov.full).values,
                          "none": (cov.present == 0).values}, index=cov.index)
    fig, ax, x = bars(["full", "partial", "none"], masks, SYS, "s", "coverage")
    ax.set_xticks(x, [f"Full chain (n = {int(masks.full.sum())})", f"Partly (n = {int(masks.partial.sum())})",
                      f"None (n = {int(masks.none.sum())})"])
    ax.set_ylabel("Exact match")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0.0, 1.16))
    save(fig, "coverage_slide")


def frontier() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    series = {"A": [f"A_k{k}" for k in (1, 2, 3, 5)], "B": [f"B_t{t}" for t in (1, 2, 3, 4)],
              "C": [f"C_t{t}" for t in (1, 2, 3, 4)], "PCC": ["C_t1", "PCCrepeat", "PCCt3", "PCCt4"]}
    labels = {"A": "A (k = 1, 2, 3, 5)", "B": "B (budget 1-4)", "C": "C (budget 1-4)", "PCC": "PC-C (budget 1-4)"}
    for s, cfgs in series.items():
        xs = [S[f"2w.s.{c}"]["tokens"] for c in cfgs]
        e = [mf.em_ci("2w", "s", c) for c in cfgs]
        ax.errorbar(xs, [v[0] for v in e], yerr=[[v[0] - v[1] for v in e], [v[2] - v[0] for v in e]], color=COL[s], marker=MARK[s],
                    ms=7, lw=2, capsize=3, label=labels[s])
    e = mf.em_ci("2w", "s", "PCCtrain")
    ax.errorbar([S["2w.s.PCCtrain"]["tokens"]], [e[0]], yerr=[[e[0] - e[1]], [e[2] - e[0]]], color=OK["green"], marker="P", ms=10,
                ls="none", capsize=3, label="PC-C, training-split graph")
    ax.set_xlabel("Mean tokens per question")
    ax.set_ylabel("Exact match")
    ax.set_ylim(0.15, 0.68)
    ax.legend(frameon=False, loc="upper right", fontsize=12, ncol=2)
    save(fig, "frontier_slide")


def amortization() -> None:
    a = mf.D["costs"]["amort"]["C-B"]
    T = mf.D["costs"]["extract"]["tokens"]
    tb, tc = S["hq.s.B"]["tokens"], S["hq.s.C"]["tokens"]
    q = np.linspace(0, 40_000, 400)
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ax.plot(q, q * tb / 1e6, color=COL["B"], lw=2.2, label="B (no graph)")
    ax.plot(q, (T + q * tc) / 1e6, color=COL["C"], lw=2.2, label="C (extraction + queries)")
    ax.axvline(a["q_tokens"], color="black", lw=1, ls="--")
    ax.text(a["q_tokens"] * 1.04, 1.5, "break-even")
    ax.set_xlabel("HotpotQA queries (thousands)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}"))
    ax.set_ylabel("Cumulative tokens (millions)")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "amortization_slide")


if __name__ == "__main__":
    for f in (hop2, settings, types, coverage, frontier, amortization):
        f()
    print(f"slide figures -> {OUT}: {sorted(p.name for p in OUT.glob('*_slide.pdf'))}")
