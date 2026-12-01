"""
Accuracy-vs-cost frontier for the 2WikiMultiHopQA ablations.

Reads `results/ablations/summary.csv` (written by `python -m
eval.ablations summary`) and plots exact match against mean tokens per
question, the cost axis on which the systems differ most (every
configuration makes exactly one LLM call per question). Two panels
separate the two sweeps: the hop budget at k = 3, and retrieval depth k
at each system's default budget. Within each panel the configurations
of one system are joined in sweep order. The dashed line is the Pareto
frontier over all configurations in both panels: the points that no
other configuration beats on both accuracy and cost at once.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from eval.ablations import ABLATIONS_DIR

SERIES = {
    # system label -> (color, marker, line style, name-label offset in points)
    "A": ("#2a78d6", "o", "-", (6, 4)),
    "B": ("#eb6834", "s", "-", (6, 6)),
    "C": ("#1baf7a", "D", "-", (6, 4)),
    # Without traversal, C's walk is B's walk, so the two lines nearly
    # coincide; dashing this one and labelling it below keeps both visible.
    "C (no traverse)": ("#eda100", "^", (0, (5, 2)), (6, -16)),
}
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"


def pareto_frontier(summary: pd.DataFrame) -> pd.DataFrame:
    """Configurations not dominated on (lower tokens, higher EM) by any other."""
    points = summary.sort_values(["mean_tokens", "em"], ascending=[True, False])
    frontier, best_em = [], -1.0
    for _, row in points.iterrows():
        if row["em"] > best_em:
            frontier.append(row)
            best_em = row["em"]
    return pd.DataFrame(frontier)


def _panel(ax, summary: pd.DataFrame, rows: pd.DataFrame, sweep: str, frontier: pd.DataFrame, title: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.plot(frontier["mean_tokens"], frontier["em"], linestyle=(0, (4, 3)), color=TEXT_SECONDARY,
            linewidth=1, zorder=1, label="Pareto frontier (all configs)")
    for system, (color, marker, style, name_offset) in SERIES.items():
        series = rows[rows["system"] == system].sort_values(sweep)
        if series.empty:
            continue
        ax.plot(series["mean_tokens"], series["em"], color=color, linewidth=2, linestyle=style, marker=marker,
                markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3, label=system)
        # Label sweep values selectively: every point of a well-spread
        # series, only the ends of a tightly clustered one, and none on the
        # no-traverse line, whose points sit on B's.
        spread = series["mean_tokens"].max() - series["mean_tokens"].min()
        labelled = [] if system == "C (no traverse)" else (
            series.index if spread > 150 else [series.index[0], series.index[-1]])
        for i in labelled:
            row = series.loc[i]
            ax.annotate(f"{sweep[0]}={row[sweep]:g}", (row["mean_tokens"], row["em"]), textcoords="offset points",
                        xytext=(6, -11), fontsize=7.5, color=TEXT_SECONDARY)
        last = series.iloc[-1]
        ax.annotate(system, (last["mean_tokens"], last["em"]), textcoords="offset points", xytext=name_offset,
                    fontsize=9, color=TEXT_PRIMARY, fontweight="bold")
    ax.set_title(title, fontsize=11, color=TEXT_PRIMARY, loc="left")
    ax.set_xlabel("Mean tokens per question (one LLM call each)", color=TEXT_SECONDARY)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY)
    ax.set_xlim(left=0, right=summary["mean_tokens"].max() * 1.15)


def plot(summary: pd.DataFrame, path: Path) -> Path:
    frontier = pareto_frontier(summary)
    # System A has no hop budget, so it appears only in the k panel; at
    # one hop, B and C-without-traversal reduce to A's own pipeline.
    hop_rows = summary[(summary["k"] == 3) & (summary["system"] != "A")]
    k_rows = summary[(summary["system"] == "A") | ((summary["system"].isin(["B", "C"])) & (summary["target"] == 2))]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, facecolor=SURFACE)
    _panel(axes[0], summary, hop_rows, "target", frontier, "Hop budget (k = 3)")
    _panel(axes[1], summary, k_rows, "k", frontier, "Retrieval depth k (default hop budget)")
    axes[0].set_ylabel("Exact match", color=TEXT_SECONDARY)
    handles, labels = axes[0].get_legend_handles_labels()
    handles += axes[1].get_legend_handles_labels()[0][1:2]  # System A, drawn only in the right panel
    labels += ["A"]
    fig.suptitle("2WikiMultiHopQA: accuracy vs. cost across ablation configurations (n = 1,000)",
                 fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    return path


if __name__ == "__main__":
    summary = pd.read_csv(ABLATIONS_DIR / "summary.csv")
    out = plot(summary, ABLATIONS_DIR / "frontier.png")
    print(f"Wrote {out}")
    print(pareto_frontier(summary)[["config", "em", "mean_tokens"]].round(3).to_string(index=False))
