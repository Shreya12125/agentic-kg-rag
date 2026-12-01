"""
Unified analysis across both datasets: costs, amortization, and paired
bootstrap confidence intervals. Every number is computed from the
result CSVs already on disk; nothing here calls a model.

Inputs
------
- 2WikiMultiHopQA main comparison: `results/system_{a,b,c}_full.csv`.
- HotpotQA main comparison: `results/hotpotqa/system_{a,b,c}.csv`.
- One-time construction cost: `results/kg_construction_cost.csv`.
- Update cost: `results/update_cost.csv`.

Outputs (results/final/)
------------------------
- `cost_<dataset>.csv`: per-query cost per system, plus the graph's
  one-time construction cost and its update cost.
- `amortization_hotpotqa.json`: queries needed before System C's
  per-query savings repay the HotpotQA graph's construction cost.
- `bootstrap_em_differences.csv`: paired bootstrap 95% intervals on EM
  differences (A-B, B-C, A-C), overall and per question type.
- `em_by_type.png`: EM per question type with bootstrap intervals.

Paired bootstrap
----------------
Every system answered the same questions, so differences are resampled
in pairs: each of 10,000 resamples (seed 42) draws question indices
with replacement and computes the mean EM difference over those
questions for both systems at once. The 2.5th and 97.5th percentiles of
the resampled differences form the interval. Pairing removes the
between-question variance shared by both systems, which an unpaired
comparison of two independent intervals would wrongly count twice.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from eval.harness import RESULTS_DIR

FINAL_DIR = RESULTS_DIR / "final"
N_RESAMPLES = 10_000
SEED = 42
PRICE_INPUT_PER_M = 0.15
PRICE_OUTPUT_PER_M = 0.60

MAIN_RUNS = {
    "2wikimultihopqa": {s: RESULTS_DIR / f"system_{s.lower()}_full.csv" for s in "ABC"},
    "hotpotqa": {s: RESULTS_DIR / "hotpotqa" / f"system_{s.lower()}.csv" for s in "ABC"},
}
PAIRS = [("A", "B"), ("B", "C"), ("A", "C")]


def load_main(dataset: str) -> dict[str, pd.DataFrame]:
    runs = {s: pd.read_csv(path).set_index("qid") for s, path in MAIN_RUNS[dataset].items()}
    order = runs["A"].index
    for s, df in runs.items():
        if set(df.index) != set(order):
            raise ValueError(f"{dataset}: system {s} answered a different question set")
    return {s: df.loc[order] for s, df in runs.items()}


def paired_bootstrap(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    """Mean of a - b and its 95% paired bootstrap interval."""
    diff = a - b
    idx = rng.integers(0, len(diff), size=(N_RESAMPLES, len(diff)))
    means = diff[idx].mean(axis=1)
    return diff.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def bootstrap_table() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for dataset in MAIN_RUNS:
        runs = load_main(dataset)
        types = ["overall"] + sorted(runs["A"]["question_type"].unique())
        for qtype in types:
            mask = slice(None) if qtype == "overall" else (runs["A"]["question_type"] == qtype).values
            for x, y in PAIRS:
                ex, ey = runs[x]["em"].values[mask], runs[y]["em"].values[mask]
                mean, low, high = paired_bootstrap(ex, ey, rng)
                rows.append({"dataset": dataset, "question_type": qtype, "comparison": f"{x} - {y}",
                             "n": len(ex), "em_" + x: ex.mean(), "em_" + y: ey.mean(),
                             "difference": mean, "ci_low": low, "ci_high": high,
                             "excludes_zero": bool(low > 0 or high < 0)})
    return pd.DataFrame(rows)


def system_ci(em: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    idx = rng.integers(0, len(em), size=(N_RESAMPLES, len(em)))
    means = em[idx].mean(axis=1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def cost_tables() -> dict[str, pd.DataFrame]:
    construction = pd.read_csv(RESULTS_DIR / "kg_construction_cost.csv")
    update = pd.read_csv(RESULTS_DIR / "update_cost.csv")
    tables = {}
    for dataset in MAIN_RUNS:
        runs = load_main(dataset)
        rows = []
        for s, df in runs.items():
            rows.append({
                "item": f"System {s}, per query", "em": df["em"].mean(), "f1": df["f1"].mean(),
                "llm_calls": df["llm_calls"].mean(), "tokens": df["total_tokens"].mean(),
                "llm_latency_mean_s": df["latency_seconds"].mean(),
                "llm_latency_median_s": df["latency_seconds"].median(),
                "wall_mean_s": df["wall_seconds"].mean() if "wall_seconds" in df else np.nan,
            })
        totals = construction[(construction["dataset"] == dataset) & (construction["stage"] == "total")]
        rows.append({
            "item": "Graph construction, one-time"
                    + (f" (median of {len(totals)} runs)" if len(totals) > 1 else ""),
            "llm_calls": totals["llm_calls"].median(), "tokens": totals["llm_tokens"].median(),
            "construction_seconds": totals["seconds"].median(),
            "construction_peak_memory_mb": totals["peak_memory_mb"].median(),
            "nodes": totals["nodes"].median(), "edges": totals["edges"].median(),
        })
        for _, u in update[update["dataset"] == dataset].iterrows():
            rows.append({
                "item": f"Update, batch {u['batch']} ({u['method']})", "llm_calls": u["llm_calls"],
                "tokens": u["llm_tokens"], "construction_seconds": u["graph_seconds"] + u["llm_seconds"],
                "graph_seconds": u["graph_seconds"], "llm_seconds": u["llm_seconds"],
                "records": u["records"], "nodes": u["nodes"], "edges": u["edges"],
            })
        tables[dataset] = pd.DataFrame(rows)
    return tables


def amortization() -> dict:
    """Queries before System C's per-query savings repay HotpotQA's construction cost.

    Assumptions, stated in the output: construction is the recorded
    extraction of the 9,828 sample passages (prompt and completion
    tokens priced separately); per-query tokens are priced at the input
    rate, since prompts are hundreds of tokens and answers a few, so the
    query-side saving is if anything slightly understated; queries are
    drawn from the same distribution as the evaluation sample; the graph
    is built once and not updated.
    """
    from data.kg_hotpotqa import EXTRACTION_DIR, load_extractions, unique_passages
    from data.load_hotpotqa import load_hotpotqa

    keys = {(p.title, p.text) for p in unique_passages(load_hotpotqa(n=1000, seed=42))}
    rows = [r for r in load_extractions(EXTRACTION_DIR / "extractions.jsonl") if (r["title"], r["text"]) in keys]
    prompt = sum(r["prompt_tokens"] for r in rows)
    completion = sum(r["completion_tokens"] for r in rows)
    construction = {
        "llm_calls": len(rows), "tokens": prompt + completion,
        "usd": prompt * PRICE_INPUT_PER_M / 1e6 + completion * PRICE_OUTPUT_PER_M / 1e6,
        "api_seconds_sequential": sum(r["latency_seconds"] for r in rows),
    }
    runs = load_main("hotpotqa")
    per_query = {s: {"tokens": df["total_tokens"].mean(), "wall_s": df["wall_seconds"].mean(),
                     "em": df["em"].mean()} for s, df in runs.items()}
    result = {"construction": construction, "per_query": per_query, "versus": {}}
    for other in ("A", "B"):
        token_saving = per_query[other]["tokens"] - per_query["C"]["tokens"]
        usd_saving = token_saving * PRICE_INPUT_PER_M / 1e6
        time_saving = per_query[other]["wall_s"] - per_query["C"]["wall_s"]
        result["versus"][other] = {
            "token_saving_per_query": token_saving,
            "queries_to_repay_tokens": construction["tokens"] / token_saving if token_saving > 0 else None,
            "queries_to_repay_usd": construction["usd"] / usd_saving if usd_saving > 0 else None,
            "wall_saving_per_query_s": time_saving,
            "queries_to_repay_wall_clock": (construction["api_seconds_sequential"] / time_saving
                                            if time_saving > 0 else None),
            "em_difference_c_minus_other": per_query["C"]["em"] - per_query[other]["em"],
        }
    result["assumptions"] = amortization.__doc__.split("Assumptions, stated in the output:")[1].strip()
    return result


def em_by_type_figure(path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a"}
    surface, ink, muted, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    rng = np.random.default_rng(SEED)
    datasets = list(MAIN_RUNS)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), facecolor=surface,
                             gridspec_kw={"width_ratios": [5, 3]}, sharey=True)
    for ax, dataset in zip(axes, datasets):
        runs = load_main(dataset)
        types = ["overall"] + sorted(runs["A"]["question_type"].unique())
        width = 0.26
        for i, (s, df) in enumerate(runs.items()):
            means, lows, highs = [], [], []
            for qtype in types:
                em = df["em"].values if qtype == "overall" else df.loc[df["question_type"] == qtype, "em"].values
                low, high = system_ci(em, rng)
                means.append(em.mean()); lows.append(em.mean() - low); highs.append(high - em.mean())
            x = np.arange(len(types)) + (i - 1) * (width + 0.02)
            ax.bar(x, means, width, color=colors[s], label=f"System {s}", zorder=3)
            ax.errorbar(x, means, yerr=[lows, highs], fmt="none", ecolor=muted, elinewidth=1, capsize=2, zorder=4)
        ax.set_xticks(np.arange(len(types)), [t.replace("_", "\n") for t in types], color=muted)
        ax.set_title({"2wikimultihopqa": "2WikiMultiHopQA", "hotpotqa": "HotpotQA"}[dataset],
                     loc="left", color=ink, fontsize=11)
        ax.set_facecolor(surface)
        ax.grid(axis="y", color=grid, linewidth=0.8, zorder=0)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color(grid)
        ax.tick_params(colors=muted, length=0)
    axes[0].set_ylabel("Exact match", color=muted)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Exact match by question type (n = 1,000 per dataset; whiskers: 95% bootstrap interval)",
                 color=ink, fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=surface)


if __name__ == "__main__":
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)

    for dataset, table in cost_tables().items():
        table.to_csv(FINAL_DIR / f"cost_{dataset}.csv", index=False)
        print(f"\n== Cost: {dataset}")
        print(table.dropna(axis=1, how="all").round(3).to_string(index=False))

    result = amortization()
    with open(FINAL_DIR / "amortization_hotpotqa.json", "w") as f:
        json.dump(result, f, indent=2)
    print("\n== Amortization (HotpotQA)")
    print(json.dumps(result, indent=2))

    boot = bootstrap_table()
    boot.to_csv(FINAL_DIR / "bootstrap_em_differences.csv", index=False)
    print("\n== Paired bootstrap, EM differences")
    print(boot[["dataset", "question_type", "comparison", "n", "difference", "ci_low", "ci_high",
                "excludes_zero"]].round(3).to_string(index=False))

    em_by_type_figure(FINAL_DIR / "em_by_type.png")
    print(f"\nWrote {FINAL_DIR}")
