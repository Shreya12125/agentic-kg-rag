"""
Regenerate every results table and figure from the result CSVs.

Makes no LLM calls and rebuilds no knowledge graph: it only re-aggregates
the per-question CSVs that the experiment runs wrote, so anyone with the
CSVs can reproduce every reported number and figure exactly.

    python -m scripts.regenerate_all

Outputs:
    results/ablations/summary.csv, results/ablations/frontier.png
    results/hotpotqa/summary.csv
    results/final/cost_*.csv, amortization_hotpotqa.json,
        bootstrap_em_differences.csv, em_by_type.png, ablation_frontier.png,
        alias_em_2wiki.csv, bootstrap_alias_em_2wiki.csv
    results/adaptive/versus_fixed.csv
    results/improvements/summary.csv
"""

from __future__ import annotations

import json
import shutil

from eval import adaptive, ablations, alias_em, analysis, improvements, plot_ablations, run_hotpotqa
from eval.harness import RESULTS_DIR


def main() -> None:
    summary = ablations.summarize(ablations.load_results(ablations.ABLATIONS_DIR))
    summary.to_csv(ablations.ABLATIONS_DIR / "summary.csv", index=False)
    plot_ablations.plot(summary, ablations.ABLATIONS_DIR / "frontier.png")

    import pandas as pd

    hotpot = {s: pd.read_csv(run_hotpotqa.HOTPOT_DIR / f"system_{s.lower()}.csv") for s in "ABC"}
    run_hotpotqa.report(hotpot).to_csv(run_hotpotqa.HOTPOT_DIR / "summary.csv", index=False)

    analysis.FINAL_DIR.mkdir(parents=True, exist_ok=True)
    for dataset, table in analysis.cost_tables().items():
        table.to_csv(analysis.FINAL_DIR / f"cost_{dataset}.csv", index=False)
    with open(analysis.FINAL_DIR / "amortization_hotpotqa.json", "w") as f:
        json.dump(analysis.amortization(), f, indent=2)
    analysis.bootstrap_table().to_csv(analysis.FINAL_DIR / "bootstrap_em_differences.csv", index=False)
    analysis.em_by_type_figure(analysis.FINAL_DIR / "em_by_type.png")
    shutil.copy(ablations.ABLATIONS_DIR / "frontier.png", analysis.FINAL_DIR / "ablation_frontier.png")
    alias_em.summary_table().to_csv(analysis.FINAL_DIR / "alias_em_2wiki.csv", index=False)
    alias_em.bootstrap_alias().to_csv(analysis.FINAL_DIR / "bootstrap_alias_em_2wiki.csv", index=False)
    adaptive.versus_fixed().to_csv(adaptive.ADAPTIVE_DIR / "versus_fixed.csv", index=False)
    improvements.compare().to_csv(improvements.IMPROVEMENTS_DIR / "summary.csv", index=False)
    print(f"Regenerated tables and figures under {RESULTS_DIR}")


if __name__ == "__main__":
    main()
