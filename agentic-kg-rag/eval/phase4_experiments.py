"""
System C and PC-C on the post-processed extracted graphs (HotpotQA, MuSiQue).

`data.kg_improved.build_improved_graph` rebuilds each extracted graph
from its cached extraction (no LLM call) with relations normalized,
near-duplicate entities merged, trivial values and small components
removed, and a confidence on every edge. This runs System C and PC-C on
those graphs, at the main comparison's settings and with
`GraphEntityLinker` over the improved graph, over the same 1,000-
question seed-42 samples, and compares each by paired bootstrap with
the same system on the original graph and with System B:

- `C_improved` against `results/{hotpotqa,musique}/system_c.csv`.
- `PCC_improved` against `results/improvements/{dataset}_C_cond.csv`.

`build` (also run implicitly by `pilot` and `full` when a graph is
missing) writes, per dataset, to `results/kg_{dataset}_improved/`:
`graph.pkl`; `build_stats.json`, with what each pass changed and the
dataset's `density_report` on the original and the improved graph; and
`review_sample_50.csv`, the same manual-review sheet as the original
graph's, so that the merges can be checked by hand before the results
are read. `density_report` locates each question's seed entities by the
canonical form of its supporting titles, so a title merged into another
node counts as absent from the improved graph: its seed coverage is a
lower bound.

Results go to `results/phase4/{dataset}_{config}.csv`.

Usage:
    python -m eval.phase4_experiments build     # graphs and build statistics only, no API calls
    python -m eval.phase4_experiments pilot
    python -m eval.phase4_experiments full
    python -m eval.phase4_experiments compare
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from eval.extended_eval import (
    MAIN_B,
    PILOT_SIZE,
    SAMPLE_SIZE,
    SEED,
    compare_variants,
    load_graphs,
    load_sample,
    run_jobs,
    system_fn,
    warm_up,
)
from eval.harness import RESULTS_DIR

PHASE4_DIR = RESULTS_DIR / "phase4"
DATASETS = ("hotpotqa", "musique")

CONFIGS = {
    "C_improved": {},
    "PCC_improved": {"condition_on_path": True},
}


def baselines(dataset: str) -> dict[str, list[tuple[str, Path]]]:
    b = ("B", MAIN_B[dataset])
    return {
        "C_improved": [("C, original graph", RESULTS_DIR / dataset / "system_c.csv"), b],
        "PCC_improved": [("C_cond, original graph", RESULTS_DIR / "improvements" / f"{dataset}_C_cond.csv"), b],
    }


def _density(dataset: str, graph, examples) -> dict:
    if dataset == "hotpotqa":
        from data.kg_hotpotqa import density_report
        from data.load_hotpotqa import load_raw_records
    else:
        from data.kg_musique import density_report
        from data.load_musique import load_raw_records
    return density_report(graph, examples, load_raw_records())


def build(datasets=DATASETS) -> dict[str, dict]:
    """Build, save, and report on each dataset's improved graph."""
    from data.kg_hotpotqa import build_extracted_graph, load_extractions, write_review_sample
    from data.kg_improved import IMPROVED_DIRS, build_improved_graph, extraction_path, save_graph

    reports = {}
    for dataset in datasets:
        out_dir = IMPROVED_DIRS[dataset]
        extractions = load_extractions(extraction_path(dataset))
        stats: dict[str, dict] = {}
        improved = build_improved_graph(extractions, stats=stats)
        save_graph(improved, out_dir / "graph.pkl")
        examples = load_sample(dataset, SAMPLE_SIZE, SEED)
        report = {"stages": stats,
                  "density_original": _density(dataset, build_extracted_graph(extractions), examples),
                  "density_improved": _density(dataset, improved, examples)}
        (out_dir / "build_stats.json").write_text(json.dumps(report, indent=2, default=str))
        write_review_sample(improved, extractions, out_dir / "review_sample_50.csv")
        reports[dataset] = report
    return reports


def run(n: int, out_dir: Path, datasets=DATASETS, workers: int = 4) -> dict:
    warm_up()
    graphs = load_graphs({(d, "improved") for d in datasets})
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = {}
    for dataset in datasets:
        examples = load_sample(dataset, SAMPLE_SIZE, SEED)[:n]
        graph, linker = graphs[(dataset, "improved")]
        for name, kwargs in CONFIGS.items():
            jobs[out_dir / f"{dataset}_{name}.csv"] = (examples, system_fn("C", kwargs, graph, linker), name, dataset)
    return run_jobs(jobs, workers)


def compare(out_dir: Path = PHASE4_DIR) -> pd.DataFrame:
    return compare_variants([(dataset, name, out_dir / f"{dataset}_{name}.csv", label, path)
                             for dataset in DATASETS for name, pairs in baselines(dataset).items()
                             for label, path in pairs])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["build", "pilot", "full", "compare"])
    parser.add_argument("--datasets", nargs="*", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    pd.set_option("display.width", 250)
    cols = ["dataset", "variant", "baseline", "n", "em", "em_baseline", "em_difference", "ci_low", "ci_high",
            "f1", "f1_difference", "tokens", "tokens_baseline", "mean_graph_hops", "dead_end_rate", "truncated"]
    if args.mode == "build":
        for dataset, report in build(args.datasets).items():
            print(f"== {dataset}")
            for stage, values in report["stages"].items():
                print(f"  {stage}: {values}")
            for key, value in report["density_original"].items():
                improved = report["density_improved"].get(key)
                fmt = (lambda v: f"{v:.2f}") if isinstance(value, float) else str
                print(f"  {key}: {fmt(value)} -> {fmt(improved)}")
    elif args.mode == "pilot":
        results = run(PILOT_SIZE, PHASE4_DIR / "pilot", args.datasets, args.workers)
        print(compare(PHASE4_DIR / "pilot").reindex(columns=cols).round(3).to_string(index=False))
        tokens = sum(df["total_tokens"].mean() for df in results.values()) * SAMPLE_SIZE
        print(f"Projected full run: {tokens:,.0f} tokens, ${tokens * 0.15 / 1e6:.2f}-${tokens * 0.60 / 1e6:.2f}")
    else:
        if args.mode == "full":
            run(SAMPLE_SIZE, PHASE4_DIR, args.datasets, args.workers)
        table = compare()
        table.to_csv(PHASE4_DIR / "summary.csv", index=False)
        print(table.reindex(columns=cols).round(3).to_string(index=False))
