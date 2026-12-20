"""
Walk refinements for path-conditioned System C (PC-C), on all three datasets.

Each configuration is PC-C (`condition_on_path=True`, default budget,
k = 3) with one or all of the opt-in refinements of
`agents.nodes.graph_traverse` turned on, run over the same 1,000-question
seed-42 samples as `eval/improvements.py`:

- `C_cond_dynamic`: the dead-end threshold falls by 0.05 per position
  along the walk path (`dynamic_threshold`).
- `C_cond_topk`: the three best edges are each extended to the end of
  the hop budget and the path with the highest cumulative score is
  followed (`path_top_k=3`). At the default two-hop budget this is a
  one-edge lookahead at the first hop only.
- `C_cond_cycle`: edges back into an entity the walk has visited at an
  earlier hop are not candidates (`detect_cycles`). Runs made before
  the first hop's seeds stopped counting as visited are superseded
  (see `agents/nodes/graph_traverse.py`).
- `C_cond_all`: all three together.
- `C_cond_rerun`: PC-C itself, rerun with this code. Its traversal is
  deterministic, so its `graph_hops` and `dead_ends` should match the
  stored `C_cond` run question for question; any difference in EM is
  run-to-run variation of the model, the noise floor the other
  configurations' differences are read against.

Each is compared, by paired bootstrap, with the stored PC-C run
(`results/improvements/{dataset}_C_cond.csv`) and with the main
comparison's System B on the same questions; on 2Wiki also with the
repeated PC-C run of `eval/robustness.py` (`review/runs/sample_PCC_repeat.csv`).
As there, 2Wiki uses the pooled graph and gold-ID linker, HotpotQA and
MuSiQue their extracted graphs with `GraphEntityLinker`.

Results go to `results/phase3/{dataset}_{config}.csv`.

Usage:
    python -m eval.phase3_experiments pilot
    python -m eval.phase3_experiments full
    python -m eval.phase3_experiments compare
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from eval.extended_eval import (
    DATASETS,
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

PHASE3_DIR = RESULTS_DIR / "phase3"
IMPROVEMENTS_DIR = RESULTS_DIR / "improvements"
GRAPH_KIND = {"2wikimultihopqa": "pooled", "hotpotqa": "extracted", "musique": "extracted"}

_COND = {"condition_on_path": True}
CONFIGS = {
    "C_cond_dynamic": {**_COND, "dynamic_threshold": True},
    "C_cond_topk": {**_COND, "path_top_k": 3},
    "C_cond_cycle": {**_COND, "detect_cycles": True},
    "C_cond_all": {**_COND, "dynamic_threshold": True, "path_top_k": 3, "detect_cycles": True},
    "C_cond_rerun": dict(_COND),
}


def baselines(dataset: str) -> list[tuple[str, Path]]:
    pairs = [("C_cond", IMPROVEMENTS_DIR / f"{dataset}_C_cond.csv"), ("B", MAIN_B[dataset])]
    if dataset == "2wikimultihopqa":
        pairs.append(("C_cond repeat", RESULTS_DIR.parent / "review" / "runs" / "sample_PCC_repeat.csv"))
    return pairs


def run(n: int, out_dir: Path, datasets=DATASETS, configs=tuple(CONFIGS), workers: int = 4) -> dict:
    warm_up()
    graphs = load_graphs({(d, GRAPH_KIND[d]) for d in datasets})
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = {}
    for dataset in datasets:
        examples = load_sample(dataset, SAMPLE_SIZE, SEED)[:n]
        graph, linker = graphs[(dataset, GRAPH_KIND[dataset])]
        for name in configs:
            jobs[out_dir / f"{dataset}_{name}.csv"] = (examples, system_fn("C", CONFIGS[name], graph, linker),
                                                       name, dataset)
    return run_jobs(jobs, workers)


def compare(out_dir: Path = PHASE3_DIR) -> pd.DataFrame:
    return compare_variants([(dataset, name, out_dir / f"{dataset}_{name}.csv", label, path)
                             for dataset in DATASETS for name in CONFIGS for label, path in baselines(dataset)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pilot", "full", "compare"])
    parser.add_argument("--datasets", nargs="*", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--configs", nargs="*", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    pd.set_option("display.width", 250)
    cols = ["dataset", "variant", "baseline", "n", "em", "em_baseline", "em_difference", "ci_low", "ci_high",
            "f1", "f1_difference", "tokens", "tokens_baseline", "mean_graph_hops", "dead_end_rate", "truncated"]
    if args.mode == "pilot":
        results = run(PILOT_SIZE, PHASE3_DIR / "pilot", args.datasets, args.configs, args.workers)
        print(compare(PHASE3_DIR / "pilot").reindex(columns=cols).round(3).to_string(index=False))
        tokens = sum(df["total_tokens"].mean() for df in results.values()) * SAMPLE_SIZE
        print(f"Projected full run: {tokens:,.0f} tokens, ${tokens * 0.15 / 1e6:.2f}-${tokens * 0.60 / 1e6:.2f}")
    else:
        if args.mode == "full":
            run(SAMPLE_SIZE, PHASE3_DIR, args.datasets, args.configs, args.workers)
        table = compare()
        table.to_csv(PHASE3_DIR / "summary.csv", index=False)
        print(table.reindex(columns=cols).round(3).to_string(index=False))
