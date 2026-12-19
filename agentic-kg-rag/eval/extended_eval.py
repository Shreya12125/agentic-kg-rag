"""
Larger samples and repeated seeds for Systems A, B, C, and PC-C, on all
three datasets.

Every headline result so far comes from one 1,000-question sample per
dataset (seed 42) and one run per system. Two runs here measure how
much those numbers depend on that choice:

- `seeds`: every system on 1,000-question samples drawn with seeds 42,
  7, and 123. The spread across seeds combines sample-to-sample
  variation with run-to-run variation of the model; the per-run
  bootstrap interval measures only the first. Samples of different
  seeds are drawn independently and can share questions (on 2Wiki
  about 8% of a 1,000-question sample is in any other); they are not
  the disjoint held-out set of `eval/robustness.py`.
- `n2000`: every system on a 2,000-question sample (seed 42), halving
  the variance of each estimate. `random.sample` switches algorithm
  with sample size, so on 2Wiki and HotpotQA this is not a superset of
  the 1,000-question seed-42 sample; on MuSiQue (2,417 answerable
  questions) it is. Either way, it is compared within itself only.

Systems, at the main comparison's settings (k = 3, B two rounds, C two
hops, dead-end threshold 0.45): A, B, C, and PC-C (`PCC`,
`condition_on_path=True`). On 2Wiki, C and PC-C walk the pooled
dev+train graph with the gold-ID linker, as in the main comparison, and
again the training-split-only graph (`C_train`, `PCC_train`), in which
no evaluation question's own chain was pooled. On HotpotQA and MuSiQue
they walk the extracted graphs with `GraphEntityLinker`.

Results are written to `results/extended_eval/{dataset}_{system}_{seed}.csv`
(the `seeds` run) and `results/extended_eval/n2000/` (the `n2000` run),
checkpointed per question by `eval.harness.run_harness`, so an
interrupted run resumes. The two 2Wiki graphs together take about 4GB;
`--datasets` and `--systems` restrict a run to fewer of them.

`compare` writes two tables: `summary_runs.csv`, one row per result
file, with EM and F1, their 95% bootstrap intervals, and EM minus
System B on the same questions with its paired interval; and
`summary_seeds.csv`, the mean and standard deviation of those figures
across the three seeds.

The helpers below (samples, graphs, system construction, paired
comparison) are shared with `eval/phase3_experiments.py` and
`eval/phase4_experiments.py`.

Usage:
    python -m eval.extended_eval pilot     # first 50 questions of every sample, prints a cost estimate
    python -m eval.extended_eval full      # every sample in full, then compare
    python -m eval.extended_eval compare   # tables from the result files on disk
"""

from __future__ import annotations

import argparse
import functools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from eval.analysis import paired_bootstrap, system_ci
from eval.harness import RESULTS_DIR, run_harness

EXTENDED_DIR = RESULTS_DIR / "extended_eval"
SAMPLE_SIZE = 1000
LARGE_SAMPLE_SIZE = 2000
PILOT_SIZE = 50
SEED = 42
SEEDS = (42, 7, 123)

DATASETS = ("2wikimultihopqa", "hotpotqa", "musique")

# name -> (system, graph, keyword arguments); graph is None for A and B.
SYSTEMS = {
    "2wikimultihopqa": {
        "A": ("A", None, {}),
        "B": ("B", None, {}),
        "C": ("C", "pooled", {}),
        "PCC": ("C", "pooled", {"condition_on_path": True}),
        "C_train": ("C", "train", {}),
        "PCC_train": ("C", "train", {"condition_on_path": True}),
    },
    **{dataset: {
        "A": ("A", None, {}),
        "B": ("B", None, {}),
        "C": ("C", "extracted", {}),
        "PCC": ("C", "extracted", {"condition_on_path": True}),
    } for dataset in ("hotpotqa", "musique")},
}

# run -> (sample size, seeds, subdirectory)
RUNS = {"seeds": (SAMPLE_SIZE, SEEDS, ""), "n2000": (LARGE_SAMPLE_SIZE, (SEED,), "n2000")}

# The main comparison's System B run on each dataset's seed-42 sample.
MAIN_B = {
    "2wikimultihopqa": RESULTS_DIR / "system_b_full.csv",
    "hotpotqa": RESULTS_DIR / "hotpotqa" / "system_b.csv",
    "musique": RESULTS_DIR / "musique" / "system_b.csv",
}


def load_sample(dataset: str, n: int, seed: int) -> list:
    """`n` questions of `dataset`, drawn with `seed` exactly as each dataset's own loader draws them."""
    if dataset == "2wikimultihopqa":
        from data.load_2wiki import load_2wiki
        return load_2wiki(n=n, seed=seed)
    if dataset == "hotpotqa":
        from data.load_hotpotqa import load_hotpotqa
        return load_hotpotqa(n=n, seed=seed)
    if dataset == "musique":
        from data.load_musique import load_musique
        return load_musique(n=n, seed=seed)
    raise ValueError(f"unknown dataset: {dataset!r}")


def load_graphs(keys: set[tuple[str, str]]) -> dict[tuple[str, str], tuple]:
    """(dataset, graph kind) -> (knowledge graph, linker), loading each graph once.

    Kinds: "pooled" (2Wiki dev+train) and "train" (2Wiki train only),
    both with the default gold-ID linker (None); "extracted" (the
    dataset's LLM-extracted graph) and "improved" (that graph after
    `data.kg_improved`), both with a `GraphEntityLinker` over the graph.
    """
    from agents.nodes.learned_linker import GraphEntityLinker

    loaded = {}
    for dataset, kind in sorted(keys):
        if kind in ("pooled", "train"):
            from data.kg_2wiki import load_dense_graph
            graph = load_dense_graph() if kind == "pooled" else load_dense_graph(("train",))
            loaded[(dataset, kind)] = (graph, None)
            continue
        if kind == "improved":
            from data.kg_improved import load_improved_graph
            graph = load_improved_graph(dataset)
        elif dataset == "hotpotqa":
            from data.kg_hotpotqa import load_extracted_graph
            graph = load_extracted_graph()
        else:
            from data.kg_musique import load_extracted_graph
            graph = load_extracted_graph()
        loaded[(dataset, kind)] = (graph, GraphEntityLinker(graph))
    return loaded


def system_fn(system: str, kwargs: dict, graph=None, linker=None):
    """A one-argument callable for `run_harness`, as every existing runner binds it."""
    from agents.graphs.system_a import run_system_a
    from agents.graphs.system_b import run_system_b
    from agents.graphs.system_c import run_system_c

    if system == "A":
        return functools.partial(run_system_a, **kwargs)
    if system == "B":
        return functools.partial(run_system_b, **kwargs)
    return functools.partial(run_system_c, knowledge_graph=graph, linker=linker, **kwargs)


def warm_up() -> None:
    """Load the shared encoder and spaCy pipeline once, before any thread can race to initialize them."""
    from agents.nodes.entity_linker import _get_nlp
    from retrieval.embed import encode

    encode(["warm-up"])
    _get_nlp()


def run_jobs(jobs: dict[Path, tuple], workers: int = 4) -> dict[Path, pd.DataFrame]:
    """Run every (examples, fn, system name, dataset) job, checkpointed to its key's path."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {path: pool.submit(run_harness, examples, fn, system_name=name, benchmark=dataset,
                                     checkpoint_path=path)
                   for path, (examples, fn, name, dataset) in jobs.items()}
        return {path: f.result() for path, f in futures.items()}


def result_path(out_dir: Path, run: str, dataset: str, system: str, seed: int) -> Path:
    subdirectory = RUNS[run][2]
    return (out_dir / subdirectory if subdirectory else out_dir) / f"{dataset}_{system}_{seed}.csv"


def _specs(datasets, systems, runs) -> list[tuple[str, str, str, int]]:
    return [(run, dataset, system, seed)
            for run in runs for dataset in datasets for system in SYSTEMS[dataset] if system in systems
            for seed in RUNS[run][1]]


def run(n: int | None, out_dir: Path, datasets=DATASETS, systems=None, runs=tuple(RUNS),
        workers: int = 4) -> dict[Path, pd.DataFrame]:
    """Run the selected systems on the selected samples; `n` truncates every sample (None: in full)."""
    specs = _specs(datasets, systems or {s for d in datasets for s in SYSTEMS[d]}, runs)
    warm_up()
    graphs = load_graphs({(d, SYSTEMS[d][s][1]) for _, d, s, _ in specs if SYSTEMS[d][s][1]})
    samples = {}
    jobs = {}
    for run_name, dataset, name, seed in specs:
        size = RUNS[run_name][0]
        if (dataset, size, seed) not in samples:
            samples[(dataset, size, seed)] = load_sample(dataset, size, seed)
        system, graph_kind, kwargs = SYSTEMS[dataset][name]
        graph, linker = graphs.get((dataset, graph_kind), (None, None))
        path = result_path(out_dir, run_name, dataset, name, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        jobs[path] = (samples[(dataset, size, seed)][:n], system_fn(system, kwargs, graph, linker), name, dataset)
    return run_jobs(jobs, workers)


def score_run(df: pd.DataFrame, rng: np.random.Generator) -> dict:
    """EM and F1 with 95% bootstrap intervals, cost, walk diagnostics, and EM per question type."""
    em, f1 = df["em"].values.astype(float), df["f1"].values.astype(float)
    em_low, em_high = system_ci(em, rng)
    f1_low, f1_high = system_ci(f1, rng)
    row = {"n": len(df), "em": em.mean(), "em_ci_low": em_low, "em_ci_high": em_high,
           "f1": f1.mean(), "f1_ci_low": f1_low, "f1_ci_high": f1_high,
           "tokens": df["total_tokens"].mean(), "truncated": int(df["truncated"].sum()),
           "mean_graph_hops": df["graph_hops"].mean(), "dead_end_rate": (df["dead_ends"] > 0).mean()}
    row.update({f"em_{t}": v for t, v in df.groupby("question_type")["em"].mean().items()})
    return row


def paired_difference(new: pd.DataFrame, base: pd.DataFrame, rng: np.random.Generator) -> dict | None:
    """EM and F1 of `new` minus `base` on `new`'s questions, with paired 95% bootstrap intervals.

    None if `base` did not answer every question `new` did.
    """
    new, base = new.set_index("qid"), base.set_index("qid")
    if new.empty or not set(new.index) <= set(base.index):
        return None
    base = base.loc[new.index]
    em, em_low, em_high = paired_bootstrap(new["em"].values.astype(float), base["em"].values.astype(float), rng)
    f1, f1_low, f1_high = paired_bootstrap(new["f1"].values.astype(float), base["f1"].values.astype(float), rng)
    return {"em_baseline": base["em"].mean(), "em_difference": em, "ci_low": em_low, "ci_high": em_high,
            "f1_difference": f1, "f1_ci_low": f1_low, "f1_ci_high": f1_high,
            "tokens_baseline": base["total_tokens"].mean()}


def compare_variants(pairs: list[tuple[str, str, Path, str, Path]]) -> pd.DataFrame:
    """One row per (dataset, variant, result path, baseline label, baseline path) whose files both exist.

    The same columns as `eval.improvements.compare`, plus F1
    differences, so that the phase tables read alongside it.
    """
    rng = np.random.default_rng(SEED)
    rows = []
    for dataset, variant, path, base_label, base_path in pairs:
        if not path.exists() or not base_path.exists():
            continue
        new = pd.read_csv(path)
        difference = paired_difference(new, pd.read_csv(base_path), rng)
        if difference is None:
            continue
        rows.append({"dataset": dataset, "variant": variant, "baseline": base_label,
                     **score_run(new, rng), **difference})
    return pd.DataFrame(rows)


def compare(out_dir: Path = EXTENDED_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-run table and across-seed table (see the module docstring)."""
    rng = np.random.default_rng(SEED)
    rows = []
    for run_name, dataset, system, seed in _specs(DATASETS, {s for d in DATASETS for s in SYSTEMS[d]}, RUNS):
        path = result_path(out_dir, run_name, dataset, system, seed)
        if not path.exists():
            continue
        df = pd.read_csv(path)
        row = {"run": run_name, "dataset": dataset, "system": system, "seed": seed, **score_run(df, rng)}
        base_path = result_path(out_dir, run_name, dataset, "B", seed)
        if system != "B" and base_path.exists():
            difference = paired_difference(df, pd.read_csv(base_path), rng)
            if difference is not None:
                row.update({"em_minus_B": difference["em_difference"], "em_minus_B_ci_low": difference["ci_low"],
                            "em_minus_B_ci_high": difference["ci_high"]})
        rows.append(row)
    runs = pd.DataFrame(rows)
    if runs.empty:
        return runs, runs

    seeded = runs[runs["run"] == "seeds"]
    figures = [c for c in ("em", "f1", "tokens", "em_minus_B") if c in seeded]
    seeds = seeded.groupby(["dataset", "system"], sort=False).agg(
        n_seeds=("seed", "count"), **{f"{c}_{stat}": (c, stat) for c in figures for stat in ("mean", "std")},
    ).reset_index()
    return runs, seeds


def cost_projection(results: dict[Path, pd.DataFrame]) -> float:
    """Projected tokens for the full run, from each pilot file's mean tokens per question."""
    tokens = 0.0
    for path, df in results.items():
        size = LARGE_SAMPLE_SIZE if path.parent.name == RUNS["n2000"][2] else SAMPLE_SIZE
        tokens += df["total_tokens"].mean() * size
    return tokens


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pilot", "full", "compare"])
    parser.add_argument("--datasets", nargs="*", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--systems", nargs="*", default=None)
    parser.add_argument("--runs", nargs="*", default=list(RUNS), choices=list(RUNS))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    pd.set_option("display.width", 250)
    cols = ["run", "dataset", "system", "seed", "n", "em", "em_ci_low", "em_ci_high", "f1", "tokens",
            "em_minus_B", "em_minus_B_ci_low", "em_minus_B_ci_high"]

    if args.mode == "pilot":
        pilot_dir = EXTENDED_DIR / "pilot"
        results = run(PILOT_SIZE, pilot_dir, args.datasets, args.systems, args.runs, args.workers)
        runs, seeds = compare(pilot_dir)
        print(runs[[c for c in cols if c in runs]].round(3).to_string(index=False))
        tokens = cost_projection(results)
        print(f"Projected full run: {tokens:,.0f} tokens, ${tokens * 0.15 / 1e6:.2f}-${tokens * 0.60 / 1e6:.2f}")
    else:
        if args.mode == "full":
            run(None, EXTENDED_DIR, args.datasets, args.systems, args.runs, args.workers)
        runs, seeds = compare()
        runs.to_csv(EXTENDED_DIR / "summary_runs.csv", index=False)
        seeds.to_csv(EXTENDED_DIR / "summary_seeds.csv", index=False)
        print(runs[[c for c in cols if c in runs]].round(3).to_string(index=False))
        print()
        print(seeds.round(3).to_string(index=False))
