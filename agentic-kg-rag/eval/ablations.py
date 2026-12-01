"""
Budget and retrieval-depth ablations on 2WikiMultiHopQA.

The main comparison fixes three parameters chosen once from the
dataset's structure rather than tuned: System B retrieves twice
(`TARGET_RETRIEVALS_B = 2`), System C takes two hops (`TARGET_HOPS_C =
2`), and every retrieval returns three passages (`DEFAULT_TOP_K = 3`).
These ablations check how much the A/B/C comparison depends on those
choices, and isolate what the knowledge graph contributes on its own:

- **Hop budget:** B's retrieval rounds and C's total hops each swept
  over {1, 2, 3, 4} at k = 3.
- **Retrieval depth:** k swept over {1, 2, 3, 5} for A, and for B and C
  at their default two-hop budget.
- **With/without traversal:** System C with Graph-Traverse made
  unreachable (`allow_traverse=False`) at each hop budget, k = 3.
  Entity linking still runs; only access to the graph is removed, so
  the difference from standard C at the same budget is the graph's own
  contribution, separated from the choice of hop count.

The hop sweep stops at 4 because the systems' outer backstop
(`DEFAULT_MAX_HOPS = 4` in `system_b.py` and `system_c.py`) fires on the
same hop as a target of 4, so no swept value is truncated by it.

Every configuration runs through `eval.harness.run_harness` over the
same 1,000-question sample (seed 42), with the same model, prompt, and
encoder as the main comparison, and is checkpointed to its own CSV under
`results/ablations/`. Configurations run concurrently in threads of one
process so that the knowledge graph (about 2GB to build) is loaded once.
`latency_seconds`, which counts only time inside the LLM call, is
unaffected by this, but `wall_seconds` reflects CPU contention between
the concurrent configurations and is comparable only within this set of
runs.

Usage:
    python -m eval.ablations pilot      # first 50 questions of the sample, prints a cost estimate
    python -m eval.ablations full       # all 1,000 questions
    python -m eval.ablations summary    # aggregate results/ablations/*.csv
"""

from __future__ import annotations

import argparse
import functools
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from eval.harness import RESULTS_DIR, run_harness

ABLATIONS_DIR = RESULTS_DIR / "ablations"
PILOT_DIR = ABLATIONS_DIR / "pilot"
PILOT_SIZE = 50
SAMPLE_SIZE = 1000
SEED = 42

# gpt-4o-mini list price, USD per million tokens.
PRICE_INPUT_PER_M = 0.15
PRICE_OUTPUT_PER_M = 0.60

# name -> (system, keyword arguments)
CONFIGS: dict[str, tuple[str, dict]] = {}
for _k in (1, 2, 3, 5):
    CONFIGS[f"A_k{_k}"] = ("A", {"k": _k})
for _t in (1, 2, 3, 4):
    CONFIGS[f"B_t{_t}_k3"] = ("B", {"target_retrievals": _t, "k": 3})
    CONFIGS[f"C_t{_t}_k3"] = ("C", {"target_hops": _t, "k": 3})
    CONFIGS[f"Cnotrav_t{_t}_k3"] = ("C", {"target_hops": _t, "k": 3, "allow_traverse": False})
for _k in (1, 2, 5):
    CONFIGS[f"B_t2_k{_k}"] = ("B", {"target_retrievals": 2, "k": _k})
    CONFIGS[f"C_t2_k{_k}"] = ("C", {"target_hops": 2, "k": _k})


def system_fn(name: str, knowledge_graph=None):
    from agents.graphs.system_a import run_system_a
    from agents.graphs.system_b import run_system_b
    from agents.graphs.system_c import run_system_c

    system, kwargs = CONFIGS[name]
    if system == "A":
        return functools.partial(run_system_a, **kwargs)
    if system == "B":
        return functools.partial(run_system_b, **kwargs)
    return functools.partial(run_system_c, knowledge_graph=knowledge_graph, **kwargs)


def run_configs(names: list[str], n: int, out_dir: Path, workers: int) -> None:
    from data.kg_2wiki import load_dense_graph
    from data.load_2wiki import load_2wiki

    examples = load_2wiki(n=SAMPLE_SIZE, seed=SEED)[:n]
    graph = load_dense_graph() if any(CONFIGS[name][0] == "C" for name in names) else None
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load the shared encoder and spaCy pipeline once, before any thread
    # can race to initialize them.
    from agents.nodes.entity_linker import _get_nlp
    from retrieval.embed import encode

    encode(["warm-up"])
    _get_nlp()

    def run_one(name: str) -> tuple[str, int]:
        df = run_harness(examples, system_fn(name, graph), system_name=name, checkpoint_path=out_dir / f"{name}.csv")
        return name, len(df)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_one, name) for name in names]
        for future in as_completed(futures):
            name, rows = future.result()
            print(f"  done {name}: {rows} rows", flush=True)


def load_results(directory: Path) -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in sorted(directory.glob("*.csv")) if path.stem in CONFIGS]
    return pd.concat(frames, ignore_index=True)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """One row per configuration: accuracy, cost, per-type EM, and hop decomposition."""
    rows = []
    for name, group in df.groupby("system", sort=False):
        system, kwargs = CONFIGS[name]
        row = {
            "config": name,
            "system": system if kwargs.get("allow_traverse", True) else "C (no traverse)",
            "target": kwargs.get("target_retrievals", kwargs.get("target_hops", 1)),
            "k": kwargs["k"],
            "n": len(group),
            "em": group["em"].mean(),
            "f1": group["f1"].mean(),
            "mean_tokens": group["total_tokens"].mean(),
            "mean_latency_s": group["latency_seconds"].mean(),
            "mean_wall_s": group["wall_seconds"].mean(),
            "llm_calls": group["llm_calls"].mean(),
            "truncated": int(group["truncated"].sum()),
            "mean_hops": group["hops_used"].mean(),
            "mean_graph_hops": group["graph_hops"].mean(),
            "dead_end_rate": (group["dead_ends"] > 0).mean(),
        }
        for qtype, em in group.groupby("question_type")["em"].mean().items():
            row[f"em_{qtype}"] = em
        rows.append(row)
    order = list(CONFIGS)
    return pd.DataFrame(rows).sort_values("config", key=lambda s: s.map(order.index)).reset_index(drop=True)


def cost_estimate(df: pd.DataFrame, n_full: int) -> pd.DataFrame:
    """Project the full run's token spend from pilot rows.

    The harness records total tokens per call, not the prompt/completion
    split, so the projection is given as a bracket: every token priced
    at the input rate (lower bound) and at the output rate (upper
    bound). Answers are a few tokens long against prompts of hundreds,
    so the true figure sits close to the lower bound.
    """
    per_config = df.groupby("system")["total_tokens"].mean() * n_full
    return pd.DataFrame({
        "projected_tokens": per_config.round(),
        "usd_low": per_config * PRICE_INPUT_PER_M / 1e6,
        "usd_high": per_config * PRICE_OUTPUT_PER_M / 1e6,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pilot", "full", "summary"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--configs", nargs="*", default=list(CONFIGS))
    args = parser.parse_args()

    if args.mode == "pilot":
        run_configs(args.configs, PILOT_SIZE, PILOT_DIR, args.workers)
        pilot = load_results(PILOT_DIR)
        estimate = cost_estimate(pilot, SAMPLE_SIZE)
        pd.set_option("display.width", 200)
        print(summarize(pilot)[["config", "n", "em", "f1", "mean_tokens", "mean_hops", "mean_graph_hops", "dead_end_rate"]].round(3).to_string())
        print(estimate.round(3).to_string())
        print(f"Projected full run ({SAMPLE_SIZE} questions x {len(estimate)} configs): "
              f"{estimate.projected_tokens.sum():,.0f} tokens, ${estimate.usd_low.sum():.2f}-${estimate.usd_high.sum():.2f}")
    elif args.mode == "full":
        run_configs(args.configs, SAMPLE_SIZE, ABLATIONS_DIR, args.workers)
    else:
        summary = summarize(load_results(ABLATIONS_DIR))
        path = ABLATIONS_DIR / "summary.csv"
        summary.to_csv(path, index=False)
        pd.set_option("display.width", 250)
        print(summary.round(3).to_string())
        print(f"Wrote {path}")
    sys.exit(0)
