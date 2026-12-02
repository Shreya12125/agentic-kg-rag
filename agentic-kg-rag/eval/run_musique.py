"""
Systems A, B, and C on MuSiQue (answerable setting).

The same three systems as the 2WikiMultiHopQA and HotpotQA comparisons,
with the same model, prompt, encoder, harness, and default budgets
(k = 3; B retrieves twice, C takes two hops), over the 1,000-question
MuSiQue sample (seed 42). As for HotpotQA, and for the same reason
(MuSiQue ships no Wikidata annotation):

- System C walks the LLM-extracted graph (`data/kg_musique.py`) rather
  than a gold-triple graph.
- System C's entities are resolved by `GraphEntityLinker`
  (`agents/nodes/learned_linker.py`) from the question text.

The default two-hop budget matches MuSiQue's 2-hop questions only; its
3- and 4-hop questions are run at the same budget here so that the
three datasets are compared under one setting. A budget sweep is a
separate experiment.

Results are checkpointed to `results/musique/system_{a,b,c}.csv`.
Question types are hop counts (2hop, 3hop, 4hop).

Usage:
    python -m eval.run_musique pilot   # first 50 questions, prints a cost estimate
    python -m eval.run_musique full    # all 1,000, then sanity checks and summary
"""

from __future__ import annotations

import argparse
import functools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from eval.harness import RESULTS_DIR, run_harness

MUSIQUE_DIR = RESULTS_DIR / "musique"
SAMPLE_SIZE = 1000
PILOT_SIZE = 50
SEED = 42


def systems():
    from agents.graphs.system_a import run_system_a
    from agents.graphs.system_b import run_system_b
    from agents.graphs.system_c import run_system_c
    from agents.nodes.entity_linker import _get_nlp
    from agents.nodes.learned_linker import GraphEntityLinker
    from data.kg_musique import load_extracted_graph
    from retrieval.embed import encode

    encode(["warm-up"])
    _get_nlp()
    graph = load_extracted_graph()
    return {
        "A": run_system_a,
        "B": run_system_b,
        "C": functools.partial(run_system_c, knowledge_graph=graph, linker=GraphEntityLinker(graph)),
    }


def run(n: int, out_dir: Path) -> dict[str, pd.DataFrame]:
    from data.load_musique import load_musique

    examples = load_musique(n=SAMPLE_SIZE, seed=SEED)[:n]
    out_dir.mkdir(parents=True, exist_ok=True)
    fns = systems()
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {
            name: pool.submit(run_harness, examples, fn, system_name=name, benchmark="musique",
                              checkpoint_path=out_dir / f"system_{name.lower()}.csv")
            for name, fn in fns.items()
        }
        return {name: f.result() for name, f in futures.items()}


def report(results: dict[str, pd.DataFrame]) -> None:
    ids = [set(df["qid"]) for df in results.values()]
    print(f"Identical question IDs across systems: {all(i == ids[0] for i in ids)} ({len(ids[0])} questions)")
    rows = []
    for name, df in results.items():
        row = {"system": name, "n": len(df), "em": df["em"].mean(), "f1": df["f1"].mean(),
               "mean_tokens": df["total_tokens"].mean(), "mean_latency_s": df["latency_seconds"].mean(),
               "mean_wall_s": df["wall_seconds"].mean(), "llm_calls": df["llm_calls"].mean(),
               "truncated": int(df["truncated"].sum()), "mean_graph_hops": df["graph_hops"].mean(),
               "dead_end_rate": (df["dead_ends"] > 0).mean()}
        by_type = df.groupby("question_type")
        row.update({f"n_{t}": v for t, v in by_type.size().items()})
        row.update({f"em_{t}": v for t, v in by_type["em"].mean().items()})
        row.update({f"f1_{t}": v for t, v in by_type["f1"].mean().items()})
        row.update({f"tokens_{t}": v for t, v in by_type["total_tokens"].mean().items()})
        rows.append(row)
    summary = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(summary.round(3).to_string(index=False))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pilot", "full"])
    args = parser.parse_args()

    if args.mode == "pilot":
        results = run(PILOT_SIZE, MUSIQUE_DIR / "pilot")
        report(results)
        tokens = sum(df["total_tokens"].mean() for df in results.values()) * SAMPLE_SIZE
        print(f"Projected full run: {tokens:,.0f} tokens, ${tokens * 0.15 / 1e6:.2f}-${tokens * 0.60 / 1e6:.2f}")
    else:
        summary = report(run(SAMPLE_SIZE, MUSIQUE_DIR))
        summary.to_csv(MUSIQUE_DIR / "summary.csv", index=False)
