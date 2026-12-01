"""
Robustness checks for System C on 2WikiMultiHopQA.

Two threats to the 2Wiki results are tested, with every setting frozen
at the values of the main comparison (k = 3, T_B = T_C = 2, max_hops = 4,
max_calls = 3, dead-end threshold 0.45, the triple template and
generation prompt of `agents/`):

1. Own-chain edges. The graph pools the gold chains of the validation
   split, from which the evaluation questions are drawn, so each
   question's own chain is in the graph by construction. The masked
   configurations hide, per question, every edge contributed by that
   question alone (`data.kg_2wiki.OwnOnlyEdgeMask`). Unmasked results are
   an upper bound (a graph as connected as complete Wikidata); masked
   results a conservative lower bound (true facts are hidden as well).

2. Tuning on the evaluation sample. The dead-end threshold and path
   conditioning were designed on the seed-42 sample, so all systems are
   also run end to end on 1,000 held-out validation questions (seed 7,
   disjoint from it).

A repeat of path-conditioned System C on the seed-42 sample measures
run-to-run variation against the original run.

Each run directory receives `manifest.json` with the code commit, the
frozen configuration, the held-out disjointness counts, and the model
snapshots the API reported.

Usage:
    python -m eval.robustness pilot
    python -m eval.robustness full
    python -m eval.robustness theta-pilot | theta-full
    python -m eval.robustness bvariant-pilot | bvariant-full
    python -m eval.robustness latency
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

SEED, HELD_OUT_SEED, SAMPLE_SIZE, PILOT_SIZE = 42, 7, 1000, 50
OUT_DIR = Path(__file__).resolve().parent.parent / "review" / "runs"

# (sample, system, options)
CONFIGS = {
    "sample_C_masked": ("sample", "C", {"mask": True}),
    "sample_PCC_masked": ("sample", "C", {"mask": True, "condition_on_path": True}),
    "sample_PCC_repeat": ("sample", "C", {"condition_on_path": True}),
    "heldout_A": ("heldout", "A", {}),
    "heldout_B": ("heldout", "B", {}),
    "heldout_C": ("heldout", "C", {}),
    "heldout_PCC": ("heldout", "C", {"condition_on_path": True}),
    "heldout_C_masked": ("heldout", "C", {"mask": True}),
    "heldout_PCC_masked": ("heldout", "C", {"mask": True, "condition_on_path": True}),
}

# Sensitivity of the dead-end threshold, on the seed-42 sample only. The
# reported value (0.45) is already covered by the main C run and the
# path-conditioned C run, so it is not repeated here.
THETA_SWEEP = {f"sample_{label}_theta{t:.2f}": ("sample", "C", {"dead_end_threshold": t, **extra})
               for t in (0.35, 0.40, 0.50, 0.55)
               for label, extra in (("C", {}), ("PCC", {"condition_on_path": True}))}


# Baseline-fairness variant of System B (question plus the top passage
# of the latest round), on the seed-42 sample.
B_VARIANT = {"sample_B_top1": ("sample", "B", {"reformulation": "top1"})}

# End-to-end wall-clock per question, run sequentially (one worker) on
# the first 100 questions of the seed-42 sample, so that no run shares
# the encoder or the network with another.
LATENCY = {f"latency_{name}": ("sample", system, options) for name, system, options in (
    ("A", "A", {}), ("B", "B", {}), ("C", "C", {}), ("PCC", "C", {"condition_on_path": True}))}


def samples() -> tuple[list, list, dict]:
    from data.load_2wiki import load_2wiki

    sample = load_2wiki(n=SAMPLE_SIZE, seed=SEED)
    pool = load_2wiki(n=None)
    taken = {e.qid for e in sample}
    held_out = random.Random(HELD_OUT_SEED).sample([e for e in pool if e.qid not in taken], SAMPLE_SIZE)
    held_ids = {e.qid for e in held_out}
    counts = {"dev_pool": len(pool), "sample": len(taken), "held_out": len(held_ids),
              "overlap": len(taken & held_ids),
              "held_out_types": pd.Series([e.question_type for e in held_out]).value_counts().to_dict()}
    assert counts["overlap"] == 0 and len(held_ids) == SAMPLE_SIZE
    return sample, held_out, counts


def frozen_config() -> dict:
    from agents.graphs.system_c import DEFAULT_MAX_CALLS, DEFAULT_MAX_HOPS
    from agents.nodes import generate
    from agents.nodes.graph_traverse import DEAD_END_SIMILARITY_THRESHOLD, verbalize_triple
    from agents.nodes.vector_retrieve import DEFAULT_TOP_K
    from agents.router import TARGET_HOPS_C
    from agents.graphs.system_b import run_system_b
    import inspect

    return {
        "k": DEFAULT_TOP_K, "target_hops_C": TARGET_HOPS_C,
        "target_retrievals_B": inspect.signature(run_system_b).parameters["target_retrievals"].default,
        "max_hops": DEFAULT_MAX_HOPS, "max_calls": DEFAULT_MAX_CALLS,
        "dead_end_threshold": DEAD_END_SIMILARITY_THRESHOLD,
        "triple_template": verbalize_triple("{s}", "{r}", "{o}"),
        "model": generate.DEFAULT_MODEL, "temperature": generate._TEMPERATURE,
        "prompt_sha256": hashlib.sha256(generate._PROMPT_TEMPLATE.encode()).hexdigest(),
    }


def commit() -> dict:
    root = Path(__file__).resolve().parent.parent
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "agents", "data", "eval", "retrieval"],
                           cwd=root, capture_output=True, text=True).stdout.strip()
    return {"commit": head, "code_dirty": bool(dirty)}


def build_jobs(n: int, configs: dict = CONFIGS) -> tuple[dict, dict]:
    from agents.graphs.system_a import run_system_a
    from agents.graphs.system_b import run_system_b
    from agents.graphs.system_c import run_system_c
    from agents.nodes.entity_linker import _get_nlp
    from data.kg_2wiki import OwnOnlyEdgeMask, edge_provenance, load_dense_graph
    from retrieval.embed import encode

    encode(["warm-up"])
    _get_nlp()
    graph = load_dense_graph()
    mask = OwnOnlyEdgeMask(edge_provenance())
    sample, held_out, counts = samples()
    data = {"sample": sample[:n], "heldout": held_out[:n]}
    jobs = {}
    for name, (which, system, options) in configs.items():
        options = dict(options)
        if system == "A":
            fn = run_system_a
        elif system == "B":
            fn = functools.partial(run_system_b, **options)
        else:
            fn = functools.partial(run_system_c, knowledge_graph=graph,
                                   edge_mask=mask if options.pop("mask", False) else None, **options)
        jobs[name] = (data[which], fn)
    return jobs, counts


def run(n: int, out_dir: Path, workers: int = 4, configs: dict = CONFIGS) -> dict:
    from eval.harness import run_harness

    meta = commit()
    jobs, counts = build_jobs(n, configs)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"disjointness": counts, **meta}, indent=2))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {name: pool.submit(run_harness, examples, fn, system_name=name, benchmark="2wikimultihopqa",
                                     checkpoint_path=out_dir / f"{name}.csv")
                   for name, (examples, fn) in jobs.items()}
        results = {name: f.result() for name, f in futures.items()}
    models = sorted({str(m) for df in results.values() if "model_version" in df for m in df["model_version"].dropna()})
    manifest = {**meta, "configs": {k: [v[0], v[1], v[2]] for k, v in configs.items()},
                "frozen_config": frozen_config(), "disjointness": counts, "model_versions": models,
                "rows": {k: len(v) for k, v in results.items()}}
    label = {id(CONFIGS): "", id(THETA_SWEEP): "_theta", id(B_VARIANT): "_bvariant", id(LATENCY): "_latency"}[id(configs)]
    (out_dir / f"manifest{label}.json").write_text(json.dumps(manifest, indent=2, default=str))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pilot", "full", "theta-pilot", "theta-full", "bvariant-pilot",
                                         "bvariant-full", "latency"])
    args = parser.parse_args()
    if args.mode == "latency":
        run(100, OUT_DIR, workers=1, configs=LATENCY)
    elif args.mode.startswith("bvariant"):
        full = args.mode == "bvariant-full"
        results = run(SAMPLE_SIZE if full else PILOT_SIZE, OUT_DIR if full else OUT_DIR / "pilot", configs=B_VARIANT)
        if not full:
            tokens = sum(df["total_tokens"].mean() for df in results.values()) * SAMPLE_SIZE
            print(f"Projected full run: {tokens:,.0f} tokens, ${tokens * 0.15 / 1e6:.2f}-${tokens * 0.60 / 1e6:.2f}")
    elif args.mode.startswith("theta"):
        if args.mode == "theta-full":
            run(SAMPLE_SIZE, OUT_DIR, configs=THETA_SWEEP)
        else:
            results = run(PILOT_SIZE, OUT_DIR / "pilot", configs=THETA_SWEEP)
            tokens = sum(df["total_tokens"].mean() for df in results.values()) * SAMPLE_SIZE
            print(f"Projected full sweep: {tokens:,.0f} tokens, ${tokens * 0.15 / 1e6:.2f}-${tokens * 0.60 / 1e6:.2f}")
    elif args.mode == "pilot":
        results = run(PILOT_SIZE, OUT_DIR / "pilot")
        for name, df in results.items():
            print(f"{name:22s} em={df['em'].mean():.3f} tokens={df['total_tokens'].mean():.0f}")
        tokens = sum(df["total_tokens"].mean() for df in results.values()) * SAMPLE_SIZE
        print(f"Projected full run: {tokens:,.0f} tokens, ${tokens * 0.15 / 1e6:.2f}-${tokens * 0.60 / 1e6:.2f}")
    else:
        run(SAMPLE_SIZE, OUT_DIR)
