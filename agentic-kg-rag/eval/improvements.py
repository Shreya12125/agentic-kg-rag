"""
Diagnostics and System C improvements, on both datasets.

Each configuration is a new variant run over the same 1,000-question
samples (seed 42) through the same harness; the main comparison's
results are left untouched. Outputs go to `results/improvements/`.

Diagnostics (System A's pipeline, bounding it from both sides):
- `A_closedbook`: no context, a minimal question-only prompt with the
  same answer-format instruction. What the model knows without
  retrieval; also a control for memorization of the benchmark.
- `A_all10`: every one of the question's passages (k = 10), so
  retrieval loses nothing and any remaining error is generation's.

System C improvements (default budget, k = 3 unless stated):
- `C_cond`: hops after the first are scored against the question
  followed by the edges already taken, instead of the bare question
  (`condition_on_path`; validated offline in
  `agents/nodes/graph_traverse.py`).
- `C_cond_src`: as `C_cond`, and each traversed edge also brings the
  question's own passage(s) naming its entities (or, on HotpotQA, its
  source passage) into the context (`attach_sources`).
- 2Wiki only, to qualify `C_cond`: with gold IDs restricted to the
  entities the question names (`C_cond_qgold`), with the learned linker
  and no gold IDs (`C_cond_learned`), and at three and four hops
  (`C_cond_t3`, `C_cond_t4`).

Budget (HotpotQA only, completing the 2Wiki hop sweep's four-hop point):
- `B_t4`, `C_t4`: fixed four-hop budgets, separating the effect of a
  larger budget from that of adaptive stopping.

On HotpotQA every System C variant uses `GraphEntityLinker` over the
extracted graph, as in the main HotpotQA comparison.

Usage:
    python -m eval.improvements pilot
    python -m eval.improvements full
    python -m eval.improvements compare
"""

from __future__ import annotations

import argparse
import functools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from eval.harness import RESULTS_DIR, run_harness

IMPROVEMENTS_DIR = RESULTS_DIR / "improvements"
SAMPLE_SIZE = 1000
PILOT_SIZE = 50
SEED = 42

CONFIGS = {
    "2wikimultihopqa": {
        "A_closedbook": ("A", {"closed_book": True}),
        "A_all10": ("A", {"k": 10}),
        "C_cond": ("C", {"condition_on_path": True}),
        "C_cond_src": ("C", {"condition_on_path": True, "attach_sources": True}),
        "C_cond_qgold": ("C", {"condition_on_path": True, "linker": "question_gold"}),
        "C_cond_learned": ("C", {"condition_on_path": True, "linker": "learned"}),
        "C_cond_t3": ("C", {"condition_on_path": True, "target_hops": 3}),
        "C_cond_t4": ("C", {"condition_on_path": True, "target_hops": 4}),
    },
    "hotpotqa": {
        "A_closedbook": ("A", {"closed_book": True}),
        "A_all10": ("A", {"k": 10}),
        "B_t4": ("B", {"target_retrievals": 4}),
        "C_t4": ("C", {"target_hops": 4}),
        "C_cond": ("C", {"condition_on_path": True}),
        "C_cond_src": ("C", {"condition_on_path": True, "attach_sources": True}),
    },
    "musique": {
        "C_cond": ("C", {"condition_on_path": True}),
        "C_cond_src": ("C", {"condition_on_path": True, "attach_sources": True}),
    },
}

# What each variant is compared with, by paired bootstrap: the
# configuration it modifies and, for System C variants, System B at the
# same hop budget, the control that isolates what the graph contributes.
_W, _H, _M = RESULTS_DIR, RESULTS_DIR / "hotpotqa", RESULTS_DIR / "musique"
BASELINES = {
    "2wikimultihopqa": {
        "A_closedbook": [("A", _W / "system_a_full.csv")],
        "A_all10": [("A", _W / "system_a_full.csv")],
        "C_cond": [("C", _W / "system_c_full.csv"), ("B", _W / "system_b_full.csv")],
        "C_cond_src": [("C_cond", IMPROVEMENTS_DIR / "2wikimultihopqa_C_cond.csv"),
                       ("B", _W / "system_b_full.csv")],
        "C_cond_qgold": [("C, question-named gold IDs", _W / "linking" / "C_t2_k3_questiongold.csv"),
                         ("B", _W / "system_b_full.csv")],
        "C_cond_learned": [("C, learned linker", _W / "linking" / "C_t2_k3_learned.csv"),
                           ("B", _W / "system_b_full.csv")],
        "C_cond_t3": [("C, 3 hops", _W / "ablations" / "C_t3_k3.csv"),
                      ("B, 3 hops", _W / "ablations" / "B_t3_k3.csv")],
        "C_cond_t4": [("C, 4 hops", _W / "ablations" / "C_t4_k3.csv"),
                      ("B, 4 hops", _W / "ablations" / "B_t4_k3.csv")],
    },
    "hotpotqa": {
        "A_closedbook": [("A", _H / "system_a.csv")],
        "A_all10": [("A", _H / "system_a.csv")],
        "B_t4": [("B", _H / "system_b.csv")],
        "C_t4": [("C", _H / "system_c.csv"), ("B, 4 hops", IMPROVEMENTS_DIR / "hotpotqa_B_t4.csv")],
        "C_cond": [("C", _H / "system_c.csv"), ("B", _H / "system_b.csv")],
        "C_cond_src": [("C_cond", IMPROVEMENTS_DIR / "hotpotqa_C_cond.csv"), ("B", _H / "system_b.csv")],
    },
    "musique": {
        "C_cond": [("C", _M / "system_c.csv"), ("B", _M / "system_b.csv")],
        "C_cond_src": [("C_cond", IMPROVEMENTS_DIR / "musique_C_cond.csv"), ("B", _M / "system_b.csv")],
    },
}


def build_jobs(n: int) -> dict:
    from agents.graphs.system_a import run_system_a
    from agents.graphs.system_b import run_system_b
    from agents.graphs.system_c import run_system_c
    from agents.nodes.entity_linker import _get_nlp
    from agents.nodes.learned_linker import GraphEntityLinker
    from data.kg_2wiki import load_dense_graph
    from data.kg_hotpotqa import load_extracted_graph
    from data.kg_musique import load_extracted_graph as load_musique_extracted_graph
    from data.load_2wiki import load_2wiki
    from data.load_hotpotqa import load_hotpotqa
    from data.load_musique import load_musique
    from retrieval.embed import encode

    encode(["warm-up"])
    _get_nlp()
    graphs = {"2wikimultihopqa": load_dense_graph(), "hotpotqa": load_extracted_graph(),
              "musique": load_musique_extracted_graph()}
    from agents.nodes.entity_linker import link_question_entities

    linkers = {"2wikimultihopqa": None, "hotpotqa": GraphEntityLinker(graphs["hotpotqa"]),
               "musique": GraphEntityLinker(graphs["musique"])}
    named_linkers = {"question_gold": link_question_entities,
                     "learned": GraphEntityLinker(graphs["2wikimultihopqa"])}
    samples = {"2wikimultihopqa": load_2wiki(n=SAMPLE_SIZE, seed=SEED)[:n],
               "hotpotqa": load_hotpotqa(n=SAMPLE_SIZE, seed=SEED)[:n],
               "musique": load_musique(n=SAMPLE_SIZE, seed=SEED)[:n]}
    jobs = {}
    for dataset, configs in CONFIGS.items():
        for name, (system, kwargs) in configs.items():
            if system == "A":
                fn = functools.partial(run_system_a, **kwargs)
            elif system == "B":
                fn = functools.partial(run_system_b, **kwargs)
            else:
                kwargs = dict(kwargs)
                linker = named_linkers[kwargs.pop("linker")] if "linker" in kwargs else linkers[dataset]
                fn = functools.partial(run_system_c, knowledge_graph=graphs[dataset], linker=linker, **kwargs)
            jobs[(dataset, name)] = (samples[dataset], fn)
    return jobs


def run(n: int, out_dir: Path, workers: int = 4) -> dict:
    jobs = build_jobs(n)
    out_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {key: pool.submit(run_harness, examples, fn, system_name=key[1], benchmark=key[0],
                                    checkpoint_path=out_dir / f"{key[0]}_{key[1]}.csv")
                   for key, (examples, fn) in jobs.items()}
        return {key: f.result() for key, f in futures.items()}


def compare(out_dir: Path = IMPROVEMENTS_DIR, n_resamples: int = 10_000) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for dataset, baselines in BASELINES.items():
        for name, base_label, base_path in ((n, l, p) for n, pairs in baselines.items() for l, p in pairs):
            path = out_dir / f"{dataset}_{name}.csv"
            if base_path.parent == IMPROVEMENTS_DIR:
                base_path = out_dir / base_path.name
            if not path.exists() or not base_path.exists():
                continue
            new = pd.read_csv(path).set_index("qid")
            base = pd.read_csv(base_path).set_index("qid")
            if new.empty or not set(new.index) <= set(base.index):
                continue
            base = base.loc[new.index]
            diff = new["em"].values - base["em"].values
            idx = rng.integers(0, len(diff), size=(n_resamples, len(diff)))
            low, high = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
            row = {"dataset": dataset, "variant": name, "baseline": base_label, "n": len(new),
                   "em": new["em"].mean(), "f1": new["f1"].mean(), "em_baseline": base["em"].mean(),
                   "em_difference": diff.mean(), "ci_low": low, "ci_high": high,
                   "tokens": new["total_tokens"].mean(), "tokens_baseline": base["total_tokens"].mean(),
                   "truncated": int(new["truncated"].sum()),
                   "mean_graph_hops": new["graph_hops"].mean(), "dead_end_rate": (new["dead_ends"] > 0).mean()}
            row.update({f"em_{t}": v for t, v in new.groupby("question_type")["em"].mean().items()})
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pilot", "full", "compare"])
    args = parser.parse_args()
    pd.set_option("display.width", 250)
    cols = ["dataset", "variant", "baseline", "n", "em", "em_baseline", "em_difference", "ci_low", "ci_high",
            "tokens", "tokens_baseline", "mean_graph_hops", "dead_end_rate", "truncated"]
    if args.mode == "pilot":
        results = run(PILOT_SIZE, IMPROVEMENTS_DIR / "pilot")
        print(compare(IMPROVEMENTS_DIR / "pilot")[cols].round(3).to_string(index=False))
        tokens = sum(df["total_tokens"].mean() for df in results.values()) * SAMPLE_SIZE
        print(f"Projected full run: {tokens:,.0f} tokens, ${tokens * 0.15 / 1e6:.2f}-${tokens * 0.60 / 1e6:.2f}")
    else:
        if args.mode == "full":
            run(SAMPLE_SIZE, IMPROVEMENTS_DIR)
        table = compare()
        table.to_csv(IMPROVEMENTS_DIR / "summary.csv", index=False)
        print(table[cols].round(3).to_string(index=False))
