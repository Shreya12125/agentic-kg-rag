"""
Adaptive stopping for Systems B and C: threshold calibration and runs.

The fixed-budget routers take a set number of hops whatever the
question needs. The adaptive routers (`agents.router.
make_adaptive_route_system_b` / `make_adaptive_route_system_c`) instead
stop once a retrieval round's best new passage is no longer relevant to
the question: its cosine similarity to the question falls below a
threshold tau. Both systems use the same rule, so the B-versus-C
comparison stays like-for-like, and neither spends an extra LLM call.

Calibration
-----------
tau is chosen per dataset, without any LLM call, on questions disjoint
from the evaluation sample (1,000 validation questions drawn with seed
7, excluding the seed-42 sample). System B's retrieval is replayed on
each for four rounds; every round after the first contributes one
observation: the best new passage's similarity to the question, labelled
by whether that passage is a gold supporting passage. tau is the
similarity that best separates supporting from distractor passages
(maximum Youden's J: true-positive rate minus false-positive rate). A
round whose best new passage scores below tau is therefore more likely
to have found only distractors, which is the condition for stopping.

Runs
----
Adaptive B and adaptive C (k = 3, hop cap 4) over each dataset's 1,000-
question evaluation sample, through the same harness, written to
`results/adaptive/`. On HotpotQA, System C uses the learned linker over
the extracted graph, as in the main HotpotQA comparison.

Usage:
    python -m eval.adaptive calibrate
    python -m eval.adaptive pilot
    python -m eval.adaptive full
"""

from __future__ import annotations

import argparse
import functools
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from eval.harness import RESULTS_DIR, run_harness

ADAPTIVE_DIR = RESULTS_DIR / "adaptive"
SAMPLE_SIZE = 1000
PILOT_SIZE = 50
SEED = 42
CALIBRATION_SEED = 7
ROUNDS = 4


def held_out(dataset: str) -> list:
    if dataset == "2wikimultihopqa":
        from data.load_2wiki import load_2wiki
        sample, pool = load_2wiki(n=SAMPLE_SIZE, seed=SEED), load_2wiki(n=None)
    else:
        from data.load_hotpotqa import load_hotpotqa
        sample, pool = load_hotpotqa(n=SAMPLE_SIZE, seed=SEED), load_hotpotqa(n=None)
    taken = {e.qid for e in sample}
    return random.Random(CALIBRATION_SEED).sample([e for e in pool if e.qid not in taken], SAMPLE_SIZE)


def calibration_observations(examples) -> pd.DataFrame:
    """Replay B's retrieval (no generation) and record each later round's best new passage."""
    from agents.nodes.vector_retrieve import DEFAULT_TOP_K, make_vector_retrieve_node
    from agents.state import initial_state
    from retrieval.faiss_index import PassageIndex

    rows = []
    for example in examples:
        index = PassageIndex(example.passages)
        node = make_vector_retrieve_node(index, k=DEFAULT_TOP_K)
        supporting = {p.text for p in example.passages if p.is_supporting}
        state = initial_state(example.question)
        for round_number in range(1, ROUNDS + 1):
            update = node(state)
            new = update["accumulated_context"]
            if round_number > 1 and new:
                scores = {r.passage.text: r.score for r in index.search(example.question, k=len(index))}
                best = max(new, key=lambda text: scores[text])
                rows.append({"qid": example.qid, "round": round_number, "score": scores[best],
                             "supporting": best in supporting})
            state = {**state, "accumulated_context": state["accumulated_context"] + new,
                     "hop_count": state["hop_count"] + 1}
    return pd.DataFrame(rows)


def youden_threshold(obs: pd.DataFrame) -> dict:
    scores, labels = obs["score"].values, obs["supporting"].values
    best = {"j": -1.0}
    for tau in np.unique(scores):
        tpr = (scores[labels] >= tau).mean()
        fpr = (scores[~labels] >= tau).mean()
        if tpr - fpr > best["j"]:
            best = {"tau": float(tau), "j": float(tpr - fpr), "tpr": float(tpr), "fpr": float(fpr)}
    best.update(observations=len(obs), supporting_share=float(labels.mean()),
                mean_score_supporting=float(scores[labels].mean()),
                mean_score_distractor=float(scores[~labels].mean()))
    return best


def calibrate() -> dict:
    result = {}
    for dataset in ("2wikimultihopqa", "hotpotqa"):
        result[dataset] = youden_threshold(calibration_observations(held_out(dataset)))
    ADAPTIVE_DIR.mkdir(parents=True, exist_ok=True)
    with open(ADAPTIVE_DIR / "thresholds.json", "w") as f:
        json.dump(result, f, indent=2)
    return result


def run(n: int, out_dir: Path) -> dict[str, pd.DataFrame]:
    from agents.graphs.system_b import run_system_b
    from agents.graphs.system_c import run_system_c
    from agents.nodes.entity_linker import _get_nlp
    from agents.nodes.learned_linker import GraphEntityLinker
    from data.kg_2wiki import load_dense_graph
    from data.kg_hotpotqa import load_extracted_graph
    from data.load_2wiki import load_2wiki
    from data.load_hotpotqa import load_hotpotqa
    from retrieval.embed import encode

    with open(ADAPTIVE_DIR / "thresholds.json") as f:
        tau = {d: v["tau"] for d, v in json.load(f).items()}
    encode(["warm-up"])
    _get_nlp()
    wiki_graph, hotpot_graph = load_dense_graph(), load_extracted_graph()
    jobs = {
        ("2wikimultihopqa", "B_adaptive"): (load_2wiki(n=SAMPLE_SIZE, seed=SEED)[:n],
            functools.partial(run_system_b, adaptive_threshold=tau["2wikimultihopqa"])),
        ("2wikimultihopqa", "C_adaptive"): (load_2wiki(n=SAMPLE_SIZE, seed=SEED)[:n],
            functools.partial(run_system_c, knowledge_graph=wiki_graph,
                              adaptive_threshold=tau["2wikimultihopqa"])),
        ("hotpotqa", "B_adaptive"): (load_hotpotqa(n=SAMPLE_SIZE, seed=SEED)[:n],
            functools.partial(run_system_b, adaptive_threshold=tau["hotpotqa"])),
        ("hotpotqa", "C_adaptive"): (load_hotpotqa(n=SAMPLE_SIZE, seed=SEED)[:n],
            functools.partial(run_system_c, knowledge_graph=hotpot_graph, linker=GraphEntityLinker(hotpot_graph),
                              adaptive_threshold=tau["hotpotqa"])),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {key: pool.submit(run_harness, examples, fn, system_name=key[1], benchmark=key[0],
                                    checkpoint_path=out_dir / f"{key[0]}_{key[1]}.csv")
                   for key, (examples, fn) in jobs.items()}
        return {key: f.result() for key, f in futures.items()}


FIXED = {
    "2wikimultihopqa": {"A": RESULTS_DIR / "system_a_full.csv", "B": RESULTS_DIR / "system_b_full.csv",
                        "C": RESULTS_DIR / "system_c_full.csv"},
    "hotpotqa": {s: RESULTS_DIR / "hotpotqa" / f"system_{s.lower()}.csv" for s in "ABC"},
}


def compare(results: dict) -> pd.DataFrame:
    rows = []
    for (dataset, name), df in results.items():
        for label, d in ((f"{name[0]} fixed (main comparison)",
                          pd.read_csv(FIXED[dataset][name[0]]).set_index("qid").loc[df["qid"]].reset_index()),
                         (name, df)):
            row = {"dataset": dataset, "system": label, "n": len(d), "em": d["em"].mean(), "f1": d["f1"].mean(),
                   "mean_tokens": d["total_tokens"].mean(), "llm_calls": d["llm_calls"].mean(),
                   "mean_hops": d["hops_used"].mean() if "hops_used" in d else np.nan,
                   "truncated": int(d["truncated"].sum())}
            row.update({f"em_{t}": v for t, v in d.groupby("question_type")["em"].mean().items()})
            rows.append(row)
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(table.round(3).to_string(index=False))
    return table


def versus_fixed(n_resamples: int = 10_000) -> pd.DataFrame:
    """Paired bootstrap of adaptive runs against fixed-budget runs on the same questions.

    Adaptive walks mostly run to the 4-hop cap, so besides the default
    two-hop systems they are compared with the fixed four-hop 2Wiki
    configurations from the hop-budget sweep (`results/ablations/`) and
    with the fixed four-hop HotpotQA runs (`results/improvements/`).
    """
    fixed = {
        ("2wikimultihopqa", "B"): {"fixed 2 hops": FIXED["2wikimultihopqa"]["B"],
                                    "fixed 4 hops": RESULTS_DIR / "ablations" / "B_t4_k3.csv"},
        ("2wikimultihopqa", "C"): {"fixed 2 hops": FIXED["2wikimultihopqa"]["C"],
                                    "fixed 4 hops": RESULTS_DIR / "ablations" / "C_t4_k3.csv"},
        ("hotpotqa", "B"): {"fixed 2 hops": FIXED["hotpotqa"]["B"],
                             "fixed 4 hops": RESULTS_DIR / "improvements" / "hotpotqa_B_t4.csv"},
        ("hotpotqa", "C"): {"fixed 2 hops": FIXED["hotpotqa"]["C"],
                             "fixed 4 hops": RESULTS_DIR / "improvements" / "hotpotqa_C_t4.csv"},
    }
    rng = np.random.default_rng(SEED)
    rows = []
    for (dataset, system), baselines in fixed.items():
        adaptive = pd.read_csv(ADAPTIVE_DIR / f"{dataset}_{system}_adaptive.csv").set_index("qid")
        for label, path in baselines.items():
            base = pd.read_csv(path).set_index("qid").loc[adaptive.index]
            diff = adaptive["em"].values - base["em"].values
            idx = rng.integers(0, len(diff), size=(n_resamples, len(diff)))
            low, high = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
            rows.append({"dataset": dataset, "system": system, "baseline": label,
                         "em_adaptive": adaptive["em"].mean(), "em_baseline": base["em"].mean(),
                         "difference": diff.mean(), "ci_low": low, "ci_high": high,
                         "tokens_adaptive": adaptive["total_tokens"].mean(), "tokens_baseline": base["total_tokens"].mean(),
                         "mean_hops_adaptive": adaptive["hops_used"].mean(),
                         "share_at_cap": (adaptive["hops_used"] >= ROUNDS).mean()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["calibrate", "pilot", "full", "compare"])
    args = parser.parse_args()
    if args.mode == "calibrate":
        print(json.dumps(calibrate(), indent=2))
    elif args.mode == "pilot":
        results = run(PILOT_SIZE, ADAPTIVE_DIR / "pilot")
        compare(results)
        tokens = sum(df["total_tokens"].mean() for df in results.values()) * SAMPLE_SIZE
        print(f"Projected full run: {tokens:,.0f} tokens, ${tokens * 0.15 / 1e6:.2f}-${tokens * 0.60 / 1e6:.2f}")
    elif args.mode == "full":
        compare(run(SAMPLE_SIZE, ADAPTIVE_DIR)).to_csv(ADAPTIVE_DIR / "summary.csv", index=False)
    else:
        table = versus_fixed()
        table.to_csv(ADAPTIVE_DIR / "versus_fixed.csv", index=False)
        pd.set_option("display.width", 250)
        print(table.round(3).to_string(index=False))
