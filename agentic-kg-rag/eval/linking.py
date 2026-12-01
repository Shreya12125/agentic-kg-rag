"""
Accuracy of entity linking without gold IDs, and its effect on System C.

Two measurements:

**Linking accuracy.** `GraphEntityLinker` (agents/nodes/learned_linker.py)
is run over each evaluation sample's questions against that dataset's
graph, and its linked entities are compared with a reference set:

- 2WikiMultiHopQA: the dataset's gold seed entities (`entity_ids`,
  Wikidata QIDs). This is a direct accuracy measurement.
- HotpotQA: no gold entity IDs exist, so the reference is a proxy: the
  graph nodes named by the titles of each question's two supporting
  passages. A link counts as correct if it resolves to one of those
  nodes. This understates precision wherever a question names an
  entity that is not itself a supporting-passage title, and it is
  reported as "accuracy against the supporting-title proxy", never as
  linking accuracy outright.

Reported per dataset: the share of questions with at least one correct
link (hit rate), precision (correct links / all links), recall (correct
links / reference entities), and the share of questions left with an
empty frontier.

**2Wiki ablations.** System C (default budget, k = 3) is re-run on the
2Wiki sample through the same harness with two substitutes for the
default gold-ID linker, and compared with the default-linker run under
the same conditions (`results/ablations/C_t2_k3.csv`):

- `questiongold`: gold IDs restricted to the entities the question
  names (`link_question_entities`). The default linker also seeds the
  bridge entity of every chain question; the difference between the
  two is what that leak contributes.
- `learned`: `GraphEntityLinker`, with no gold IDs at all. The
  difference from `questiongold` is the cost of imperfect linking.

Usage:
    python -m eval.linking accuracy
    python -m eval.linking pilot      # 50 questions of the 2Wiki ablation
    python -m eval.linking full       # all 1,000
"""

from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path

import pandas as pd

from eval.harness import RESULTS_DIR, run_harness

LINKING_DIR = RESULTS_DIR / "linking"
SAMPLE_SIZE = 1000
SEED = 42


def score_links(linked: list[set[str]], reference: list[set[str]]) -> dict:
    correct = [len(l & r) for l, r in zip(linked, reference)]
    n_linked = sum(len(l) for l in linked)
    n_reference = sum(len(r) for r in reference)
    return {
        "questions": len(linked),
        "hit_rate": sum(c > 0 for c in correct) / len(linked),
        "precision": sum(correct) / n_linked if n_linked else 0.0,
        "recall": sum(correct) / n_reference if n_reference else 0.0,
        "empty_frontier": sum(not l for l in linked) / len(linked),
        "mean_links_per_question": n_linked / len(linked),
    }


def accuracy() -> dict:
    """Linking accuracy for both mention modes, on both datasets.

    2Wiki is scored against two references: all gold `entity_ids`, and
    the question-named subset (`link_question_entities`), which excludes
    the bridge entities a linker should not find from the question text.
    The extended mention rules were written after inspecting linking
    failures in the evaluation sample, so they are also scored on 1,000
    held-out 2Wiki dev questions (seed 7, disjoint from the sample).
    """
    import random

    from agents.nodes.entity_linker import link_question_entities
    from agents.nodes.learned_linker import GraphEntityLinker
    from data.kg_2wiki import load_dense_graph
    from data.kg_hotpotqa import canonicalize, load_extracted_graph
    from data.load_2wiki import load_2wiki
    from data.load_hotpotqa import load_hotpotqa

    report = {}
    sample = load_2wiki(n=SAMPLE_SIZE, seed=SEED)
    sample_ids = {e.qid for e in sample}
    pool = [e for e in load_2wiki(n=None) if e.qid not in sample_ids]
    held_out = random.Random(7).sample(pool, SAMPLE_SIZE)
    graph = load_dense_graph()
    for mode in ("ner", "extended"):
        linker = GraphEntityLinker(graph, mentions=mode)
        for label, examples in (("sample", sample), ("held-out", held_out)):
            linked = [linker.link(e.question) for e in examples]
            report[f"2wiki {label} [{mode}] vs all gold entity_ids"] = score_links(
                linked, [set(e.entity_ids) for e in examples])
            report[f"2wiki {label} [{mode}] vs question-named gold"] = score_links(
                linked, [link_question_entities(e) for e in examples])
            if label == "sample":
                with open(LINKING_DIR / f"links_2wiki_{mode}.jsonl", "w", encoding="utf-8") as f:
                    for e, l in zip(examples, linked):
                        f.write(json.dumps({"qid": e.qid, "question": e.question, "linked": sorted(l),
                                            "question_gold": sorted(link_question_entities(e))}) + "\n")

    examples = load_hotpotqa(n=SAMPLE_SIZE, seed=SEED)
    graph = load_extracted_graph()
    reference = [{canonicalize(t) for t, _ in e.supporting_facts} for e in examples]
    report["hotpotqa supporting titles present as graph nodes"] = (
        sum(len({r for r in ref if r in graph}) for ref in reference) / sum(len(ref) for ref in reference)
    )
    for mode in ("ner", "extended"):
        linker = GraphEntityLinker(graph, mentions=mode)
        linked = [linker.link(e.question) for e in examples]
        report[f"hotpotqa sample [{mode}] vs supporting-title proxy"] = score_links(linked, reference)
        with open(LINKING_DIR / f"links_hotpotqa_{mode}.jsonl", "w", encoding="utf-8") as f:
            for e, l, r in zip(examples, linked, reference):
                f.write(json.dumps({"qid": e.qid, "question": e.question, "linked": sorted(l), "proxy": sorted(r)},
                                   ensure_ascii=False) + "\n")
    return report


def run_2wiki_ablation(variant: str, n: int, out_dir: Path) -> pd.DataFrame:
    from agents.graphs.system_c import run_system_c
    from agents.nodes.entity_linker import link_question_entities
    from agents.nodes.learned_linker import GraphEntityLinker
    from data.kg_2wiki import load_dense_graph
    from data.load_2wiki import load_2wiki
    from retrieval.embed import encode

    graph = load_dense_graph()
    linker = link_question_entities if variant == "questiongold" else GraphEntityLinker(graph)
    encode(["warm-up"])
    system = functools.partial(run_system_c, knowledge_graph=graph, target_hops=2, k=3, linker=linker)
    examples = load_2wiki(n=SAMPLE_SIZE, seed=SEED)[:n]
    name = f"C_t2_k3_{variant}"
    return run_harness(examples, system, system_name=name, checkpoint_path=out_dir / f"{name}.csv")


def compare(df: pd.DataFrame, others: dict[str, Path] | None = None) -> None:
    gold = pd.read_csv(RESULTS_DIR / "ablations" / "C_t2_k3.csv").set_index("qid").loc[df["qid"]]
    runs = [("gold IDs (default, leaks bridge)", gold.reset_index())]
    for label, path in (others or {}).items():
        if path.exists():
            other = pd.read_csv(path).set_index("qid")
            if set(df["qid"]) <= set(other.index):
                runs.append((label, other.loc[df["qid"]].reset_index()))
    runs.append((df["system"].iloc[0], df))
    rows = []
    for name, d in runs:
        row = {"linker": name, "n": len(d), "em": d["em"].mean(), "f1": d["f1"].mean(),
               "mean_tokens": d["total_tokens"].mean(), "mean_graph_hops": d["graph_hops"].mean(),
               "dead_end_rate": (d["dead_ends"] > 0).mean()}
        row.update({f"em_{t}": v for t, v in d.groupby("question_type")["em"].mean().items()})
        rows.append(row)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    usd_low, usd_high = df["total_tokens"].sum() * 0.15 / 1e6, df["total_tokens"].sum() * 0.60 / 1e6
    print(f"tokens this run: {df['total_tokens'].sum():,} (${usd_low:.3f}-${usd_high:.3f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["accuracy", "pilot", "full"])
    parser.add_argument("--variant", choices=["questiongold", "learned"], default="learned")
    args = parser.parse_args()
    others = {"question-named gold IDs": LINKING_DIR / "C_t2_k3_questiongold.csv"}
    LINKING_DIR.mkdir(parents=True, exist_ok=True)

    if args.mode == "accuracy":
        report = accuracy()
        with open(LINKING_DIR / "accuracy.json", "w") as f:
            json.dump(report, f, indent=2)
        print(json.dumps(report, indent=2))
    elif args.mode == "pilot":
        df = run_2wiki_ablation(args.variant, 50, LINKING_DIR / "pilot")
        compare(df)
        print(f"Projected full run: ~{df['total_tokens'].mean() * SAMPLE_SIZE:,.0f} tokens")
    else:
        df = run_2wiki_ablation(args.variant, SAMPLE_SIZE, LINKING_DIR)
        compare(df, others if args.variant == "learned" else None)
