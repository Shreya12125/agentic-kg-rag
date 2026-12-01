"""
Incremental update versus full rebuild of the knowledge graphs.

When new documents arrive, a graph can either be extended with only the
new material, or rebuilt from everything seen so far. This experiment
splits each graph's source data into three sequential batches and, after
each batch, compares the two:

- **Incremental update:** extend the graph from the previous step with
  the new batch only (`extend_knowledge_graph` / `extend_extracted_graph`).
- **Full rebuild:** build a fresh graph from all batches so far.

2WikiMultiHopQA: the 180,030 dev + train records, in file order, split
into thirds. Merging needs no entity resolution, since nodes are keyed by
Wikidata QID. Only graph construction is timed; JSON parsing scales with
the records read and is measured separately in `eval.construction_cost`.

HotpotQA: the 9,828 unique passages of the evaluation sample, in
first-seen order, split into thirds. New mentions are resolved against
existing nodes by canonical surface form. Each step's LLM extraction
cost (calls, tokens, summed API latency) is taken from the per-passage
usage recorded when the passages were extracted: an incremental update
pays for the new batch only, while a rebuild re-extracts every passage
so far. The rebuild's extraction cost is therefore an accounting
figure, not money re-spent in this experiment; graph construction is
timed for real. Timings are the median of three repetitions.

After each step the two graphs are checked for equivalence rather than
assumed equal: node and edge counts, the exact set of (subject,
relation, object) edges, node labels, and the edge Graph-Traverse
selects for 200 evaluation questions from the same starting frontier.
Any divergence is reported.

Usage:
    python -m eval.update_cost
"""

from __future__ import annotations

import copy
import csv
import json
import statistics
import time

import networkx as nx

from eval.harness import RESULTS_DIR

OUT_CSV = RESULTS_DIR / "update_cost.csv"
REPEATS = 3
N_BATCHES = 3
TRAVERSAL_QUESTIONS = 200


def _thirds(items: list) -> list[list]:
    size = -(-len(items) // N_BATCHES)
    return [items[i * size:(i + 1) * size] for i in range(N_BATCHES)]


def _timed(fn) -> tuple[float, object]:
    start = time.perf_counter()
    result = fn()
    return time.perf_counter() - start, result


def _edge_set(graph: nx.MultiDiGraph) -> set[tuple[str, str, str]]:
    return {(u, d["relation"], v) for u, v, d in graph.edges(data=True)}


def _equivalence(a: nx.MultiDiGraph, b: nx.MultiDiGraph, frontiers: list[tuple[str, set[str]]]) -> dict:
    from agents.nodes.graph_traverse import make_graph_traverse_node
    from agents.state import initial_state

    traverse_a, traverse_b = make_graph_traverse_node(a), make_graph_traverse_node(b)
    traversal_mismatches = 0
    for question, frontier in frontiers:
        state = initial_state(question)
        state["entity_frontier"] = frontier
        out_a, out_b = traverse_a(state), traverse_b(state)
        if (out_a.get("entity_frontier"), out_a.get("accumulated_context")) != (
                out_b.get("entity_frontier"), out_b.get("accumulated_context")):
            traversal_mismatches += 1
    return {
        "nodes_equal": a.number_of_nodes() == b.number_of_nodes(),
        "edges_equal": a.number_of_edges() == b.number_of_edges(),
        "edge_sets_equal": _edge_set(a) == _edge_set(b),
        "node_labels_equal": all(a.nodes[n]["name"] == b.nodes[n]["name"] for n in a.nodes) if set(a) == set(b) else False,
        "traversal_questions": len(frontiers),
        "traversal_mismatches": traversal_mismatches,
    }


def run_dataset(dataset: str, batches: list[list], build, extend, extraction_cost, frontiers) -> tuple[list[dict], list[dict]]:
    rows, checks = [], []
    incremental = nx.MultiDiGraph()
    for step in range(1, N_BATCHES + 1):
        new_batch = batches[step - 1]
        so_far = [item for batch in batches[:step] for item in batch]

        # Incremental: extend a copy of the previous step's graph, so each
        # repetition starts from the same state; the copy is not timed.
        inc_times = []
        for _ in range(REPEATS):
            base = copy.deepcopy(incremental)
            seconds, grown = _timed(lambda: extend(base, new_batch))
            inc_times.append(seconds)
        incremental = grown

        rebuild_times = []
        for _ in range(REPEATS):
            seconds, rebuilt = _timed(lambda: build(so_far))
            rebuild_times.append(seconds)

        for method, records, seconds, graph in (("incremental", new_batch, inc_times, incremental),
                                                ("rebuild", so_far, rebuild_times, rebuilt)):
            rows.append({"dataset": dataset, "batch": step, "method": method, "records": len(records),
                         "graph_seconds": round(statistics.median(seconds), 4),
                         **extraction_cost(records),
                         "nodes": graph.number_of_nodes(), "edges": graph.number_of_edges()})
        check = {"dataset": dataset, "batch": step, **_equivalence(incremental, rebuilt, frontiers)}
        checks.append(check)
        print(rows[-2], rows[-1], check, sep="\n", flush=True)
    return rows, checks


def main() -> None:
    from agents.nodes.entity_linker import link_question_entities
    from data.kg_2wiki import build_knowledge_graph, extend_knowledge_graph
    from data.kg_hotpotqa import (EXTRACTION_DIR, build_extracted_graph, canonicalize, extend_extracted_graph,
                                  load_extractions, unique_passages)
    from data.load_2wiki import load_2wiki, load_raw_records
    from data.load_hotpotqa import load_hotpotqa

    no_llm = lambda records: {"llm_calls": 0, "llm_tokens": 0, "llm_seconds": 0.0}
    all_rows, all_checks = [], []

    pairs = [(r["evidences"], r["evidences_id"]) for split in ("dev", "train") for r in load_raw_records(split)]
    wiki = load_2wiki(n=1000, seed=42)[:TRAVERSAL_QUESTIONS]
    frontiers = [(e.question, link_question_entities(e)) for e in wiki]
    rows, checks = run_dataset("2wikimultihopqa", _thirds(pairs), build_knowledge_graph,
                               extend_knowledge_graph, no_llm, frontiers)
    all_rows += rows
    all_checks += checks
    del pairs

    examples = load_hotpotqa(n=1000, seed=42)
    by_key = {(r["title"], r["text"]): r for r in load_extractions(EXTRACTION_DIR / "extractions.jsonl")}
    extractions = [by_key[(p.title, p.text)] for p in unique_passages(examples)]

    def llm_cost(records):
        return {"llm_calls": len(records),
                "llm_tokens": sum(r["prompt_tokens"] + r["completion_tokens"] for r in records),
                "llm_seconds": round(sum(r["latency_seconds"] for r in records), 1)}

    frontiers = [(e.question, {canonicalize(e.supporting_facts[0][0])}) for e in examples[:TRAVERSAL_QUESTIONS]]
    rows, checks = run_dataset("hotpotqa", _thirds(extractions), build_extracted_graph,
                               extend_extracted_graph, llm_cost, frontiers)
    all_rows += rows
    all_checks += checks

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    with open(RESULTS_DIR / "update_cost_equivalence.json", "w") as f:
        json.dump(all_checks, f, indent=2)
    print(f"Wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
