"""
Knowledge-graph construction for MuSiQue by LLM triple extraction.

MuSiQue, like HotpotQA, ships no gold triples and no entity IDs, so its
graph is extracted from passage text by exactly the HotpotQA procedure
(`data/kg_hotpotqa.py`): the same gpt-4o-mini extraction prompt, the
same conservative canonical node key, and the same graph assembly. All
of that is imported from `data.kg_hotpotqa` rather than restated here;
this module holds only what differs for MuSiQue: where extractions are
cached (`results/kg_musique/`), which questions supply the corpus, and
how density and recoverability are measured.

Corpus
------
One global graph over the union of passages loaded for the 1,000-
question evaluation sample (`data.load_musique`, seed 42), deduplicated
by (title, text). MuSiQue gives each question twenty paragraphs rather
than HotpotQA's ten, so the corpus, and the extraction bill, is roughly
twice as large per question; the pilot mode prints the projection
before any full run.

Passage titles
--------------
Each edge records the titles of the passages it came from (`sources`),
as for HotpotQA. MuSiQue draws several distinct paragraphs from the
same Wikipedia article, so a title does not always identify one
paragraph: provenance is per article here, not per paragraph. Traversal
never reads `sources`; only the recoverability measures below do.
"""

from __future__ import annotations

import time
from pathlib import Path

import networkx as nx

from data.kg_hotpotqa import (
    build_extracted_graph,
    canonicalize,
    extend_extracted_graph,
    extract_all,
    extract_triples,
    load_extractions,
    unique_passages,
    write_review_sample,
)

EXTRACTION_DIR = Path(__file__).resolve().parent.parent / "results" / "kg_musique"


def load_extracted_graph(path: Path | None = None) -> nx.MultiDiGraph:
    """Build the MuSiQue graph from the cached full extraction."""
    return build_extracted_graph(load_extractions(path or EXTRACTION_DIR / "extractions.jsonl"))


def density_report(graph: nx.MultiDiGraph, examples, raw_records: list[dict]) -> dict:
    """Density and gold-fact recoverability where the evaluation sample queries the graph.

    As for HotpotQA, the titles of each question's supporting passages
    stand in for its seed entities, and coverage and branching are
    measured at those nodes.

    MuSiQue marks evidence per paragraph rather than per sentence, but
    its `question_decomposition` names, for each hop, the supporting
    paragraph and the hop's own answer. A hop counts as recoverable if
    the graph holds an edge extracted from that paragraph's title whose
    object is the hop's answer, in canonical form. This is stricter than
    HotpotQA's substring proxy: a fact extracted correctly but split
    from the answer's node by a missed merge does not count.

    Consecutive hops are linked if an edge joins their supporting
    titles' nodes in either direction, i.e. the bridge from one hop's
    paragraph to the next exists as a single edge. A question's chain
    is linked if every such consecutive pair is; pairs whose two hops
    share a title are skipped, and a question with no remaining pair is
    not counted. Both are also broken down by hop count.
    """
    by_id = {r["id"]: r for r in raw_records}
    seeds = {canonicalize(t) for e in examples for t, _ in e.supporting_facts}
    present = [s for s in seeds if s in graph]
    multi = [s for s in present if graph.out_degree(s) > 1]

    objects_by_source: dict[str, set[str]] = {}
    for _u, v, data in graph.edges(data=True):
        for title in data["sources"]:
            objects_by_source.setdefault(title, set()).add(v)

    recoverable = total_hops = linked_pairs = total_pairs = 0
    chains: dict[str, list[int]] = {}  # question type -> [linked chains, chains measured]
    answers_present = 0
    for e in examples:
        record = by_id[e.qid]
        title_by_idx = {p["idx"]: p["title"] for p in record["paragraphs"]}
        hop_titles = [title_by_idx[d["paragraph_support_idx"]] for d in record["question_decomposition"]]
        for title, step in zip(hop_titles, record["question_decomposition"]):
            total_hops += 1
            if canonicalize(step["answer"]) in objects_by_source.get(title, ()):
                recoverable += 1

        pairs = [(canonicalize(a), canonicalize(b)) for a, b in zip(hop_titles, hop_titles[1:])]
        pairs = [(a, b) for a, b in pairs if a != b]
        links = [a in graph and b in graph and (graph.has_edge(a, b) or graph.has_edge(b, a)) for a, b in pairs]
        linked_pairs += sum(links)
        total_pairs += len(links)
        if links:
            counts = chains.setdefault(e.question_type, [0, 0])
            counts[0] += all(links)
            counts[1] += 1
        answers_present += canonicalize(e.answer) in graph

    out_degrees = [d for _, d in graph.out_degree()]
    nonzero = [d for d in out_degrees if d > 0]
    report = {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "nodes_with_out_edges": len(nonzero),
        "mean_out_degree_nonzero": sum(nonzero) / len(nonzero),
        "nodes_with_multiple_out_edges": sum(d > 1 for d in out_degrees),
        "seed_entities": len(seeds),
        "seeds_present": len(present),
        "seeds_with_choice": len(multi),
        "median_seed_out_degree": sorted(graph.out_degree(s) for s in present)[len(present) // 2] if present else 0,
        "hops": total_hops,
        "hops_recoverable": recoverable,
        "consecutive_hop_pairs": total_pairs,
        "consecutive_hop_pairs_linked": linked_pairs,
        "questions_with_linked_chain": sum(linked for linked, _ in chains.values()),
        "questions_with_measured_chain": sum(measured for _, measured in chains.values()),
        "answers_present_as_node": answers_present,
        "questions": len(examples),
    }
    for question_type, (linked, measured) in sorted(chains.items()):
        report[f"linked_chain_{question_type}"] = f"{linked}/{measured}"
    return report


if __name__ == "__main__":
    import argparse
    import random

    from data.load_musique import load_musique

    parser = argparse.ArgumentParser(description="MuSiQue triple extraction.")
    parser.add_argument("mode", choices=["pilot", "full", "build"])
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    examples = load_musique(n=1000, seed=42)
    passages = unique_passages(examples)

    if args.mode == "full":
        start = time.perf_counter()
        rows = extract_all(passages, EXTRACTION_DIR / "extractions.jsonl", workers=args.workers)
        print(f"Extracted {len(rows)}/{len(passages)} passages in {time.perf_counter() - start:.0f}s this invocation")
        raise SystemExit(0)

    if args.mode == "build":
        from eval.construction_cost import append_rows, next_run_id, peak_rss_mb
        from data.load_musique import load_raw_records

        extractions = load_extractions(EXTRACTION_DIR / "extractions.jsonl")
        keys = {(p.title, p.text) for p in passages}
        extractions = [r for r in extractions if (r["title"], r["text"]) in keys]
        assert len(extractions) == len(passages), f"{len(extractions)}/{len(passages)} passages extracted"

        stats: dict[str, int] = {}
        start = time.perf_counter()
        graph = build_extracted_graph(extractions, stats=stats)
        build_seconds = time.perf_counter() - start

        calls = len(extractions)
        prompt = sum(r["prompt_tokens"] for r in extractions)
        completion = sum(r["completion_tokens"] for r in extractions)
        extract_seconds = sum(r["latency_seconds"] for r in extractions)
        size = {"nodes": graph.number_of_nodes(), "edges": graph.number_of_edges()}
        run_id = next_run_id("musique")
        base = {"run": run_id, "dataset": "musique", "skipped_length_mismatch": "", "skipped_non_qid": "",
                "peak_memory_mb": ""}
        # Extraction time is the sum of per-call API latencies, as for
        # HotpotQA: the sequential-equivalent cost.
        append_rows([
            {**base, "stage": "extract", "seconds": round(extract_seconds, 3), "records": calls,
             "nodes": "", "edges": "", "llm_calls": calls, "llm_tokens": prompt + completion},
            {**base, "stage": "build", "seconds": round(build_seconds, 3), "records": calls, **size,
             "llm_calls": 0, "llm_tokens": 0},
            {**base, "stage": "total", "seconds": round(extract_seconds + build_seconds, 3), "records": calls, **size,
             "peak_memory_mb": round(peak_rss_mb(), 1), "llm_calls": calls, "llm_tokens": prompt + completion},
        ])
        usd = prompt * 0.15 / 1e6 + completion * 0.60 / 1e6
        print(f"Extraction: {calls} calls, {prompt:,} prompt + {completion:,} completion tokens (${usd:.2f}), "
              f"{extract_seconds:.0f}s summed API latency; truncated {sum(r['truncated'] for r in extractions)}, "
              f"unparseable {sum(r['parse_error'] for r in extractions)}")
        print(f"Build: {build_seconds:.2f}s, stats {stats}")
        report = density_report(graph, examples, load_raw_records())
        for key, value in report.items():
            print(f"  {key}: {value:.2f}" if isinstance(value, float) else f"  {key}: {value}")
        review = write_review_sample(graph, extractions, EXTRACTION_DIR / "review_sample_50.csv")
        print(f"Review sheet: {review}")
        raise SystemExit(0)
    # A seeded random draw across the whole sample, as for HotpotQA, so
    # the pilot sees the same mix of supporting and distractor passages
    # the full run will.
    pilot = random.Random(42).sample(passages, args.n)
    rows = extract_all(pilot, EXTRACTION_DIR / "pilot_extractions.jsonl")
    rows = [r for r in rows if (r["title"], r["text"]) in {(p.title, p.text) for p in pilot}]

    prompt = sum(r["prompt_tokens"] for r in rows)
    completion = sum(r["completion_tokens"] for r in rows)
    triples = sum(len(r["triples"]) for r in rows)
    scale = len(passages) / len(rows)
    usd = lambda p, c: p * 0.15 / 1e6 + c * 0.60 / 1e6
    print(f"Pilot: {len(rows)} passages, {triples} triples ({triples / len(rows):.1f}/passage), "
          f"{prompt} prompt + {completion} completion tokens, ${usd(prompt, completion):.4f}")
    print(f"  truncated: {sum(r['truncated'] for r in rows)}, unparseable: {sum(r['parse_error'] for r in rows)}, "
          f"mean latency {sum(r['latency_seconds'] for r in rows) / len(rows):.2f}s")
    print(f"Full run projection: {len(passages)} unique passages -> ~{triples * scale:,.0f} triples, "
          f"{prompt * scale:,.0f} prompt + {completion * scale:,.0f} completion tokens, "
          f"${usd(prompt * scale, completion * scale):.2f}")
