"""
Knowledge-graph construction for HotpotQA by LLM triple extraction.

HotpotQA ships no gold triples and no entity IDs, so, unlike the
2WikiMultiHopQA graph (`data/kg_2wiki.py`), this graph has to be
extracted from passage text. Its construction therefore has a real LLM
cost, which is logged into the same `results/kg_construction_cost.csv`
schema as the 2Wiki build so that the two can be compared directly.

Corpus
------
One global graph over the union of passages loaded for the 1,000-
question evaluation sample (`data.load_hotpotqa`, seed 42), deduplicated
by (title, text). No external split is pooled in. LLM extraction can
pull several facts out of each passage, so branching at an entity can
arise from the sample's own corpus, which is not the case for 2Wiki,
where each question contributes only its own gold path.

Extraction
----------
One gpt-4o-mini call per passage (temperature 0, JSON output) returns
(subject, relation, object) triples, the same shape as 2Wiki's
`evidences`. The prompt sees only the passage's title and text, never
whether that passage is a supporting fact for any question: the graph
must not encode which facts are gold, for the same reason the 2Wiki
graph is never filtered to gold reasoning paths. Relations are asked
for as short attribute phrases that read correctly in
`verbalize_triple`'s template ("{subject}'s {relation} is {object}."),
matching the Wikidata-property style of 2Wiki's relations. Extractions
are cached per passage in a JSONL file, so an interrupted run resumes
without paying for a passage twice.

Node identity
-------------
Without QIDs, a node is identified by a conservative canonical form of
its surface string: Unicode NFKC, lowercased, punctuation removed, a
leading article dropped, whitespace collapsed. Two mentions are merged
only when these forms are identical. No coreference resolution or fuzzy
merging is attempted across passages. An aggressive merger would
manufacture edges between distinct entities that share a name, and so
make traversal look better connected than the extracted facts justify.
The cost of this choice is missed merges (e.g. "Moscow State
University" vs. "Lomonosov Moscow State University"), which are
measured rather than assumed away.

Measured quality
----------------
A random sample of 50 edges (seed 42), each checked by hand against
its source passage by the authors: 47/50 (94%, 95% Wilson interval
84-98%) are stated by their passage; 1/50 (2%, 0-10%) joins an
entity to a different one sharing its surface form (the year "2000"
with the quantity "2,000"); 6/50 (12%, 6-24%) leave the same entity
split across two nodes (e.g. "Costa Mesa, California" and "Costa
Mesa"). Conservative matching thus trades rare false merges for more
frequent missed ones. Across the 801 bridge questions of the
evaluation sample, the two supporting passages are joined by a direct
edge in 358 (44.7%), and in 527 (65.8%) if substring near-duplicates
are counted as the same entity: an estimate of the connectivity that
missed merges cost. Each node keeps the first surface
form seen for it as its `name`, for verbalization, and every surface
form merged into it as `surface_forms`, so that merges can be audited.

Literal values
--------------
Dates and quantities are kept as nodes. The 2Wiki graph drops them only
because they carry no Wikidata QID; here they are often the answer
itself (a founding year, a birth date), and dropping them would remove
the final hop of many reasoning chains. They are harmless to traversal:
Graph-Traverse follows outgoing edges only, and a literal is almost
never the subject of an extracted triple, so a value such as "1948"
shared by unrelated passages does not become a hub the walk can pass
through.
"""

from __future__ import annotations

import json
import re
import string
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import networkx as nx
import openai

from agents.nodes.generate import DEFAULT_MODEL, _get_client, _seconds_until_retry
from data.load_2wiki import Passage

EXTRACTION_DIR = Path(__file__).resolve().parent.parent / "results" / "kg_hotpotqa"

_TEMPERATURE = 0
_MAX_COMPLETION_TOKENS = 1200
_MAX_RATE_LIMIT_RETRIES = 5

_EXTRACTION_PROMPT = """Extract the facts stated in the passage below as (subject, relation, object) triples, in the style of Wikidata statements.

Subject:
- The specific named entity the fact is about: a person, place, organization, work, event, etc., explicitly named in the passage.
- Never a pronoun or a generic phrase such as "he", "the film", "the series", "the company". Write the full name it refers to instead (usually the passage title, "{title}").

Relation:
- A short lowercase noun phrase naming an attribute of the subject, such that "<subject>'s <relation> is <object>." is a true English sentence about the subject.
- Use one of these whenever it fits: instance of, genre, occupation, country, country of citizenship, nationality, place of birth, date of birth, place of death, date of death, spouse, father, mother, child, sibling, educated at, employer, member of, position held, award received, founder, founded date, headquarters location, location, located in, part of, director, producer, screenwriter, composer, performer, cast member, author, publisher, record label, original broadcaster, publication date, release date, first broadcast date, inception date, owned by, parent organization, capital, population, area, league, sports team, notable work, character role.
- Otherwise coin a similar noun phrase. Never a verb, a preposition, or "is".

Direction:
- The subject is the entity the fact describes and the object is the value of that attribute. "X is part of Y" is (X, part of, Y); "Y was directed by Z" is (Y, director, Z); "A was founded in B in 1990" is (A, location, B) and (A, founded date, 1990).

Object:
- A specific named entity, a date, or a quantity, written as the passage gives it. For "instance of" or "genre", a short category name (e.g. "television series", "film", "village"), not a description.
- Never a descriptive clause or sentence fragment.

Other rules:
- Use only facts the passage states. Do not add outside knowledge.
- One fact per triple; a fact with several values becomes several triples.
- Skip anything that cannot be expressed in this form.

Passage title: {title}
Passage: {text}

Respond with JSON only, in exactly this form: {{"triples": [["subject", "relation", "object"], ...]}}"""

_ARTICLE = re.compile(r"^(the|a|an)\s+")
_PUNCTUATION = str.maketrans("", "", string.punctuation)


def canonicalize(surface: str) -> str:
    """Conservative node key: identical only for near-identical surface strings."""
    text = unicodedata.normalize("NFKC", surface).lower().translate(_PUNCTUATION)
    text = " ".join(text.split())
    return _ARTICLE.sub("", text)


def unique_passages(examples) -> list[Passage]:
    """The sample's passages, deduplicated by (title, text), in first-seen order."""
    seen: set[tuple[str, str]] = set()
    passages = []
    for example in examples:
        for passage in example.passages:
            key = (passage.title, passage.text)
            if key not in seen:
                seen.add(key)
                passages.append(passage)
    return passages


@dataclass
class Extraction:
    title: str
    text: str
    triples: list[list[str]]
    prompt_tokens: int
    completion_tokens: int
    latency_seconds: float
    truncated: bool
    parse_error: bool


def extract_triples(passage: Passage, model: str = DEFAULT_MODEL) -> Extraction:
    """One extraction call for one passage. Malformed triples are dropped, not repaired."""
    prompt = _EXTRACTION_PROMPT.format(title=passage.title, text=passage.text)
    attempt = 0
    while True:
        try:
            start = time.monotonic()
            response = _get_client().chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_completion_tokens=_MAX_COMPLETION_TOKENS,
                temperature=_TEMPERATURE,
                response_format={"type": "json_object"},
            )
            latency = time.monotonic() - start
            break
        except openai.RateLimitError as error:
            attempt += 1
            if attempt > _MAX_RATE_LIMIT_RETRIES:
                raise
            time.sleep(_seconds_until_retry(error))

    choice = response.choices[0]
    triples, parse_error = [], False
    try:
        payload = json.loads(choice.message.content or "")
        for item in payload.get("triples", []):
            if (isinstance(item, list) and len(item) == 3
                    and all(isinstance(x, str) and x.strip() for x in item)):
                triples.append([x.strip() for x in item])
    except (json.JSONDecodeError, AttributeError):
        parse_error = True
    return Extraction(
        title=passage.title,
        text=passage.text,
        triples=triples,
        prompt_tokens=response.usage.prompt_tokens,
        completion_tokens=response.usage.completion_tokens,
        latency_seconds=latency,
        truncated=choice.finish_reason == "length",
        parse_error=parse_error,
    )


def load_extractions(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_all(passages: list[Passage], path: Path, workers: int = 4) -> list[dict]:
    """Extract every passage not already cached in `path` (JSONL), appending as each completes."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from dataclasses import asdict

    done = {(r["title"], r["text"]) for r in load_extractions(path)}
    todo = [p for p in passages if (p.title, p.text) not in done]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(extract_triples, p) for p in todo]):
            f.write(json.dumps(asdict(future.result()), ensure_ascii=False) + "\n")
            f.flush()
    return load_extractions(path)


def build_extracted_graph(extractions: Iterable[dict], stats: dict[str, int] | None = None) -> nx.MultiDiGraph:
    """Assemble extracted triples into one graph keyed by canonical surface form.

    Identical (subject, relation, object) triples, after canonicalizing
    both ends and lowercasing the relation, collapse into one edge, as in
    the 2Wiki build. Each edge records the titles of the passages it was
    extracted from (`sources`), which is what lets gold supporting facts
    be checked for recoverability afterwards; traversal never reads it.
    Triples whose subject and object canonicalize to the same node are
    dropped as self-loops.

    A full build is `extend_extracted_graph` applied to an empty graph.
    """
    return extend_extracted_graph(nx.MultiDiGraph(), extractions, stats=stats)


def extend_extracted_graph(
    graph: nx.MultiDiGraph, extractions: Iterable[dict], stats: dict[str, int] | None = None
) -> nx.MultiDiGraph:
    """Add further passages' triples to an existing graph in place (see `build_extracted_graph`).

    Each new mention is resolved against existing nodes by its canonical
    form, a dictionary lookup per mention, so resolving new against
    existing entities costs no more per triple than building from
    scratch. The (subject, relation, object) edge index is kept on the
    graph (`graph.graph["edge_index"]`) between updates.
    """
    edge_index: dict[tuple[str, str, str], tuple[str, str, int]] = graph.graph.setdefault("edge_index", {})
    counts = {"records": 0, "triples": 0, "skipped_self_loop": 0, "skipped_empty": 0, "duplicate_triples": 0}

    for record in extractions:
        counts["records"] += 1
        for subject, relation, obj in record["triples"]:
            counts["triples"] += 1
            subj_key, obj_key, rel = canonicalize(subject), canonicalize(obj), " ".join(relation.lower().split())
            if not subj_key or not obj_key or not rel:
                counts["skipped_empty"] += 1
                continue
            if subj_key == obj_key:
                counts["skipped_self_loop"] += 1
                continue
            for key, surface in ((subj_key, subject), (obj_key, obj)):
                if key not in graph:
                    graph.add_node(key, name=surface, surface_forms=[surface])
                elif surface not in graph.nodes[key]["surface_forms"]:
                    graph.nodes[key]["surface_forms"].append(surface)
            edge_key = (subj_key, rel, obj_key)
            if edge_key in edge_index:
                counts["duplicate_triples"] += 1
                u, v, k = edge_index[edge_key]
                sources = graph.edges[u, v, k]["sources"]
                if record["title"] not in sources:
                    sources.append(record["title"])
                continue
            k = graph.add_edge(subj_key, obj_key, relation=rel, sources=[record["title"]])
            edge_index[edge_key] = (subj_key, obj_key, k)

    if stats is not None:
        stats.update(counts)
    return graph


def load_extracted_graph(path: Path | None = None) -> nx.MultiDiGraph:
    """Build the HotpotQA graph from the cached full extraction."""
    return build_extracted_graph(load_extractions(path or EXTRACTION_DIR / "extractions.jsonl"))


def density_report(graph: nx.MultiDiGraph, examples, raw_records: list[dict]) -> dict:
    """Density and gold-fact recoverability where the evaluation sample queries the graph.

    HotpotQA has no seed-entity annotation, so the titles of each
    question's two supporting passages stand in for its seed entities,
    and coverage and branching are measured at those nodes, as
    `data/kg_2wiki.py` does at 2Wiki's gold seed QIDs.

    A gold supporting sentence counts as recoverable if the graph holds
    an edge extracted from that sentence's passage whose object, in
    canonical form, occurs in the sentence's canonical text. Extraction
    runs per passage, not per sentence, so this is a proxy: it credits
    a sentence whenever a fact naming one of its values was extracted
    from its passage. A question's supporting pair counts as linked if
    an edge joins the two supporting titles' nodes in either direction,
    i.e. the bridge between its two passages exists as a single hop.
    """
    by_id = {r["id"]: r for r in raw_records}
    seeds = {canonicalize(t) for e in examples for t, _ in e.supporting_facts}
    present = [s for s in seeds if s in graph]
    multi = [s for s in present if graph.out_degree(s) > 1]

    edges_by_source: dict[str, list[str]] = {}
    for _u, v, data in graph.edges(data=True):
        for title in data["sources"]:
            edges_by_source.setdefault(title, []).append(v)

    recoverable = total_facts = linked = 0
    for e in examples:
        sentences = dict(by_id[e.qid]["context"])
        for title, sent_id in e.supporting_facts:
            if sent_id >= len(sentences.get(title, [])):
                continue  # HotpotQA contains a few supporting-fact indices past the passage's end
            total_facts += 1
            sentence = canonicalize(sentences[title][sent_id])
            if any(obj and f" {obj} " in f" {sentence} " for obj in edges_by_source.get(title, [])):
                recoverable += 1
        a, b = (canonicalize(t) for t in dict.fromkeys(t for t, _ in e.supporting_facts))
        if a in graph and b in graph and (graph.has_edge(a, b) or graph.has_edge(b, a)):
            linked += 1

    out_degrees = [d for _, d in graph.out_degree()]
    nonzero = [d for d in out_degrees if d > 0]
    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "nodes_with_out_edges": len(nonzero),
        "mean_out_degree_nonzero": sum(nonzero) / len(nonzero),
        "nodes_with_multiple_out_edges": sum(d > 1 for d in out_degrees),
        "seed_entities": len(seeds),
        "seeds_present": len(present),
        "seeds_with_choice": len(multi),
        "median_seed_out_degree": sorted(graph.out_degree(s) for s in present)[len(present) // 2] if present else 0,
        "supporting_facts": total_facts,
        "supporting_facts_recoverable": recoverable,
        "questions_with_linked_supporting_pair": linked,
        "questions": len(examples),
    }


def _near_duplicates(graph: nx.MultiDiGraph, key: str, token_index: dict[str, set[str]], limit: int = 5) -> list[str]:
    """Other nodes plausibly naming the same entity: one name's tokens contain the other's."""
    tokens = set(key.split())
    if not tokens:
        return []
    rarest = min(tokens, key=lambda t: len(token_index.get(t, ())))
    candidates = []
    for other in token_index.get(rarest, ()):
        if other == key:
            continue
        other_tokens = set(other.split())
        if len(tokens & other_tokens) >= min(2, len(tokens)) and (tokens <= other_tokens or other_tokens <= tokens):
            candidates.append(other)
    return sorted(candidates, key=len)[:limit]


def write_review_sample(graph: nx.MultiDiGraph, extractions: list[dict], path: Path, n: int = 50, seed: int = 42) -> Path:
    """Write `n` randomly drawn edges, with their source passages, for manual precision review.

    For each end of the edge the sheet lists every surface form merged
    into that node and any near-duplicate nodes left unmerged, so that
    false merges and missed merges can be judged alongside precision.
    The judgement columns are left empty.
    """
    import csv
    import random

    from agents.nodes.graph_traverse import verbalize_triple

    text_by_title = {r["title"]: r["text"] for r in extractions}
    token_index: dict[str, set[str]] = {}
    for node in graph.nodes:
        for token in node.split():
            token_index.setdefault(token, set()).add(node)

    edges = sorted((u, v, d["relation"], d["sources"][0]) for u, v, d in graph.edges(data=True))
    sample = random.Random(seed).sample(edges, n)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id", "verbalized", "subject", "relation", "object", "source_title", "source_text",
            "subject_merged_forms", "subject_unmerged_near_duplicates",
            "object_merged_forms", "object_unmerged_near_duplicates",
            "correct (y/n)", "false_merge (y/n)", "missed_merge (y/n)", "notes",
        ])
        for i, (u, v, relation, source) in enumerate(sample, start=1):
            writer.writerow([
                i, verbalize_triple(graph.nodes[u]["name"], relation, graph.nodes[v]["name"]),
                graph.nodes[u]["name"], relation, graph.nodes[v]["name"], source, text_by_title.get(source, ""),
                " | ".join(graph.nodes[u]["surface_forms"]), " | ".join(_near_duplicates(graph, u, token_index)),
                " | ".join(graph.nodes[v]["surface_forms"]), " | ".join(_near_duplicates(graph, v, token_index)),
                "", "", "", "",
            ])
    return path


if __name__ == "__main__":
    import argparse
    import random

    from data.load_hotpotqa import load_hotpotqa

    parser = argparse.ArgumentParser(description="HotpotQA triple extraction.")
    parser.add_argument("mode", choices=["pilot", "full", "build"])
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    examples = load_hotpotqa(n=1000, seed=42)
    passages = unique_passages(examples)

    if args.mode == "full":
        start = time.perf_counter()
        rows = extract_all(passages, EXTRACTION_DIR / "extractions.jsonl", workers=args.workers)
        print(f"Extracted {len(rows)}/{len(passages)} passages in {time.perf_counter() - start:.0f}s this invocation")
        raise SystemExit(0)

    if args.mode == "build":
        from eval.construction_cost import append_rows, next_run_id, peak_rss_mb
        from data.load_hotpotqa import load_raw_records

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
        run_id = next_run_id("hotpotqa")
        base = {"run": run_id, "dataset": "hotpotqa", "skipped_length_mismatch": "", "skipped_non_qid": "",
                "peak_memory_mb": ""}
        # Extraction time is the sum of per-call API latencies: the
        # sequential-equivalent cost, independent of how many requests
        # were issued concurrently.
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
    # A seeded random draw across the whole sample, rather than the
    # first few questions' passages, so the pilot sees the same mix of
    # supporting and distractor passages the full run will.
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
