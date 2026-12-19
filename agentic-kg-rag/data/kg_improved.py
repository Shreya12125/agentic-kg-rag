"""
Post-processing for the LLM-extracted knowledge graphs (HotpotQA, MuSiQue).

`data/kg_hotpotqa.py` builds its graph conservatively: two mentions are
one node only when their canonical forms are identical, and relations
are kept exactly as the model wrote them. Its measured cost is missed
merges (12% of sampled edges leave an entity split across two nodes)
and a long tail of relation spellings for the same attribute. This
module adds four opt-in passes over a graph that `build_extracted_graph`
produced, and leaves that builder, and every graph the reported results
used, unchanged. `eval/phase4_experiments.py` measures their effect.

Passes
------
- `normalize_relations`: each relation is mapped onto the canonical set
  the extraction prompt already asks for (`CANONICAL_RELATIONS`, read
  from that prompt so the two cannot drift apart). An explicit alias
  table handles phrasings that share almost no characters with their
  canonical form ("born in" -> "place of birth", "directed by" ->
  "director"), with the object deciding between place and date for
  "born in", "died in", and "founded in". Character-level fuzzy
  matching (`fuzz.ratio` >= 90) is only a fallback, for near-spellings
  such as "places of birth". Active-voice verbs ("directed", "wrote")
  are deliberately not mapped: (person, directed, film) is not (person,
  director, film), and mapping it would reverse the fact.
- `fuzzy_canonicalize`: near-duplicate nodes are merged when one
  name's tokens contain the other's (`fuzz.token_set_ratio` > 90), e.g.
  "moscow state university" into "lomonosov moscow state university".
  Subset matching is what makes that merge possible, and it is also its
  risk: "united states" and "united states army" pass the same test.
  Three guards remove the commonest false merges: the shorter name needs
  at least two tokens (so "paris" never absorbs "paris hilton"); names
  differing by a token containing a digit stay apart (so "summer
  olympics" does not absorb "2000 summer olympics"); and a name
  contained in more than one other name is merged with none of them,
  since merging is transitive ("new york" would otherwise join "new
  york city" to "new york yankees"). The rest must be
  measured, with the same review sheet as the original graph, before
  any result on a merged graph is trusted.
- `clean_graph`: drops self-loops, edges whose subject or object is a
  single character or a number of fewer than four digits, and weakly
  connected components of fewer than three nodes. The numeric rule
  keeps years but also removes small quantities, which are sometimes
  the answer ("3 albums"); the component rule removes entities the
  graph knows a single fact about, some of which are a supporting
  passage's only extracted fact. `density_report` before and after
  shows what this costs in recoverable facts.
- `add_edge_confidence`: each edge gets a `confidence` in (0, 1), the
  product of a support term, 1 - 0.5 ** (number of source passages),
  and 1.0 for a canonical relation or `NONCANONICAL_FACTOR` otherwise.
  It is an uncalibrated heuristic, recorded for analysis; Graph-
  Traverse does not read it.

Every pass returns a new graph, keeps `graph.graph["edge_index"]`
consistent so that `extend_extracted_graph` can still add passages, and
fills an optional `stats` dict with what it changed. A mention added
later is resolved only by exact canonical key, so it does not join a
node it would have been fuzzily merged into.
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Callable, Iterable

import networkx as nx
from rapidfuzz import fuzz, process

from data.kg_hotpotqa import _EXTRACTION_PROMPT, build_extracted_graph, canonicalize, load_extractions

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
IMPROVED_DIRS = {"hotpotqa": RESULTS_DIR / "kg_hotpotqa_improved", "musique": RESULTS_DIR / "kg_musique_improved"}

CANONICAL_RELATIONS = tuple(
    r.strip() for r in re.search(r"Use one of these whenever it fits: (.+?)\.\n", _EXTRACTION_PROMPT).group(1).split(",")
)
_CANONICAL = set(CANONICAL_RELATIONS)

MERGE_THRESHOLD = 90
RELATION_FUZZY_CUTOFF = 90
MIN_COMPONENT_SIZE = 3
NONCANONICAL_FACTOR = 0.8

# Phrasing -> canonical relation. Only forms whose direction matches the
# canonical relation's: passive "X by" forms and nouns, never active verbs.
_RELATION_ALIASES = {
    "directed by": "director", "produced by": "producer", "composed by": "composer",
    "performed by": "performer", "founded by": "founder", "published by": "publisher",
    "authored by": "author", "owner": "owned by",
    "birthplace": "place of birth", "birth place": "place of birth",
    "birth date": "date of birth", "birthdate": "date of birth", "born on": "date of birth",
    "death place": "place of death", "death date": "date of death", "died on": "date of death",
    "wife": "spouse", "husband": "spouse", "married to": "spouse",
    "son": "child", "daughter": "child", "children": "child",
    "brother": "sibling", "sister": "sibling", "siblings": "sibling",
    "citizenship": "country of citizenship",
    "alma mater": "educated at", "education": "educated at", "studied at": "educated at",
    "employed by": "employer",
    "headquarters": "headquarters location", "headquartered in": "headquarters location",
    "founding date": "founded date", "founding year": "founded date", "founded on": "founded date",
    "year founded": "founded date",
    "release year": "release date", "released on": "release date",
    "premiere date": "first broadcast date", "first aired": "first broadcast date",
    "network": "original broadcaster", "broadcaster": "original broadcaster",
    "label": "record label", "starring": "cast member", "actor": "cast member",
    "team": "sports team", "plays for": "sports team",
    "type": "instance of", "category": "instance of",
    "award": "award received", "awards": "award received",
    "position": "position held", "office held": "position held",
    "parent company": "parent organization", "situated in": "located in",
}
# Phrasing -> (canonical relation for a place, for a date), chosen by the object.
_PLACE_OR_DATE = {
    "born in": ("place of birth", "date of birth"), "born": ("place of birth", "date of birth"),
    "died in": ("place of death", "date of death"), "died": ("place of death", "date of death"),
    "founded in": ("location", "founded date"), "established in": ("location", "founded date"),
}
_MONTHS = r"january|february|march|april|may|june|july|august|september|october|november|december"
_DATE = re.compile(rf"\b(1[0-9]{{3}}|20[0-9]{{2}})\b|\b({_MONTHS})\b", re.IGNORECASE)


def _looks_like_date(text: str) -> bool:
    return bool(_DATE.search(text))


def normalize_relation(relation: str, obj: str | None = None) -> str:
    """Map one extracted relation onto `CANONICAL_RELATIONS` where it can be, else return it cleaned.

    `obj`, the triple's object as extracted, decides between the place
    and the date reading of "born in" and similar; without it the place
    reading is taken.
    """
    rel = " ".join(relation.lower().split())
    if rel in _CANONICAL:
        return rel
    if rel in _RELATION_ALIASES:
        return _RELATION_ALIASES[rel]
    if rel in _PLACE_OR_DATE:
        place, date = _PLACE_OR_DATE[rel]
        return date if obj is not None and _looks_like_date(obj) else place
    match = process.extractOne(rel, CANONICAL_RELATIONS, scorer=fuzz.ratio, score_cutoff=RELATION_FUZZY_CUTOFF)
    return match[0] if match else rel


def _reindex(graph: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """Rebuild the (subject, relation, object) edge index that `extend_extracted_graph` maintains."""
    graph.graph["edge_index"] = {(u, d["relation"], v): (u, v, k) for u, v, k, d in graph.edges(keys=True, data=True)}
    return graph


def _rebuild(
    graph: nx.MultiDiGraph,
    node_map: dict[str, str] | None = None,
    relation_fn: Callable[[str, str, str, dict], str] | None = None,
    keep_edge: Callable[[str, str, dict], bool] | None = None,
) -> tuple[nx.MultiDiGraph, dict[str, int]]:
    """A copy of `graph` with nodes renamed by `node_map`, relations rewritten, and edges filtered.

    Edges that become identical (same subject, relation, object) merge
    into one, pooling their `sources` and the relations they were
    extracted under (`extracted_relations`); edges that become
    self-loops are dropped. Nodes merged into one keep the
    representative's `name` and the union of their `surface_forms`.
    """
    node_map = node_map or {}
    out = nx.MultiDiGraph()
    counts = {"self_loops_dropped": 0, "duplicate_edges_merged": 0, "edges_filtered": 0}
    for node, data in graph.nodes(data=True):
        target = node_map.get(node, node)
        if target not in out:
            source = graph.nodes[target]
            out.add_node(target, name=source["name"], surface_forms=list(source["surface_forms"]),
                         merged_keys=list(source.get("merged_keys", [target])))
        attrs = out.nodes[target]
        if node != target:
            attrs["merged_keys"].extend(data.get("merged_keys", [node]))
            attrs["surface_forms"].extend(s for s in data["surface_forms"] if s not in attrs["surface_forms"])

    index: dict[tuple[str, str, str], tuple[str, str, int]] = {}
    for u, v, data in graph.edges(data=True):
        if keep_edge is not None and not keep_edge(u, v, data):
            counts["edges_filtered"] += 1
            continue
        u2, v2 = node_map.get(u, u), node_map.get(v, v)
        if u2 == v2:
            counts["self_loops_dropped"] += 1
            continue
        relation = relation_fn(u, v, graph.nodes[v]["name"], data) if relation_fn else data["relation"]
        extracted = data.get("extracted_relations", [data["relation"]])
        key = (u2, relation, v2)
        if key in index:
            counts["duplicate_edges_merged"] += 1
            existing = out.edges[index[key]]
            existing["sources"].extend(s for s in data["sources"] if s not in existing["sources"])
            existing["extracted_relations"].extend(r for r in extracted if r not in existing["extracted_relations"])
            continue
        k = out.add_edge(u2, v2, relation=relation, sources=list(data["sources"]), extracted_relations=list(extracted))
        index[key] = (u2, v2, k)
    out.graph["edge_index"] = index
    return out, counts


def normalize_relations(graph: nx.MultiDiGraph, stats: dict[str, int] | None = None) -> nx.MultiDiGraph:
    """Apply `normalize_relation` to every edge (see the module docstring)."""
    changed = 0

    def relation_fn(_u, _v, obj_name, data):
        nonlocal changed
        relation = normalize_relation(data["relation"], obj_name)
        changed += relation != data["relation"]
        return relation

    out, counts = _rebuild(graph, relation_fn=relation_fn)
    if stats is not None:
        relations = [d["relation"] for _, _, d in out.edges(data=True)]
        stats.update(counts, relations_changed=changed, distinct_relations_before=len(
            {d["relation"] for _, _, d in graph.edges(data=True)}), distinct_relations_after=len(set(relations)),
            edges_with_canonical_relation=sum(r in _CANONICAL for r in relations))
    return out


def fuzzy_canonicalize(
    graph: nx.MultiDiGraph,
    threshold: int = MERGE_THRESHOLD,
    min_tokens: int = 2,
    stats: dict[str, int] | None = None,
) -> nx.MultiDiGraph:
    """Merge near-duplicate nodes (`fuzz.token_set_ratio` > `threshold`) into one; see the module docstring.

    Each name is compared only with the names containing its own rarest
    token, so the pass does not compare every pair of nodes; a subset
    pair is always found this way, from the shorter name's side.
    Merging is transitive (union-find): if a ~ b and b ~ c, all three
    become one node. Each group keeps the member with the most edges as
    its representative, its key and `name`.
    """
    keys = [n for n in graph.nodes if len(n.split()) >= min_tokens]
    token_index: dict[str, set[str]] = {}
    for key in keys:
        for token in key.split():
            token_index.setdefault(token, set()).add(key)

    parent = {key: key for key in keys}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    matches, checked = [], set()
    for key in keys:
        tokens = set(key.split())
        rarest = min(tokens, key=lambda t: len(token_index[t]))
        for other in token_index[rarest]:
            pair = (min(key, other), max(key, other))
            if other == key or pair in checked:
                continue
            checked.add(pair)
            other_tokens = set(other.split())
            if any(any(c.isdigit() for c in t) for t in tokens ^ other_tokens):
                continue
            if fuzz.token_set_ratio(key, other) > threshold:
                matches.append(pair)

    # A name whose tokens are a strict subset of several others' is
    # ambiguous between them ("new york": "new york city", "new york
    # yankees"), so it is merged with none; otherwise the transitive
    # merge would join them all through it.
    def subset_side(a: str, b: str) -> str | None:
        ta, tb = set(a.split()), set(b.split())
        return a if ta < tb else b if tb < ta else None

    supersets: dict[str, set[str]] = {}
    for a, b in matches:
        short = subset_side(a, b)
        if short is not None:
            supersets.setdefault(short, set()).add(b if short == a else a)
    ambiguous = {short for short, longer in supersets.items() if len(longer) > 1}
    skipped = 0
    for a, b in matches:
        if subset_side(a, b) in ambiguous:
            skipped += 1
            continue
        parent[find(a)] = find(b)

    groups: dict[str, list[str]] = {}
    for key in keys:
        groups.setdefault(find(key), []).append(key)
    node_map = {}
    for members in groups.values():
        if len(members) == 1:
            continue
        representative = max(members, key=lambda n: (graph.degree(n), -len(n), n))
        node_map.update({m: representative for m in members if m != representative})

    out, counts = _rebuild(graph, node_map=node_map)
    if stats is not None:
        stats.update(counts, matched_pairs=len(matches), ambiguous_names=len(ambiguous),
                     pairs_skipped_ambiguous=skipped, merged_groups=sum(len(m) > 1 for m in groups.values()),
                     nodes_merged_away=len(node_map), nodes_before=graph.number_of_nodes(),
                     nodes_after=out.number_of_nodes())
    return out


def _is_trivial(key: str) -> bool:
    """A single character, or a number of fewer than four digits (years are kept)."""
    return len(key) == 1 or (key.isdigit() and len(key) < 4)


def clean_graph(
    graph: nx.MultiDiGraph, min_component_size: int = MIN_COMPONENT_SIZE, stats: dict[str, int] | None = None
) -> nx.MultiDiGraph:
    """Drop self-loops, trivial-valued edges, and small components (see the module docstring)."""
    out, counts = _rebuild(graph, keep_edge=lambda u, v, _d: u != v and not _is_trivial(u) and not _is_trivial(v))
    isolated = [n for n in out.nodes if out.degree(n) == 0]
    out.remove_nodes_from(isolated)
    small = [c for c in nx.weakly_connected_components(out) if len(c) < min_component_size]
    small_edges = sum(out.subgraph(c).number_of_edges() for c in small)
    out.remove_nodes_from(n for c in small for n in c)
    _reindex(out)
    if stats is not None:
        stats.update(counts, isolated_nodes_dropped=len(isolated), small_components_dropped=len(small),
                     small_component_edges_dropped=small_edges, nodes_after=out.number_of_nodes(),
                     edges_after=out.number_of_edges())
    return out


def add_edge_confidence(graph: nx.MultiDiGraph, stats: dict[str, float] | None = None) -> nx.MultiDiGraph:
    """Set each edge's `confidence` in place (see the module docstring) and return the graph."""
    for _u, _v, data in graph.edges(data=True):
        support = 1 - 0.5 ** len(data["sources"])
        data["confidence"] = support * (1.0 if data["relation"] in _CANONICAL else NONCANONICAL_FACTOR)
    if stats is not None:
        values = [d["confidence"] for _, _, d in graph.edges(data=True)]
        stats.update(mean_confidence=sum(values) / len(values) if values else 0.0,
                     edges_with_multiple_sources=sum(len(d["sources"]) > 1 for _, _, d in graph.edges(data=True)))
    return graph


def build_improved_graph(extractions: Iterable[dict], stats: dict[str, dict] | None = None) -> nx.MultiDiGraph:
    """The extracted graph with every pass applied: relations, then merging, then cleaning, then confidence.

    Merging runs before cleaning so that components are sized, and
    merge-created self-loops dropped, on the merged graph.
    """
    stages: dict[str, dict] = {"build": {}, "relations": {}, "merge": {}, "clean": {}, "confidence": {}}
    graph = build_extracted_graph(extractions, stats=stages["build"])
    graph = normalize_relations(graph, stats=stages["relations"])
    graph = fuzzy_canonicalize(graph, stats=stages["merge"])
    graph = clean_graph(graph, stats=stages["clean"])
    graph = add_edge_confidence(graph, stats=stages["confidence"])
    if stats is not None:
        stats.update(stages)
    return graph


def extraction_path(dataset: str) -> Path:
    """The cached full extraction a dataset's graph is built from."""
    if dataset == "hotpotqa":
        from data.kg_hotpotqa import EXTRACTION_DIR
    elif dataset == "musique":
        from data.kg_musique import EXTRACTION_DIR
    else:
        raise ValueError(f"no extracted graph for dataset {dataset!r}")
    return EXTRACTION_DIR / "extractions.jsonl"


def save_graph(graph: nx.MultiDiGraph, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_improved_graph(dataset: str, rebuild: bool = False) -> nx.MultiDiGraph:
    """The improved graph for `dataset`, from `IMPROVED_DIRS[dataset]/graph.pkl`, built and saved if missing."""
    path = IMPROVED_DIRS[dataset] / "graph.pkl"
    if path.exists() and not rebuild:
        with open(path, "rb") as f:
            return pickle.load(f)
    graph = build_improved_graph(load_extractions(extraction_path(dataset)))
    save_graph(graph, path)
    return graph
