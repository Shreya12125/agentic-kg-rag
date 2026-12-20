"""
Graph-Traverse node for System C.

This is the step that has to avoid the oracle trap in practice, not
just in how the graph was built (see data/kg_2wiki.py): given the
entities currently in the frontier, it must genuinely search among
their real outgoing edges and select one by scoring, never by looking
up the question's own gold triple.

Scoring works by verbalizing each candidate triple as a short sentence,
embedding it with the same encoder used for passage retrieval, and
comparing it against the question's embedding by cosine similarity —
selecting the highest-scoring candidate across all frontier entities'
edges combined, not per entity.

Threshold, chosen from measurement rather than guessed
--------------------------------------------------------
Checked against 138 questions in this project's evaluation sample
whose first gold hop has real branching (the seed entity has more than
one outgoing edge): the highest-scoring candidate is the correct one
87.7% of the time. Its score, however, does not reliably signal
whether that pick was right: the mean top score when the pick is
correct (0.731) is essentially the same as when it is wrong (0.744) —
a wrong pick is usually still a topically plausible one, not an
obviously bad one, so score magnitude cannot be used to second-guess
argmax's choice. What score magnitude does separate cleanly is the
presence of any plausible candidate at all: scoring a genuinely
unrelated question against unrelated triples gives a ceiling of 0.41,
well below the 0.51 minimum seen even among *correct* picks. The dead-
end threshold below is set at 0.45, in the gap between those two
figures, so it catches a frontier whose edges are all off-topic noise
without ever rejecting a plausible (right or wrong) candidate.

Path conditioning, for hops after the first
-------------------------------------------
The threshold above was calibrated on first hops, where a correct edge
names the question's own entity. A correct later edge describes an
intermediate entity the question never mentions ("Éric Rohmer's
employer is Cahiers du cinéma" for "Where does the founder of Les Films
du Losange work at?"), so its similarity to the bare question is low
even when it is right. Measured on the 556 compositional and inference
questions of the 2WikiMultiHopQA evaluation sample, from the gold
bridge entity: the highest-scoring second-hop edge is the gold edge in
422 of 524 questions with any outgoing edge, yet scored against the
bare question 313 second hops fall below the threshold, 256 of them
with the correct edge on top. With `condition_on_path=True`, hops after
the first are scored against the question followed by the edges taken
so far. Candidate ranking is unchanged (still 422 correct), but dead
ends fall to 71 and correct second hops rise from 166 to 370, with the
share of advancing hops that are correct rising from 78.7% to 81.7%.
Because this was found on the evaluation sample, it was re-checked on
1,000 held-out validation questions disjoint from it (seed 7): correct
second hops rise from 154 to 369 of 511, dead ends fall from 295 to 44,
and the share of advancing hops that are correct rises from 71.3% to
79.0%.

Opt-in walk refinements (not yet measured)
-------------------------------------------
Three further options are off by default, so every reported
configuration is unchanged; `eval/phase3_experiments.py` measures them.

- `dynamic_threshold`: the dead-end threshold falls by
  `threshold_decay` for each position further along the walk path
  (hop 1 uses the base value, hop 2 the base minus one decay, and so
  on), on the same reasoning as path conditioning: a correct later edge
  is further from the question's own wording.
- `top_k > 1`: instead of committing to the single best-scoring edge,
  the `top_k` best edges above the threshold are each extended by a
  lookahead to the end of the hop budget (`walk_hops`), keeping the
  `top_k` best edges at every depth, and the first edge of the path with
  the highest cumulative score (the sum of its edges' scores) is taken.
  The walk still advances one edge per hop, so hop and cost accounting
  are unchanged, and the lookahead is recomputed at the next hop. It
  spends encoder calls only, no LLM call. At the last hop of the budget
  there is nothing to look ahead to and the choice is the plain argmax.
- `detect_cycles`: edges into an entity the walk has stood on at an
  earlier hop (kept in `visited_entities`) are not candidates, and the
  lookahead never steps back to the entity it just left. The first
  hop's seeds are not treated as visited: on 2Wiki the gold linker
  seeds the bridge entity as well, and an earlier version that counted
  seeds as visited blocked the correct first hop into it (2Wiki EM fell
  from 0.504 to 0.333; those runs are superseded).
"""

from __future__ import annotations

import networkx as nx
import numpy as np

from agents.router import TARGET_HOPS_C
from agents.state import AgentState
from retrieval.embed import encode

DEAD_END_SIMILARITY_THRESHOLD = 0.45
DEFAULT_THRESHOLD_DECAY = 0.05

def verbalize_triple(subject_name: str, relation: str, object_name: str) -> str:
    """Render a (subject, relation, object) triple as a short natural-language sentence.

    Template-based and cheap: no LLM call. The result only needs to be
    good enough for the shared sentence encoder to judge its relevance
    to the question, not to read fluently — 2Wiki's relation strings
    (`father`, `employer`, `country of citizenship`, ...) are already
    close enough to natural English for this generic template to work
    across all of them.
    """
    return f"{subject_name}'s {relation} is {object_name}."


def _normalize_title(text: str) -> str:
    return " ".join(text.lower().replace("_", " ").split())


def make_graph_traverse_node(
    graph: nx.MultiDiGraph,
    condition_on_path: bool = False,
    passages=None,
    excluded_edges: frozenset = frozenset(),
    dead_end_threshold: float = DEAD_END_SIMILARITY_THRESHOLD,
    dynamic_threshold: bool = False,
    threshold_decay: float = DEFAULT_THRESHOLD_DECAY,
    top_k: int = 1,
    walk_hops: int = TARGET_HOPS_C,
    detect_cycles: bool = False,
):
    """Build a Graph-Traverse node bound to the dense knowledge graph.

    Like Vector-Retrieve's `PassageIndex`, the graph is built once
    (shared across every question in a run, unlike the per-question
    passage index) and closed over rather than threaded through state.

    `condition_on_path` scores hops after the first against the question
    followed by the edges already taken (see "Path conditioning" above).

    `passages`, if given, are the question's own passages: when an edge
    is taken, any of them whose title names the edge's subject or object
    (or, for an extracted graph, the passage the edge was extracted from)
    is added to the context alongside the verbalized edge, so the
    generator sees the fact in its source sentence rather than only as a
    templated triple. Only the question's own corpus is used, the same
    passages Systems A and B retrieve from.

    `excluded_edges`, a set of (subject, relation, object) keys, are
    removed from the candidates before scoring (see
    `data.kg_2wiki.OwnOnlyEdgeMask`).

    `dead_end_threshold` defaults to the value used in every reported
    configuration and is exposed only for a sensitivity sweep.

    `dynamic_threshold` and `threshold_decay`, `top_k` and `walk_hops`
    (the hop budget the lookahead plans to), and `detect_cycles` are the
    opt-in refinements described in the module docstring. At their
    defaults the node behaves exactly as before they existed.
    """
    by_title = {}
    for passage in passages or []:
        by_title.setdefault(_normalize_title(passage.title), passage.text)

    def threshold_at(position: int) -> float:
        """The dead-end threshold for the `position`-th edge of the walk path (1-based)."""
        if not dynamic_threshold:
            return dead_end_threshold
        return dead_end_threshold - threshold_decay * (position - 1)

    def candidates_from(entities, visited) -> list[tuple[str, str]]:
        candidates = []  # (object_qid, verbalized_text)
        for entity in entities:
            if entity not in graph:
                continue
            for _subject, obj_qid, data in graph.out_edges(entity, data=True):
                if excluded_edges and (entity, data["relation"], obj_qid) in excluded_edges:
                    continue
                if obj_qid in visited:
                    continue
                text = verbalize_triple(graph.nodes[entity]["name"], data["relation"], graph.nodes[obj_qid]["name"])
                candidates.append((obj_qid, text))
        return candidates

    def score(question: str, texts: list[str], path: list[str]) -> np.ndarray:
        candidate_embeddings = encode(texts)
        query = question
        if condition_on_path and path:
            query = query + " " + " ".join(path)
        question_embedding = encode([query])[0]
        return candidate_embeddings @ question_embedding  # both L2-normalized: inner product = cosine similarity

    def best_continuation(question: str, entity: str, path: list[str], visited: set, depth: int) -> float:
        """Highest cumulative score of up to `depth` further edges from `entity`, keeping the `top_k` best per step."""
        if depth == 0:
            return 0.0
        candidates = candidates_from([entity], visited)
        if not candidates:
            return 0.0
        scores = score(question, [text for _, text in candidates], path)
        threshold = threshold_at(len(path) + 1)
        best = 0.0
        for index in np.argsort(-scores, kind="stable")[:top_k]:
            if scores[index] < threshold:
                break
            obj_qid, text = candidates[index]
            onward = visited | {entity, obj_qid} if detect_cycles else visited
            best = max(best, float(scores[index]) + best_continuation(question, obj_qid, path + [text], onward, depth - 1))
        return best

    def graph_traverse_node(state: AgentState) -> dict:
        # Only entities the walk has stood on during earlier hops count as
        # visited, not the seeds of the first hop: on 2Wiki the gold
        # linker seeds the bridge entity too (see entity_linker.py), and
        # treating it as visited would block the correct first hop into it.
        visited = set(state.get("visited_entities", ())) if detect_cycles else set()
        candidates = candidates_from(state["entity_frontier"], visited)

        if not candidates:
            # No frontier entity has any outgoing edge at all.
            return {"hop_count": 1, "made_progress": False, "dead_ends": 1,
                    "last_action": "traverse", "last_evidence_score": 0.0}

        texts = [text for _, text in candidates]
        path = state.get("walk_path") or []
        scores = score(state["question"], texts, path)

        best_index = int(np.argmax(scores))
        best_score = float(scores[best_index])
        threshold = threshold_at(len(path) + 1)

        lookahead = walk_hops - state["hop_count"] - 1
        if top_k > 1 and lookahead > 0 and best_score >= threshold:
            totals = {}
            for index in np.argsort(-scores, kind="stable")[:top_k]:
                if scores[index] < threshold:
                    break
                obj_qid, text = candidates[index]
                onward = visited | set(state["entity_frontier"]) | {obj_qid} if detect_cycles else visited
                totals[int(index)] = float(scores[index]) + best_continuation(
                    state["question"], obj_qid, path + [text], onward, lookahead)
            # Ties go to the higher-scoring first edge, the order `totals` was filled in.
            best_index = max(totals, key=totals.get)
            best_score = float(scores[best_index])

        if best_score < threshold:
            # Every candidate looks unrelated to the question — a real
            # search was performed, it just found nothing worth acting
            # on, so this is reported as a dead end rather than
            # committing to a low-confidence guess.
            return {"hop_count": 1, "made_progress": False, "dead_ends": 1,
                    "last_action": "traverse", "last_evidence_score": best_score}

        best_object_qid, best_text = candidates[best_index]
        context = [best_text]
        if by_title:
            subject = next(e for e in state["entity_frontier"]
                           if e in graph and graph.has_edge(e, best_object_qid))
            titles = {_normalize_title(str(graph.nodes[n].get("name", n))) for n in (subject, best_object_qid)}
            for data in graph.get_edge_data(subject, best_object_qid).values():
                titles.update(_normalize_title(t) for t in data.get("sources", []))
            seen = set(state["accumulated_context"])
            context += [by_title[t] for t in sorted(titles) if t in by_title and by_title[t] not in seen]
        return {
            "accumulated_context": context,
            "walk_path": [best_text],
            "entity_frontier": {best_object_qid},
            "visited_entities": set(state["entity_frontier"]) | {best_object_qid},
            "hop_count": 1,
            "made_progress": True,
            "graph_hops": 1,
            "last_action": "traverse",
            "last_evidence_score": best_score,
        }

    return graph_traverse_node
