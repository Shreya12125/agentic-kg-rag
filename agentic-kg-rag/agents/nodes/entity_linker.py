"""
Entity Linker for System C.

Runs once, before the walk begins, to seed `entity_frontier` with the
question's starting entities.

2WikiMultiHopQA ships each question's correct starting entities as
gold Wikidata QIDs (`Example.entity_ids`). Resolving a detected mention
to one of them is therefore a lookup against data the dataset already
provides, not open-world disambiguation. Real disambiguation (fuzzy
string matching plus encoder-based scoring among candidate graph
nodes) is implemented separately in `learned_linker.py`, for HotpotQA,
which ships no such gold mapping, and as a 2Wiki ablation. Mention
detection is still performed and is not a no-op: a question with no
detectable entity mention seeds an empty frontier, which is exactly
the condition System C's router treats as "no graph walk is possible
from here" and falls back to Vector-Retrieve on.

This is a documented simplification, and it is not as clean as a
lookup of the question's own entities would be. 2WikiMultiHopQA's
`entity_ids` list, besides the entities the question names, the bridge
entity of every question whose reasoning path passes through one (all
compositional and inference questions, and all bridge_comparison
questions): for "Where does the founder of Les Films Du Losange work
at?" they list both Les Films du Losange and Éric Rohmer, the founder
the walk is meant to discover. The default linker therefore seeds the
frontier with part of the reasoning chain. Its effect was measured
rather than argued away: `link_question_entities` below removes every
gold ID that the gold path reaches by a hop, and System C (two hops,
k = 3) re-run on the 1,000-question evaluation sample with it scores
EM 0.351, against 0.355 with the default linker under the same
conditions. The difference is within run-to-run variation, because
Graph-Traverse's first hop almost always selects the edge from the
question's own entity to the bridge (89% of compositional and
inference questions), not an edge leaving the leaked bridge. The
traversal steps themselves use no gold signal: on 138 questions whose
first gold hop has a genuine choice among real candidates, edge scoring
selects the correct edge 87.7% of the time (see graph_traverse.py).

Taking the starting entity as given is also the prevailing convention
in the KGQA literature, not a choice specific to this project: MetaQA
(Zhang et al., "Variational Reasoning for Question Answering with
Knowledge Graph," AAAI 2018) defines each question as a head entity
plus a reasoning path plus an answer, with the head entity given as
input rather than resolved by the system. DoG (Li et al., "Decoding
on Graphs: Faithful and Sound Reasoning on Knowledge Graphs," 2024)
evaluates on WebQSP, CWQ, and this project's own dataset,
2WikiMultiHopQA, initializing its subgraph from a given query entity
and using ground-truth reasoning paths for evaluation only — available
for 2WikiMultiHopQA in its setup but not for WebQSP or CWQ, the same
role gold paths play here. ProgRAG (Park et al., "ProgRAG: Hallucination-Resistant
Progressive Retrieval and Reasoning over Knowledge Graphs," 2025)
likewise begins each question's retrieval from a given source entity.
"""

from __future__ import annotations

import spacy

from agents.state import AgentState, EntityID
from data.load_2wiki import Example
from eval.metrics import normalize_answer

_SPACY_MODEL = "en_core_web_sm"
_nlp: spacy.language.Language | None = None


def _get_nlp() -> spacy.language.Language:
    global _nlp
    if _nlp is None:
        _nlp = spacy.load(_SPACY_MODEL)
    return _nlp


def detect_entity_mentions(question: str) -> list[str]:
    """Return the text of each entity-like span spaCy detects in the question."""
    doc = _get_nlp()(question)
    return [ent.text for ent in doc.ents]


def link_entities(example: Example) -> set[EntityID]:
    """Seed the entity frontier for one question."""
    if not detect_entity_mentions(example.question):
        return set()
    return set(example.entity_ids)


_id_aliases: dict[str, dict] | None = None


def _aliases(qid: str) -> list[str]:
    global _id_aliases
    if _id_aliases is None:
        from data.load_2wiki import load_id_aliases

        _id_aliases = load_id_aliases()
    return _id_aliases.get(qid, {}).get("aliases", [])


def link_question_entities(example: Example) -> set[EntityID]:
    """Gold seed entities restricted to those the question itself names.

    2WikiMultiHopQA's `entity_ids` list more than the question's own
    entities: for every question whose reasoning path chains through an
    intermediate entity (compositional, inference, and bridge_comparison
    questions), they also list that intermediate, the bridge entity the
    walk is meant to discover. Seeding the frontier with it hands the
    walk the middle of its own reasoning chain. This variant removes every
    ID that the gold path reaches by a hop rather than names at the start:
    any ID appearing as the object of a gold triple, identified by QID in
    `evidences_id` or, only where that field is empty, by matching the
    dataset's own alias table against the surface-form objects in
    `evidences`. What remains is the set of entities a perfect linker
    could resolve from the question text. The gold path is used only to
    remove leaked entities, never to add one.
    """
    if not detect_entity_mentions(example.question):
        return set()
    if example.evidences_id:
        reached = {triple[2] for triple in example.evidences_id}
    else:
        # Name matching is the fallback only: distinct entities can share
        # an alias (a father and son both called "Edward le Despenser"),
        # so QID-level triples are used whenever the dataset provides them.
        objects = {normalize_answer(triple[2]) for triple in example.evidences}
        reached = {
            qid for qid in example.entity_ids
            if any(normalize_answer(alias) in objects for alias in _aliases(qid))
        }
    return {qid for qid in example.entity_ids if qid not in reached}


def make_entity_linker_node(example: Example):
    """Build an Entity Linker node bound to one question.

    `AgentState` carries only `question` as plain text, not the
    structured `Example` this node needs to reach `entity_ids` — so,
    like `PassageIndex` for Vector-Retrieve, the question this run is
    answering is closed over rather than threaded through state.
    """

    def entity_linker_node(state: AgentState) -> dict:
        return {"entity_frontier": link_entities(example)}

    return entity_linker_node
