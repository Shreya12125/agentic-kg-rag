"""
Entity linking without gold entity IDs.

`agents/nodes/entity_linker.py` seeds System C's frontier from the gold
Wikidata IDs that 2WikiMultiHopQA ships. HotpotQA ships no such IDs, so
running System C on it requires resolving each mention in the question
to a graph node from the question text alone. This module does that in
two stages, using only the graph and the shared sentence encoder:

1. **Candidate generation.** Each entity mention spaCy detects in the
   question is matched against every node label in the graph by fuzzy
   string similarity (`rapidfuzz`'s `token_sort_ratio` on lowercased
   labels, which tolerates word-order and punctuation differences such
   as "Ed Wood (film)" vs. "Ed Wood film"). Labels scoring at least
   `MIN_FUZZY_SCORE` are kept, up to `MAX_CANDIDATES` per mention.
2. **Disambiguation.** Each candidate is described by its own known
   triples, verbalized with the same template Graph-Traverse uses, and
   the candidate whose description is most similar to the question
   (cosine similarity under the shared encoder) is selected. Distinct
   entities sharing a name, such as two people called "John Smith",
   are thereby told apart by what the graph knows about each, not by
   any annotation.

Mention detection
-----------------
spaCy's small English NER model, used alone, mis-segments the title-
like names these datasets are built from: it fuses the two films of a
comparison question into one span ("The Fighting Demon or Blood Of The
Losers"), truncates long personal names ("Ieuan Ab" for "Ieuan Ab Owain
Glyndŵr"), and keeps possessives ("Frederick Of Liege's"). The default
`mentions="extended"` mode therefore pools spaCy's entities with
maximal runs of capitalized tokens (allowing lowercase connectors such
as "of", "de", "von" inside a run), drops value-type entities (dates,
numbers), then splits every span on " or ",
strips possessive endings, and drops spans contained in a longer one.
`mentions="ner"` keeps spaCy's spans unmodified, for comparison.

One entity is linked per mention, so the frontier holds at most as many
entities as the question has detected mentions. A mention with no
candidate above the fuzzy threshold links to nothing; a question with
no linked mention seeds an empty frontier, which System C's router
treats exactly as it treats an unlinkable question under the gold
linker: it falls back to Vector-Retrieve.

Linking spends no LLM call: candidate generation is string matching and
disambiguation is embedding similarity, so substituting this linker for
the gold one leaves System C's cost accounting unchanged.
"""

from __future__ import annotations

import re

import networkx as nx
import numpy as np
from rapidfuzz import fuzz, process, utils

from agents.nodes.entity_linker import _get_nlp, detect_entity_mentions
from agents.nodes.graph_traverse import verbalize_triple
from retrieval.embed import encode

MIN_FUZZY_SCORE = 85
MAX_CANDIDATES = 10
MAX_DESCRIPTION_TRIPLES = 15

# "and" is deliberately not a connector: comparison questions join their
# two entities with it ("Were Scott Derrickson and Ed Wood ...").
_CONNECTORS = {"of", "the", "de", "von", "van", "der", "den", "la", "le", "du", "da", "del", "di", "y", "al", "bin", "ibn"}
# Value-like entity types name no graph entity a walk could start from.
_VALUE_LABELS = {"DATE", "TIME", "CARDINAL", "ORDINAL", "QUANTITY", "PERCENT", "MONEY"}
_QUESTION_WORDS = {"who", "whom", "whose", "what", "which", "when", "where", "why", "how", "is", "are", "was",
                   "were", "did", "do", "does", "has", "have", "had", "can", "in", "on", "at", "for"}
_POSSESSIVE = re.compile(r"(?:'s|’s|'|’)$")


def _capitalized_runs(doc) -> list[str]:
    """Maximal runs of capitalized tokens, with lowercase connectors allowed inside a run."""
    runs, current = [], []

    def close():
        while current and current[-1].text.lower() in _CONNECTORS:
            current.pop()
        if current:
            runs.append(doc[current[0].i: current[-1].i + 1].text)
        current.clear()

    for token in doc:
        text = token.text
        starts_upper = text[:1].isupper() or text[:1].isdigit()
        if token.i == 0 and text.lower() in _QUESTION_WORDS:
            continue
        if starts_upper or (text in "()–-.,'’" and current) or (current and text.lower() in _CONNECTORS):
            if text == "," :
                close()
                continue
            current.append(token)
        else:
            close()
    close()
    return runs


def extract_mentions(question: str, mode: str = "extended") -> list[str]:
    """Entity mentions in `question`; see the module docstring for the two modes."""
    if mode == "ner":
        return detect_entity_mentions(question)
    doc = _get_nlp()(question)
    spans = [ent.text for ent in doc.ents if ent.label_ not in _VALUE_LABELS] + _capitalized_runs(doc)
    pieces = []
    for span in spans:
        for piece in re.split(r"\s+or\s+", span):
            piece = _POSSESSIVE.sub("", piece.strip(" ?,.\"")).strip()
            if len(piece) > 1 and piece.lower() not in _QUESTION_WORDS:
                pieces.append(piece)
    unique = list(dict.fromkeys(pieces))
    return [m for m in unique if not any(m != other and m.lower() in other.lower() for other in unique)]


class GraphEntityLinker:
    """Links question mentions to nodes of one knowledge graph."""

    def __init__(self, graph: nx.MultiDiGraph, mentions: str = "extended"):
        self.graph = graph
        self.mentions = mentions
        self._nodes = list(graph.nodes)
        # Lowercased, punctuation stripped, whitespace collapsed, so that
        # matching is insensitive to case and to commas, parentheses, etc.
        self._labels = [utils.default_process(str(graph.nodes[n].get("name", n))) for n in self._nodes]
        self._description_cache: dict[str, np.ndarray] = {}

    def candidates(self, mention: str) -> list[tuple[str, float]]:
        """Graph nodes whose label fuzzily matches `mention`, best first, as (node, score)."""
        matches = process.extract(
            utils.default_process(mention), self._labels, scorer=fuzz.token_sort_ratio,
            score_cutoff=MIN_FUZZY_SCORE, limit=MAX_CANDIDATES,
        )
        return [(self._nodes[index], score) for _label, score, index in matches]

    def description(self, node: str) -> str:
        """A node's own known triples, verbalized: outgoing edges first, then incoming."""
        g = self.graph
        name = lambda n: str(g.nodes[n].get("name", n))
        sentences = [verbalize_triple(name(node), d["relation"], name(v)) for _, v, d in g.out_edges(node, data=True)]
        sentences += [verbalize_triple(name(u), d["relation"], name(node)) for u, _, d in g.in_edges(node, data=True)]
        return " ".join(sentences[:MAX_DESCRIPTION_TRIPLES]) or name(node)

    def _description_embedding(self, node: str) -> np.ndarray:
        if node not in self._description_cache:
            self._description_cache[node] = encode([self.description(node)])[0]
        return self._description_cache[node]

    def link_mention(self, mention: str, question_embedding: np.ndarray) -> str | None:
        candidates = self.candidates(mention)
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0][0]
        scores = [float(self._description_embedding(node) @ question_embedding) for node, _ in candidates]
        return candidates[int(np.argmax(scores))][0]

    def __call__(self, example) -> set[str]:
        """Linker interface used by System C: seed entities for one `Example`."""
        return self.link(example.question)

    def link(self, question: str) -> set[str]:
        """Resolve every detected mention in `question` to at most one graph node."""
        mentions = extract_mentions(question, self.mentions)
        if not mentions:
            return set()
        question_embedding = encode([question])[0]
        linked = (self.link_mention(m, question_embedding) for m in mentions)
        return {node for node in linked if node is not None}
