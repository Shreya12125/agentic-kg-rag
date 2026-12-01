"""
Vector-Retrieve node for Systems B and C.

Unlike System A, which retrieves once against the raw question, this
node may run several times over the course of a walk, each time
against a reformulated query built from what has been gathered so far.
It is built as a factory (`make_vector_retrieve_node`) rather than a
bare function because it needs a `PassageIndex` bound to one question's
ten-passage corpus, and that index is constructed once per question
before the graph runs — the same index System A builds — rather than
carried through the shared state schema, which otherwise has no reason
to know about passages at all.
"""

from __future__ import annotations

from agents.state import AgentState
from retrieval.faiss_index import PassageIndex

DEFAULT_TOP_K = 3


def reformulate_query(state: AgentState, mode: str = "all", k: int = DEFAULT_TOP_K) -> str:
    """Build the search query for the next retrieval round.

    The reformulation is a plain heuristic — the original question with
    everything retrieved so far appended — rather than an LLM call.
    This is a deliberate choice, not an oversight: if reformulation
    itself spent an LLM call, System B's cost would no longer be
    comparable to System A's on Generate calls alone, and the
    comparison the two systems exist to support (does iteration alone
    help, independent of generation cost) would be confounded by
    iteration itself becoming more expensive to run.

    `mode="top1"` appends only the highest-ranked passage of the latest
    round instead of everything gathered, a variant used to test how
    much System B depends on this particular reformulation.
    """
    if not state["accumulated_context"]:
        return state["question"]
    if mode == "top1":
        context = state["accumulated_context"]
        return state["question"] + " " + context[max(len(context) - k, 0)]
    return state["question"] + " " + " ".join(state["accumulated_context"])


def make_vector_retrieve_node(passage_index: PassageIndex, k: int = DEFAULT_TOP_K, reformulation: str = "all"):
    """Build a Vector-Retrieve node bound to one question's passage index."""

    def vector_retrieve_node(state: AgentState) -> dict:
        query = reformulate_query(state, reformulation, k)
        already_seen = set(state["accumulated_context"])

        # Search the whole corpus rather than just the top k, then drop
        # passages already gathered on an earlier hop. Reformulating the
        # query by appending prior context tends to keep the same
        # top-ranked passages near the top again on a corpus this small
        # (ten passages), so without this filtering step, a second hop
        # would often just re-retrieve the first hop's results and
        # contribute nothing new — defeating the purpose of iterating.
        candidates = passage_index.search(query, k=len(passage_index))
        new_results = [r for r in candidates if r.passage.text not in already_seen][:k]

        # Relevance of the best newly gathered passage to the question
        # itself (not to the reformulated query, which by construction
        # resembles what was already retrieved). Read only by adaptive
        # stopping; a round that finds nothing new scores 0.
        new_texts = {r.passage.text for r in new_results}
        evidence_score = max(
            (r.score for r in passage_index.search(state["question"], k=len(passage_index))
             if r.passage.text in new_texts),
            default=0.0,
        )
        return {
            "accumulated_context": [r.passage.text for r in new_results],
            "hop_count": 1,
            "last_action": "retrieve",
            "last_evidence_score": evidence_score,
        }

    return vector_retrieve_node
