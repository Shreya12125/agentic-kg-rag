"""
Non-LLM routing heuristics for Systems B and C.

Built as a heuristic rather than an LLM call, per the project's cost-
accounting design: if the router itself required a model call, every
hop would cost two calls instead of one, and the accuracy-cost
comparison between systems would be measuring routing overhead as much
as retrieval strategy.

Each router function folds in the Budget Check itself rather than
treating it as a separate graph node. A LangGraph conditional edge is
already "the check that runs before every routing decision" the
project's design calls for — composing `budget_exhausted` with the
routing heuristic achieves that directly, without an extra node that
would have no state of its own to transform.

Each router is produced by a factory parameterized on its hop target
(`make_route_system_b`, `make_route_system_c`), so that the target can
be varied per run in a budget ablation without mutating module-level
state. `route_system_b` and `route_system_c` are the routers at the
default targets, used for the main comparison.
"""

from __future__ import annotations

from typing import Literal

from agents.budget import budget_exhausted
from agents.state import AgentState

# Across the full dataset, roughly three-quarters of questions resolve
# via a gold reasoning path of exactly two triples (the remainder,
# mostly comparison-type questions, chain through more). Two retrieval
# rounds is therefore a reasonable "context probably looks sufficient"
# default for System B's router rather than an arbitrary constant — it
# is a fixed heuristic, not one adapted to a given question's apparent
# difficulty. Its sensitivity is measured by the hop-budget sweep in
# eval/ablations.py.
TARGET_RETRIEVALS_B = 2


def make_route_system_b(target_retrievals: int = TARGET_RETRIEVALS_B):
    """Build System B's two-way router: retrieve up to `target_retrievals` times, then generate.

    Graph-Traverse is not a reachable action here — this is what makes
    System B the scientific control for isolating whether iteration
    alone (as opposed to the knowledge graph specifically) improves on
    System A.
    """

    def route_system_b(state: AgentState) -> Literal["retrieve", "generate"]:
        if budget_exhausted(state):
            return "generate"
        if state["hop_count"] < target_retrievals:
            return "retrieve"
        return "generate"

    return route_system_b


route_system_b = make_route_system_b()


# Same rationale as TARGET_RETRIEVALS_B: two hops covers most gold
# reasoning paths in this dataset. System C counts any hop toward this
# total regardless of action (a Vector-Retrieve hop and a Graph-Traverse
# hop count the same), so this is a total-hops budget, not a per-action one.
TARGET_HOPS_C = 2


def make_route_system_c(target_hops: int = TARGET_HOPS_C, allow_traverse: bool = True):
    """Build System C's three-way router, generating once `target_hops` hops have been taken.

    Graph-Traverse is preferred over Vector-Retrieve whenever there is
    a frontier to walk from and the previous hop (if the previous hop
    was a traversal) made progress. `made_progress` is what prevents
    the router from retrying a frontier Graph-Traverse has already
    reported as a dead end: since neither the frontier nor
    `made_progress` changes on a dead-end hop, retrying it would only
    reproduce the same dead end, so once it goes false the router
    falls back to Vector-Retrieve for the remainder of the walk (or
    until Vector-Retrieve's own gathered context is judged sufficient).

    With `allow_traverse=False`, Graph-Traverse is never selected and
    every hop is a Vector-Retrieve, while entity linking still runs
    first. This is the ablation that isolates the knowledge graph's own
    contribution at a matched hop budget: everything else about System
    C's walk is held fixed and only access to the graph is removed.
    """

    def route_system_c(state: AgentState) -> Literal["retrieve", "traverse", "generate"]:
        if budget_exhausted(state):
            return "generate"
        if state["hop_count"] >= target_hops:
            return "generate"
        if allow_traverse and state["entity_frontier"] and state["made_progress"]:
            return "traverse"
        return "retrieve"

    return route_system_c


route_system_c = make_route_system_c()


def make_adaptive_route_system_b(threshold: float, max_retrievals: int = 4):
    """System B with adaptive stopping instead of a fixed number of rounds.

    Retrieves at least once, then keeps retrieving while the latest
    round's best new passage is relevant to the question (cosine
    similarity at least `threshold`), up to `max_retrievals` rounds. A
    round whose best new passage falls below the threshold signals that
    the remaining corpus is mostly distractors, so further rounds would
    add noise rather than the next fact; the walk then answers.

    The decision uses only similarities already computed by retrieval,
    so stopping adds no LLM call and the system's cost stays one call
    per question, as for the fixed-budget routers.
    """

    def route(state: AgentState) -> Literal["retrieve", "generate"]:
        if budget_exhausted(state) or state["hop_count"] >= max_retrievals:
            return "generate"
        if state["hop_count"] == 0 or state["last_evidence_score"] >= threshold:
            return "retrieve"
        return "generate"

    return route


def make_adaptive_route_system_c(threshold: float, max_hops: int = 4, allow_traverse: bool = True):
    """System C with adaptive stopping instead of a fixed hop target.

    The walk keeps traversing while Graph-Traverse advances (its own
    dead-end threshold already rejects frontiers with no relevant edge),
    and falls back to Vector-Retrieve when it cannot. After a retrieval
    hop it applies the same rule as adaptive System B: continue only if
    that round's best new passage scores at least `threshold` against
    the question. The cap is `max_hops` total hops. Like System B's
    adaptive router, it spends no LLM call.
    """

    def route(state: AgentState) -> Literal["retrieve", "traverse", "generate"]:
        if budget_exhausted(state) or state["hop_count"] >= max_hops:
            return "generate"
        if allow_traverse and state["entity_frontier"] and state["made_progress"]:
            return "traverse"
        if state["last_action"] == "retrieve" and state["last_evidence_score"] < threshold:
            return "generate"
        return "retrieve"

    return route
