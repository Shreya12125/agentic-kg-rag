"""
System C: the full agentic system.

All three actions the project compares are reachable here: Vector-
Retrieve, Graph-Traverse, and Generate, chosen between at each step by
`route_system_c`. Whatever advantage this system shows over System B
is attributable to the knowledge graph specifically, since B has every
other piece of this design (the shared state, the budget, the same
Generate step) except Graph-Traverse itself.

The dense knowledge graph (see data/kg_2wiki.py) is expensive to build
and shared across every question in a run, unlike a question's
`PassageIndex`, so it is built once by the caller and passed in rather
than constructed inside `run_system_c`.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
from langgraph.graph import END, START, StateGraph

from agents.nodes.entity_linker import make_entity_linker_node
from agents.nodes.generate import generate_node
from agents.nodes.graph_traverse import (
    DEAD_END_SIMILARITY_THRESHOLD,
    DEFAULT_THRESHOLD_DECAY,
    make_graph_traverse_node,
)
from agents.nodes.vector_retrieve import DEFAULT_TOP_K, make_vector_retrieve_node
from agents.router import TARGET_HOPS_C, make_adaptive_route_system_c, make_route_system_c
from agents.state import AgentState, initial_state
from data.load_2wiki import Example
from retrieval.faiss_index import PassageIndex

# See agents/router.py for why these are set to 4 and 3: the router's
# own TARGET_HOPS_C (2) reaches Generate on its own under normal
# operation, so max_hops acts as a backstop, and max_calls is nominal
# since Generate is the only call-spending node and runs at most once.
DEFAULT_MAX_HOPS = 4
DEFAULT_MAX_CALLS = 3


@dataclass
class SystemResult:
    qid: str
    predicted_answer: str
    llm_calls: int
    total_tokens: int
    latency_seconds: float
    truncated: bool
    hops_used: int
    graph_hops: int
    dead_ends: int


def build_system_c_graph(
    passage_index: PassageIndex,
    knowledge_graph: nx.MultiDiGraph,
    example: Example,
    k: int = DEFAULT_TOP_K,
    target_hops: int = TARGET_HOPS_C,
    allow_traverse: bool = True,
    linker=None,
    adaptive_threshold: float | None = None,
    condition_on_path: bool = False,
    attach_sources: bool = False,
    excluded_edges: frozenset = frozenset(),
    dead_end_threshold: float = DEAD_END_SIMILARITY_THRESHOLD,
    dynamic_threshold: bool = False,
    threshold_decay: float = DEFAULT_THRESHOLD_DECAY,
    path_top_k: int = 1,
    detect_cycles: bool = False,
):
    if adaptive_threshold is None:
        route_system_c = make_route_system_c(target_hops, allow_traverse=allow_traverse)
    else:
        route_system_c = make_adaptive_route_system_c(
            adaptive_threshold, max_hops=DEFAULT_MAX_HOPS, allow_traverse=allow_traverse)
    graph = StateGraph(AgentState)
    if linker is None:
        graph.add_node("link_entities", make_entity_linker_node(example))
    else:
        graph.add_node("link_entities", lambda state: {"entity_frontier": linker(example)})
    graph.add_node("retrieve", make_vector_retrieve_node(passage_index, k=k))
    graph.add_node("traverse", make_graph_traverse_node(
        knowledge_graph, condition_on_path=condition_on_path,
        passages=example.passages if attach_sources else None, excluded_edges=excluded_edges,
        dead_end_threshold=dead_end_threshold, dynamic_threshold=dynamic_threshold,
        threshold_decay=threshold_decay, top_k=path_top_k,
        walk_hops=target_hops if adaptive_threshold is None else DEFAULT_MAX_HOPS,
        detect_cycles=detect_cycles))
    graph.add_node("generate", generate_node)

    # Entity linking spends no hop and no call, and hop_count/call_count
    # are both zero before it runs, so the budget can never already be
    # exhausted at this point — an unconditional edge into it is
    # simpler than a conditional one that could only ever take one path.
    graph.add_edge(START, "link_entities")

    destinations = {"retrieve": "retrieve", "traverse": "traverse", "generate": "generate"}
    graph.add_conditional_edges("link_entities", route_system_c, destinations)
    graph.add_conditional_edges("retrieve", route_system_c, destinations)
    graph.add_conditional_edges("traverse", route_system_c, destinations)
    graph.add_edge("generate", END)

    return graph.compile()


def run_system_c(
    example: Example,
    knowledge_graph: nx.MultiDiGraph,
    max_hops: int = DEFAULT_MAX_HOPS,
    max_calls: int = DEFAULT_MAX_CALLS,
    k: int = DEFAULT_TOP_K,
    target_hops: int = TARGET_HOPS_C,
    allow_traverse: bool = True,
    linker=None,
    adaptive_threshold: float | None = None,
    condition_on_path: bool = False,
    attach_sources: bool = False,
    edge_mask=None,
    dead_end_threshold: float = DEAD_END_SIMILARITY_THRESHOLD,
    dynamic_threshold: bool = False,
    threshold_decay: float = DEFAULT_THRESHOLD_DECAY,
    path_top_k: int = 1,
    detect_cycles: bool = False,
) -> SystemResult:
    """Answer one question with System C.

    `k` (passages per Vector-Retrieve hop) and `target_hops` (total hops
    before the router chooses Generate) default to the values used in
    the main comparison and are exposed for the budget ablation. Since
    Graph-Traverse adds one verbalized triple per hop regardless of
    `k`, `k` only affects walks that fall back to Vector-Retrieve.
    `allow_traverse=False` makes Graph-Traverse unreachable (see
    `agents.router.make_route_system_c`) for the with/without-graph
    ablation.

    `linker`, if given, replaces the default gold-ID entity linker: a
    callable from the `Example` to the set of seed entity IDs. Two are
    used: `agents.nodes.entity_linker.link_question_entities` (gold IDs
    restricted to the entities the question names) and an
    `agents.nodes.learned_linker.GraphEntityLinker` over the same
    `knowledge_graph`, which resolves mentions from the question text
    alone and is required on datasets without gold entity IDs.

    `adaptive_threshold`, if given, replaces the fixed hop target with
    adaptive stopping (`agents.router.make_adaptive_route_system_c`),
    capped at `max_hops` hops.

    `condition_on_path` and `attach_sources` enable path-conditioned
    edge scoring and source-passage context in Graph-Traverse (see
    `agents.nodes.graph_traverse.make_graph_traverse_node`).

    `edge_mask`, if given, is a callable from the `Example` to a set of
    edge keys hidden from Graph-Traverse for that question (see
    `data.kg_2wiki.OwnOnlyEdgeMask`); the graph itself is not modified.

    `dynamic_threshold`, `threshold_decay`, `path_top_k` (Graph-
    Traverse's `top_k`, named apart from the retrieval depth `k`), and
    `detect_cycles` are the opt-in walk refinements of
    `agents.nodes.graph_traverse`; the lookahead plans to `target_hops`,
    or to `max_hops` under adaptive stopping.

    `knowledge_graph` must be supplied by the caller (see
    `data.kg_2wiki.load_dense_graph`) rather than built here, since it
    is shared across every question in an evaluation run. To pass this
    system to `eval.harness.run_harness`, which expects a one-argument
    callable, bind it first: `functools.partial(run_system_c,
    knowledge_graph=graph)`.
    """
    index = PassageIndex(example.passages)
    compiled = build_system_c_graph(
        index, knowledge_graph, example, k=k, target_hops=target_hops, allow_traverse=allow_traverse,
        linker=linker, adaptive_threshold=adaptive_threshold,
        condition_on_path=condition_on_path, attach_sources=attach_sources,
        excluded_edges=edge_mask(example) if edge_mask is not None else frozenset(),
        dead_end_threshold=dead_end_threshold, dynamic_threshold=dynamic_threshold,
        threshold_decay=threshold_decay, path_top_k=path_top_k, detect_cycles=detect_cycles,
    )

    state = initial_state(example.question, max_hops=max_hops, max_calls=max_calls)
    result = compiled.invoke(state)

    return SystemResult(
        qid=example.qid,
        predicted_answer=result["answer"],
        llm_calls=result["call_count"],
        total_tokens=result["total_tokens"],
        latency_seconds=result["total_latency_seconds"],
        truncated=result["truncated"],
        hops_used=result["hop_count"],
        graph_hops=result["graph_hops"],
        dead_ends=result["dead_ends"],
    )


if __name__ == "__main__":
    from data.kg_2wiki import load_dense_graph
    from data.load_2wiki import load_2wiki

    print("Loading dense knowledge graph (dev + train)...")
    knowledge_graph = load_dense_graph()

    examples = load_2wiki(n=5, seed=0)
    for example in examples:
        result = run_system_c(example, knowledge_graph)
        print(f"question: {example.question}")
        print(f"gold: {example.answer!r}  predicted: {result.predicted_answer!r}")
        print(
            f"llm_calls={result.llm_calls} total_tokens={result.total_tokens} "
            f"latency={result.latency_seconds:.2f}s"
        )
        print()
