"""
Worked example and failure cases for the thesis, with real traversal traces.

Each walk is replayed offline with the same nodes and router as System C,
with only the final generation step replaced by a stub that records the
context, so no LLM call is made. The answers shown are the ones stored in
the result files of the actual runs. The candidate edges and scores printed
at each traversal step are recomputed with the same template and encoder,
and the script asserts that the replayed walk selects the same edges the
traversal node selected.

Selection rule (fixed in code, not chosen by reading outcomes one by one):
- worked example: the first compositional question of the evaluation sample
  (sample order) for which bare-question C dead-ends at the second graph hop
  and PC-C advances to the correct second edge;
- failure cases: for each pattern below, the first question in sample order
  that matches it.

    python -m scripts.make_examples
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import agents.graphs.system_c as sc
from agents.nodes.graph_traverse import DEAD_END_SIMILARITY_THRESHOLD, verbalize_triple
from data.kg_2wiki import load_dense_graph
from data.load_2wiki import load_2wiki
from data.load_hotpotqa import load_hotpotqa
from retrieval.embed import encode
from retrieval.faiss_index import PassageIndex
from scripts.thesis_data import load

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "thesis" / "generated" / "tables"
TRACE: list = []
_orig_traverse = sc.make_graph_traverse_node


def _traced_traverse(graph, condition_on_path=False, passages=None, **kw):
    node = _orig_traverse(graph, condition_on_path=condition_on_path, passages=passages, **kw)

    def wrapped(state):
        cands = []
        for ent in state["entity_frontier"]:
            if ent in graph:
                for _, obj, data in graph.out_edges(ent, data=True):
                    cands.append(verbalize_triple(graph.nodes[ent]["name"], data["relation"], graph.nodes[obj]["name"]))
        query = state["question"]
        if condition_on_path and state.get("walk_path"):
            query = query + " " + " ".join(state["walk_path"])
        scored = []
        if cands:
            sc_ = encode(cands) @ encode([query])[0]
            scored = sorted(zip(cands, map(float, sc_)), key=lambda x: -x[1])
        out = node(state)
        chosen = out.get("walk_path", [None])[0] if out.get("walk_path") else None
        if scored and chosen is not None:
            assert chosen == scored[0][0], (chosen, scored[0])
        TRACE.append({"action": "traverse", "query_has_path": query != state["question"], "candidates": scored[:4],
                      "n_candidates": len(scored), "advanced": bool(out.get("made_progress")), "chosen": chosen})
        return out
    return wrapped


def _stub_generate(state):
    TRACE.append({"action": "generate", "context": list(state["accumulated_context"])})
    return {"answer": "", "call_count": 1, "total_tokens": 0, "total_latency_seconds": 0.0, "truncated": False}


sc.make_graph_traverse_node = _traced_traverse
sc.generate_node = _stub_generate


def replay(example, graph, condition: bool) -> list:
    TRACE.clear()
    sc.run_system_c(example, graph, condition_on_path=condition)
    return list(TRACE)


def tex(s: str) -> str:
    return (s.replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%").replace("$", "\\$").replace("#", "\\#")
            .replace("_", "\\_").replace("{", "\\{").replace("}", "\\}").replace("~", "\\textasciitilde{}").replace("^", "\\^{}"))


def trace_rows(tr: list) -> list[str]:
    rows, hop = [], 0
    for step in tr:
        if step["action"] != "traverse":
            continue
        hop += 1
        q = "question + path" if step["query_has_path"] else "question"
        if not step["candidates"]:
            rows.append(rf"{hop} & {q} & \multicolumn{{2}}{{l}}{{no outgoing edge}} & dead end \\")
            continue
        for i, (c, s) in enumerate(step["candidates"][:3]):
            dec = ("advance" if step["advanced"] else f"dead end ($<{DEAD_END_SIMILARITY_THRESHOLD}$)") if i == 0 else ""
            rows.append(rf"{hop if i == 0 else ''} & {q if i == 0 else ''} & {tex(c)} & {s:.3f} & {dec} \\")
        if step["n_candidates"] > 3:
            rows.append(" & & \\textit{\\ldots{} " + str(step["n_candidates"] - 3) + " more} & & \\\\")
    return rows


def answers(qid: str, ds: str = "2w") -> dict:
    cfgs = ("A", "B", "C", "PCC", "Ctrain", "PCCtrain") if ds == "2w" else ("A", "B", "C", "PCC")
    return {c: str(load(ds, "s", c).loc[qid].predicted_answer) for c in cfgs} | {"gold": str(load(ds, "s", "A").loc[qid].gold_answer)}


def main() -> None:
    graph, train_graph = load_dense_graph(), load_dense_graph(("train",))
    sample = load_2wiki(n=1000, seed=42)
    hop2 = pd.read_csv(ROOT / "review/repro/hop2_per_question.csv")
    hq_ = hop2[hop2.set == "sample"].pivot(index="qid", columns="mode", values=["dead_end", "argmax_correct"])
    chosen = None
    for e in sample:
        if e.question_type != "compositional" or e.qid not in hq_.index:
            continue
        r = hq_.loc[e.qid]
        if r[("dead_end", "question")] and not r[("dead_end", "conditioned")] and r[("argmax_correct", "conditioned")]:
            pc = load("2w", "s", "PCC").loc[e.qid]
            c = load("2w", "s", "C").loc[e.qid]
            if pc.em == 1 and c.em == 0:
                chosen = e
                break
    assert chosen is not None
    bare, cond = replay(chosen, graph, False), replay(chosen, graph, True)
    a = answers(chosen.qid)
    rows = [r"\multicolumn{5}{l}{\textit{(a) System C: every hop scored against the question}} \\"] + trace_rows(bare) + \
           [r"\midrule", r"\multicolumn{5}{l}{\textit{(b) PC-C: hops after the first scored against the question and the path}} \\"] + trace_rows(cond)
    lines = [r"\begin{table}[htbp]", r"\centering", r"\scriptsize",
             rf"\caption[Worked example: traversal trace]{{Worked example: traversal trace for the question ``{tex(chosen.question)}'' (gold answer: {tex(a['gold'])}). "
             rf"The three highest-scoring candidate edges are shown at each graph hop. Stored answers: C ``{tex(a['C'])}'', PC-C ``{tex(a['PCC'])}'', "
             rf"B ``{tex(a['B'])}''. The example is the first compositional question of the evaluation sample on which C dead-ends at the second hop and PC-C answers correctly.}}",
             r"\label{tab:example}", r"\begin{tabular}{clp{0.52\linewidth}rl}", r"\toprule", r"Hop & Scored against & Candidate edge & Score & Decision \\", r"\midrule"]
    lines += rows + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "example.tex").write_text("\n".join(lines) + "\n")

    # Failure cases, one per pattern, first match in sample order.
    cov = pd.read_csv(ROOT / "review/train_graph_coverage_sample.csv").set_index("qid")
    patterns = [
        ("Chain only partly in the training-split graph; PC-C wrong, B right",
         lambda e: e.question_type == "compositional" and cov.loc[e.qid].present > 0 and not cov.loc[e.qid].full
         and load("2w", "s", "PCCtrain").loc[e.qid].em == 0 and load("2w", "s", "B").loc[e.qid].em == 1),
        ("PC-C answers that the information is unavailable (training-split graph)",
         lambda e: str(load("2w", "s", "PCCtrain").loc[e.qid].predicted_answer).lower().startswith("unknown")
         and load("2w", "s", "B").loc[e.qid].em == 1),
        ("Path conditioning advances to a wrong second edge (unmasked graph)",
         lambda e: e.qid in hq_.index and not hq_.loc[e.qid][("dead_end", "conditioned")] and not hq_.loc[e.qid][("argmax_correct", "conditioned")]
         and load("2w", "s", "PCC").loc[e.qid].em == 0),
    ]
    blocks = []
    for title, pred in patterns:
        e = next(x for x in sample if pred(x))
        g = train_graph if "training-split" in title else graph
        tr = replay(e, g, True)
        a = answers(e.qid)
        blocks.append((title, e, tr, a))
    hs = load_hotpotqa(n=1000, seed=42)
    from agents.nodes.learned_linker import GraphEntityLinker
    from data.kg_hotpotqa import load_extracted_graph
    hg = load_extracted_graph()
    linker = GraphEntityLinker(hg)
    he = next(x for x in hs if x.question_type == "bridge" and load("hq", "s", "C").loc[x.qid].em == 0 and load("hq", "s", "B").loc[x.qid].em == 1)
    TRACE.clear()
    sc.run_system_c(he, hg, linker=linker, condition_on_path=True)
    blocks.append(("HotpotQA bridge question; C wrong, B right (extracted graph, learned linker)", he, list(TRACE), answers(he.qid, "hq")))
    lines = [r"\begin{table}[htbp]", r"\centering", r"\scriptsize",
             r"\caption[Failure cases with their traversal traces]{Failure cases with their traversal traces (path-conditioned scoring). Each case is the first question in sample order matching the stated pattern; answers are those stored from the actual runs.}",
             r"\label{tab:failures}", r"\begin{tabular}{clp{0.52\linewidth}rl}", r"\toprule", r"Hop & Scored against & Candidate edge & Score & Decision \\", r"\midrule"]
    for i, (title, e, tr, a) in enumerate(blocks):
        names = {"A": "A", "B": "B", "C": "C", "PCC": "PC-C", "Ctrain": "C (training-split graph)", "PCCtrain": "PC-C (training-split graph)"}
        ans = "; ".join(f"{names[k]} ``{tex(v)}''" for k, v in a.items() if k != "gold")
        lines.append(rf"\multicolumn{{5}}{{p{{0.95\linewidth}}}}{{\textit{{({chr(97 + i)}) {tex(title)}.}} ``{tex(e.question)}'' Gold: {tex(a['gold'])}. Stored answers: {ans}.}} \\")
        tr_rows = trace_rows(tr)
        lines += tr_rows if tr_rows else [r" & \multicolumn{4}{l}{no graph hop (no seed entity linked); the walk falls back to retrieval} \\"]
        if i < len(blocks) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "failures.tex").write_text("\n".join(lines) + "\n")
    values = {}
    for letter, (title, e, tr, a) in zip("abcd", blocks):
        first = next((st for st in tr if st["action"] == "traverse" and st["candidates"]), None)
        if first:
            sc_ = [x[1] for x in first["candidates"]]
            values[f"fail_{letter}"] = {"n_candidates_hop1": first["n_candidates"], "top1": sc_[0],
                                        "spread_top3": sc_[0] - sc_[min(2, len(sc_) - 1)]}
    json.dump({"example": chosen.qid, "failures": [b[1].qid for b in blocks], "values": values},
              open(OUT / "examples_qids.json", "w"), indent=1)
    print("example", chosen.qid, chosen.question)
    for b in blocks:
        print("failure", b[1].qid, b[0])


if __name__ == "__main__":
    main()
