"""
Regenerate the offline numbers of thesis chapter 4 (dead-end threshold) and chapter 5 (second-hop table).

No LLM calls. Procedures follow the original analysis scripts recovered from the
development transcripts, and each reproduced number is printed next to the value the
thesis states. Extra diagnostics the thesis does not report (genuine-choice subsets,
score distributions, noise floor over many question/triple pairs) are added.

    python -I review/repro/hop2_and_threshold.py   (run from the repo root with PYTHONPATH=.)

Outputs: review/repro/hop2_table.csv, review/repro/hop2_per_question.csv,
         review/repro/threshold_calibration.csv
"""
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from agents.nodes.graph_traverse import DEAD_END_SIMILARITY_THRESHOLD as T, verbalize_triple
from data.kg_2wiki import load_dense_graph
from data.load_2wiki import load_2wiki
from retrieval.embed import encode

OUT = ROOT / "review" / "repro"
G = load_dense_graph()
name = lambda n: G.nodes[n]["name"]


def held_out_2wiki():
    sample = load_2wiki(n=1000, seed=42)
    taken = {e.qid for e in sample}
    return random.Random(7).sample([e for e in load_2wiki(n=None) if e.qid not in taken], 1000)


def hop2(examples, label):
    """From the gold bridge entity, score its out-edges against the bare question or question + gold first edge."""
    res = {m: Counter() for m in ("question", "conditioned")}
    rows = []
    for e in examples:
        if e.question_type not in ("compositional", "inference") or len(e.evidences_id) < 2:
            continue
        (s1, r1, o1), (s2, r2, o2) = e.evidences_id[0], e.evidences_id[1]
        if o1 not in G or s1 not in G:
            continue
        hop1 = verbalize_triple(name(s1), r1, name(o1))
        cands = [(v, verbalize_triple(name(o1), d["relation"], name(v)), d["relation"]) for _, v, d in G.out_edges(o1, data=True)]
        for mode, r in res.items():
            r["chain questions"] += 1
            if not cands:
                continue
            r["with any outgoing edge"] += 1
            query = e.question if mode == "question" else e.question + " " + hop1
            sc = encode([c[1] for c in cands]) @ encode([query])[0]
            b = int(np.argmax(sc))
            correct = cands[b][2] == r2 and cands[b][0] == o2
            gold_idx = [i for i, c in enumerate(cands) if c[2] == r2 and c[0] == o2]
            r["correct edge ranked first"] += correct
            if len(cands) > 1:
                r["genuine choice (>1 candidate)"] += 1
                r["genuine choice: correct ranked first"] += correct
            if sc[b] < T:
                r["dead ends (below 0.45)"] += 1
                r["dead ends: correct ranked first"] += correct
            else:
                r["hops that advanced"] += 1
                r["advanced: correct"] += correct
            rows.append({"set": label, "mode": mode, "qid": e.qid, "n_candidates": len(cands),
                         "best_score": float(sc[b]), "gold_present": bool(gold_idx),
                         "gold_score": float(sc[gold_idx[0]]) if gold_idx else np.nan,
                         "argmax_correct": bool(correct), "dead_end": bool(sc[b] < T)})
    for r in res.values():
        r["precision of advancing hops"] = r["advanced: correct"] / max(r["hops that advanced"], 1)
    return res, rows


def threshold(examples):
    """First-hop calibration (original procedure) plus a broader noise floor."""
    wins, checked, win_s, lose_s, correct_edge_scores = 0, 0, [], [], []
    for ex in examples:
        if not ex.evidences_id or len(ex.evidences_id) != len(ex.evidences):
            continue
        s, rel, o = ex.evidences_id[0]
        if s not in G or G.out_degree(s) <= 1:
            continue
        edges = list(G.out_edges(s, data=True))
        sc = encode([verbalize_triple(name(a), d["relation"], name(b)) for a, b, d in edges]) @ encode([ex.question])[0]
        bi = int(np.argmax(sc))
        ok = edges[bi][1] == o and edges[bi][2]["relation"] == rel
        checked += 1
        wins += ok
        (win_s if ok else lose_s).append(float(sc[bi]))
        correct_edge_scores += [float(x) for (a, b, d), x in zip(edges, sc) if b == o and d["relation"] == rel]
        if checked >= 150:
            break
    # Original noise floor: 30 triples of random other questions against ONE question (examples[0]).
    rnd = random.Random(0)
    others = [verbalize_triple(*ex.evidences[0]) for ex in rnd.sample(examples, 30) if ex.evidences]
    orig_noise = encode(others) @ encode([examples[0].question])[0]
    # Broader noise floor: each of 1,000 questions against the first gold triple of a different random question.
    rnd = random.Random(1)
    with_ev = [e for e in examples if e.evidences]
    qs, ts = [], []
    for e in with_ev:
        other = rnd.choice(with_ev)
        while other.qid == e.qid:
            other = rnd.choice(with_ev)
        qs.append(e.question)
        ts.append(verbalize_triple(*other.evidences[0]))
    broad = np.sum(encode(qs) * encode(ts), axis=1)
    return {
        "checked (first hop with >1 out-edge)": checked, "argmax correct": wins, "argmax accuracy": wins / checked,
        "mean best score when correct": np.mean(win_s), "mean best score when wrong": np.mean(lose_s),
        "min best score among correct picks": np.min(win_s),
        "min correct-edge score (all 138)": np.min(correct_edge_scores),
        "correct picks with best score < 0.45": int(sum(x < T for x in win_s)),
        "orig noise: n pairs": len(orig_noise), "orig noise: max": float(np.max(orig_noise)),
        "broad noise: n pairs": len(broad), "broad noise: max": float(np.max(broad)),
        "broad noise: 99th pct": float(np.percentile(broad, 99)), "broad noise: share >= 0.45": float(np.mean(broad >= T)),
    }


if __name__ == "__main__":
    sample = load_2wiki(n=1000, seed=42)
    stated = {
        "sample": {"question": dict(zip(
            ["chain questions", "with any outgoing edge", "correct edge ranked first", "dead ends (below 0.45)",
             "dead ends: correct ranked first", "hops that advanced", "advanced: correct"],
            [556, 524, 422, 313, 256, 211, 166])), "conditioned": dict(zip(
            ["chain questions", "with any outgoing edge", "correct edge ranked first", "dead ends (below 0.45)",
             "dead ends: correct ranked first", "hops that advanced", "advanced: correct"],
            [556, 524, 422, 71, 52, 453, 370]))},
        "held-out": {"question": {"chain questions": 533, "with any outgoing edge": 511, "correct edge ranked first": 413,
                                  "dead ends (below 0.45)": 295, "dead ends: correct ranked first": 259,
                                  "hops that advanced": 216, "advanced: correct": 154},
                     "conditioned": {"chain questions": 533, "with any outgoing edge": 511, "correct edge ranked first": 404,
                                     "dead ends (below 0.45)": 44, "dead ends: correct ranked first": 35,
                                     "hops that advanced": 467, "advanced: correct": 369}},
    }
    table, per_q = [], []
    for label, exs in (("sample", sample), ("held-out", held_out_2wiki())):
        res, rows = hop2(exs, label)
        per_q += rows
        for mode, r in res.items():
            for k, v in r.items():
                s = stated[label][mode].get(k)
                table.append({"set": label, "mode": mode, "quantity": k, "reproduced": v, "thesis": s,
                              "match": "" if s is None else ("yes" if abs(v - s) < 1e-9 else "NO")})
    pd.DataFrame(table).to_csv(OUT / "hop2_table.csv", index=False)
    pd.DataFrame(per_q).to_csv(OUT / "hop2_per_question.csv", index=False)
    print(pd.DataFrame(table).to_string(index=False))
    th = threshold(sample)
    thesis = {"checked (first hop with >1 out-edge)": 138, "argmax accuracy": 0.877, "mean best score when correct": 0.731,
              "mean best score when wrong": 0.744, "min best score among correct picks": 0.51, "orig noise: max": 0.41}
    tdf = pd.DataFrame([{"quantity": k, "reproduced": v, "thesis": thesis.get(k)} for k, v in th.items()])
    tdf.to_csv(OUT / "threshold_calibration.csv", index=False)
    print(tdf.to_string(index=False))
