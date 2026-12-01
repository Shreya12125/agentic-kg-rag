"""Train-only graph analysis (no LLM): accuracy vs B and plain C, and gold-chain coverage (observational).

    PYTHONPATH=. .venv/bin/python review/analysis_train_graph.py <run_dir>
Writes review/train_graph_tables.md.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from data.kg_2wiki import load_dense_graph, record_edge_keys
from data.load_2wiki import load_2wiki
from eval.robustness import samples

RUN = Path(sys.argv[1])
TYPES = ["bridge_comparison", "comparison", "compositional", "inference"]


def L(p):
    d = pd.read_csv(p).set_index("qid")
    assert len(d) == 1000 and d.index.is_unique, p
    return d


def boot(d):
    r = np.random.default_rng(42).integers(0, len(d), (10_000, len(d)))
    lo, hi = np.percentile(d[r].mean(1), [2.5, 97.5])
    return f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"


def mcn(x, y):
    b, c = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
    return binomtest(b, b + c).pvalue if b + c else 1.0


sets = {
    "sample (seed 42)": {"B": L("results/system_b_full.csv"), "C (dev+train graph)": L("results/system_c_full.csv"),
                         "PC-C (dev+train graph)": L("results/improvements/2wikimultihopqa_C_cond.csv"),
                         "C masked": L("review/runs/sample_C_masked.csv"), "PC-C masked": L("review/runs/sample_PCC_masked.csv"),
                         "C train-only": L(RUN / "traingraph_sample_C.csv"), "PC-C train-only": L(RUN / "traingraph_sample_PCC.csv")},
    "held-out (seed 7)": {"B": L("review/runs/heldout_B.csv"), "C (dev+train graph)": L("review/runs/heldout_C.csv"),
                          "PC-C (dev+train graph)": L("review/runs/heldout_PCC.csv"),
                          "C masked": L("review/runs/heldout_C_masked.csv"), "PC-C masked": L("review/runs/heldout_PCC_masked.csv"),
                          "C train-only": L(RUN / "traingraph_heldout_C.csv"), "PC-C train-only": L(RUN / "traingraph_heldout_PCC.csv")},
}
out = []
for name, d in sets.items():
    idx = d["B"].index
    d = {k: v.loc[idx] for k, v in d.items()}
    sets[name] = d
    out.append(f"\n### {name}\n\n| System | EM | F1 | Tokens | " + " | ".join(f"EM {t}" for t in TYPES) + " | Graph hops |")
    out.append("|---|---|---|---|" + "---|" * len(TYPES) + "---|")
    for k, v in d.items():
        ty = v.groupby("question_type").em.mean()
        gh = f"{v.graph_hops.mean():.3f}" if "graph_hops" in v else "–"
        out.append(f"| {k} | {v.em.mean():.3f} | {v.f1.mean():.3f} | {v.total_tokens.mean():.0f} | " + " | ".join(f"{ty[t]:.3f}" for t in TYPES) + f" | {gh} |")
    out.append("\n| Comparison | Scope | n | ΔEM [95% CI] | ΔF1 [95% CI] | McNemar p |\n|---|---|---|---|---|---|")
    for a, b in [("C train-only", "B"), ("PC-C train-only", "B"), ("C train-only", "C (dev+train graph)"),
                 ("PC-C train-only", "C (dev+train graph)"), ("PC-C train-only", "C train-only"),
                 ("PC-C train-only", "PC-C (dev+train graph)"), ("PC-C train-only", "PC-C masked")]:
        X, Y = d[a], d[b]
        for t in ["all"] + TYPES:
            k = np.ones(len(X), bool) if t == "all" else (X.question_type == t).values
            de = (X.em.values - Y.em.values)[k].astype(float)
            df = (X.f1.values - Y.f1.values)[k].astype(float)
            out.append(f"| {a} − {b} | {t} | {k.sum()} | {boot(de)} | {boot(df)} | {mcn(X.em.values[k], Y.em.values[k]):.2g} |")

# Coverage of each question's gold chain in the train-only graph (observational).
graph_keys = load_dense_graph(("train",)).graph["edge_keys"]
sample, held_out, _ = samples()
out.append("\n### Gold-chain coverage in the train-only graph (observational)\n")
out.append("A question's gold triples are its `evidences` paired with `evidences_id`. A triple can be present only if both "
           "ends are Wikidata QIDs; literal-valued triples (dates, quantities) and paths whose `evidences_id` failed to "
           "resolve can never be edges. *Coverage* = share of a question's gold triples that are edges of the graph "
           "(denominator: all gold triples of the question, including unrepresentable ones). *Full chain present* = every "
           "gold triple is an edge. Splits by coverage are **observational**: coverage is not randomised and correlates "
           "with question type and entity popularity.\n")
for label, exs in (("sample (seed 42)", sample), ("held-out (seed 7)", held_out)):
    rows = []
    for e in exs:
        n_gold = len(e.evidences)
        keys = record_edge_keys(e.evidences, e.evidences_id)
        present = sum(k in graph_keys for k in keys)
        rows.append({"qid": e.qid, "type": e.question_type, "n_gold": n_gold, "representable": len(keys),
                     "present": present, "coverage": present / n_gold if n_gold else 0.0,
                     "full": n_gold > 0 and present == n_gold})
    cov = pd.DataFrame(rows).set_index("qid")
    out.append(f"\n**{label}**\n\n| Type | n | Mean coverage | Representable share | Full chain present | Partial | None |\n|---|---|---|---|---|---|---|")
    for t in TYPES + ["all"]:
        c = cov if t == "all" else cov[cov.type == t]
        out.append(f"| {t} | {len(c)} | {c.coverage.mean():.3f} | {(c.representable / c.n_gold).mean():.3f} | "
                   f"{c.full.sum()} ({c.full.mean():.1%}) | {((c.present > 0) & ~c.full).sum()} | {(c.present == 0).sum()} |")
    d = sets[label]
    out.append(f"\nEM split by gold-chain presence ({label}; observational):\n\n| System | Full chain present (n) | Partial (n) | None (n) |\n|---|---|---|---|")
    groups = {"full": cov.full, "partial": (cov.present > 0) & ~cov.full, "none": cov.present == 0}
    for k in ["B", "C train-only", "PC-C train-only", "C (dev+train graph)", "PC-C (dev+train graph)"]:
        v = d[k].loc[cov.index]
        out.append(f"| {k} | " + " | ".join(f"{v.em[g.values].mean():.3f} ({int(g.sum())})" for g in groups.values()) + " |")
    for k in ["C train-only", "PC-C train-only"]:
        v, b = d[k].loc[cov.index], d["B"].loc[cov.index]
        out.append(f"\n{k} − B by presence ({label}): " + "; ".join(
            f"{name} {boot((v.em - b.em).values[g.values].astype(float))}" for name, g in groups.items() if g.sum() > 1))
    if label.startswith("sample"):
        cov.to_csv("review/train_graph_coverage_sample.csv")
    else:
        cov.to_csv("review/train_graph_coverage_heldout.csv")

Path("review/train_graph_tables.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
