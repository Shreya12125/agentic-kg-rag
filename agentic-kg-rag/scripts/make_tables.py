"""
Generate every results table of the thesis (booktabs) from thesis/generated/results.json.

Each table is written to thesis/generated/tables/<name>.tex and contains only
the tabular body and its caption/label wrapper, so chapters \\input it. Values
are formatted here from the stored results; no table is typed by hand.

    python -m scripts.make_tables
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = json.loads((ROOT / "thesis" / "generated" / "results.json").read_text())
S, C = D["results"]["summary"], D["results"]["cmp"]
OUT = ROOT / "thesis" / "generated" / "tables"
T2W = ["compositional", "inference", "comparison", "bridge_comparison"]
TNAME = {"compositional": "Compositional", "inference": "Inference", "comparison": "Comparison",
         "bridge_comparison": "Bridge-comp.", "bridge": "Bridge", "all": "All"}


def n3(x: float) -> str:
    s = f"{x:.3f}"
    return s.replace("-", "$-$") if x < 0 else s


def sg(x: float) -> str:
    return f"$+${x:.3f}" if x >= 0 else f"$-${abs(x):.3f}"


def ci(c: dict) -> str:
    """'+0.155 [0.128, 0.182]', with non-significant differences marked by a dagger."""
    mark = "" if c["sig"] else r"$^{\dagger}$"
    return f"{sg(c['d'])} [{n3(c['lo'])}, {n3(c['hi'])}]{mark}"


def cis(c: dict) -> str:
    """Stacked cell: difference on the first line, interval on the second."""
    mark = "" if c["sig"] else r"$^{\dagger}$"
    return (r"\begin{tabular}[c]{@{}c@{}}" + f"{sg(c['d'])}{mark}" + r"\\ " +
            r"{\tiny " + f"[{n3(c['lo'])}, {n3(c['hi'])}]" + r"}\end{tabular}")


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}\\%"


def intc(x: float) -> str:
    return f"{int(round(x)):,}"


def bold_best(vals: list[str], nums: list[float], higher: bool = True) -> list[str]:
    best = max(nums) if higher else min(nums)
    return [rf"\textbf{{{v}}}" if abs(n - best) < 1e-12 else v for v, n in zip(vals, nums)]


def table(name: str, caption: str, label: str, colspec: str, header: list[str], rows: list[list[str]],
          midrules: tuple[int, ...] = (), size: str = r"\small", note: str = "") -> None:
    short = caption.split(". ")[0].rstrip(".")
    lines = [r"\begin{table}[htbp]", r"\centering", size, rf"\caption[{short}]{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for i, r in enumerate(rows):
        if i in midrules:
            lines.append(r"\midrule")
        lines.append(" & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines.append(rf"\par\smallskip\parbox{{0.95\linewidth}}{{\footnotesize {note}}}")
    lines.append(r"\end{table}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")


DAGGER = r"Differences are paired (same questions); intervals are 95\% bootstrap intervals (10{,}000 resamples, seed 42). $^{\dagger}$: interval includes zero."


def t_datasets() -> None:
    d = D["data"]
    s2, h2, hs = d["2w.types.s"], d["2w.types.h"], d["hq.types.s"]
    rows = [
        ["2WikiMultiHopQA", "Evaluation sample (seed 42)", "1,000", f"{s2['compositional']} / {s2['inference']} / {s2['comparison']} / {s2['bridge_comparison']}"],
        ["", "Held-out set (seed 7)", "1,000", f"{h2['compositional']} / {h2['inference']} / {h2['comparison']} / {h2['bridge_comparison']}"],
        ["", "Validation split (pool)", intc(d["2w.dev"]), "--"],
        ["HotpotQA", "Evaluation sample (seed 42)", "1,000", f"{hs['bridge']} / {hs['comparison']}"],
        ["", "Validation split (pool)", intc(d["hq.dev"]), f"{d['hq.types_all']['bridge']:,} / {d['hq.types_all']['comparison']:,}"],
    ]
    table("datasets", "Question sets used in this thesis. Types are compositional / inference / comparison / bridge-comparison for 2WikiMultiHopQA and bridge / comparison for HotpotQA. Every question comes with ten passages (" + str(d["hq.ten_passages"]) + " of the 1,000 HotpotQA questions have exactly ten). The held-out set is drawn after removing the evaluation sample, so the two sets share no question.",
          "tab:datasets", "llrl", ["Dataset", "Set", "Questions", "Question types"], rows, midrules=(3,), size=r"\footnotesize")


def t_graphs() -> None:
    d = D["data"]
    g = {k: d[f"2w.kg.{k}"] for k in ("devtrain", "dev", "train")}
    rows = []
    for lab, k in (("Validation + training splits", "devtrain"), ("Validation split only", "dev"), ("Training split only", "train")):
        x = g[k]
        rows.append(["2Wiki" if k == "devtrain" else "", lab, intc(x["nodes"]), intc(x["edges"]), f"{x['outdeg_nonzero']:.2f}",
                     f"{x['present']:,} / {x['seeds']:,} ({pct(x['present'] / x['seeds'], 0)})", intc(x["multi"])])
    h = d["hq.kg"]
    rows.append(["HotpotQA", "LLM extraction from the sample's passages", intc(h["nodes"]), intc(h["edges"]), "--",
                 f"{h['seeds_present']:,} / {h['seeds']:,} ({pct(h['seeds_present'] / h['seeds'], 0)})", intc(h["seeds_multi"])])
    table("graphs", "Knowledge graphs. Seed coverage is measured at the evaluation sample's seed entities (2WikiMultiHopQA: gold \\texttt{entity\\_ids}; HotpotQA: supporting-passage titles, a proxy). ``Choice'' counts present seeds with more than one outgoing edge. Mean out-degree is over nodes with at least one outgoing edge.",
          "tab:graphs", "lp{3.2cm}rrrrr", ["Dataset", "Source of triples", "Nodes", "Edges", "Out-deg.", "Seeds present", "Choice"], rows, size=r"\scriptsize")


def t_prompts() -> None:
    p = D["costs"]["pilots"]
    rows = [["Triples extracted"] + [intc(x["triples"]) for x in p],
            ["Distinct relation strings"] + [intc(x["distinct_rel"]) for x in p],
            ["Generic subjects or objects"] + [intc(x["generic"]) for x in p],
            ["Objects longer than eight words"] + [intc(x["long_obj"]) for x in p]]
    table("prompts", "Format checks of the three extraction prompts on the same 50 pilot passages. Generic phrases are those of a fixed list (``the series'', ``the film'', pronouns and similar).",
          "tab:prompts", "lrrr", ["Check", "Version 1", "Version 2", "Version 3"], rows)


def row_main(ds: str, cfg: str, label: str) -> list:
    x = S[f"{ds}.s.{cfg}"]
    return [label, x["em"], x["f1"], x["tokens"], x["latency_median"], x["calls"], x["abstain"]]


def t_main() -> None:
    rows, nums = [], []
    for ds, name in (("2w", "2WikiMultiHopQA"), ("hq", "HotpotQA")):
        block = [row_main(ds, c, l) for c, l in (("A", "A: single retrieval"), ("B", "B: iterative retrieval"), ("C", "C: retrieval + graph"))]
        em = bold_best([n3(r[1]) for r in block], [r[1] for r in block])
        f1 = bold_best([n3(r[2]) for r in block], [r[2] for r in block])
        tok = bold_best([intc(r[3]) for r in block], [r[3] for r in block], higher=False)
        for i, r in enumerate(block):
            rows.append([name if i == 0 else "", r[0], em[i], f1[i], tok[i], f"{r[4]:.2f}", f"{r[5]:.0f}", pct(r[6])])
    table("main", "Main comparison on the evaluation samples (1,000 questions each). Tokens are the prompt and completion tokens of the single model call; latency is the median time inside that call. ``Unavailable'' is the share of answers stating that the information is not available (e.g. ``Unknown''). Best value per dataset in bold.",
          "tab:main", "llrrrrrr", ["Dataset", "System", "EM", "F1", "Tokens", "Latency (s)", "Calls", "Unavailable"], rows, midrules=(3,), size=r"\footnotesize")


def t_main_cmp() -> None:
    rows = []
    for ds, name in (("2w", "2WikiMultiHopQA"), ("hq", "HotpotQA")):
        for a, b in (("B", "A"), ("C", "B"), ("C", "A")):
            c = C[f"{ds}.s.{a}-{b}"]
            rows.append([name, f"{a} $-$ {b}", ci(c["all.em"]), ci(c["all.f1"]), f"{c['all.p']:.2g}"])
    table("main_cmp", "Paired differences between the systems of Table~\\ref{tab:main}. " + DAGGER, "tab:main-cmp", "llccc",
          ["Dataset", "Difference", r"$\Delta$EM [95\% CI]", r"$\Delta$F1 [95\% CI]", "McNemar $p$"], rows, midrules=(3,), size=r"\footnotesize")


def t_settings() -> None:
    rows, mids = [], []
    for qs, qname in (("s", "Evaluation sample (seed 42)"), ("h", "Held-out set (seed 7)")):
        if rows:
            mids.append(len(rows))
        rows.append([rf"\multicolumn{{8}}{{l}}{{\textit{{{qname}}}}}"])
        for setting, cfgC, cfgP in (("Training split (primary)", "Ctrain", "PCCtrain"), ("Own edges masked", "Cmask", "PCCmask"),
                                    ("Unmasked (upper bound)", "C", "PCC")):
            for sysname, cfg, base in (("C", cfgC, None), ("PC-C", cfgP, cfgC)):
                x = S[f"2w.{qs}.{cfg}"]
                vsC = cis(C[f"2w.{qs}.{cfg}-{base}"]["all.em"]) if base else "--"
                rows.append([setting if sysname == "C" else "", sysname, n3(x["em"]), n3(x["f1"]), intc(x["tokens"]),
                             cis(C[f"2w.{qs}.{cfg}-B"]["all.em"]), cis(C[f"2w.{qs}.{cfg}-B"]["all.f1"]), vsC])
        b = S[f"2w.{qs}.B"]
        rows.append(["(reference)", "B", n3(b["em"]), n3(b["f1"]), intc(b["tokens"]), "--", "--", "--"])
    table("settings", "System C and path-conditioned System C (PC-C) under the three graph settings, on the evaluation sample and the held-out set. ``vs.\\ B'' and ``vs.\\ C'' are paired differences against System B and against plain System C in the same graph setting. Runs: on the evaluation sample, B and the unmasked C and PC-C are the original runs of Table~\\ref{tab:main} and Section~\\ref{sec:res-pathcond}, while the masked and training-split rows are later runs; no run of B was made with that later code. On the held-out set, every row comes from the same code. " + DAGGER,
          "tab:settings", "llrrrccc", ["Graph setting", "System", "EM", "F1", "Tokens", r"$\Delta$EM vs.\ B", r"$\Delta$F1 vs.\ B", r"$\Delta$EM vs.\ C"],
          rows, midrules=tuple(mids), size=r"\scriptsize")


def t_types_train() -> None:
    rows = []
    for qs, qname in (("s", "Evaluation"), ("h", "Held-out")):
        for t in T2W:
            x = {k: S[f"2w.{qs}.{k}"][f"em_{t}"] for k in ("A", "B", "Ctrain", "PCCtrain")}
            rows.append([qname if t == T2W[0] else "", TNAME[t], str(S[f"2w.{qs}.A"][f"n_{t}"]), n3(x["A"]), n3(x["B"]), n3(x["Ctrain"]), n3(x["PCCtrain"]),
                         cis(C[f"2w.{qs}.PCCtrain-Ctrain"][f"{t}.em"]), cis(C[f"2w.{qs}.PCCtrain-B"][f"{t}.em"]), cis(C[f"2w.{qs}.PCCtrain-A"][f"{t}.em"])])
    table("types_train", "Exact match by question type with the training-split graph (primary setting). PC-C is compared with plain C on the same graph, with System B, and with System A. On the evaluation sample, A and B are the original runs of Table~\\ref{tab:main}. " + DAGGER,
          "tab:types-train", "llrrrrrccc", ["Set", "Type", "$n$", "A", "B", "C", "PC-C", "PC-C $-$ C", "PC-C $-$ B", "PC-C $-$ A"], rows, midrules=(4,), size=r"\scriptsize")


def t_types_all() -> None:
    rows = []
    for setting, cfgC, cfgP in (("Training only", "Ctrain", "PCCtrain"), ("Masked", "Cmask", "PCCmask"), ("Unmasked", "C", "PCC")):
        for t in T2W:
            rows.append([setting if t == T2W[0] else "", TNAME[t], cis(C[f"2w.s.{cfgC}-B"][f"{t}.em"]), cis(C[f"2w.s.{cfgP}-B"][f"{t}.em"]),
                         cis(C[f"2w.s.{cfgP}-{cfgC}"][f"{t}.em"]), cis(C[f"2w.s.{cfgP}-B"][f"{t}.f1"])])
    table("types_all", "Per-type paired differences on the evaluation sample in the three graph settings. B is the original run of Table~\\ref{tab:main}. " + DAGGER,
          "tab:types-all", "llcccc", ["Setting", "Type", r"C $-$ B (EM)", r"PC-C $-$ B (EM)", r"PC-C $-$ C (EM)", r"PC-C $-$ B (F1)"],
          rows, midrules=(4, 8), size=r"\scriptsize")


def t_main_types() -> None:
    rows = []
    for t in T2W:
        vals = [S[f"2w.s.{k}"][f"em_{t}"] for k in ("A", "B", "C", "PCC")]
        b = bold_best([n3(v) for v in vals], vals)
        rows.append([TNAME[t], str(S["2w.s.A"][f"n_{t}"])] + b)
    for t in ("bridge", "comparison"):
        vals = [S[f"hq.s.{k}"][f"em_{t}"] for k in ("A", "B", "C", "PCC")]
        b = bold_best([n3(v) for v in vals], vals)
        rows.append([f"{TNAME[t]} (HotpotQA)", str(S["hq.s.A"][f"n_{t}"])] + b)
    table("main_types", "Exact match by question type on the evaluation samples (unmasked graph for 2WikiMultiHopQA). PC-C is path-conditioned System C. Best value per row in bold.",
          "tab:main-types", "lrrrrr", ["Question type", "$n$", "A", "B", "C", "PC-C"], rows, midrules=(4,))


def t_hop2() -> None:
    o = D["offline"]
    q = [("Chain questions", "chain_questions"), ("\\quad with any outgoing edge", "with_any_outgoing_edge"),
         ("\\quad with more than one outgoing edge", "genuine_choice_1_candidate"),
         ("Correct edge ranked first (any)", "correct_edge_ranked_first"),
         ("Correct edge ranked first (more than one edge)", "genuine_choice_correct_ranked_first"),
         ("Dead ends (best score below 0.45)", "dead_ends_below_0_45"), ("\\quad of which correct edge ranked first", "dead_ends_correct_ranked_first"),
         ("Hops that advanced", "hops_that_advanced"), ("\\quad of which correct", "advanced_correct"), ("Precision of advancing hops", "precision_of_advancing_hops")]
    import re
    rows = []
    for lab, key in q:
        def g(s, m):
            for k, v in o.items():
                if k.startswith(f"hop2.{s}.{m}.") and re.sub(r"[^A-Za-z0-9]+", "_", k.split(".", 3)[3]).strip("_") == key:
                    return v
            raise KeyError(key)
        vals = [g(s, m) for s, m in (("s", "q"), ("s", "c"), ("h", "q"), ("h", "c"))]
        rows.append([lab] + [pct(v) if key.startswith("precision") else intc(v) for v in vals])
    # Rebuild with a two-level header.
    lines = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
             r"\caption[Second hop examined offline from the gold bridge entity]{Second hop examined offline from the gold bridge entity, scoring each outgoing edge against the bare question (Q) or against the question followed by the verbalised gold first edge (Q+P). Chain questions are the compositional and inference questions. The held-out questions are disjoint from the evaluation sample. No language model is involved.}",
             r"\label{tab:hop2}", r"\begin{tabular}{lrrrr}", r"\toprule",
             r" & \multicolumn{2}{c}{Evaluation sample} & \multicolumn{2}{c}{Held-out set} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r" & Q & Q+P & Q & Q+P \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "hop2.tex").write_text("\n".join(lines) + "\n")


def t_ablations() -> None:
    rows = []
    for t in (1, 2, 3, 4):
        r = [str(t)]
        for s in ("B", "C", "Cnotrav"):
            x = S[f"2w.s.{s}_t{t}"]
            r += [n3(x["em"]), intc(x["tokens"])]
        x = S["2w.s.C_t1"] if t == 1 else S[f"2w.s.{'PCCrepeat' if t == 2 else f'PCCt{t}'}"]
        r += [n3(x["em"]) if t > 1 else "--", intc(x["tokens"]) if t > 1 else "--"]
        r.append(f"{S[f'2w.s.C_t{t}']['graph_hops']:.2f}")
        r.append(pct(S[f"2w.s.C_t{t}"]["dead_end_rate"], 0))
        rows.append(r)
    lines = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
             r"\caption[Hop-budget sweep on the 2WikiMultiHopQA evaluation sample]{Hop-budget sweep on the 2WikiMultiHopQA evaluation sample (unmasked graph, $k = 3$). C$\setminus$T is System C with graph traversal switched off. PC-C at a budget of one is identical to C, since path conditioning only affects hops after the first. Graph hops and dead-end walks are for plain C. Runs: B, C and C$\setminus$T are the October ablation runs, so the budget-two row holds the repeat runs of B and C, not the originals of Table~\ref{tab:main}; PC-C at budget two is the repeat run, and at three and four separate runs.}",
             r"\label{tab:hops}", r"\begin{tabular}{lrrrrrrrrrr}", r"\toprule",
             r"Budget & \multicolumn{2}{c}{B} & \multicolumn{2}{c}{C} & \multicolumn{2}{c}{C$\setminus$T} & \multicolumn{2}{c}{PC-C} & Graph & Dead-end \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
             r"$T$ & EM & Tok. & EM & Tok. & EM & Tok. & EM & Tok. & hops & walks \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "hops.tex").write_text("\n".join(lines) + "\n")
    rows = []
    for k in (1, 2, 3, 5):
        a = S[f"2w.s.A_k{k}"]
        b = S[f"2w.s.B_t2" if k == 3 else f"2w.s.B_k{k}"]
        c = S[f"2w.s.C_t2" if k == 3 else f"2w.s.C_k{k}"]
        rows.append([str(k), n3(a["em"]), intc(a["tokens"]), n3(b["em"]), intc(b["tokens"]), n3(c["em"]), intc(c["tokens"])])
    lines = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
             r"\caption[Retrieval-depth sweep on the 2WikiMultiHopQA evaluation sample]{Retrieval-depth sweep on the 2WikiMultiHopQA evaluation sample (unmasked graph). $k$ is the number of passages per retrieval round; B and C use a budget of two. All runs are the October ablation runs; the $k = 3$ row is therefore the repeat run of A, B and C, not the originals of Table~\ref{tab:main}.}",
             r"\label{tab:depth}", r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r" & \multicolumn{2}{c}{A} & \multicolumn{2}{c}{B} & \multicolumn{2}{c}{C} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r"$k$ & EM & Tok. & EM & Tok. & EM & Tok. \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "depth.tex").write_text("\n".join(lines) + "\n")


def t_theta() -> None:
    rows = []
    for th in ("0.35", "0.40", "0.45", "0.50", "0.55"):
        c, p = S[f"2w.s.C_th{th}"], S[f"2w.s.PCC_th{th}"]
        rows.append([th, n3(c["em"]), n3(p["em"]), cis(C[f"2w.s.PCC_th{th}-C_th{th}"]["all.em"]), cis(C[f"2w.s.C_th{th}-B_t2"]["all.em"]),
                     cis(C[f"2w.s.PCC_th{th}-B_t2"]["all.em"]), pct(c["dead_end_rate"], 0), pct(p["dead_end_rate"], 0)])
    table("theta", "Sensitivity to the dead-end threshold $\\theta$ on the 2WikiMultiHopQA evaluation sample (unmasked graph). The reported configuration uses $\\theta = 0.45$; the sweep was run afterwards and was not used to choose $\\theta$. Runs: C at 0.45 is the October repeat run of C and PC-C at 0.45 the repeat run of PC-C (Table~\\ref{tab:noise}); the other values are separate runs of the sweep. B is the October repeat run of B, not the original of Table~\\ref{tab:main}; no run of B was made with the sweep code itself. " + DAGGER,
          "tab:theta", "lrrcccrr", [r"$\theta$", "C", "PC-C", "PC-C $-$ C", "C $-$ B", "PC-C $-$ B", "C dead ends", "PC-C dead ends"], rows, size=r"\scriptsize")


def t_linking() -> None:
    l = D["misc"]["link"]
    def g(k):
        return l[k]
    rows = []
    for lab, k in (("2WikiMultiHopQA, evaluation", "2wiki sample [extended] vs question-named gold"), ("2WikiMultiHopQA, held-out", "2wiki held-out [extended] vs question-named gold"),
                   ("2WikiMultiHopQA, evaluation (NER only)", "2wiki sample [ner] vs question-named gold"),
                   ("HotpotQA, evaluation (title proxy)", "hotpotqa sample [extended] vs supporting-title proxy")):
        x = g(k)
        rows.append([lab, pct(x["hit_rate"]), pct(x["precision"]), pct(x["recall"]), pct(x["empty_frontier"]), f"{x['mean_links_per_question']:.2f}"])
    table("linking", "Accuracy of the learned entity linker. For 2WikiMultiHopQA the reference is the gold entities the question itself names; for HotpotQA it is the titles of the two supporting passages, a proxy that understates precision. Hit rate is the share of questions with at least one correct link; precision and recall are over links.",
          "tab:linking", "lrrrrr", ["Questions", "Hit rate", "Precision", "Recall", "No link", "Links / q."], rows, size=r"\footnotesize")
    rows = []
    for lab, cfg, pcfg in (("Gold IDs (default)", "C_t2", None), ("Gold IDs named in the question", "Cqgold", "PCCqgold"), ("Learned linker, no gold IDs", "Clearned", "PCClearned")):
        x = S[f"2w.s.{cfg}"]
        p = S[f"2w.s.{pcfg}"] if pcfg else S["2w.s.PCCrepeat"]
        rows.append([lab, n3(x["em"]), n3(x["f1"]), intc(x["tokens"]), n3(p["em"]), n3(p["f1"])])
    table("linkers", "System C and PC-C with three entity linkers on the 2WikiMultiHopQA evaluation sample (unmasked graph). Runs: the gold-ID row uses the October repeat runs of C and PC-C (Table~\\ref{tab:noise}), not the originals of Table~\\ref{tab:main}; the other rows are single runs from the October code.",
          "tab:linkers", "lrrrrr", ["Seed entities", "C EM", "C F1", "C tokens", "PC-C EM", "PC-C F1"], rows)


def t_adaptive() -> None:
    E, M, thr = D["results"]["equiv"], D["misc"], D["misc"]["adaptive_thr"]
    rows = []
    for ds, name, key in (("2w", "2WikiMultiHopQA", "2wikimultihopqa"), ("hq", "HotpotQA", "hotpotqa")):
        for s, fixed in (("C", "C_t4" if ds == "2w" else "Ct4"), ("B", "B_t4" if ds == "2w" else "Bt4")):
            e = E[f"{ds}.{s}adapt-{fixed}"]
            a = M[f"adapt.{ds}.{s}adapt"]
            rows.append(["2Wiki" if (ds == "2w" and s == "C") else ("HotpotQA" if s == "C" else ""), s, f"{thr[key]['tau']:.3f}" if s == "C" else "", n3(S[f"{ds}.s.{s}adapt"]["em"]), n3(S[f"{ds}.s.{fixed}"]["em"]),
                         cis({"d": e["d"], "lo": e["lo90"], "hi": e["hi90"], "sig": True}), "yes" if e["equivalent"] else "no",
                         f"{a['mean_hops']:.2f}", pct(a["at_cap"], 0), intc(S[f"{ds}.s.{s}adapt"]["tokens"]), intc(S[f"{ds}.s.{fixed}"]["tokens"])])
    table("adaptive", "Adaptive stopping against a fixed budget of four hops. The difference carries a 90\\% bootstrap interval, the two one-sided test for equivalence within $\\pm 0.02$ EM.",
          "tab:adaptive", "llrrrcrrrrr", ["Data", "Sys.", r"$\tau$", "EM ad.", "EM fix.", r"$\Delta$EM (90\%)", r"Equiv.", "Hops", "At cap", "Tok. ad.", "Tok. fix."],
          rows, midrules=(2,), size=r"\scriptsize")


def t_costs() -> None:
    c = D["costs"]
    b, e = c["build2w"], c["extract"]
    rows = [["2Wiki", "Assemble given triples", f"{b['min']:.2f}--{b['max']:.2f} s (3 runs)", f"{b['mem_min_gb']:.1f}--{b['mem_max_gb']:.1f} GB", "0", "0", "\\$0"],
            ["HotpotQA", "LLM extraction + build", f"{e['latency_sum']:,.0f} s API + {c['buildhq']['seconds']:.2f} s build", f"{c['buildhq']['mem_mb'] / 1024:.2f} GB",
             intc(e["calls"]), intc(e["tokens"]), f"\\${e['usd']:.2f}"]]
    table("construction", "One-time cost of building each graph. For HotpotQA the API time is the sum of the latencies of all extraction calls. The 2WikiMultiHopQA time covers reading and JSON-decoding the raw records, filtering the triples and assembling the graph, in a fresh process, over three runs; it is the cost of assembling triples the dataset already provides, not of building a graph from text. The HotpotQA build time is graph assembly from the stored extractions, in a single run.",
          "tab:construction", "lp{2.6cm}p{3.0cm}rrrr", ["Dataset", "Construction", "Time", "Memory", "Calls", "Tokens", "Cost"], rows, size=r"\footnotesize")
    rows = []
    for r in c["update"]:
        rows.append(["2WikiMultiHopQA" if r["dataset"].startswith("2wiki") else "HotpotQA", str(r["batch"]), r["method"], intc(r["records"]),
                     f"{r['graph_seconds']:.2f}", intc(r["llm_calls"]), intc(r["nodes"]), intc(r["edges"])])
    table("update", "Incremental update against full rebuild, with the source data split into three sequential batches. After every batch both graphs had identical node and edge sets and labels, and traversal selected the same edge for all 200 test questions. Build time is graph assembly alone from records already in memory, without reading or decoding files, as the median of three repetitions, so it is lower than the construction times of Table~\\ref{tab:construction}. At this scale build times are within timing noise (for example, HotpotQA batch 1); the saving of an incremental update lies in model calls: " + f"{intc(c['update_calls']['incremental'])} calls in total for incremental updates against {intc(c['update_calls']['rebuild_each'])} for rebuilding after every batch.",
          "tab:update", "lrlrrrrr", ["Dataset", "Batch", "Method", "Records read", "Build (s)", "LLM calls", "Nodes", "Edges"], rows, midrules=(6,), size=r"\footnotesize")
    a = c["amort"]
    rows = []
    for lab, k in (("C vs.\\ B", "C-B"), ("C vs.\\ A", "C-A"), ("C vs.\\ B, 4 steps", "Ct4-Bt4")):
        x = a[k]
        rows.append([lab, f"{x['saving']:.0f}", intc(x["q_tokens"]), intc(x["q_usd"]), intc(x["q_usd_blend"]), intc(x["q_usd_x2"]), sg(-x["em_gap"])])
    table("amortization", "Number of HotpotQA queries after which System C's token saving per query repays the extraction cost, under several pricing assumptions. The break-even is counted in tokens, in dollars at the input price of \\$0.15 per million tokens, at a blended price of \\$0.30 per million, and with the extraction cost doubled. The last column is C's exact-match difference against the comparison system: every saving comes with lower accuracy.",
          "tab:amortization", "lrrrrrr", ["Comparison", "Saved / q.", "Tokens", "\\$0.15/M", "\\$0.30/M", "Cost $\\times$2", r"$\Delta$EM"], rows, size=r"\footnotesize")


def t_hotpot() -> None:
    rows = []
    for cfg, lab, base in (("PCC", "PC-C", "C"), ("PCCsrc", "PC-C + source passages", "PCC"), ("Ct4", "C, four hops", "C"), ("Bt4", "B, four hops", "B"),
                           ("Aall10", "A, all ten passages", "A"), ("Aclosed", "A, no context (closed book)", "A")):
        x = S[f"hq.s.{cfg}"]
        rows.append([lab, n3(x["em"]), n3(x["f1"]), intc(x["tokens"]), f"{base}", ci(C[f"hq.s.{cfg}-{base}"]["all.em"])])
    table("hotpot_variants", "Further configurations on the HotpotQA evaluation sample. " + DAGGER, "tab:hotpot-variants", "lrrrlc",
          ["Configuration", "EM", "F1", "Tokens", "vs.", r"$\Delta$EM [95\% CI]"], rows, size=r"\footnotesize")


def t_diag2w() -> None:
    rows = []
    for cfg, lab, base in (("PCCsrc", "PC-C + source passages", "PCC"), ("PCCt3", "PC-C, three hops", "C_t3"), ("PCCt4", "PC-C, four hops", "C_t4"),
                           ("Aall10", "A, all ten passages", "A_k3"), ("Aclosed", "A, no context (closed book)", "A_k3"), ("Btop1", "B, top-passage reformulation", "B_t2"),
                           ("PCCrepeat", "PC-C, repeated run", "PCC")):
        x = S[f"2w.s.{cfg}"]
        bl = {"C_t3": "C, 3 hops", "C_t4": "C, 4 hops", "A_k3": "A (repeat)", "B_t2": "B (repeat)", "PCC": "PC-C (original)"}.get(base, base)
        rows.append([lab, n3(x["em"]), n3(x["f1"]), intc(x["tokens"]), bl, ci(C[f"2w.s.{cfg}-{base}"]["all.em"])])
    table("diag2w", "Further configurations on the 2WikiMultiHopQA evaluation sample (unmasked graph). Each configuration is compared with a baseline from the same group of runs: A and B diagnostics with the October repeat runs of A and B, source passages with the original PC-C run made with it, and the three- and four-hop runs with the ablation runs at the same budget. " + DAGGER, "tab:diag2w", "lrrrlc",
          ["Configuration", "EM", "F1", "Tokens", "vs.", r"$\Delta$EM [95\% CI]"], rows, size=r"\footnotesize")


def t_latency_noise() -> None:
    rows = []
    for s, lab in (("A", "A"), ("B", "B"), ("C", "C"), ("PCC", "PC-C")):
        x = S[f"2w.l.{s}"]
        rows.append([lab, intc(x["tokens"]), f"{x['latency_median']:.2f}", f"{x['wall_median']:.2f}", f"{x['wall_seconds']:.2f}"])
    table("latency", "End-to-end time per question, measured on the first 100 questions of the 2WikiMultiHopQA evaluation sample with the systems run one at a time and nothing else running. API is the time inside the model call; wall-clock includes embedding, indexing, linking and edge scoring.",
          "tab:latency", "lrrrr", ["System", "Tokens", "API median (s)", "Wall median (s)", "Wall mean (s)"], rows)
    nd = D["nondet"]
    rows = []
    for s, lab, runs in (("A", "A", "September and October runs"), ("B", "B", "September and October runs"), ("C", "C", "September and October runs"), ("PCC", "PC-C", "original and repeat")):
        x = nd[s]
        rows.append([lab, runs, pct(x["flip"]), n3(x["em_a"]), n3(x["em_b"])])
    table("noise", "Run-to-run variation: the same configuration run twice on the same 1,000 questions with temperature zero.",
          "tab:noise", "llrrr", ["System", "Runs compared", "Answers that changed", "EM (first)", "EM (second)"], rows)


def t_coverage() -> None:
    rows = []
    for qs, qn in (("s", "Evaluation"), ("h", "Held-out")):
        cv = D["misc"][f"cov.{qs}"]
        for t in T2W:
            x = cv[t]
            rows.append([qn if t == T2W[0] else "", TNAME[t], str(x["n"]), pct(x["repr_share"]), pct(x["mean_cov"]), f"{x['full']} ({pct(x['full_share'])})"])
        rows.append(["", "All", "1000", "--", pct(cv["mean_cov"]), f"{cv['full']} ({pct(cv['full_share'])})"])
    table("coverage", "Coverage of the questions' gold reasoning chains in the training-split graph. Representable is the share of a question's gold triples whose two ends are both entities (literal values such as dates can never be edges); coverage is the share of all gold triples present as edges; full chain counts questions whose every gold triple is present.",
          "tab:coverage", "llrrrr", ["Set", "Type", "$n$", "Representable", "Coverage", "Full chain present"], rows, midrules=(5,), size=r"\footnotesize")
    rows = []
    for qs, qn in (("s", "Evaluation"), ("h", "Held-out")):
        cv = D["misc"][f"cov.{qs}"]
        n = {"full": cv["full"], "partial": cv["partial"], "none": cv["none"]}
        for g, gl in (("full", "Full chain present"), ("partial", "Partly present"), ("none", "No gold triple present")):
            v = cv["vsB.PCCtrain"][g]
            rows.append([qn if g == "full" else "", gl, str(n[g]), n3(cv["em.A"][g]), n3(cv["em.B"][g]), n3(cv["em.Ctrain"][g]), n3(cv["em.PCCtrain"][g]),
                         f"{sg(v[0])} [{n3(v[1])}, {n3(v[2])}]"])
    table("coverage_em", "Exact match split by how much of the question's gold chain the training-split graph contains. The split is observational: chain presence is not assigned at random and is strongly associated with question type.",
          "tab:coverage-em", "llrrrrrc", ["Set", "Gold chain in graph", "$n$", "A", "B", "C", "PC-C", "PC-C $-$ B"], rows, midrules=(3,), size=r"\scriptsize")


def t_verify() -> None:
    m = D["misc"]
    rows = []
    for k, lab in (("correct", "Fact stated by the source passage"), ("false_merge", "A merged node joins different entities"), ("missed_merge", "An unmerged node is the same entity")):
        x = m[f"verify.{k}"]
        rows.append([lab, f"{x['k']} / {x['n']}", pct(x["k"] / x["n"], 0), f"[{pct(x['lo'])}, {pct(x['hi'])}]"])
    table("verify", "Manual check of 50 randomly sampled HotpotQA graph edges (seed 42), judged by a team member against the source passages. Intervals are 95\\% Wilson intervals.",
          "tab:verify", "lrrr", ["Judgement", "Count", "Share", "95\\% CI"], rows)


def t_hyper() -> None:
    a = D["misc"]["adaptive_thr"]
    rows = [["Language model", "gpt-4o-mini, snapshot gpt-4o-mini-2024-07-18, temperature 0, max.\\ 300 completion tokens"],
            ["Encoder", "all-MiniLM-L6-v2, 384 dimensions, unit-normalised"],
            ["Passage index", "FAISS flat inner-product index per question (10 passages)"],
            ["Passages per retrieval round $k$", "3"],
            ["Budget $T_B$, $T_C$", "2 (swept 1--4)"],
            ["Backstop", "4 hops, 3 model calls (never reached in any reported run)"],
            ["Dead-end threshold $\\theta$", "0.45 (swept 0.35--0.55 afterwards)"],
            ["Triple template", "``\\{s\\}'s \\{r\\} is \\{o\\}.''"],
            ["Linker (learned)", "rapidfuzz token-sort ratio $\\geq 85$, top 10 candidates, up to 15 triples per candidate"],
            ["Adaptive threshold $\\tau$", f"{a['2wikimultihopqa']['tau']:.3f} (2WikiMultiHopQA), {a['hotpotqa']['tau']:.3f} (HotpotQA); cap 4 hops"],
            ["Samples", "1,000 questions, seed 42; held-out 1,000, seed 7"],
            ["Bootstrap", "paired, 10,000 resamples, seed 42"]]
    table("hyper", "Settings shared by every reported run unless a table states otherwise.", "tab:hyper", "lp{0.62\\linewidth}", ["Setting", "Value"], rows, size=r"\footnotesize")


def t_appendix() -> None:
    al = D["alias"]["table"]
    rows = []
    for r in al:
        rows.append([str(r["run"]).replace("_", "\\_"), n3(r["em"]), n3(r["em_alias"])] + [n3(r[f"em_alias_{t}"]) for t in T2W])
    table("alias", "Alias-aware exact match on 2WikiMultiHopQA. Evaluation sample, unmasked graph. A prediction is also counted correct if it matches an alias or demonym of the gold answer's Wikidata entity; answers that are dates, numbers or yes/no have no aliases.",
          "tab:alias", "lrrrrrr", ["Run", "EM", "Alias EM", "Comp.", "Inf.", "Comp.", "Br.-comp."], rows, size=r"\scriptsize")
    with open(OUT / "alias.tex") as f:
        txt = f.read().replace("& Comp. & Inf. & Comp. & Br.-comp.", "& Compositional & Inference & Comparison & Bridge-comp.")
    (OUT / "alias.tex").write_text(txt)
    rows = []
    for qs, qn in (("s", "Evaluation"), ("h", "Held-out")):
        for t in T2W:
            vals = [S[f"2w.{qs}.{k}"][f"f1_{t}"] for k in ("A", "B", "C", "PCC", "Ctrain", "PCCtrain")]
            rows.append([qn if t == T2W[0] else "", TNAME[t]] + bold_best([n3(v) for v in vals], vals))
    table("types_f1", "F1 by question type on 2WikiMultiHopQA. C and PC-C are given with the unmasked graph and with the training-split graph (train). Best value per row in bold.",
          "tab:types-f1", "llrrrrrr", ["Set", "Type", "A", "B", "C", "PC-C", "C (train)", "PC-C (train)"], rows, midrules=(4,), size=r"\footnotesize")


def main() -> None:
    for f in (t_datasets, t_graphs, t_prompts, t_main, t_main_cmp, t_settings, t_types_train, t_types_all, t_main_types, t_hop2,
              t_ablations, t_theta, t_linking, t_adaptive, t_costs, t_hotpot, t_diag2w, t_latency_noise, t_coverage, t_verify, t_hyper, t_appendix):
        f()
    print(f"tables -> {OUT}: {sorted(p.name for p in OUT.glob('*.tex'))}")


if __name__ == "__main__":
    main()
