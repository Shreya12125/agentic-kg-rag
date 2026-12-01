"""
Every number reported in the thesis, computed from the stored result files.

The thesis text never states a result directly: `scripts/make_macros.py`
turns the dictionary built here into LaTeX macros, and
`scripts/make_tables.py` / `scripts/make_figures.py` build the tables and
figures from the same dictionary and the same per-question files. No LLM
call is made; the datasets are loaded (and downloaded once if absent) only
for dataset and graph statistics.

    python -m scripts.thesis_data        # writes thesis/generated/results.json
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
R, V = ROOT / "results", ROOT / "review" / "runs"
OUT = ROOT / "thesis" / "generated" / "results.json"
SEED, NB = 42, 10_000
TYPES_2W = ["compositional", "inference", "comparison", "bridge_comparison"]
TYPES_HQ = ["bridge", "comparison"]
PRICE_IN, PRICE_OUT = 0.15e-6, 0.60e-6  # gpt-4o-mini list price per token, USD
ABSTAIN = re.compile(r"unknown|not provided|not mentioned|cannot|no information", re.I)

# Per-question result files, by (dataset, question set, configuration).
FILES = {
    ("2w", "s", "A"): R / "system_a_full.csv",
    ("2w", "s", "B"): R / "system_b_full.csv",
    ("2w", "s", "C"): R / "system_c_full.csv",
    ("2w", "s", "PCC"): R / "improvements/2wikimultihopqa_C_cond.csv",
    ("2w", "s", "Cmask"): V / "sample_C_masked.csv",
    ("2w", "s", "PCCmask"): V / "sample_PCC_masked.csv",
    ("2w", "s", "Ctrain"): V / "train_graph/traingraph_sample_C.csv",
    ("2w", "s", "PCCtrain"): V / "train_graph/traingraph_sample_PCC.csv",
    ("2w", "s", "PCCrepeat"): V / "sample_PCC_repeat.csv",
    ("2w", "s", "PCCsrc"): R / "improvements/2wikimultihopqa_C_cond_src.csv",
    ("2w", "s", "PCCqgold"): R / "improvements/2wikimultihopqa_C_cond_qgold.csv",
    ("2w", "s", "PCClearned"): R / "improvements/2wikimultihopqa_C_cond_learned.csv",
    ("2w", "s", "PCCt3"): R / "improvements/2wikimultihopqa_C_cond_t3.csv",
    ("2w", "s", "PCCt4"): R / "improvements/2wikimultihopqa_C_cond_t4.csv",
    ("2w", "s", "Aall10"): R / "improvements/2wikimultihopqa_A_all10.csv",
    ("2w", "s", "Aclosed"): R / "improvements/2wikimultihopqa_A_closedbook.csv",
    ("2w", "s", "Cqgold"): R / "linking/C_t2_k3_questiongold.csv",
    ("2w", "s", "Clearned"): R / "linking/C_t2_k3_learned.csv",
    ("2w", "s", "Cadapt"): R / "adaptive/2wikimultihopqa_C_adaptive.csv",
    ("2w", "s", "Badapt"): R / "adaptive/2wikimultihopqa_B_adaptive.csv",
    ("2w", "s", "Btop1"): V / "sample_B_top1.csv",
    ("2w", "h", "A"): V / "heldout_A.csv",
    ("2w", "h", "B"): V / "heldout_B.csv",
    ("2w", "h", "C"): V / "heldout_C.csv",
    ("2w", "h", "PCC"): V / "heldout_PCC.csv",
    ("2w", "h", "Cmask"): V / "heldout_C_masked.csv",
    ("2w", "h", "PCCmask"): V / "heldout_PCC_masked.csv",
    ("2w", "h", "Ctrain"): V / "train_graph/traingraph_heldout_C.csv",
    ("2w", "h", "PCCtrain"): V / "train_graph/traingraph_heldout_PCC.csv",
    ("hq", "s", "A"): R / "hotpotqa/system_a.csv",
    ("hq", "s", "B"): R / "hotpotqa/system_b.csv",
    ("hq", "s", "C"): R / "hotpotqa/system_c.csv",
    ("hq", "s", "PCC"): R / "improvements/hotpotqa_C_cond.csv",
    ("hq", "s", "PCCsrc"): R / "improvements/hotpotqa_C_cond_src.csv",
    ("hq", "s", "Ct4"): R / "improvements/hotpotqa_C_t4.csv",
    ("hq", "s", "Bt4"): R / "improvements/hotpotqa_B_t4.csv",
    ("hq", "s", "Aall10"): R / "improvements/hotpotqa_A_all10.csv",
    ("hq", "s", "Aclosed"): R / "improvements/hotpotqa_A_closedbook.csv",
    ("hq", "s", "Cadapt"): R / "adaptive/hotpotqa_C_adaptive.csv",
    ("hq", "s", "Badapt"): R / "adaptive/hotpotqa_B_adaptive.csv",
}
for k in (1, 2, 3, 5):
    FILES[("2w", "s", f"A_k{k}")] = R / f"ablations/A_k{k}.csv"
for t in (1, 2, 3, 4):
    for s in ("B", "C", "Cnotrav"):
        FILES[("2w", "s", f"{s}_t{t}")] = R / f"ablations/{s}_t{t}_k3.csv"
for k in (1, 2, 5):
    for s in ("B", "C"):
        FILES[("2w", "s", f"{s}_k{k}")] = R / f"ablations/{s}_t2_k{k}.csv"
for th in ("0.35", "0.40", "0.50", "0.55"):
    FILES[("2w", "s", f"C_th{th}")] = V / f"sample_C_theta{th}.csv"
    FILES[("2w", "s", f"PCC_th{th}")] = V / f"sample_PCC_theta{th}.csv"
FILES[("2w", "s", "C_th0.45")] = R / "ablations/C_t2_k3.csv"
FILES[("2w", "s", "PCC_th0.45")] = V / "sample_PCC_repeat.csv"
for s in ("A", "B", "C", "PCC"):
    FILES[("2w", "l", s)] = V / f"latency_{s}.csv"

_cache: dict = {}


def load(ds: str, qs: str, cfg: str) -> pd.DataFrame:
    key = (ds, qs, cfg)
    if key not in _cache:
        d = pd.read_csv(FILES[key]).set_index("qid")
        n = 100 if qs == "l" else 1000
        assert len(d) == n and d.index.is_unique, FILES[key]
        _cache[key] = d
    return _cache[key]


def boot(d: np.ndarray) -> tuple[float, float, float]:
    idx = np.random.default_rng(SEED).integers(0, len(d), (NB, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def mcnemar(x: np.ndarray, y: np.ndarray) -> float:
    b, c = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
    return float(binomtest(b, b + c).pvalue) if b + c else 1.0


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def summary(d: pd.DataFrame, types: list[str]) -> dict:
    out = {"n": len(d), "em": d.em.mean(), "f1": d.f1.mean(), "tokens": d.total_tokens.mean(),
           "latency_median": d.latency_seconds.median(), "calls": d.llm_calls.mean(),
           "truncated": int(d.truncated.sum()), "abstain": d.predicted_answer.astype(str).str.contains(ABSTAIN).mean()}
    for col in ("graph_hops", "hops_used", "wall_seconds"):
        if col in d:
            out[col] = d[col].mean()
    if "dead_ends" in d:
        out["dead_end_rate"] = (d.dead_ends > 0).mean()
    if "wall_seconds" in d:
        out["wall_median"] = d.wall_seconds.median()
        out["latency_mean"] = d.latency_seconds.mean()
        out["nonllm_mean"] = (d.wall_seconds - d.latency_seconds).mean()
    for t in types:
        k = d.question_type == t
        out[f"em_{t}"] = d.em[k].mean()
        out[f"f1_{t}"] = d.f1[k].mean()
        out[f"n_{t}"] = int(k.sum())
    return out


def compare(a: pd.DataFrame, b: pd.DataFrame, types: list[str]) -> dict:
    b = b.loc[a.index]
    out = {}
    for t in ["all"] + types:
        k = np.ones(len(a), bool) if t == "all" else (a.question_type == t).values
        for m in ("em", "f1"):
            dm, lo, hi = boot((a[m].values - b[m].values)[k].astype(float))
            out[f"{t}.{m}"] = {"d": dm, "lo": lo, "hi": hi, "sig": not (lo <= 0 <= hi)}
        out[f"{t}.p"] = mcnemar(a.em.values[k], b.em.values[k])
        out[f"{t}.n"] = int(k.sum())
        dd = (a.em.values - b.em.values)[k].astype(float)
        out[f"{t}.mde"] = float(2.8 * dd.std(ddof=1) / math.sqrt(len(dd))) if len(dd) > 1 else float("nan")
    return out


def results_section() -> dict:
    S: dict = {"summary": {}, "cmp": {}}
    for (ds, qs, cfg) in FILES:
        S["summary"][f"{ds}.{qs}.{cfg}"] = summary(load(ds, qs, cfg), TYPES_2W if ds == "2w" else TYPES_HQ)
    pairs = []
    for qs in ("s", "h"):
        for base in ("A", "B"):
            for cfg in ("C", "PCC", "Cmask", "PCCmask", "Ctrain", "PCCtrain"):
                pairs.append(("2w", qs, cfg, base))
        pairs += [("2w", qs, "B", "A"), ("2w", qs, "PCC", "C"), ("2w", qs, "PCCmask", "Cmask"),
                  ("2w", qs, "PCCtrain", "Ctrain"), ("2w", qs, "Cmask", "C"), ("2w", qs, "PCCmask", "PCC"),
                  ("2w", qs, "Ctrain", "C"), ("2w", qs, "PCCtrain", "PCC"), ("2w", qs, "PCCtrain", "PCCmask")]
    pairs += [("2w", "s", c, b) for c, b in [
        ("PCCrepeat", "PCC"), ("PCCsrc", "PCC"), ("PCCsrc", "B"), ("PCCqgold", "Cqgold"), ("PCCqgold", "B"),
        ("PCClearned", "Clearned"), ("PCClearned", "B"), ("PCCt3", "C_t3"), ("PCCt3", "B_t3"), ("PCCt4", "C_t4"),
        ("PCCt4", "B_t4"), ("Aall10", "A"), ("Aclosed", "A"), ("Cqgold", "C_t2"), ("Clearned", "Cqgold"),
        ("Clearned", "B_t2"), ("Btop1", "B"), ("PCC", "Btop1"), ("PCCmask", "Btop1"), ("PCCtrain", "Btop1"),
        ("Cadapt", "C_t4"), ("Badapt", "B_t4"), ("Cadapt", "C"), ("Badapt", "B"),
        ("C_t1", "B_t1"), ("C_t2", "B_t2"), ("C_t3", "B_t3"), ("C_t4", "B_t4"), ("Cnotrav_t2", "B_t2"),
        ("C_t2", "Cnotrav_t2"), ("A_k3", "A"), ("B_t2", "B"), ("C_t2", "C")]]
    # Like-for-like pairs within the October repeat runs (A_k3, B_t2, C_t2, PCCrepeat): sweeps, ablations
    # and diagnostics are compared against the repeat baseline, never against the September originals.
    pairs += [("2w", "s", c, b) for c, b in [
        ("PCCrepeat", "B_t2"), ("PCCrepeat", "C_t2"), ("PCClearned", "B_t2"), ("Aall10", "A_k3"), ("Aclosed", "A_k3"),
        ("Btop1", "B_t2"), ("PCCrepeat", "Btop1")]]
    pairs += [("2w", "s", f"PCC_th{t}", f"C_th{t}") for t in ("0.35", "0.40", "0.45", "0.50", "0.55")]
    pairs += [("2w", "s", f"{s}_th{t}", "B_t2") for t in ("0.35", "0.40", "0.45", "0.50", "0.55") for s in ("C", "PCC")]
    pairs += [("hq", "s", c, b) for c, b in [
        ("B", "A"), ("C", "B"), ("C", "A"), ("PCC", "C"), ("PCC", "B"), ("PCCsrc", "PCC"), ("PCCsrc", "B"),
        ("Ct4", "C"), ("Ct4", "Bt4"), ("Bt4", "B"), ("Aall10", "A"), ("Aclosed", "A"), ("Bt4", "Aall10"),
        ("Cadapt", "Ct4"), ("Badapt", "Bt4"), ("Cadapt", "C"), ("Badapt", "B")]]
    for ds, qs, a, b in pairs:
        types = TYPES_2W if ds == "2w" else TYPES_HQ
        S["cmp"][f"{ds}.{qs}.{a}-{b}"] = compare(load(ds, qs, a), load(ds, qs, b), types)
    # Equivalence of adaptive and fixed four-hop budgets (TOST at +/-0.02 via a 90% interval).
    S["equiv"] = {}
    for ds, a, b in (("2w", "Cadapt", "C_t4"), ("2w", "Badapt", "B_t4"), ("hq", "Cadapt", "Ct4"), ("hq", "Badapt", "Bt4")):
        x, y = load(ds, "s", a), load(ds, "s", b).loc[load(ds, "s", a).index]
        d = (x.em - y.em).values.astype(float)
        idx = np.random.default_rng(SEED).integers(0, len(d), (NB, len(d)))
        lo, hi = np.percentile(d[idx].mean(1), [5, 95])
        S["equiv"][f"{ds}.{a}-{b}"] = {"d": d.mean(), "lo90": lo, "hi90": hi, "equivalent": bool(-0.02 < lo and hi < 0.02)}
    return S


def nondeterminism() -> dict:
    out = {}
    for name, a, b in (("A", ("2w", "s", "A"), ("2w", "s", "A_k3")), ("B", ("2w", "s", "B"), ("2w", "s", "B_t2")),
                       ("C", ("2w", "s", "C"), ("2w", "s", "C_t2")), ("PCC", ("2w", "s", "PCC"), ("2w", "s", "PCCrepeat"))):
        x, y = load(*a), load(*b).loc[load(*a).index]
        out[name] = {"flip": (x.predicted_answer_normalized.astype(str) != y.predicted_answer_normalized.astype(str)).mean(),
                     "em_a": x.em.mean(), "em_b": y.em.mean(), "em_diff": abs(x.em.mean() - y.em.mean())}
    out["max_em_diff"] = max(v["em_diff"] for v in out.values() if isinstance(v, dict))
    out["min_flip"] = min(v["flip"] for v in out.values() if isinstance(v, dict))
    out["max_flip"] = max(v["flip"] for v in out.values() if isinstance(v, dict))
    out["fingerprints_pilot"] = int(pd.concat([pd.read_csv(f) for f in sorted((V / "pilot").glob("heldout_*.csv"))])
                                    ["system_fingerprint"].nunique())
    out["fingerprint_calls_pilot"] = int(sum(len(pd.read_csv(f)) for f in sorted((V / "pilot").glob("heldout_*.csv"))))
    return out


def offline_sections() -> dict:
    out = {}
    h = pd.read_csv(ROOT / "review/repro/hop2_table.csv")
    for _, r in h.iterrows():
        out[f"hop2.{'s' if r.set == 'sample' else 'h'}.{'q' if r['mode'] == 'question' else 'c'}.{r.quantity}"] = float(r.reproduced)
    pq = pd.read_csv(ROOT / "review/repro/hop2_per_question.csv")
    q = pq[(pq.set == "sample") & (pq["mode"] == "question")]
    c = pq[(pq.set == "sample") & (pq["mode"] == "conditioned")]
    de = q[q.dead_end]
    out["hop2.s.q.gold_score_dead_mean"] = de.gold_score.mean()
    out["hop2.s.q.gold_score_adv_mean"] = q[~q.dead_end].gold_score.mean()
    out["hop2.s.q.gold_score_mean"] = q.gold_score.mean()
    out["hop2.s.c.gold_score_mean"] = c.gold_score.mean()
    out["hop2.s.single_candidate"] = int((q.n_candidates == 1).sum())
    t = pd.read_csv(ROOT / "review/repro/threshold_calibration.csv").set_index("quantity").reproduced
    out["thr"] = {k: float(v) for k, v in t.items()}
    return out


def dataset_and_graph() -> dict:
    from data.kg_2wiki import load_dense_graph
    from data.load_2wiki import load_2wiki, load_raw_records
    from data.load_hotpotqa import load_hotpotqa

    out: dict = {}
    dev = load_2wiki(n=None)
    s = load_2wiki(n=1000, seed=SEED)
    taken = {e.qid for e in s}
    held = random.Random(7).sample([e for e in dev if e.qid not in taken], 1000)
    out["2w.dev"] = len(dev)
    out["2w.train_records"] = sum(1 for _ in load_raw_records("train"))
    out["2w.types.s"] = Counter(e.question_type for e in s)
    out["2w.types.h"] = Counter(e.question_type for e in held)
    out["2w.overlap_s_h"] = len(taken & {e.qid for e in held})
    out["2w.two_triple_share"] = float(np.mean([len(e.evidences) == 2 for e in s]))
    out["2w.empty_evid"] = {t: sum(1 for e in s if e.question_type == t and len(e.evidences_id) != len(e.evidences)) for t in TYPES_2W}
    out["2w.bc_len"] = Counter(len(e.evidences) for e in s if e.question_type == "bridge_comparison")
    seeds = {q for e in s for q in e.entity_ids}
    for lab, splits in (("devtrain", ("dev", "train")), ("dev", ("dev",)), ("train", ("train",))):
        g = load_dense_graph(splits)
        pres = [q for q in seeds if q in g]
        nz = [d for _, d in g.out_degree() if d > 0]
        out[f"2w.kg.{lab}"] = {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(), "seeds": len(seeds),
                               "present": len(pres), "multi": sum(g.out_degree(q) > 1 for q in pres),
                               "outdeg_nonzero": float(np.mean(nz))}
    hp = load_hotpotqa(n=None)
    hs = load_hotpotqa(n=1000, seed=SEED)
    out["hq.dev"] = len(hp)
    out["hq.types_all"] = Counter(e.question_type for e in hp)
    out["hq.types.s"] = Counter(e.question_type for e in hs)
    out["hq.ten_passages"] = sum(len(e.passages) == 10 for e in hs)
    out["hq.two_support_all"] = sum(sum(p.is_supporting for p in e.passages) == 2 for e in hp)
    uniq = {(p.title, p.text) for e in hs for p in e.passages}
    out["hq.unique_passages"] = len(uniq)
    out["hq.unique_titles"] = len({t for t, _ in uniq})
    # Retrieval sanity check on the first 50 questions of each sample.
    from retrieval.faiss_index import PassageIndex
    for lab, exs in (("2w", s[:50]), ("hq", hs[:50])):
        top1 = top3 = 0
        for e in exs:
            sup = [h.passage.is_supporting for h in PassageIndex(e.passages).search(e.question, k=3)]
            top1 += sup[0]
            top3 += any(sup)
        out[f"{lab}.retrieval_top1"], out[f"{lab}.retrieval_top3"] = top1, top3
    # HotpotQA extracted graph and its connectivity.
    from data.kg_hotpotqa import canonicalize, load_extracted_graph
    g = load_extracted_graph()
    out["hq.kg"] = {"nodes": g.number_of_nodes(), "edges": g.number_of_edges()}
    num = [n for n in g if str(n).replace(" ", "").isdigit()]
    out["hq.kg"]["numeric_nodes"] = len(num)
    out["hq.kg"]["numeric_out_edges"] = int(sum(g.out_degree(n) for n in num))
    sup_seeds = {canonicalize(t) for e in hs for t, _ in e.supporting_facts}
    present = [x for x in sup_seeds if x in g]
    out["hq.kg"].update({"seeds": len(sup_seeds), "seeds_present": len(present), "seeds_multi": sum(g.out_degree(x) > 1 for x in present)})
    linked, loose, tot = Counter(), Counter(), Counter()
    linked_ids = []
    for e in hs:
        a, b = [canonicalize(t) for t in dict.fromkeys(t for t, _ in e.supporting_facts)]
        tot[e.question_type] += 1
        if a in g and b in g and (g.has_edge(a, b) or g.has_edge(b, a)):
            linked[e.question_type] += 1
            if e.question_type == "bridge":
                linked_ids.append(e.qid)

        def near(x, y):
            return x in g and any(y in v or v in y for v in g.successors(x) if len(v) > 3)
        if near(a, b) or near(b, a):
            loose[e.question_type] += 1
    out["hq.link"] = {"bridge": linked["bridge"], "comparison": linked["comparison"], "n_bridge": tot["bridge"],
                      "n_comparison": tot["comparison"], "loose_bridge": loose["bridge"], "loose_comparison": loose["comparison"]}
    out["hq.link"]["bridge_ci"] = wilson(linked["bridge"], tot["bridge"])
    out["hq.link"]["loose_comparison_ci"] = wilson(loose["comparison"], tot["comparison"])
    out["hq.linked_ids"] = linked_ids
    return out


def extraction_and_costs() -> dict:
    out: dict = {}
    ex = [json.loads(l) for l in open(R / "kg_hotpotqa/extractions.jsonl")]
    pt, ct = sum(r["prompt_tokens"] for r in ex), sum(r["completion_tokens"] for r in ex)
    out["extract"] = {"calls": len(ex), "prompt": pt, "completion": ct, "tokens": pt + ct, "usd": pt * PRICE_IN + ct * PRICE_OUT,
                      "latency_sum": sum(r["latency_seconds"] for r in ex), "truncated": sum(bool(r["truncated"]) for r in ex),
                      "parse_error": sum(bool(r["parse_error"]) for r in ex),
                      "triples": sum(len(r["triples"]) for r in ex)}
    pil = []
    for f in ("pilot_extractions_prompt_v1", "pilot_extractions_prompt_v2", "pilot_extractions"):
        rr = [json.loads(l) for l in open(R / f"kg_hotpotqa/{f}.jsonl")]
        ts = [t for r in rr for t in r["triples"]]
        rels = Counter(t[1].lower() for t in ts)
        pil.append({"usd": sum(r["prompt_tokens"] * PRICE_IN + r["completion_tokens"] * PRICE_OUT for r in rr),
                    "triples": len(ts), "distinct_rel": len(rels), "long_obj": sum(len(t[2].split()) > 8 for t in ts),
                    "generic": sum(t[0].lower() in _GENERIC or t[2].lower() in _GENERIC for t in ts)})
    out["pilots"] = pil
    out["extract"]["usd_with_pilots"] = out["extract"]["usd"] + sum(p["usd"] for p in pil)
    cc = pd.read_csv(R / "kg_construction_cost.csv")
    tw = cc[(cc.dataset == "2wikimultihopqa") & (cc.stage == "total")]
    out["build2w"] = {"min": tw.seconds.min(), "max": tw.seconds.max(), "mean": tw.seconds.mean(), "sd": tw.seconds.std(ddof=1),
                      "mem_min_gb": tw.peak_memory_mb.min() / 1024, "mem_max_gb": tw.peak_memory_mb.max() / 1024,
                      "parse_mean": cc[(cc.dataset == "2wikimultihopqa") & (cc.stage == "parse")].seconds.mean(),
                      "build_mean": cc[(cc.dataset == "2wikimultihopqa") & (cc.stage == "build")].seconds.mean(),
                      "records": int(tw.records.iloc[0]), "skipped_len": int(tw.skipped_length_mismatch.iloc[0]),
                      "skipped_lit": int(tw.skipped_non_qid.iloc[0])}
    hb = cc[(cc.dataset == "hotpotqa") & (cc.stage == "build")]
    out["buildhq"] = {"seconds": float(hb.seconds.iloc[0]), "mem_mb": float(cc[(cc.dataset == "hotpotqa") & (cc.stage == "total")].peak_memory_mb.iloc[0])}
    up = pd.read_csv(R / "update_cost.csv")
    out["update"] = up.to_dict(orient="records")
    hq = up[up.dataset == "hotpotqa"]
    out["update_calls"] = {"incremental": int(hq[hq.method == "incremental"].llm_calls.sum()),
                           "rebuild_each": int(hq[hq.method == "rebuild"].llm_calls.sum())}
    out["update_equiv"] = json.load(open(R / "update_cost_equivalence.json"))
    # Amortization, recomputed from tokens: construction tokens over per-query token saving.
    T, usd = out["extract"]["tokens"], out["extract"]["usd"]
    am = {}
    for lab, c, b in (("C-B", ("hq", "s", "C"), ("hq", "s", "B")), ("C-A", ("hq", "s", "C"), ("hq", "s", "A")),
                      ("Ct4-Bt4", ("hq", "s", "Ct4"), ("hq", "s", "Bt4"))):
        s = load(*b).total_tokens.mean() - load(*c).total_tokens.mean()
        am[lab] = {"saving": s, "q_tokens": T / s, "q_usd": usd / (s * PRICE_IN), "q_usd_blend": usd / (s * 0.30e-6),
                   "q_usd_x2": 2 * usd / (s * PRICE_IN), "em_gap": load(*b).em.mean() - load(*c).em.mean()}
    out["amort"] = am
    return out


_GENERIC = ('the series', 'the film', 'the company', 'the band', 'he', 'she', 'it', 'they', 'the show', 'the album',
            'the song', 'the team', 'a re-run of the series', 'much of the action', 'engagements')


def misc() -> dict:
    out: dict = {}
    sheet = pd.read_csv(ROOT / "review/repro/review_sheet_human.csv", dtype=str).fillna("")
    for col, key in (("correct (y/n)", "correct"), ("false_merge (y/n)", "false_merge"), ("missed_merge (y/n)", "missed_merge")):
        k = int((sheet[col].str.strip().str.lower() == "y").sum())
        lo, hi = wilson(k, len(sheet))
        out[f"verify.{key}"] = {"k": k, "n": len(sheet), "lo": lo, "hi": hi}
    out["verify.reassigned"] = int((sheet["reassigned, not human-verified"].str.len() > 0).sum())
    acc = json.load(open(R / "linking/accuracy.json"))
    out["link"] = {k: v for k, v in acc.items()}
    out["adaptive_thr"] = json.load(open(R / "adaptive/thresholds.json"))
    for ds, cfg in (("2w", "Cadapt"), ("2w", "Badapt"), ("hq", "Cadapt"), ("hq", "Badapt")):
        d = load(ds, "s", cfg)
        out[f"adapt.{ds}.{cfg}"] = {"at_cap": (d.hops_used >= 4).mean(), "mean_hops": d.hops_used.mean()}
    for which in ("sample", "heldout"):
        cov = pd.read_csv(ROOT / f"review/train_graph_coverage_{which}.csv").set_index("qid")
        key = "s" if which == "sample" else "h"
        o = {"full": int(cov.full.sum()), "full_share": cov.full.mean(), "mean_cov": cov.coverage.mean(),
             "partial": int(((cov.present > 0) & ~cov.full).sum()), "none": int((cov.present == 0).sum())}
        for t in TYPES_2W:
            c = cov[cov.type == t]
            o[t] = {"n": len(c), "full": int(c.full.sum()), "full_share": c.full.mean(), "mean_cov": c.coverage.mean(),
                    "repr_share": (c.representable / c.n_gold).mean()}
        o["none_cmptype_share"] = cov[cov.present == 0].type.isin(["comparison", "bridge_comparison"]).mean()
        groups = {"full": cov.full, "partial": (cov.present > 0) & ~cov.full, "none": cov.present == 0}
        for cfg in ("A", "B", "Ctrain", "PCCtrain"):
            d = load("2w", key, cfg).loc[cov.index]
            o[f"em.{cfg}"] = {g: d.em[m.values].mean() for g, m in groups.items()}
        for cfg in ("Ctrain", "PCCtrain"):
            d, b = load("2w", key, cfg).loc[cov.index], load("2w", key, "B").loc[cov.index]
            o[f"vsB.{cfg}"] = {g: boot((d.em - b.em).values[m.values].astype(float)) for g, m in groups.items()}
        out[f"cov.{key}"] = o
    # HotpotQA: path conditioning on bridge questions whose supporting passages are linked.
    return out


def hotpot_linked(link_ids: list[str]) -> dict:
    c, p, b = load("hq", "s", "C"), load("hq", "s", "PCC"), load("hq", "s", "B")
    p, b = p.loc[c.index], b.loc[c.index]
    k = c.index.isin(link_ids)
    nb = ((c.question_type == "bridge").values) & ~k
    return {"linked": {"n": int(k.sum()), "C": c.em[k].mean(), "PCC": p.em[k].mean(), "B": b.em[k].mean(),
                       "d": boot((p.em - c.em).values[k].astype(float)), "CminusB": boot((c.em - b.em).values[k].astype(float))},
            "unlinked": {"n": int(nb.sum()), "C": c.em[nb].mean(), "PCC": p.em[nb].mean(), "B": b.em[nb].mean(),
                         "d": boot((p.em - c.em).values[nb].astype(float)), "CminusB": boot((c.em - b.em).values[nb].astype(float))},
            "yesno": {s: float(load("hq", "s", s).em[load("hq", "s", s).gold_answer.astype(str).str.lower().isin(["yes", "no"])].mean())
                      for s in ("A", "B", "C")},
            "n_yesno": int(c.gold_answer.astype(str).str.lower().isin(["yes", "no"]).sum())}


def alias_em() -> dict:
    t = pd.read_csv(R / "final/alias_em_2wiki.csv")
    b = pd.read_csv(R / "final/bootstrap_alias_em_2wiki.csv")
    return {"table": t.to_dict(orient="records"), "boot": b.to_dict(orient="records")}


def derived(data: dict) -> dict:
    """Ratios and shares quoted in the text, derived from the values above."""
    S, o, dd, m = data["results"]["summary"], data["offline"], data["data"], data["misc"]
    out = {}
    for st in ("s", "h"):
        for md in ("q", "c"):
            out[f"hop2.{st}.{md}.genuine_share"] = o[f"hop2.{st}.{md}.genuine choice: correct ranked first"] / o[f"hop2.{st}.{md}.genuine choice (>1 candidate)"]
            out[f"hop2.{st}.{md}.any_share"] = o[f"hop2.{st}.{md}.correct edge ranked first"] / o[f"hop2.{st}.{md}.with any outgoing edge"]
            out[f"hop2.{st}.{md}.dead_share"] = o[f"hop2.{st}.{md}.dead ends (below 0.45)"] / o[f"hop2.{st}.{md}.with any outgoing edge"]
        out[f"hop2.{st}.correct_ratio"] = o[f"hop2.{st}.c.advanced: correct"] / o[f"hop2.{st}.q.advanced: correct"]
    out["hop2.s.single_candidate"] = o["hop2.s.q.with any outgoing edge"] - o["hop2.s.q.genuine choice (>1 candidate)"]
    for st in ("s", "h"):
        for cfg in ("PCC", "PCCmask", "PCCtrain", "C", "Ctrain"):
            out[f"tokratio.{st}.{cfg}"] = S[f"2w.{st}.{cfg}"]["tokens"] / S[f"2w.{st}.B"]["tokens"]
    out["tokratio.hq.C"] = S["hq.s.C"]["tokens"] / S["hq.s.B"]["tokens"]
    for k in ("devtrain", "dev", "train"):
        g = dd[f"2w.kg.{k}"]
        out[f"kg.{k}.present_share"] = g["present"] / g["seeds"]
    h = dd["hq.kg"]
    out["hq.seeds_present_share"] = h["seeds_present"] / h["seeds"]
    l = dd["hq.link"]
    out["hq.link.bridge_share"] = l["bridge"] / l["n_bridge"]
    out["hq.link.loose_bridge_share"] = l["loose_bridge"] / l["n_bridge"]
    out["hq.link.loose_comparison_share"] = l["loose_comparison"] / l["n_comparison"]
    out["hq.link.loose_minus_strict_pts"] = 100 * (l["loose_bridge"] - l["bridge"]) / l["n_bridge"]
    for t, n in dd["2w.empty_evid"].items():
        out[f"empty_evid_share.{t}"] = n / dd["2w.types.s"][t]
    out["verify.correct_share"] = m["verify.correct"]["k"] / m["verify.correct"]["n"]
    out["pcc_gain_s"] = S["2w.s.PCC"]["em"] - S["2w.s.C"]["em"]
    out["two_triple_pct"] = dd["2w.two_triple_share"]
    out["bc_pathlen_min"], out["bc_pathlen_max"] = min(int(x) for x in dd["2w.bc_len"]), max(int(x) for x in dd["2w.bc_len"])
    b = {r["comparison"]: r for r in data["alias"]["boot"]}
    out["alias.CminusB"] = {"d": -b["B - C"]["difference"], "lo": -b["B - C"]["ci_high"], "hi": -b["B - C"]["ci_low"]}
    # Holm adjustment over the confirmatory family: the six main system comparisons.
    fam = [("2w", "B-A"), ("2w", "C-B"), ("2w", "C-A"), ("hq", "B-A"), ("hq", "C-B"), ("hq", "C-A")]
    ps = [data["results"]["cmp"][f"{d}.s.{c}"]["all.p"] for d, c in fam]
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    for (d, c), a in zip(fam, adj):
        out[f"holm.{d}.{c}"] = a
    return out


def main() -> None:
    data = {"results": results_section(), "nondet": nondeterminism(), "offline": offline_sections(),
            "data": dataset_and_graph(), "costs": extraction_and_costs(), "misc": misc(), "alias": alias_em()}
    data["hq_linked"] = hotpot_linked(data["data"].pop("hq.linked_ids"))
    data["derived"] = derived(data)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1, default=lambda o: dict(o) if isinstance(o, Counter) else float(o)))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
