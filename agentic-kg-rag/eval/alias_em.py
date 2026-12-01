"""
Alias-aware exact match for 2WikiMultiHopQA: a secondary metric.

Standard EM (`eval.metrics.exact_match`) credits a prediction only if it
matches the gold answer string after normalization, so "Cahiers du
cinema" scores 0 against "Cahiers du cinéma", and "Austrian" against
"Austria". 2WikiMultiHopQA ships a Wikidata alias table
(`id_aliases.json`) for the entity behind every entity-valued answer,
which allows a looser but still principled criterion: a prediction is
also correct if it matches, after the same normalization, any alias or
demonym of the gold answer's Wikidata entity (`answer_id`).

This is reported alongside standard EM, never in place of it. Standard
EM remains the headline metric, so results stay comparable with
published 2WikiMultiHopQA numbers and with HotpotQA, which ships no
alias table and therefore has no alias-aware variant. Answers that are
literals (dates, numbers, yes/no) have no `answer_id` and no aliases,
so for them alias-aware EM equals standard EM.

The alias table contains some noise for well-known entities (for
Austria: the country code "at", a flag emoji, an unrelated phrase), so
aliases that normalize to fewer than three characters are ignored.

Usage:
    python -m eval.alias_em
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from eval.harness import RESULTS_DIR
from eval.metrics import normalize_answer

MIN_ALIAS_LENGTH = 3

RUN_FILES = {
    "main": {f"System {s.upper()}": RESULTS_DIR / f"system_{s}_full.csv" for s in "abc"},
    "linking": {
        "C, question-named gold IDs": RESULTS_DIR / "linking" / "C_t2_k3_questiongold.csv",
        "C, learned linker": RESULTS_DIR / "linking" / "C_t2_k3_learned.csv",
    },
}


def gold_alias_sets() -> dict[str, set[str]]:
    """Normalized acceptable answers per question: the gold string plus its entity's aliases."""
    from data.load_2wiki import load_2wiki, load_id_aliases

    aliases = load_id_aliases()
    sets = {}
    for example in load_2wiki(n=1000, seed=42):
        accepted = {normalize_answer(example.answer)}
        entry = aliases.get(example.answer_id or "", {})
        for alias in entry.get("aliases", []) + entry.get("demonyms", []):
            normalized = normalize_answer(alias)
            if len(normalized) >= MIN_ALIAS_LENGTH:
                accepted.add(normalized)
        sets[example.qid] = accepted
    return sets


def add_alias_em(df: pd.DataFrame, accepted: dict[str, set[str]]) -> pd.DataFrame:
    """Return `df` with an `em_alias` column (1 if the prediction matches any accepted form)."""
    df = df.copy()
    predicted = df["predicted_answer"].fillna("").astype(str).map(normalize_answer)
    df["em_alias"] = [int(p in accepted[q]) for p, q in zip(predicted, df["qid"])]
    return df


def summary_table() -> pd.DataFrame:
    accepted = gold_alias_sets()
    rows = []
    run_files = dict(RUN_FILES["main"])
    run_files.update({name: path for name, path in RUN_FILES["linking"].items() if path.exists()})
    ablations = RESULTS_DIR / "ablations"
    run_files.update({f"ablation {p.stem}": p for p in sorted(ablations.glob("*.csv")) if p.stem != "summary"})
    for name, path in run_files.items():
        df = add_alias_em(pd.read_csv(path), accepted)
        if not (df["em_alias"] >= df["em"]).all():
            raise AssertionError(f"{name}: alias-aware EM below standard EM on some row")
        row = {"run": name, "n": len(df), "em": df["em"].mean(), "em_alias": df["em_alias"].mean(),
               "gain": df["em_alias"].mean() - df["em"].mean()}
        for qtype, group in df.groupby("question_type"):
            row[f"em_{qtype}"] = group["em"].mean()
            row[f"em_alias_{qtype}"] = group["em_alias"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_alias(n_resamples: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """Paired bootstrap 95% intervals on alias-aware EM differences between the main systems."""
    accepted = gold_alias_sets()
    runs = {s: add_alias_em(pd.read_csv(p), accepted).set_index("qid") for s, p in RUN_FILES["main"].items()}
    order = runs["System A"].index
    em = {s.split()[-1]: df.loc[order, "em_alias"].values for s, df in runs.items()}
    rng = np.random.default_rng(seed)
    rows = []
    for x, y in (("A", "B"), ("B", "C"), ("A", "C")):
        diff = em[x] - em[y]
        idx = rng.integers(0, len(diff), size=(n_resamples, len(diff)))
        means = diff[idx].mean(axis=1)
        low, high = np.percentile(means, [2.5, 97.5])
        rows.append({"comparison": f"{x} - {y}", "difference": diff.mean(), "ci_low": low, "ci_high": high,
                     "excludes_zero": bool(low > 0 or high < 0)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = RESULTS_DIR / "final"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    table = summary_table()
    table.to_csv(out / "alias_em_2wiki.csv", index=False)
    print(table[["run", "n", "em", "em_alias", "gain"]].round(3).to_string(index=False))
    boot = bootstrap_alias()
    boot.to_csv(out / "bootstrap_alias_em_2wiki.csv", index=False)
    print(boot.round(3).to_string(index=False))
