"""
Loading and sampling for HotpotQA (Yang et al., 2018), distractor setting.

Produces the same `Example` / `Passage` objects as `data.load_2wiki`, so
that Systems A, B, and C, the passage index, and the evaluation harness
run on HotpotQA unchanged.

Source
------
The validation split of the distractor setting, as mirrored on the
Hugging Face Hub (`hotpotqa/hotpot_qa`, config `distractor`), pinned to
a fixed repository revision and checked against the file's published
SHA-256, so the sample drawn from it cannot change silently. HotpotQA's
test split has no public answers, so the validation split is the
evaluation pool, as it is for 2WikiMultiHopQA.

What the data contains
----------------------
7,405 questions, each with:

    id                unique question identifier
    question          question text
    answer            gold answer, surface form; 458 are "yes"/"no"
    type              HotpotQA's own label: "bridge" (5,918) or
                      "comparison" (1,487). These are not 2Wiki's four
                      types and are kept as they are rather than mapped
                      onto them.
    level             difficulty; "hard" for every validation question
    supporting_facts  (title, sentence index) pairs; every question's
                      supporting facts span exactly two passages
    context           (title, sentences) passages: ten for 7,345
                      questions, between two and nine for the other 60

Unlike 2WikiMultiHopQA, HotpotQA ships no Wikidata IDs, no gold
reasoning-path triples, no seed entities, and no answer aliases. The
corresponding `Example` fields (`answer_id`, `entity_ids`, `evidences`,
`evidences_id`) are therefore empty. Any knowledge graph or entity
linking over HotpotQA must be built from the passage text itself.
"""

from __future__ import annotations

import hashlib
import random
import urllib.request
from pathlib import Path

from data.load_2wiki import RAW_DIR, Example, Passage

_REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"
_URL = (
    "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/"
    f"{_REVISION}/distractor/validation-00000-of-00001.parquet"
)
_SHA256 = "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"

HOTPOT_DIR = RAW_DIR / "hotpotqa"
_VALIDATION_PARQUET = HOTPOT_DIR / "validation-distractor.parquet"

VALID_QUESTION_TYPES = {"bridge", "comparison"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_raw(force: bool = False) -> Path:
    """Fetch the pinned validation parquet into data/raw/hotpotqa/ and verify it."""
    HOTPOT_DIR.mkdir(parents=True, exist_ok=True)
    if force or not _VALIDATION_PARQUET.exists():
        urllib.request.urlretrieve(_URL, _VALIDATION_PARQUET)
    actual = _sha256(_VALIDATION_PARQUET)
    if actual != _SHA256:
        raise ValueError(f"{_VALIDATION_PARQUET} has SHA-256 {actual}, expected {_SHA256}")
    return _VALIDATION_PARQUET


def load_raw_records() -> list[dict]:
    """Return the validation split as plain Python records."""
    import pandas as pd

    df = pd.read_parquet(_download_raw())
    records = []
    for row in df.itertuples(index=False):
        records.append({
            "id": row.id,
            "question": row.question,
            "answer": row.answer,
            "type": row.type,
            "level": row.level,
            "supporting_facts": [
                [str(title), int(sent_id)]
                for title, sent_id in zip(row.supporting_facts["title"], row.supporting_facts["sent_id"])
            ],
            "context": [
                [str(title), [str(sentence) for sentence in sentences]]
                for title, sentences in zip(row.context["title"], row.context["sentences"])
            ],
        })
    return records


def _parse_record(record: dict) -> Example:
    if record["type"] not in VALID_QUESTION_TYPES:
        raise ValueError(f"unrecognized question type: {record['type']!r}")
    supporting_titles = {title for title, _sent_id in record["supporting_facts"]}
    passages = [
        Passage(
            title=title,
            # HotpotQA sentences carry their own leading whitespace;
            # stripped and re-joined exactly as for 2WikiMultiHopQA.
            text=" ".join(sentence.strip() for sentence in sentences),
            is_supporting=title in supporting_titles,
        )
        for title, sentences in record["context"]
    ]
    return Example(
        qid=record["id"],
        question=record["question"],
        answer=record["answer"],
        answer_id=None,
        question_type=record["type"],
        entity_ids=[],
        evidences=[],
        evidences_id=[],
        supporting_facts=record["supporting_facts"],
        passages=passages,
    )


def load_hotpotqa(n: int | None = 1000, seed: int = 42) -> list[Example]:
    """Load a reproducible random sample of HotpotQA's validation split.

    Sampling matches `load_2wiki`: a plain `random.Random(seed).sample`
    over the split's records in file order, not stratified by type.
    """
    records = load_raw_records()
    if n is not None and n < len(records):
        records = random.Random(seed).sample(records, n)
    return [_parse_record(r) for r in records]


if __name__ == "__main__":
    from collections import Counter

    examples = load_hotpotqa(n=1000, seed=42)
    print(f"Loaded {len(examples)} examples")
    print("Question type distribution:", Counter(e.question_type for e in examples))
    print("Passage counts:", dict(sorted(Counter(len(e.passages) for e in examples).items())))
    print("Supporting passages per question:", Counter(sum(p.is_supporting for p in e.passages) for e in examples))
    print("Supporting-fact sentences per question:", dict(sorted(Counter(len(e.supporting_facts) for e in examples).items())))
    yes_no = sum(e.answer.lower() in ("yes", "no") for e in examples)
    print(f"Yes/no answers: {yes_no}/{len(examples)}")
    unique_titles = {p.title for e in examples for p in e.passages}
    print(f"Passages in the sample: {sum(len(e.passages) for e in examples)} ({len(unique_titles)} distinct titles)")

    example = examples[0]
    print("\nExample record:")
    print(f"  qid: {example.qid}")
    print(f"  type: {example.question_type}")
    print(f"  question: {example.question}")
    print(f"  answer: {example.answer!r}")
    print(f"  supporting_facts: {example.supporting_facts}")
    print(f"  passages: {len(example.passages)}; supporting: {[p.title for p in example.passages if p.is_supporting]}")
