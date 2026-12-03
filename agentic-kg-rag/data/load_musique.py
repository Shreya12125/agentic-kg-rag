"""
Loading and sampling for MuSiQue (Trivedi et al., 2022), answerable setting.

Produces the same `Example` / `Passage` objects as `data.load_2wiki`, so
that Systems A, B, and C, the passage index, and the evaluation harness
run on MuSiQue unchanged.

Source
------
The validation split of the answerable setting (MuSiQue-Ans), the
authors' `musique_ans_v1.0_dev.jsonl` as mirrored on the Hugging Face
Hub (`voidful/MuSiQue`), pinned to a fixed repository revision and
checked against the file's SHA-256, so the sample drawn from it cannot
change silently. MuSiQue's test split has no public answers, so the
validation split is the evaluation pool, as it is for the other two
datasets. Records whose `answerable` flag is false are dropped before
sampling.

What the data contains
----------------------
2,417 questions in the published MuSiQue-Ans validation split, each with:

    id                      unique question identifier; its prefix
                            ("2hop__", "3hop1__", "4hop3__", ...) also
                            names the question's composition shape
    question                question text
    answer                  gold answer, surface form
    answer_aliases          further accepted surface forms; not used,
                            since scoring is against `answer` alone, as
                            for HotpotQA
    answerable              true for every question in this setting
    paragraphs              (idx, title, paragraph_text, is_supporting):
                            twenty per question, the supporting
                            paragraphs together with distractors
    question_decomposition  one sub-question per hop, each with its own
                            answer and the `idx` of the paragraph that
                            supports it (`paragraph_support_idx`)

The question type is the number of hops, i.e. the length of
`question_decomposition`: "2hop", "3hop", or "4hop". MuSiQue's finer
composition shapes (e.g. 3hop1 vs. 3hop2) are not kept.

Like HotpotQA, MuSiQue ships no Wikidata IDs, no gold triples, and no
seed entities, so `answer_id`, `entity_ids`, `evidences`, and
`evidences_id` are empty, and any knowledge graph over it must be
extracted from the passage text (`data/kg_musique.py`). Supporting
evidence is marked per paragraph, not per sentence, so each supporting
paragraph becomes one `(title, 0)` supporting fact: the 0 is a
placeholder, not a sentence index.
"""

from __future__ import annotations

import json
import random
import urllib.request
from pathlib import Path

from data.load_2wiki import RAW_DIR, Example, Passage
from data.load_hotpotqa import _sha256

_REVISION = "a7d9f9a"
_URL = (
    "https://huggingface.co/datasets/voidful/MuSiQue/resolve/"
    f"{_REVISION}/musique_ans_v1.0_dev.jsonl"
)
# Empty until the first download has been hashed; while empty, the
# file's hash is printed rather than checked.
_SHA256 = "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"

MUSIQUE_DIR = RAW_DIR / "musique"
_DEV_JSONL = MUSIQUE_DIR / "musique_ans_v1.0_dev.jsonl"

VALID_QUESTION_TYPES = {"2hop", "3hop", "4hop"}


def _download_raw(force: bool = False) -> Path:
    """Fetch the pinned validation JSONL into data/raw/musique/ and verify it."""
    MUSIQUE_DIR.mkdir(parents=True, exist_ok=True)
    if force or not _DEV_JSONL.exists():
        urllib.request.urlretrieve(_URL, _DEV_JSONL)
    actual = _sha256(_DEV_JSONL)
    if not _SHA256:
        print(f"{_DEV_JSONL} has SHA-256 {actual}; set _SHA256 in data/load_musique.py to pin it")
    elif actual != _SHA256:
        raise ValueError(f"{_DEV_JSONL} has SHA-256 {actual}, expected {_SHA256}")
    return _DEV_JSONL


def load_raw_records() -> list[dict]:
    """Return the validation split's answerable questions as plain Python records."""
    with open(_download_raw(), encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    return [r for r in records if r["answerable"]]


def _parse_record(record: dict) -> Example:
    question_type = f"{len(record['question_decomposition'])}hop"
    if question_type not in VALID_QUESTION_TYPES:
        raise ValueError(f"unrecognized question type: {question_type!r}")
    passages = [
        Passage(title=p["title"], text=p["paragraph_text"].strip(), is_supporting=p["is_supporting"])
        for p in record["paragraphs"]
    ]
    return Example(
        qid=record["id"],
        question=record["question"],
        answer=record["answer"],
        answer_id=None,
        question_type=question_type,
        entity_ids=[],
        evidences=[],
        evidences_id=[],
        supporting_facts=[[p.title, 0] for p in passages if p.is_supporting],
        passages=passages,
    )


def load_musique(n: int | None = 1000, seed: int = 42) -> list[Example]:
    """Load a reproducible random sample of MuSiQue's answerable validation questions.

    Sampling matches `load_2wiki` and `load_hotpotqa`: a plain
    `random.Random(seed).sample` over the answerable records in file
    order, not stratified by hop count.
    """
    records = load_raw_records()
    if n is not None and n < len(records):
        records = random.Random(seed).sample(records, n)
    return [_parse_record(r) for r in records]


if __name__ == "__main__":
    from collections import Counter

    examples = load_musique(n=1000, seed=42)
    print(f"Loaded {len(examples)} examples")
    print("Question type distribution:", Counter(e.question_type for e in examples))
    print("Passage counts:", dict(sorted(Counter(len(e.passages) for e in examples).items())))
    print("Supporting passages per question:", dict(sorted(Counter(sum(p.is_supporting for p in e.passages) for e in examples).items())))
    shared_title = sum(len({t for t, _ in e.supporting_facts}) < len(e.supporting_facts) for e in examples)
    print(f"Questions whose supporting passages share a title: {shared_title}/{len(examples)}")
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
