"""
Loading and sampling for 2WikiMultiHopQA (Ho et al., 2020).

This module handles corpus acquisition only: downloading the dataset,
parsing it into typed records, sampling a fixed-size evaluation set, and
constructing the per-question retrieval corpus. Embedding, indexing, and
knowledge-graph construction are handled by separate modules.

Source and data variant
------------------------
The dataset is distributed by the authors (github.com/Alab-NII/2wikimultihop)
in two archive variants. This module uses the "data_ids" variant, which
augments the base release with Wikidata QIDs (`entity_ids`, `evidences_id`,
`answer_id`) alongside the surface-form question, answer, and evidence
fields. The QIDs are required here because System C's default entity
linker resolves question mentions against gold Wikidata entities rather than performing open-world disambiguation, and
because knowledge-graph construction keys nodes by QID rather than by
surface string, which is the correct choice given that distinct entities
can share a surface form.

The validation split (`dev.json`) and the entity-alias table
(`id_aliases.json`) are extracted from the archive by default. The
training split (`train.json`) is extracted only when the dense knowledge
graph is built (`data/kg_2wiki.py`), which pools its gold triples; no
training question is ever evaluated on. The test split ships without
gold answers or evidence, making it unusable for offline scoring.

Record schema
-------------
Each question in `dev.json` carries:

    _id              unique question identifier
    type             one of: comparison, inference, compositional,
                     bridge_comparison
    question         question text
    answer           gold answer, surface form
    answer_id        gold answer's Wikidata QID, where the answer denotes
                     a Wikidata entity. Absent when the answer is a literal
                     (a date, a quantity, etc.) rather than an entity.
    context          ten paragraphs per question, each a (title, sentences)
                     pair, comprising the gold supporting passages together
                     with distractor passages; this is the retrieval corpus
                     for that question.
    supporting_facts (title, sentence index) pairs identifying the gold
                     evidence sentences within `context`.
    evidences        the gold reasoning path, as (subject, relation,
                     object) triples in surface form. Path length varies
                     with question type and is not fixed at two hops.
    evidences_id     the same reasoning path with subject and object given
                     as Wikidata QIDs where the triple resolves to entities.
                     When any triple in the path does not resolve to an
                     entity pair, typically because a compared attribute is
                     a literal such as a date, the field is reported as an
                     empty list rather than a partial one. This affects
                     most comparison and bridge_comparison questions
                     (159/225 and 192/219 in the evaluation sample);
                     code that consumes `evidences_id` must therefore not
                     assume it is the same length as `evidences`.
    entity_ids       Wikidata entities for the question, given as a
                     single underscore-joined string (e.g.
                     "Q3569599_Q3570840") rather than a list. Besides the
                     entities the question names, this includes the bridge
                     entity of any question whose path runs through one
                     (see agents/nodes/entity_linker.py).

`id_aliases.json` is newline-delimited JSON, distinct from the array
format of `dev.json`; each line maps a Wikidata QID to its known aliases
and demonyms. It is used to identify bridge entities among `entity_ids`
when `evidences_id` is empty (`link_question_entities`).

Note on graph construction
---------------------------
`evidences_id` gives the gold reasoning path for a single question and
must not be treated as the traversal target: a knowledge-graph traversal
node that looked up this path directly would be answering from the
reference solution rather than searching for it. The dense graph used for
traversal is built separately, from `evidences_id` aggregated across the
full validation and training splits, so that any one question's frontier entity generally has
several candidate outgoing edges and the correct one must be selected by
scoring, not retrieved by identity.
"""

from __future__ import annotations

import json
import random
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

_DATA_IDS_ZIP_URL = "https://www.dropbox.com/s/7ep3h8unu2njfxv/data_ids.zip?dl=1"
_ZIP_MEMBER_DEV = "data_ids/dev.json"
_ZIP_MEMBER_ID_ALIASES = "data_ids/id_aliases.json"
_ZIP_MEMBER_TRAIN = "data_ids/train.json"

RAW_DIR = Path(__file__).resolve().parent / "raw"
_CACHE_ZIP = RAW_DIR / "data_ids.zip"
_DEV_JSON = RAW_DIR / "dev.json"
_ID_ALIASES_JSON = RAW_DIR / "id_aliases.json"
_TRAIN_JSON = RAW_DIR / "train.json"

VALID_QUESTION_TYPES = {"comparison", "inference", "compositional", "bridge_comparison"}


@dataclass
class Passage:
    """A single context paragraph belonging to one question's retrieval corpus."""

    title: str
    text: str
    is_supporting: bool  # whether this paragraph is part of the gold evidence


@dataclass
class Example:
    """A single 2WikiMultiHopQA question, prepared for retrieval and generation."""

    qid: str
    question: str
    answer: str
    answer_id: str | None
    question_type: str
    entity_ids: list[str]
    evidences: list[list[str]]
    evidences_id: list[list[str]]
    supporting_facts: list[list]
    passages: list[Passage]


def _download_raw(force: bool = False, include_train: bool = False) -> None:
    """Fetch and cache the source archive's members from data/raw/.

    `include_train` is off by default: the training split is over
    160,000 records and is not needed for sampling or corpus
    construction, only for building a denser knowledge graph (see
    kg_2wiki.py) than the validation split alone supports. Downloaded
    files are written to data/raw/, which is not version controlled:
    they are large and deterministically re-derivable from the source
    URL.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    required = [_DEV_JSON, _ID_ALIASES_JSON]
    if include_train:
        required.append(_TRAIN_JSON)
    if all(p.exists() for p in required) and not force:
        return

    if not _CACHE_ZIP.exists() or force:
        urllib.request.urlretrieve(_DATA_IDS_ZIP_URL, _CACHE_ZIP)

    members = [(_ZIP_MEMBER_DEV, _DEV_JSON), (_ZIP_MEMBER_ID_ALIASES, _ID_ALIASES_JSON)]
    if include_train:
        members.append((_ZIP_MEMBER_TRAIN, _TRAIN_JSON))

    with zipfile.ZipFile(_CACHE_ZIP) as zf:
        for member, target in members:
            if target.exists() and not force:
                continue
            with zf.open(member) as src, open(target, "wb") as dst:
                dst.write(src.read())

    # The archive itself is redundant once its members are extracted, and
    # is large enough to be worth discarding on memory-constrained hosts.
    _CACHE_ZIP.unlink(missing_ok=True)


def _build_passages(record: dict) -> list[Passage]:
    supporting_titles = {title for title, _sent_id in record["supporting_facts"]}
    return [
        Passage(
            title=title,
            text=" ".join(sentence.strip() for sentence in sentences),
            is_supporting=title in supporting_titles,
        )
        for title, sentences in record["context"]
    ]


def _parse_record(record: dict) -> Example:
    if record["type"] not in VALID_QUESTION_TYPES:
        raise ValueError(f"unrecognized question type: {record['type']!r}")
    entity_ids = record["entity_ids"].split("_") if record["entity_ids"] else []
    return Example(
        qid=record["_id"],
        question=record["question"],
        answer=record["answer"],
        answer_id=record.get("answer_id") or None,
        question_type=record["type"],
        entity_ids=entity_ids,
        evidences=record["evidences"],
        evidences_id=record["evidences_id"],
        supporting_facts=record["supporting_facts"],
        passages=_build_passages(record),
    )


def load_2wiki(
    split: str = "dev",
    n: int | None = 1000,
    seed: int = 42,
    force_redownload: bool = False,
) -> list[Example]:
    """Load a sample of 2WikiMultiHopQA, downloading the source data if needed.

    Args:
        split: dataset split to load. Only "dev" (the validation split) is
            supported, matching the evaluation design for this phase.
        n: number of questions to sample. If None, the full split is
            returned. Sampling is a plain reproducible random draw
            (`random.Random(seed).sample`) rather than one stratified by
            question type; if the resulting type distribution proves too
            skewed for a meaningful per-type breakdown, stratified sampling
            is the natural refinement.
        seed: seed for the sampling RNG.
        force_redownload: re-download the source archive even if a local
            cache already exists.

    Returns:
        A list of Example, one per sampled question.
    """
    if split != "dev":
        raise ValueError(f"unsupported split: {split!r}; only 'dev' is available")

    _download_raw(force=force_redownload)

    with open(_DEV_JSON, encoding="utf-8") as f:
        raw_records = json.load(f)

    if n is not None and n < len(raw_records):
        raw_records = random.Random(seed).sample(raw_records, n)

    return [_parse_record(r) for r in raw_records]


def load_raw_records(split: str = "dev") -> list[dict]:
    """Return a split's raw JSON records, without building Example/Passage objects.

    Knowledge-graph construction (kg_2wiki.py) only needs the
    `evidences`/`evidences_id` fields of each record, aggregated across
    as much of the dataset as practical; building a ten-passage
    `Example` for every one of the training split's ~167,000 records
    to reach those two fields would cost far more time and memory than
    the graph-building step needs.
    """
    if split not in ("dev", "train"):
        raise ValueError(f"unsupported split: {split!r}")
    _download_raw(include_train=(split == "train"))
    path = _DEV_JSON if split == "dev" else _TRAIN_JSON
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_id_aliases() -> dict[str, dict]:
    """Load the Wikidata alias table, keyed by QID.

    Each entry maps a QID to its known aliases and demonyms, as shipped
    alongside the dataset. Used by `link_question_entities` to identify
    bridge entities by name where `evidences_id` is empty; scoring does
    not consult it.
    """
    _download_raw()
    aliases: dict[str, dict] = {}
    with open(_ID_ALIASES_JSON, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            aliases[record["Q_id"]] = {
                "aliases": record["aliases"],
                "demonyms": record["demonyms"],
            }
    return aliases


if __name__ == "__main__":
    from collections import Counter

    examples = load_2wiki(n=1000, seed=42)
    print(f"Loaded {len(examples)} examples")
    print("Question type distribution:", Counter(e.question_type for e in examples))

    missing_answer_id = sum(1 for e in examples if e.answer_id is None)
    print(f"Examples with no answer_id (literal answers): {missing_answer_id}/{len(examples)}")

    empty_evidences_id = sum(1 for e in examples if e.evidences and not e.evidences_id)
    print(f"Examples with a reasoning path but no resolvable entity IDs: {empty_evidences_id}/{len(examples)}")

    passage_counts = {len(e.passages) for e in examples}
    print(f"Distinct passage-count values across the sample: {passage_counts}")

    example = examples[0]
    print("\nExample record:")
    print(f"  qid: {example.qid}")
    print(f"  type: {example.question_type}")
    print(f"  question: {example.question}")
    print(f"  answer: {example.answer!r} (answer_id={example.answer_id!r})")
    print(f"  entity_ids: {example.entity_ids}")
    print(f"  evidences: {example.evidences}")
    print(f"  passages: {len(example.passages)}")
