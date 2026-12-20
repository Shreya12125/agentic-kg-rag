"""
One-time knowledge-graph construction cost.

The per-question cost figures logged by `eval.harness` are query-time
only: they assume the knowledge graph already exists. This module
measures what it costs to build that graph in the first place, so that
System C's query-time savings can be weighed against a construction
cost rather than reported as if construction were free.

Each measured build is logged to `results/kg_construction_cost.csv`,
one row per (run, stage). The schema is shared across datasets: for
2WikiMultiHopQA, whose graph is assembled from triples the dataset
already ships, `llm_calls` and `llm_tokens` are always 0; for a dataset
whose triples must first be extracted from passage text by a language
model, the same columns carry that extraction's real cost.

Stages, for 2WikiMultiHopQA
---------------------------
`download`  fetching and unpacking the source archive. Logged only when
            a download actually happens: it measures network throughput
            rather than construction work, so it is kept out of the
            construction total and is absent when the data is cached.
`parse`     JSON-decoding each split's raw records.
`build`     filtering triples and assembling the NetworkX graph.
`total`     parse + build: the construction cost proper.

`build_knowledge_graph` consumes records split by split as they are
parsed, so parsing and building interleave. Parse time is measured
inside that stream and build time is the remainder of the combined
wall-clock time. This keeps the memory profile of the measured build
identical to an ordinary one, rather than loading every split up front
just to time the two stages separately.

Peak memory is the process's peak resident set size, reported on the
`total` row only. Since parsing and building interleave, a per-stage
peak is not separable without instrumentation (e.g. `tracemalloc`)
heavy enough to distort the timings being measured alongside it. Each
run executes in a fresh interpreter, so the figure is not inflated by
an earlier run in the same process. The figure includes the
interpreter's own baseline; that baseline is reported separately when
the module is run.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "kg_construction_cost.csv"

FIELDNAMES = [
    "run",
    "dataset",
    "stage",
    "seconds",
    "records",
    "skipped_length_mismatch",
    "skipped_non_qid",
    "nodes",
    "edges",
    "peak_memory_mb",
    "llm_calls",
    "llm_tokens",
]


def peak_rss_mb() -> float:
    """Peak resident set size of this process so far, in MB."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        process = kernel32.GetCurrentProcess()
        get_process_memory_info = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        get_process_memory_info.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        get_process_memory_info.restype = wintypes.BOOL
        if not get_process_memory_info(process, ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.PeakWorkingSetSize / (1024 * 1024)

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is reported in bytes on macOS and in kilobytes on Linux.
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024


def measure_2wiki(splits: tuple[str, ...] = ("dev", "train")) -> list[dict]:
    """Build the dense 2Wiki graph once, returning one row per stage (without `run`)."""
    from data.kg_2wiki import build_knowledge_graph
    from data.load_2wiki import RAW_DIR, _download_raw, load_raw_records

    baseline_mb = peak_rss_mb()
    rows: list[dict] = []
    empty = {key: "" for key in FIELDNAMES}

    required = [RAW_DIR / "dev.json", RAW_DIR / "id_aliases.json"]
    if "train" in splits:
        required.append(RAW_DIR / "train.json")
    needs_download = not all(path.exists() for path in required)
    start = time.perf_counter()
    _download_raw(include_train="train" in splits)
    download_seconds = time.perf_counter() - start
    if needs_download:
        rows.append({**empty, "stage": "download", "seconds": download_seconds})

    parse_seconds = 0.0
    parsed_records = 0

    def evidence_pairs():
        nonlocal parse_seconds, parsed_records
        for split in splits:
            parse_start = time.perf_counter()
            records = load_raw_records(split)
            parse_seconds += time.perf_counter() - parse_start
            parsed_records += len(records)
            for record in records:
                yield record["evidences"], record["evidences_id"]

    stats: dict[str, int] = {}
    start = time.perf_counter()
    graph = build_knowledge_graph(evidence_pairs(), stats=stats)
    total_seconds = time.perf_counter() - start

    size = {"nodes": graph.number_of_nodes(), "edges": graph.number_of_edges()}
    skips = {key: stats[key] for key in ("skipped_length_mismatch", "skipped_non_qid")}
    rows.append({**empty, "stage": "parse", "seconds": parse_seconds, "records": parsed_records})
    rows.append({**empty, "stage": "build", "seconds": total_seconds - parse_seconds,
                 "records": stats["records"], **skips, **size})
    rows.append({**empty, "stage": "total", "seconds": total_seconds, "records": stats["records"],
                 **skips, **size, "peak_memory_mb": round(peak_rss_mb(), 1)})

    for row in rows:
        row.update(dataset="2wikimultihopqa", llm_calls=0, llm_tokens=0)
        if row["seconds"] != "":
            row["seconds"] = round(row["seconds"], 3)
    rows[-1]["_baseline_mb"] = round(baseline_mb, 1)
    rows[-1]["_duplicate_triples"] = stats["duplicate_triples"]
    return rows


def append_rows(rows: list[dict], path: Path = RESULTS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def next_run_id(dataset: str, path: Path = RESULTS_PATH) -> int:
    if not path.exists():
        return 1
    with open(path, newline="", encoding="utf-8") as f:
        runs = [int(row["run"]) for row in csv.DictReader(f) if row["dataset"] == dataset]
    return max(runs, default=0) + 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure knowledge-graph construction cost.")
    parser.add_argument("--dataset", default="2wikimultihopqa", choices=["2wikimultihopqa"])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--single", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.single:
        # Child process: one measured build, emitted as JSON for the parent.
        print(json.dumps(measure_2wiki()))
        sys.exit(0)

    for _ in range(args.runs):
        out = subprocess.run(
            [sys.executable, "-m", "eval.construction_cost", "--dataset", args.dataset, "--single"],
            check=True, capture_output=True, text=True,
        ).stdout
        rows = json.loads(out.strip().splitlines()[-1])
        run_id = next_run_id(args.dataset)
        for row in rows:
            row["run"] = run_id
        append_rows(rows)
        total = rows[-1]
        print(
            f"run {run_id}: " + ", ".join(f"{r['stage']}={r['seconds']}s" for r in rows)
            + f" | records={total['records']} skipped_length_mismatch={total['skipped_length_mismatch']}"
            f" skipped_non_qid={total['skipped_non_qid']} duplicate_triples={total['_duplicate_triples']}"
            f" | nodes={total['nodes']} edges={total['edges']}"
            f" | peak_rss={total['peak_memory_mb']}MB (interpreter baseline {total['_baseline_mb']}MB)"
        )
    print(f"Appended to {RESULTS_PATH}")
