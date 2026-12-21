"""Fixed benchmark prompts and protocol for the web console."""
from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


BENCHMARK_PROTOCOL = {
    "temperature": 0,
    "top_p": 1,
    "top_k": 1,
    "seed": 0,
    "max_tokens": 16384,
    "ignore_eos": True,
    "presence_penalty": 0,
    "frequency_penalty": 0,
    "reasoning_effort": "high",
}


@dataclass(frozen=True, slots=True)
class BenchmarkPrompt:
    id: str
    label: str
    prompt: str


BENCHMARK_PROMPTS = (
    BenchmarkPrompt(
        "catalan-dyck",
        "Catalan / Dyck",
        "Work this with a full case analysis before answering. Let C_n be the nth Catalan number. Count the Dyck paths of semilength 12 that never touch the line y = x-3 after the start, and also avoid the points (5,8) and (8,5). Give the exact integer.",
    ),
    BenchmarkPrompt(
        "groups-of-2025",
        "Groups of 2025",
        "Prove or disprove, in complete detail: every group of order 2025 is solvable, then classify all groups of order 2025 up to isomorphism. Show the Sylow counting at each step.",
    ),
    BenchmarkPrompt(
        "prisoners-boxes",
        "Prisoners boxes",
        "You have 12 labelled prisoners, 12 boxes with random permutations of their labels, and the classic 50% strategy. Now generalize: n=2k prisoners, they may open k+3 boxes, and the permutation is known to be a product of at most 4 cycles. What is the exact success probability? Derive it from the cycle index.",
    ),
    BenchmarkPrompt(
        "lock-free-mpsc",
        "Lock-free MPSC",
        "Write a correct lock-free MPSC queue in C11 atomics that also bounds memory, never ABA-loops, and stays wait-free for the producer. Then find a remaining race and patch it. Think until you are sure.",
    ),
    BenchmarkPrompt(
        "moe-budget-4080",
        "4080 MoE budget",
        "A 4080 has 16.71 GiB. An MoE model has 36 layers × 128 experts, 13.23648 MB per expert slot, KV at 36864 B/token, SWA ratio 0.2. With memory_ratio 0.97 and 6.1 GB of non-cache residency, maximize expert slots then leftover KV. Show every byte of the budget and the unique feasible (slots, kv_tokens, swa_tokens) triple.",
    ),
    BenchmarkPrompt(
        "fifteen-puzzle",
        "15-puzzle",
        "Solve the 15-puzzle whose start is 8,7,6,5,4,3,2,1,0,15,14,13,12,11,10,9 (row-major, 0 empty). Give a shortest move sequence or a proof of minimality via pattern database bounds.",
    ),
    BenchmarkPrompt(
        "grid-three-colorings",
        "Grid 3-colorings",
        "Derive the closed form of the number of 3-colorings of the n×n grid graph with no two identical colors a knight's move apart. Compute it exactly for n=6. Show the transfer-matrix construction.",
    ),
    BenchmarkPrompt(
        "sha256-primality",
        "SHA-256 primality",
        "Take SHA-256 of the UTF-8 string 'freetoken-placement' and treat the digest as a 256-bit integer N. Factor N-1 completely, then decide whether N is prime using a deterministic Miller–Rabin set. Show every witness.",
    ),
    BenchmarkPrompt(
        "zfc-vector-bases",
        "ZFC vector bases",
        "In ZFC without choice, is there a vector space with two bases of different cardinalities? Give a full argument, including where choice is used in the usual uniqueness proof, and a model-theoretic sketch of a counterexample if one exists.",
    ),
    BenchmarkPrompt(
        "ssa-register-allocation",
        "SSA register alloc",
        "Compile this by hand to SSA then to a linear-scan register allocation for 4 registers, spilling minimally: a nested loop that computes the 20th Fibonacci via a closure that captures a mutable counter, with an exception path. Show live ranges.",
    ),
    BenchmarkPrompt(
        "bayesian-ab",
        "Bayesian A/B",
        "A Bayesian A/B test: 12 variants, each with a hierarchical Beta-Binomial, expected traffic 3e6, we must pick a winner in 7 days or lose $2.4e6 expected. Design the sequential stopping rule, the false-discovery control, and the prior. Simulate the decision boundary.",
    ),
    BenchmarkPrompt(
        "fifth-power-solutions",
        "x⁵ + y⁵ + z⁵",
        "Find all integer solutions to x^5 + y^5 + z^5 = 3xyz(x+y+z) with |x|,|y|,|z| ≤ 200. Use modular constraints first, then a descent. List every triple.",
    ),
    BenchmarkPrompt(
        "quic-cache-rfc",
        "QUIC cache RFC",
        "You are given a 50-page poorly specified RFC for a new QUIC extension that adds expert-cache invalidation frames. Write the state machine, frame layout, and a proof that it cannot livelock with 0-RTT retry. Point out three ambiguities in the RFC you invent and resolve them.",
    ),
    BenchmarkPrompt(
        "moe-decode-schedule",
        "MoE decode schedule",
        "Reconstruct a likely 12-layer transformer block schedule for gpt-oss-style MoE decode on one 4080: kernel order, CUDA graph capture constraints, and where an expert miss inserts a host-to-device copy. Estimate per-token wall time from 13.2 MB misses over PCIe 4.0 x16.",
    ),
    BenchmarkPrompt(
        "dedekind-zeta",
        "Dedekind zeta",
        "Let K be a number field of degree 8, Galois group D8, discriminant 3^4 * 5^2 * 17. Compute the Dedekind zeta residue at s=1 from the class number formula after determining the unit rank, class number, and root of unity count. Show the Minkowski bound argument.",
    ),
)


def benchmark_catalog() -> list[dict[str, str | int]]:
    return [
        {"id": item.id, "index": index, "label": item.label, "prompt": item.prompt}
        for index, item in enumerate(BENCHMARK_PROMPTS, 1)
    ]


def get_benchmark(benchmark_id: str) -> BenchmarkPrompt | None:
    return next((item for item in BENCHMARK_PROMPTS if item.id == benchmark_id), None)


BENCHMARK_RUN_ROW_LIMIT = 60
_BENCHMARK_RUN_ID = re.compile(r"^[0-9a-f]{32}$")


def _utc_now() -> tuple[datetime, str]:
    now = datetime.now(timezone.utc)
    return now, now.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _row_captured_at(row: dict[str, Any], started_at: str | None, fallback: str) -> str:
    supplied = row.get("captured_at")
    if isinstance(supplied, str) and supplied.strip():
        return supplied

    elapsed = row.get("t_s")
    if isinstance(started_at, str) and isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool):
        try:
            start = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
            if start.tzinfo is None:
                start = start.replace(tzinfo=timezone.utc)
            return (start + timedelta(seconds=float(elapsed))).isoformat(
                timespec="milliseconds"
            ).replace("+00:00", "Z")
        except (TypeError, ValueError, OverflowError):
            pass
    return fallback


def _atomic_json_write(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    encoded = json.dumps(
        document,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"
    fd, temporary_name = tempfile.mkstemp(
        prefix=".benchmark-run-",
        suffix=".tmp",
        dir=path.parent,
        text=True,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary_path, 0o600)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def save_benchmark_run(payload: dict[str, Any], directory: Path) -> dict[str, Any]:
    """Validate and persist one benchmark table as an auditable JSON artifact."""
    benchmark_id = payload.get("benchmark_id")
    requested_index = payload.get("index")
    if benchmark_id is None:
        if isinstance(requested_index, bool) or not isinstance(requested_index, int):
            raise ValueError("benchmark_id or integer index is required")
        if not 1 <= requested_index <= len(BENCHMARK_PROMPTS):
            raise ValueError("benchmark index must be between 1 and 15")
        benchmark_id = BENCHMARK_PROMPTS[requested_index - 1].id
    if not isinstance(benchmark_id, str) or get_benchmark(benchmark_id) is None:
        raise ValueError(f"unknown benchmark: {benchmark_id}")

    benchmark = get_benchmark(benchmark_id)
    assert benchmark is not None
    benchmark_index = next(
        index for index, item in enumerate(BENCHMARK_PROMPTS, 1) if item.id == benchmark.id
    )
    if requested_index is not None:
        if isinstance(requested_index, bool) or not isinstance(requested_index, int):
            raise ValueError("index must be an integer")
        if requested_index != benchmark_index:
            raise ValueError("benchmark_id and index refer to different prompts")

    model = payload.get("model")
    if model is not None and (not isinstance(model, str) or not model.strip()):
        raise ValueError("model must be a non-empty string")

    started_at = payload.get("started_at")
    if started_at is not None and not isinstance(started_at, str):
        raise ValueError("started_at must be an ISO timestamp string")

    rows = payload.get("rows", payload.get("samples"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a non-empty array")
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("every row must be a JSON object")

    metadata = payload.get("metadata", payload.get("meta", {}))
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be a JSON object")

    now, saved_at = _utc_now()
    selected_rows = []
    for row in rows[-BENCHMARK_RUN_ROW_LIMIT:]:
        copied = dict(row)
        copied["captured_at"] = _row_captured_at(copied, started_at, saved_at)
        selected_rows.append(copied)

    run_id = uuid.uuid4().hex
    file_stamp = now.strftime("%Y%m%dT%H%M%S.%f")[:-3] + "Z"
    filename = f"benchmark-{benchmark.id}-{file_stamp}-{run_id}.json"
    run_directory = Path(directory).expanduser()
    document = {
        "schema": "kernel_inference.benchmark-run.v1",
        "run_id": run_id,
        "file": filename,
        "benchmark_id": benchmark.id,
        "index": benchmark_index,
        "label": benchmark.label,
        "model": model,
        "started_at": started_at,
        "saved_at": saved_at,
        "row_limit": BENCHMARK_RUN_ROW_LIMIT,
        "row_count": len(selected_rows),
        "metadata": metadata,
        "rows": selected_rows,
    }
    _atomic_json_write(run_directory / filename, document)
    return document


def benchmark_run_summary(document: dict[str, Any], filename: str | None = None) -> dict[str, Any]:
    return {
        "run_id": document.get("run_id"),
        "file": filename or document.get("file"),
        "benchmark_id": document.get("benchmark_id"),
        "model": document.get("model"),
        "started_at": document.get("started_at"),
        "saved_at": document.get("saved_at"),
        "row_count": document.get("row_count"),
        "row_limit": document.get("row_limit", BENCHMARK_RUN_ROW_LIMIT),
    }


def list_benchmark_runs(directory: Path) -> list[dict[str, Any]]:
    run_directory = Path(directory).expanduser()
    if not run_directory.is_dir():
        return []
    summaries: list[dict[str, Any]] = []
    for path in run_directory.glob("benchmark-*.json"):
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(document, dict):
                raise ValueError("run artifact must contain a JSON object")
            summaries.append(benchmark_run_summary(document, path.name))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            summaries.append({"file": path.name, "error": str(exc)})
    return sorted(summaries, key=lambda item: item.get("saved_at", ""), reverse=True)


def load_benchmark_run(run_id: str, directory: Path) -> dict[str, Any]:
    if not _BENCHMARK_RUN_ID.fullmatch(run_id):
        raise ValueError("invalid run_id")
    run_directory = Path(directory).expanduser()
    matches = list(run_directory.glob(f"benchmark-*-{run_id}.json"))
    if not matches:
        raise FileNotFoundError(run_id)
    if len(matches) > 1:
        raise OSError(f"multiple artifacts found for run_id {run_id}")
    document = json.loads(matches[0].read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("run artifact must contain a JSON object")
    return document
