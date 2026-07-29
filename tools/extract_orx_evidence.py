#!/usr/bin/env python3
"""Extract canonical task rows and the final summary from an OpenResearch log.

The local OpenResearch CLI limits each log read to 1 MiB.  Range reads append
one presentation newline, so this script removes that byte before concatenating
adjacent ranges.  The reconstructed stream is then parsed without trusting any
pre-existing report.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import subprocess
from pathlib import Path


CHUNK_BYTES = 1_000_000


def _run_orx(*arguments: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["orx", *arguments],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _log_size(run_id: str) -> int:
    completed = _run_orx("logs", run_id, "--head", "--bytes", "1")
    diagnostic = completed.stderr.decode("utf-8", errors="replace")
    match = re.search(r"bytes 0[–-]1 of (\d+)", diagnostic)
    if match is None:
        raise RuntimeError(f"Could not parse log size from: {diagnostic}")
    return int(match.group(1))


def _read_log(run_id: str) -> bytes:
    total = _log_size(run_id)
    chunks: list[bytes] = []
    for start in range(0, total, CHUNK_BYTES):
        stop = min(start + CHUNK_BYTES, total)
        completed = _run_orx(
            "logs",
            run_id,
            "--range",
            f"{start}:{stop}",
        )
        chunk = completed.stdout
        expected = stop - start
        if len(chunk) == expected + 1 and chunk.endswith(b"\n"):
            chunk = chunk[:-1]
        elif len(chunk) != expected:
            raise RuntimeError(
                f"Expected {expected} range bytes, got {len(chunk)}"
            )
        chunks.append(chunk)
    reconstructed = b"".join(chunks)
    if len(reconstructed) != total:
        raise RuntimeError(
            f"Expected {total} reconstructed bytes, got {len(reconstructed)}"
        )
    return reconstructed


def _extract_summary(lines: list[bytes]) -> dict:
    start = lines.index(b"EVIDENCE_JSON_BEGIN") + 1
    stop = lines.index(b"EVIDENCE_JSON_END", start)
    return json.loads(b"\n".join(lines[start:stop]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--row-prefix", required=True)
    parser.add_argument("--rows-out", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path, required=True)
    args = parser.parse_args()

    stream = _read_log(args.run_id)
    lines = stream.splitlines()
    prefix = args.row_prefix.encode("utf-8")
    canonical_rows: list[bytes] = []
    digest = hashlib.sha256()
    for line in lines:
        if not line.startswith(prefix):
            continue
        row = json.loads(line[len(prefix) :])
        canonical = json.dumps(
            row,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        canonical_rows.append(canonical)
        digest.update(canonical + b"\n")

    summary = _extract_summary(lines)
    declared_rows = int(summary["reproducibility"]["test_tasks"])
    declared_digest = summary["reproducibility"]["task_rows_sha256"]
    computed_digest = digest.hexdigest()
    if len(canonical_rows) != declared_rows:
        raise RuntimeError(
            f"Expected {declared_rows} task rows, found {len(canonical_rows)}"
        )
    if computed_digest != declared_digest:
        raise RuntimeError(
            f"Digest mismatch: declared {declared_digest}, got {computed_digest}"
        )

    args.rows_out.parent.mkdir(parents=True, exist_ok=True)
    with args.rows_out.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed:
            for row in canonical_rows:
                compressed.write(row + b"\n")
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "rows": len(canonical_rows),
                "sha256": computed_digest,
                "rows_out": str(args.rows_out),
                "summary_out": str(args.summary_out),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
