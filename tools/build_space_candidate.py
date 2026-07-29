#!/usr/bin/env python3
"""Build an additive Space candidate from the exact protected revision."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protected-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, default=ROOT / "space")
    args = parser.parse_args()

    manifest = json.loads(
        (ROOT / "evidence" / "protected_space_manifest.json").read_text()
    )
    protected = args.protected_dir.resolve()
    candidate = args.candidate_dir.resolve()
    if candidate.exists():
        raise SystemExit(
            f"Candidate directory already exists; remove it deliberately: {candidate}"
        )

    for relative, record in manifest["files"].items():
        source = protected / relative
        if not source.is_file() or _sha256(source) != record["sha256"]:
            raise RuntimeError(f"Protected source mismatch: {relative}")

    shutil.copytree(
        protected,
        candidate,
        ignore=shutil.ignore_patterns(".cache"),
    )
    for path in candidate.rglob("*"):
        if path.is_dir():
            path.chmod(path.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
        elif path.is_file():
            path.chmod(path.stat().st_mode | stat.S_IWUSR)
    candidate.chmod(candidate.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
    revision = manifest["revision"]
    snapshot = candidate / "protected" / revision
    for relative in manifest["files"]:
        destination = snapshot / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(protected / relative, destination)

    additions = ROOT / "space_additions"
    for source in additions.rglob("*"):
        if not source.is_file():
            continue
        relative = source.relative_to(additions)
        destination = candidate / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    navigation_path = candidate / "logbook.json"
    navigation = json.loads(navigation_path.read_text())
    navigation["root"]["children"].extend(
        [
            {
                "slug": "claim-5-full-scale-falsification",
                "title": "Claim 5: full-scale falsification",
                "file": "pages/claim-5-full-scale-falsification/page.md",
                "children": [],
            },
            {
                "slug": "claim-6-full-scale-falsification",
                "title": "Claim 6: full-scale falsification",
                "file": "pages/claim-6-full-scale-falsification/page.md",
                "children": [],
            },
            {
                "slug": "preservation-and-reproducibility",
                "title": "Preservation and reproducibility",
                "file": "pages/preservation-and-reproducibility/page.md",
                "children": [],
            },
        ]
    )
    navigation_path.write_text(
        json.dumps(navigation, indent=2, ensure_ascii=False) + "\n"
    )

    index_path = candidate / "pages" / "index.md"
    original_index = index_path.read_text().rstrip()
    index_path.write_text(
        original_index
        + "\n"
        + "| [Claim 5: full-scale falsification](#/claim-5-full-scale-falsification) |\n"
        + "| [Claim 6: full-scale falsification](#/claim-6-full-scale-falsification) |\n"
        + "| [Preservation and reproducibility](#/preservation-and-reproducibility) |\n"
    )

    shutil.copytree(ROOT / "evidence", candidate / "evidence")
    shutil.copytree(
        ROOT / "reports" / "falsification-campaign",
        candidate / "reports" / "falsification-campaign",
    )
    shutil.copytree(ROOT / "notebooks", candidate / "notebooks")
    (candidate / "verifiers").mkdir()
    shutil.copy2(
        ROOT / "repro" / "release.py",
        candidate / "verifiers" / "verify_falsifications.py",
    )
    (candidate / "verifiers" / "requirements.txt").write_text(
        "numpy==2.3.1\n"
    )

    print(candidate)


if __name__ == "__main__":
    main()
