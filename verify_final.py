#!/usr/bin/env python3
"""Verify the published documentation, provenance, and scientific release contract."""

from __future__ import annotations

import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EXPECTED_STATUS = "PARTIAL_C1_C2_C3_C4_HISTORICAL_PROTECTED_C5_C6_FALSIFIED_HISTORICAL_SCORE_6_OF_12_NO_CURRENT_SCORE"
EXPECTED_BRANCHES = {
    "audit/c2-pac-bayes-coverage",
    "audit/c5-disclosed-stream",
    "audit/c5-full-scale",
    "audit/c6-disclosed-seed",
    "audit/c6-full-scale",
    "audit/c6-single-stream-rng",
    "historical/judged-baseline",
    "main",
    "release/cumulative-gate",
    "release/final-publication-gate",
}
EXPECTED_COMMITS = 21
CANONICAL_IDENTITY = "MachineLearning-Nerd <MachineLearning-Nerd@users.noreply.github.com>"


def load(path: str):
    return json.loads((ROOT / path).read_text())


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"verification failed: {message}")


def canonical_row_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            canonical = json.dumps(row, sort_keys=True, separators=(",", ":")).encode()
            digest.update(canonical + b"\n")
    return digest.hexdigest()


def published_branches() -> set[str]:
    remote = {
        name.removeprefix("origin/")
        for name in git(
            "for-each-ref", "refs/remotes/origin", "--format=%(refname:short)"
        ).splitlines()
        if name.startswith("origin/") and name != "origin/HEAD"
    }
    if remote:
        return remote
    return set(git("for-each-ref", "refs/heads", "--format=%(refname:short)").splitlines())


def run_scientific_verifier() -> dict:
    result = subprocess.run(
        [sys.executable, "space/verifiers/verify_falsifications.py"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    require(result.returncode == 0, result.stderr or result.stdout[-1000:])
    return json.loads(result.stdout)


def main() -> None:
    claims = load("claims.json")
    verdicts = load("reproduction_verdicts.json")
    manifest = load("EVIDENCE_MANIFEST.json")
    state = load("AUTONOMOUS_STATE.json")
    cff = (ROOT / "CITATION.cff").read_text()
    README = (ROOT / "README.md").read_text()

    expected_statuses = {
        "C1": "HISTORICAL_PROTECTED",
        "C2": "HISTORICAL_PROTECTED",
        "C3": "HISTORICAL_PROTECTED",
        "C4": "HISTORICAL_PROTECTED",
        "C5": "FALSIFIED_SCOPED",
        "C6": "FALSIFIED_SCOPED",
    }
    require(claims["overall_status"] == EXPECTED_STATUS, "claims overall status")
    require(state["overall_status"] == EXPECTED_STATUS, "state overall status")
    require(verdicts["claim_statuses"] == expected_statuses, "verdict statuses")
    require({claim["id"]: claim["status"] for claim in claims["claims"]} == expected_statuses, "claim statuses")
    require(all((ROOT / path).exists() for path in manifest["required_paths"]), "manifest paths")
    for artifact in manifest["artifacts"]:
        require(canonical_row_sha256(ROOT / artifact["path"]) == artifact["canonical_row_sha256"], f"artifact digest {artifact['path']}")
    require(claims["paper"]["arxiv"] == manifest["source"]["arxiv"] == "2606.15569", "paper source")
    require("https://arxiv.org/abs/2606.15569" in cff, "citation source")
    require(EXPECTED_STATUS in README, "README status")
    require(verdicts["historical_external_result"]["score"] == "6/12", "historical score")
    require(verdicts["historical_external_result"]["current_score_claim"] is False, "current score claim")
    require(verdicts["publication"]["publication_allowed"] is False, "publication state")
    require(verdicts["publication"]["author_endorsement_claimed"] is False, "author endorsement state")
    require("DineshAI/RZ7UHTHmfn" in (ROOT / "space/logbook.json").read_text(), "Space identity")

    scientific = run_scientific_verifier()
    require(scientific["release_ready"] is True, "scientific release verifier")
    require(scientific["claim5"]["status"] == "FALSIFIED", "Claim 5 scientific status")
    require(scientific["claim6"]["status"] == "FALSIFIED", "Claim 6 scientific status")

    branches = published_branches()
    require(branches == EXPECTED_BRANCHES, "published branches")
    require(not any(branch.startswith("orx/") for branch in branches), "legacy orx branch")
    require(int(git("rev-list", "--all", "--count")) == EXPECTED_COMMITS, "reachable commit count")
    identities = git("log", "--all", "--format=%an <%ae>\n%cn <%ce>").splitlines()
    require(identities and all(identity == CANONICAL_IDENTITY for identity in identities), "canonical commit identity")

    print(
        "FINAL_AUDIT=VERIFIED "
        f"branches={len(branches)} commits={EXPECTED_COMMITS} "
        "claims=C1:C4_historical_protected,C5:C6_falsified_scoped "
        "historical_score=6/12 current_score_claim=false publication_allowed=false"
    )


if __name__ == "__main__":
    main()
