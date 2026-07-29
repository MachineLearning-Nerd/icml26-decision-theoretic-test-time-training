"""Deterministic cumulative verifier for the falsification release."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
SPACE = ROOT / "space" if (ROOT / "space").exists() else ROOT
REPORT = ROOT / "reports" / "falsification-campaign"


def _canonical_row(row: dict[str, Any]) -> bytes:
    return json.dumps(row, sort_keys=True, separators=(",", ":")).encode()


def _load_evidence(stem: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    summary_path = EVIDENCE / "summaries" / f"{stem}.json"
    rows_path = EVIDENCE / "raw" / f"{stem}.jsonl.gz"
    summary = json.loads(summary_path.read_text())
    rows: list[dict[str, Any]] = []
    digest = hashlib.sha256()
    with gzip.open(rows_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            canonical = _canonical_row(row)
            digest.update(canonical + b"\n")
            rows.append(row)
    reproducibility = summary["reproducibility"]
    assert len(rows) == int(reproducibility["test_tasks"])
    assert digest.hexdigest() == reproducibility["task_rows_sha256"]
    return summary, rows


def _bootstrap_interval(
    values: np.ndarray,
    *,
    seed: int,
    replicates: int = 10_000,
) -> list[float]:
    rng = np.random.default_rng(seed)
    means = np.empty(replicates, dtype=np.float64)
    batch = 100
    for start in range(0, replicates, batch):
        stop = min(start + batch, replicates)
        indices = rng.integers(
            0,
            values.size,
            size=(stop - start, values.size),
        )
        means[start:stop] = np.mean(values[indices], axis=1)
    return [
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
    ]


def _claim5_check(
    stem: str,
    *,
    seed: int,
) -> dict[str, Any]:
    summary, rows = _load_evidence(stem)
    variant = summary["summary"]["primary_variant"]
    icl = np.asarray([row["mse_icl"] for row in rows])
    fixed = np.asarray(
        [row["variants"][variant]["mse_t8"] for row in rows]
    )
    evidence = np.asarray(
        [row["variants"][variant]["mse_mle_sigma"] for row in rows]
    )
    selected_t = np.asarray(
        [row["variants"][variant]["t_mle_sigma"] for row in rows]
    )
    paired = evidence - fixed
    return {
        "rows": len(rows),
        "variant": variant,
        "mse_icl": float(np.mean(icl)),
        "mse_fixed_t8": float(np.mean(fixed)),
        "mse_mle_evidence": float(np.mean(evidence)),
        "mean_selected_t": float(np.mean(selected_t)),
        "mle_minus_fixed": float(np.mean(paired)),
        "mle_minus_fixed_bootstrap_95": _bootstrap_interval(
            paired,
            seed=seed,
        ),
    }


def _claim5_disclosed_crosscheck() -> dict[str, Any]:
    _, rows = _load_evidence("claim5_seed2574_disclosed_stream")
    variant = "last4_c0p10"
    paired = np.asarray(
        [
            row["variants"][variant]["mse_mle_sigma"]
            - row["variants"][variant]["mse_t8"]
            for row in rows
        ]
    )
    return {
        "variant": variant,
        "mle_minus_fixed": float(np.mean(paired)),
        "mle_minus_fixed_bootstrap_95": _bootstrap_interval(
            paired,
            seed=5_257_410,
        ),
    }


def _claim6_budget_metrics(
    rows: list[dict[str, Any]],
    *,
    variant: str,
    seed: int,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for offset, budget in enumerate((1, 2, 4, 8, 16, 32)):
        key = str(budget)

        def metric(method: str, name: str) -> np.ndarray:
            return np.asarray(
                [
                    row["variants"][variant]["budgets"][key][method][name]
                    for row in rows
                ],
                dtype=np.float64,
            )

        query_difference = metric("query_aware", "query_mse") - metric(
            "trace_topk",
            "query_mse",
        )
        prompt_difference = metric("query_aware", "prompt_mse") - metric(
            "trace_topk",
            "prompt_mse",
        )
        results[key] = {
            "query_aware_minus_trace_query": float(
                np.mean(query_difference)
            ),
            "query_bootstrap_95": _bootstrap_interval(
                query_difference,
                seed=seed + offset,
            ),
            "query_aware_minus_trace_prompt": float(
                np.mean(prompt_difference)
            ),
            "prompt_bootstrap_95": _bootstrap_interval(
                prompt_difference,
                seed=seed + 100 + offset,
            ),
        }
    return results


def _claim6_check(stem: str, *, seed: int) -> dict[str, Any]:
    summary, rows = _load_evidence(stem)
    variant = summary["summary"]["primary_variant"]
    budgets = _claim6_budget_metrics(rows, variant=variant, seed=seed)
    lost = [
        int(budget)
        for budget, result in budgets.items()
        if result["query_aware_minus_trace_query"] >= 0.0
    ]
    significant_losses = [
        int(budget)
        for budget, result in budgets.items()
        if result["query_bootstrap_95"][0] > 0.0
    ]
    trace_prompt_wins = [
        int(budget)
        for budget, result in budgets.items()
        if result["query_aware_minus_trace_prompt"] > 0.0
    ]
    return {
        "rows": len(rows),
        "variant": variant,
        "budgets": budgets,
        "query_budgets_lost_or_tied": lost,
        "significant_query_losses": significant_losses,
        "trace_prompt_fit_wins": trace_prompt_wins,
    }


def _rng_sensitivity_control() -> dict[str, Any]:
    controls: dict[str, Any] = {}
    for stem, seed in (
        ("claim6_seed26061569_separated_rng", 6_260_615),
        ("claim6_seed2574_separated_rng", 6_002_574),
    ):
        _, rows = _load_evidence(stem)
        budgets = _claim6_budget_metrics(rows, variant="c0p10", seed=seed)
        controls[stem] = {
            "query_aware_point_wins": [
                int(budget)
                for budget, result in budgets.items()
                if result["query_aware_minus_trace_query"] < 0.0
            ]
        }
    return controls


def _spectral_iteration_crosscheck() -> dict[str, Any]:
    rng = np.random.default_rng(26061569)
    features = rng.normal(size=(10, 7))
    kernel = features @ features.T
    residual = rng.normal(size=10)
    coupling = rng.normal(size=10)
    largest = float(np.linalg.eigvalsh(kernel)[-1])
    rho = 0.2 / largest
    horizon = 8

    eigenvalues, eigenvectors = np.linalg.eigh(kernel)
    rotated_r = eigenvectors.T @ residual
    rotated_k = coupling @ eigenvectors
    factors = 1.0 - rho * eigenvalues
    response = np.divide(
        1.0 - factors**horizon,
        eigenvalues,
        out=np.full_like(eigenvalues, rho * horizon),
        where=eigenvalues > 1e-14,
    )
    spectral = float(np.sum(rotated_k * response * rotated_r))

    coefficients = np.zeros_like(residual)
    for _ in range(horizon):
        coefficients += rho * (residual - kernel @ coefficients)
    iterative = float(coupling @ coefficients)
    absolute_error = abs(spectral - iterative)
    return {
        "spectral_correction": spectral,
        "iterative_correction": iterative,
        "absolute_error": absolute_error,
        "passed": absolute_error < 1e-11,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _protected_space_check() -> dict[str, Any]:
    manifest = json.loads(
        (EVIDENCE / "protected_space_manifest.json").read_text()
    )
    revision = manifest["revision"]
    exceptions = set(manifest["shared_file_exceptions"])
    unchanged: dict[str, bool] = {}
    preserved_exceptions: dict[str, bool] = {}
    for relative, expected in manifest["files"].items():
        candidate = SPACE / relative
        if relative in exceptions:
            snapshot = SPACE / "protected" / revision / relative
            preserved_exceptions[relative] = (
                snapshot.exists() and _sha256(snapshot) == expected["sha256"]
            )
        else:
            unchanged[relative] = (
                candidate.exists() and _sha256(candidate) == expected["sha256"]
            )

    navigation = json.loads((SPACE / "logbook.json").read_text())
    children = navigation["root"]["children"]
    slugs = [child["slug"] for child in children]
    navigation_ok = all(
        slug in slugs
        for slug in (
            "overview",
            "claim-5-full-scale-falsification",
            "claim-6-full-scale-falsification",
            "preservation-and-reproducibility",
        )
    )
    report_images = sorted((REPORT / "images").glob("*.png"))
    pngs_ok = (
        len(report_images) >= 4
        and all(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") for path in report_images)
    )
    return {
        "unchanged_protected_files": unchanged,
        "preserved_shared_file_exceptions": preserved_exceptions,
        "all_unchanged": all(unchanged.values()),
        "all_exceptions_preserved": all(preserved_exceptions.values()),
        "navigation_ok": navigation_ok,
        "report_images": [path.name for path in report_images],
        "report_images_ok": pngs_ok,
        "notebook_present": (ROOT / "notebooks" / "falsification_campaign.py").exists(),
    }


def run(_: dict[str, Any]) -> dict[str, Any]:
    claim5_seed26061569 = _claim5_check(
        "claim5_seed26061569",
        seed=5_260_615,
    )
    claim5_seed2574 = _claim5_check(
        "claim5_seed2574_disclosed_stream",
        seed=5_002_574,
    )
    claim5_disclosed = _claim5_disclosed_crosscheck()
    claim6_primary = _claim6_check(
        "claim6_seed26061569_separated_rng",
        seed=6_260_615,
    )
    claim6_single_stream = _claim6_check(
        "claim6_seed2574_single_stream",
        seed=6_002_574,
    )
    rng_control = _rng_sensitivity_control()
    analytic = _spectral_iteration_crosscheck()
    protected = _protected_space_check()

    checks = {
        "claim5_full_scale_both_seeds": (
            claim5_seed26061569["rows"] == 2000
            and claim5_seed2574["rows"] == 2000
        ),
        "claim5_primary_significant_reversal": (
            claim5_seed26061569["mle_minus_fixed_bootstrap_95"][0] > 0.0
        ),
        "claim5_second_seed_point_reversal": (
            claim5_seed2574["mle_minus_fixed"] > 0.0
        ),
        "claim5_disclosed_protocol_significant_reversal": (
            claim5_disclosed["mle_minus_fixed_bootstrap_95"][0] > 0.0
        ),
        "claim6_full_scale": (
            claim6_primary["rows"] == 500
            and claim6_single_stream["rows"] == 500
        ),
        "claim6_consistency_counterexample": (
            len(claim6_single_stream["query_budgets_lost_or_tied"]) >= 1
            and len(claim6_single_stream["significant_query_losses"]) >= 1
        ),
        "claim6_prompt_fit_control": (
            claim6_single_stream["trace_prompt_fit_wins"]
            == [1, 2, 4, 8, 16, 32]
        ),
        "analytic_crosscheck": analytic["passed"],
        "protected_files_unchanged": protected["all_unchanged"],
        "shared_exceptions_preserved": protected[
            "all_exceptions_preserved"
        ],
        "space_navigation": protected["navigation_ok"],
        "report_images": protected["report_images_ok"],
        "notebook": protected["notebook_present"],
    }
    return {
        "claim5": {
            "status": "FALSIFIED",
            "seed26061569": claim5_seed26061569,
            "seed2574_disclosed_stream": claim5_seed2574,
            "disclosed_last4_c0p10_crosscheck": claim5_disclosed,
        },
        "claim6": {
            "status": "FALSIFIED",
            "seed26061569": claim6_primary,
            "seed2574_single_stream": claim6_single_stream,
            "rng_sensitivity_control": rng_control,
            "prompt_fit_distinction": "SUPPORTED",
        },
        "analytic_crosscheck": analytic,
        "protected_space": protected,
        "checks": checks,
        "release_ready": all(checks.values()),
    }


if __name__ == "__main__":
    result = run({})
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(0 if result["release_ready"] else 1)
