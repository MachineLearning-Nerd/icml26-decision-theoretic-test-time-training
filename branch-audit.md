# Branch audit

This file records the transition from generated `orx/*` branch names to descriptive names. The old names are provenance references only; the live repository should expose the clean names.

## Branch map

| Historical branch | Clean branch | What it does | Evidence boundary |
| --- | --- | --- | --- |
| `orx/protected-judged-baseline` | `historical/judged-baseline` | Preserves the protected evaluator record and Claims 1–4 baseline | Historical record; missing original verifier is not rerun |
| `orx/claim-2-pac-bayes-coverage-and-target-audit` | `audit/c2-pac-bayes-coverage` | Audits Theorem 7.2’s coverage, target, and PAC-Bayes scope | Scope audit; does not rewrite the protected score |
| `orx/claim-5-full-2000-task-reproduction` | `audit/c5-full-scale` | Runs the 2,000-task Claim 5 layer/scale sensitivity and independent pilot | Full-scale falsification route |
| `orx/claim-5-disclosed-stream-confirmation` | `audit/c5-disclosed-stream` | Confirms Claim 5 on the disclosed task/random stream | Independent full-scale confirmation of the reversal |
| `orx/claim-6-full-500-task-six-budget-reproduction` | `audit/c6-full-scale` | Runs the 500-task, 48-head, six-budget Claim 6 comparison | Falsifies the exact consistency quantifier |
| `orx/claim-6-disclosed-seed-confirmation` | `audit/c6-disclosed-seed` | Changes only the disclosed task seed and separates control RNG | Seed-sensitivity control |
| `orx/claim-6-single-stream-rng-control` | `audit/c6-single-stream-rng` | Replays the disclosed single NumPy task/control stream | Reproduces the proposed 1-of-6 Query-Aware win pattern |
| `orx/publication-and-cumulative-regression-gate` | `release/cumulative-gate` | Checks raw hashes, statistics, controls, protected files, report, and notebook | Release integrity gate |
| `orx/final-publication-metadata-and-fresh-clone-gate` | `release/final-publication-gate` | Records final publication metadata and fresh-clone checks | Publication/provenance gate |

## Claim-to-branch map

- **Claims 1–4** remain represented by the protected historical baseline. Their old evaluator-facing record is preserved at the original Space path, while the current checkout documents that the original executable source was not included.
- **Claim 5** is produced by `audit/c5-full-scale` and independently checked by `audit/c5-disclosed-stream`; both compare evidence-selected adaptation with fixed `T=8` on full task counts.
- **Claim 6** is produced by `audit/c6-full-scale`, with `audit/c6-disclosed-seed` and `audit/c6-single-stream-rng` separating seed and RNG-stream effects.
- **Release branches** validate evidence integrity and publication metadata; they are not additional scientific claims.

## Provenance rules

- `main` is the canonical branch for current evidence, reports, the tutorial, and documentation.
- Every clean branch must contain the same `README.md` and `branch-audit.md` documentation once published.
- Historical `orx/*` names may appear here as old-name provenance, but should not remain as live GitHub branch names or links.
- A protected historical result, diagnostic control, or sensitivity route must not be rewritten as a fresh `VERIFIED` or `FALSIFIED` claim without the corresponding evidence.
- Maintenance commits are authored and committed as `MachineLearning-Nerd <37579156+MachineLearning-Nerd@users.noreply.github.com>`.

