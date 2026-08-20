# A Decision-Theoretic View of Test-Time Training

Independent reproduction and falsification audit for [“A Decision-Theoretic View of Test-Time Training: When, How Far, and Which Directions to Adapt”](https://arxiv.org/abs/2606.15569).

The repository is published as [`icml26-decision-theoretic-test-time-training`](https://github.com/MachineLearning-Nerd/icml26-decision-theoretic-test-time-training).

> **Audit status:** `PARTIAL_C1_C2_C3_C4_HISTORICAL_PROTECTED_C5_C6_FALSIFIED_HISTORICAL_SCORE_6_OF_12_NO_CURRENT_SCORE`.
> Claims 1–4 retain the protected historical record; Claim 5 is falsified in the released full-scale audit, and Claim 6 is falsified only for its exact “consistently” quantifier. The current repository does not claim a new judge score, author endorsement, or publication readiness.

The claim ledger is expanded in [`CLAIM_EVIDENCE.md`](CLAIM_EVIDENCE.md), the source boundary in [`SOURCE_AUDIT.md`](SOURCE_AUDIT.md), the environment in [`ENVIRONMENT.md`](ENVIRONMENT.md), and the machine-readable verdicts in [`claims.json`](claims.json) and [`reproduction_verdicts.json`](reproduction_verdicts.json). [`verify_final.py`](verify_final.py) checks the published branch set, attribution, documentation manifest, and cumulative scientific verifier.

## What the paper does

The paper studies test-time training (TTT) as implicit Bayesian inference in the kernel regime. It asks three practical questions:

- **How far to adapt:** how the update horizon `T` should depend on the prompt’s signal-to-noise ratio (SNR), and why a fixed horizon can fail across shifts.
- **When adaptation overfits:** why taking `T → ∞` is not generally optimal.
- **Which directions to adapt:** why query-relevant eigendirections and Transformer blocks can be better choices than directions that merely fit the prompt.

The theory uses a Gaussian-process benchmark and a linear-Gaussian correction model. The repository’s later full-scale audit reproduces the paper’s `distilgpt2` digit-shift setup for the two empirical claims that were most vulnerable to exact counterexamples.

## Current claim ledger

The repository preserves the historical six-claim judged baseline and adds a fresh full-scale audit of Claims 5 and 6. “Historical protected” means the old evaluator-facing record is preserved byte-for-byte, not that its missing original verifier can be rerun from this checkout.

| Claim | Paper surface | How the claim is produced | Evidence | Status |
| --- | --- | --- | --- | --- |
| 1 | Theorem 5.2: conditional Bayes-gap identity and when a TTT filter helps | Historical Gaussian-process verifier evaluates the closed-form gap against Monte Carlo estimates and checks that a suitable TTT filter improves over ICL | [`protected/judged-baseline`](space/protected/c3590049f276fb97143e1fa008cd872e2848b4fe/), [`preservation page`](space/pages/preservation-and-reproducibility/page.md) | **HISTORICAL VERIFIED record preserved**; original executable is absent from the protected checkout |
| 2 | Theorem 7.2: evidence-based horizon selection is prompt/SNR-dependent and has a PAC-Bayes guarantee | Historical GP benchmark compares selected horizons across clean/noisy regimes; the later branch audits PAC-Bayes coverage and target scope | [`repro/claim2.py`](repro/claim2.py), [`audit/c2-pac-bayes-coverage`](https://github.com/MachineLearning-Nerd/icml26-decision-theoretic-test-time-training/tree/audit/c2-pac-bayes-coverage) | **HISTORICAL VERIFIED record preserved**; fresh claim-level score is not substituted for the protected record |
| 3 | Propositions 6.1–6.2: no fixed `T` is Bayes-optimal across SNR shifts and `T → ∞` overfits | Historical GP verifier checks a finite optimum followed by overfitting and a clean/noisy shift in the best horizon | [`protected/judged-baseline`](space/protected/c3590049f276fb97143e1fa008cd872e2848b4fe/) | **HISTORICAL VERIFIED record preserved** |
| 4 | Table 1: mixed-SNR ordering `ICL > fixed-T > evidence-T` | Historical mixed-SNR GP population compares mean query MSE for ICL, fixed `T=8`, and evidence-selected `T` | [`protected/judged-baseline`](space/protected/c3590049f276fb97143e1fa008cd872e2848b4fe/) | **HISTORICAL VERIFIED record preserved** |
| 5 | Section 9 Experiment 1: evidence-selected adaptation improves over ICL and fixed `T=8` | Run the `distilgpt2` digit-shift task at 2,000 tasks; independently pilot-select layer/scale settings, compare MSE, store paired task rows, bootstrap the MLE-minus-fixed difference, and repeat on the disclosed stream | [`repro/claim5.py`](repro/claim5.py), [`Claim 5 page`](space/pages/claim-5-full-scale-falsification/page.md), [`raw summaries`](evidence/summaries/) | **FALSIFIED** — pilot-selected evidence is worse than fixed `T=8`; disclosed-stream confirmation retains the reversal |
| 6 | Section 9 Experiment 2: Query-Aware block selection consistently beats Trace-TopK on query prediction while Trace fits prompts better | Score all 48 Value heads from the last four layers on 500 tasks and budgets `1,2,4,8,16,32`; compare query/prompt MSE, replay the disclosed single RNG stream, and retain seed and random-selection controls | [`repro/claim6.py`](repro/claim6.py), [`Claim 6 page`](space/pages/claim-6-full-scale-falsification/page.md), [`raw summaries`](evidence/summaries/) | **FALSIFIED for the exact “consistently” quantifier** — Trace-TopK wins query MSE at five of six budgets; prompt-fit/query-generalization distinction remains supported |

The fresh counterexamples are full-scale rather than toy-only: Claim 5 uses two 2,000-task runs, and Claim 6 uses three 500-task runs to separate task-seed and random-stream sensitivity. The current live judged score remains **6/12** from the protected baseline; the new falsification results are evidence for review, not a replacement judge score.

## Reproduce the current audit

The fixed command used across experiment branches is:

```bash
python -m pip install -r requirements.txt
python -m repro.run
```

The release target in [`repro/config.json`](repro/config.json) runs the cumulative verifier. It checks raw row counts and SHA-256 digests, the Claim 5 statistical reversal, the Claim 6 budget counterexample, positive and negative controls, the spectral analytic cross-check, and protected-file preservation.

The model is pinned to `distilbert/distilgpt2@2290a62682d06624634c1f46a6ad5be0f47f38aa`. Formal runs used Python 3.12.13, NumPy 2.3.1, PyTorch 2.7.1 CPU, Transformers 5.14.1, eight CPU threads, and no GPU.

For the tutorial:

```bash
python -m pip install -r requirements.txt
python -m marimo edit notebooks/falsification_campaign.py
```

## Repository contents

| Path | Purpose |
| --- | --- |
| [`repro/`](repro/) | Claim 2, 5, and 6 implementations plus the cumulative release verifier |
| [`evidence/`](evidence/) | Compressed task-level JSONL and summary files with declared digests |
| [`reports/falsification-campaign/`](reports/falsification-campaign/) | Illustrated report, figures, experiment lineage, and assessment |
| [`space/`](space/) | Evaluator-facing pages, evidence, protected baseline, and release package |
| [`space/`](space/) | Evaluator-facing pages, protected baseline, evidence, and additive target pages |
| [`notebooks/`](notebooks/) | Self-contained Marimo tutorial |
| [`tools/`](tools/) | Evidence extraction, report-figure, and Space-candidate tooling |

The protected baseline contains the historical evaluator record for Claims 1–4. The original `verify.py`, imported `core.py`, dependencies, and generated output referenced by that record are not present in the protected checkout, so this repository preserves the record without claiming to rerun missing historical code.

## Branch organization

The original branches were generated under `orx/*`. They are being renamed to describe their claim or release role. The full old-to-new mapping and claim lineage are in [`branch-audit.md`](branch-audit.md).

| Branch family | Role |
| --- | --- |
| `main` | Canonical report, notebook, raw evidence, current verifier, and documentation |
| `historical/*` | Protected judged baseline and preserved historical provenance |
| `audit/c2-*` | PAC-Bayes coverage and target-scope audit |
| `audit/c5-*` | Full-scale evidence-selection reproduction and disclosed-stream confirmation |
| `audit/c6-*` | Full-scale block-selection reproduction, seed, and RNG controls |
| `release/*` | Publication metadata and cumulative regression gates |

Branch names describe an evidence route; they do not imply that every route is an independent paper-level verification.

## Paper metadata

- **Title:** A Decision-Theoretic View of Test-Time Training: When, How Far, and Which Directions to Adapt
- **Author:** Tomoya Wakayama
- **Paper:** [arXiv:2606.15569](https://arxiv.org/abs/2606.15569)
- **Collection:** ICML 2026 reproduction audit

### Citation

```bibtex
@misc{wakayama2026decision,
  title         = {A Decision-Theoretic View of Test-Time Training: When, How Far, and Which Directions to Adapt},
  author        = {Wakayama, Tomoya},
  year          = {2026},
  eprint        = {2606.15569},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2606.15569}
}
```

## Thank you to the author

Thank you to Tomoya Wakayama for developing a decision-theoretic view of test-time training, connecting update horizons and parameter subspaces to query-aware Bayesian risk, and making the paper’s assumptions and experimental setup available for independent scrutiny. This repository is a reproduction and documentation companion, with respect for the author’s original work and attribution.

## Maintenance attribution

Repository documentation, branch naming, audit notes, and maintenance commits in this collection are attributed to **MachineLearning-Nerd**. Scientific authorship and ownership of the paper’s ideas remain with the paper’s author. The canonical maintenance identity is `MachineLearning-Nerd <MachineLearning-Nerd@users.noreply.github.com>`.
