# Claim-to-evidence ledger

This ledger distinguishes preserved historical records from executable current evidence. A status applies only to the protocol and scope named in its row.

## Claims 1–4: protected historical record

| Claim | Paper surface | How the historical claim was produced | Current evidence boundary |
| --- | --- | --- | --- |
| C1 | Theorem 5.2, conditional Bayes-gap identity and when a TTT filter helps | The protected Gaussian-process verifier compared the closed-form gap with Monte Carlo estimates and checked improvement over ICL. | The record is preserved under [`space/protected/c3590049f276fb97143e1fa008cd872e2848b4fe/`](space/protected/c3590049f276fb97143e1fa008cd872e2848b4fe/); the original verifier and dependencies are absent, so this is not a fresh rerun. |
| C2 | Theorem 7.2, evidence-based horizon selection and PAC-Bayes guarantee | The protected Gaussian-process benchmark compared selected horizons across clean/noisy regimes. The current [`repro/claim2.py`](repro/claim2.py) documents the coverage and target-scope audit. | Historical verified record retained; no fresh claim-level score replaces it. |
| C3 | Propositions 6.1–6.2, no fixed horizon is optimal across SNR and infinite adaptation overfits | The protected verifier checked a finite optimum, overfitting after the optimum, and a clean/noisy shift in the best horizon. | Historical verified record retained; original executable unavailable. |
| C4 | Table 1, mixed-SNR ordering `ICL > fixed-T > evidence-T` | The protected mixed-SNR population compared mean query MSE for ICL, fixed `T=8`, and evidence-selected `T`. | Historical verified record retained; original executable unavailable. |

## Claim 5: evidence-selected adaptation

Paper surface: Section 9 Experiment 1 and Appendix I.1–I.5. The repository constructs digit-shift tasks, uses an independent 20-task pilot to choose the layer/scale variant, then compares ICL, fixed `T=8`, and evidence-selected adaptation on 2,000 test tasks. Each task row stores the paired MSE values; the cumulative verifier checks row counts, SHA-256 digests, and bootstrap intervals.

| Run | Primary variant | Fixed `T=8` MSE | Evidence MLE MSE | Evidence − fixed | Decision |
| --- | --- | ---: | ---: | ---: | --- |
| seed `26061569` | `all6_c0p20` | `0.0742650` | `0.0766797` | `+0.0024147`, bootstrap 95% `[+0.0007339,+0.0041119]` | Reversal is significant. |
| disclosed seed `2574` | `all6_c0p20` | `0.0660597` | `0.0673123` | `+0.0012526` | Point reversal; interval crosses zero. |
| disclosed-stream cross-check | `last4_c0p10` | — | — | `+0.0014389`, bootstrap 95% `[+0.0002007,+0.0027066]` | Significant reversal under the disclosed cross-check. |

The exact released result is therefore `FALSIFIED_SCOPED`: the paper’s claimed improvement is not reproduced under the documented full-scale, pilot-selected protocol. The experiment’s unspecified layer set and winning scale are recorded as ambiguity limits rather than silently chosen as paper facts.

Evidence:

- [`repro/claim5.py`](repro/claim5.py) — implementation.
- [`evidence/summaries/claim5_seed26061569.json`](evidence/summaries/claim5_seed26061569.json) and [`evidence/raw/claim5_seed26061569.jsonl.gz`](evidence/raw/claim5_seed26061569.jsonl.gz) — primary run.
- [`evidence/summaries/claim5_seed2574_disclosed_stream.json`](evidence/summaries/claim5_seed2574_disclosed_stream.json) and [`evidence/raw/claim5_seed2574_disclosed_stream.jsonl.gz`](evidence/raw/claim5_seed2574_disclosed_stream.jsonl.gz) — disclosed-stream run.
- [`space/pages/claim-5-full-scale-falsification/page.md`](space/pages/claim-5-full-scale-falsification/page.md) — evaluator-facing explanation.

## Claim 6: Query-Aware versus Trace-TopK

Paper surface: Section 9 Experiment 2, Figure 1b–c, and Appendix I.1–I.5. The repository scores 48 Value heads from the last four layers over budgets `1,2,4,8,16,32`, comparing Query-Aware, Trace-TopK, and controls on 500 tasks. It records task-seed and random-number-stream controls separately.

The primary separated-RNG run has point Query-Aware losses/ties at budgets `[8,16,32]`. The disclosed single-stream control has losses/ties at `[2,4,8,16,32]`, with significant query losses at `[8,16,32]`. Trace-TopK wins prompt fit at all six budgets in the single-stream control. This falsifies the exact universal “consistently beats” query-MSE quantifier while supporting the narrower distinction between prompt fit and query generalization.

Evidence:

- [`repro/claim6.py`](repro/claim6.py) — implementation.
- [`evidence/summaries/claim6_seed26061569_separated_rng.json`](evidence/summaries/claim6_seed26061569_separated_rng.json) and corresponding raw JSONL — primary run.
- [`evidence/summaries/claim6_seed2574_single_stream.json`](evidence/summaries/claim6_seed2574_single_stream.json) and corresponding raw JSONL — disclosed-stream control.
- [`evidence/summaries/claim6_seed2574_separated_rng.json`](evidence/summaries/claim6_seed2574_separated_rng.json) — task-seed control.
- [`space/pages/claim-6-full-scale-falsification/page.md`](space/pages/claim-6-full-scale-falsification/page.md) — evaluator-facing explanation.

## Verification route

[`space/verifiers/verify_falsifications.py`](space/verifiers/verify_falsifications.py) is the cumulative release verifier. It checks all five compressed evidence files, the Claim 5 reversals, the Claim 6 counterexample and prompt-fit control, the spectral iteration cross-check, protected-file hashes, Space navigation, report images, and notebook presence. [`verify_final.py`](verify_final.py) additionally checks the repository publication contract.
