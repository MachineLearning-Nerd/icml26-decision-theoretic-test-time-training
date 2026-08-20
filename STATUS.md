# Reproduction status

Overall status:

`PARTIAL_C1_C2_C3_C4_HISTORICAL_PROTECTED_C5_C6_FALSIFIED_HISTORICAL_SCORE_6_OF_12_NO_CURRENT_SCORE`

This repository separates the protected historical evaluator record from the new executable audit. Claims 1–4 remain historical records because the protected checkout does not contain the original verifier, imported source, dependencies, or generated output. Claims 5 and 6 have new full-scale evidence and are falsified within the exact scopes below.

| Claim | Current status | Boundary |
| --- | --- | --- |
| C1 | `HISTORICAL_PROTECTED` | Historical Gaussian-process record preserved; original executable is unavailable. |
| C2 | `HISTORICAL_PROTECTED` | Historical horizon-selection record preserved; fresh PAC-Bayes scope audit is documented separately. |
| C3 | `HISTORICAL_PROTECTED` | Historical finite-optimum/overfitting record preserved; original executable is unavailable. |
| C4 | `HISTORICAL_PROTECTED` | Historical mixed-SNR ordering record preserved; original executable is unavailable. |
| C5 | `FALSIFIED_SCOPED` | Full-scale `distilgpt2` digit-shift audit finds evidence-selected adaptation worse than fixed `T=8`. |
| C6 | `FALSIFIED_SCOPED` | Full-scale audit falsifies the exact “consistently beats” Query-Aware quantifier; prompt-fit separation remains supported. |

The protected historical score is **6/12**. It is preserved as provenance, not reported as a new score. `current_score_claim=false`, `publication_allowed=false`, and `official_author_endorsement=false`.

See [`CLAIM_EVIDENCE.md`](CLAIM_EVIDENCE.md) for claim production paths, [`SOURCE_AUDIT.md`](SOURCE_AUDIT.md) for source limits, and [`REPORT.md`](REPORT.md) for the concise assessment.
