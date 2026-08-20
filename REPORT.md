# Audit report

## Result

The repository is a partial reproduction and falsification audit, not an author-endorsed implementation release.

- Claims 1–4: historical protected records preserved; the missing original executable prevents an honest fresh rerun.
- Claim 5: falsified in the released full-scale scope. Evidence-selected adaptation has higher MSE than fixed `T=8` in the primary 2,000-task run, with a positive bootstrap interval for evidence minus fixed MSE.
- Claim 6: falsified for the exact “consistently beats” query-MSE quantifier. Query-Aware loses at multiple budgets in the disclosed single-stream control; Trace-TopK still fits prompts better at all six budgets there.
- Historical score: `6/12`, preserved only as provenance.
- Current score claim: false. Publication allowed: false. Author endorsement: not claimed.

The full analysis, figures, raw evidence, controls, and caveats are in [`reports/falsification-campaign/report.md`](reports/falsification-campaign/report.md). The machine-readable claim boundary is in [`claims.json`](claims.json).

## Reproduction interpretation

These results test the documented implementation and protocol, including independently selected hyperparameters where the paper is underspecified. They do not establish that every possible implementation or distribution contradicts the paper. The clean branch names identify evidence routes; they do not turn controls into independent paper-level confirmations.
