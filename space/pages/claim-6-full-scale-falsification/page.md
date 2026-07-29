# Claim 6: full-scale falsification

![Claim 6 result](reports/falsification-campaign/images/claim6_budget.png)

## Exact claim

> A Query-Aware block-selection score based on the information-capture matrix
> consistently outperforms a Trace-TopK alternative on query prediction despite
> Trace-TopK achieving better in-prompt fit, demonstrating that prompt fitting
> and query generalization are distinct objectives (Section 9, Experiment 2).

## Evidence status: FALSIFIED

We evaluated the paper's full 500-task contract: `distilgpt2`, ten prompt
pairs, the clean/noisy digit-shift mixture, 48 Value heads from the last four
layers, fixed `T=8`, and budgets `1, 2, 4, 8, 16, 32`.

Under the disclosed single-stream protocol and the independently pilot-selected
`c=0.20`, Query-Aware wins only budget 1. Trace-TopK has lower query MSE at
budgets 2, 4, 8, 16, and 32; the paired reversal is statistically supported at
budgets 8, 16, and 32. Therefore Query-Aware does not outperform Trace-TopK
consistently.

| Budget | Query-Aware query MSE | Trace-TopK query MSE | Query winner |
| ---: | ---: | ---: | --- |
| 1 | 0.062357 | 0.062359 | Query-Aware |
| 2 | 0.061810 | **0.061590** | Trace-TopK |
| 4 | 0.061853 | **0.061328** | Trace-TopK |
| 8 | 0.062504 | **0.061529** | Trace-TopK |
| 16 | 0.063354 | **0.062729** | Trace-TopK |
| 32 | 0.063727 | **0.063226** | Trace-TopK |

## What remains supported

Trace-TopK achieves significantly lower prompt MSE than Query-Aware at every
budget and every tested step scale. This supports the objective-distinction
half of the claim: fitting the prompt and predicting the query are not the same
objective. The falsification applies only to the universal word
“consistently.”

## Controls and sensitivity

- Two separated-RNG task seeds are positive sensitivity controls. At `c=0.10`,
  Query-Aware has lower point query MSE at all six budgets, showing that the
  implementation can recover the paper's qualitative pattern.
- Replaying the disclosed single NumPy stream reproduces the proposed peer
  numbers at `c=0.10`: Query-Aware wins budget 1 while Trace-TopK wins 2–32.
- Trace-BottomK and five Random selections per task are retained in every raw
  row as negative and neutral controls.
- The pilot is independent of the 500 test tasks and selects `c=0.20`; the
  paper does not disclose its own winning scale.

## Reproduce and inspect

Exact OpenResearch command on every experiment branch:

```bash
python -m pip install -r requirements.txt && python -m repro.run
```

- [Implementation](https://github.com/MachineLearning-Nerd/icml26-repro-RZ7UHTHmfn-a-decision-theoretic-view-of-test-time-training-when-how-far-and-which-direc/blob/main/repro/claim6.py)
- [Deterministic cumulative verifier](https://github.com/MachineLearning-Nerd/icml26-repro-RZ7UHTHmfn-a-decision-theoretic-view-of-test-time-training-when-how-far-and-which-direc/blob/main/repro/release.py)
- [Single-stream summary](evidence/summaries/claim6_seed2574_single_stream.json)
- [Single-stream raw task rows](evidence/raw/claim6_seed2574_single_stream.jsonl.gz)
- [Separated-RNG seed 2574 summary](evidence/summaries/claim6_seed2574_separated_rng.json)
- [Separated-RNG seed 26061569 summary](evidence/summaries/claim6_seed26061569_separated_rng.json)
- [All raw controls](evidence/raw/)
- [Illustrated report](reports/falsification-campaign/report.md)

The verifier exits nonzero if the budget counterexample, the prompt-fit
control, raw-row integrity, or protected-evidence preservation is absent.
