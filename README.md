# Full-scale falsification reproduction: adaptive test-time training

[![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/MachineLearning-Nerd/icml26-repro-RZ7UHTHmfn-a-decision-theoretic-view-of-test-time-training-when-how-far-and-which-direc/blob/main/notebooks/falsification_campaign.py)

![Claim 5 full-scale result](reports/falsification-campaign/images/headline_claim5.png)

This repository independently tests Claims 5 and 6 from
*A Decision-Theoretic View of Test-Time Training: When, How Far, and Which
Directions to Adapt* (arXiv:2606.15569).

- **Claim 5 — FALSIFIED.** The paper reports ICL 0.0747, fixed T=8 0.0734,
  and MLE-evidence 0.0719 over 2,000 tasks, with mean selected T 11.2. Our
  independently pilot-selected 2,000-task run gives ICL 0.08197, fixed
  **0.07427**, and MLE evidence 0.07668, with mean T 7.095. The paired
  MLE-minus-fixed difference is +0.002415, 95% bootstrap CI
  [+0.000761, +0.004130]. A second disclosed-stream run confirms fixed
  **0.06639** versus MLE 0.06783.
- **Claim 6 — FALSIFIED for its exact consistency quantifier.** On 500 tasks
  across budgets 1/2/4/8/16/32, Query-Aware loses query MSE to Trace-TopK at
  five budgets under the disclosed stream. Trace-TopK fits prompts better at
  all six budgets, supporting the narrower prompt-fit/query-generalization
  distinction.

The setup matches the source experiment: pinned `distilgpt2`, ten
leave-one-out prompt pairs, clean/noisy digit-shift tasks, exact Value-weight
Jacobians, `T ∈ {0,…,30}`, a separate 20-task scale pilot, 2,000 Claim 5 test
tasks, and 500 Claim 6 test tasks. The imported Claim 5 wording says
“Gaussian-process benchmark,” but Section 9 actually uses this
`distilgpt2` digit-shift benchmark.

All formal jobs used Hugging Face `cpu-upgrade` with eight CPU threads and no
GPU. The fixed run command was:

```bash
python -m pip install -r requirements.txt && python -m repro.run
```

Read the [illustrated technical report](reports/falsification-campaign/report.md),
open the [self-contained tutorial notebook](notebooks/falsification_campaign.py),
inspect the [raw task-level evidence](evidence/raw/), or run the
[deterministic cumulative verifier](repro/release.py). The protected judged
Space remains byte-preserved at its canonical `#/overview` path; target pages
are additive.

## Experiment log

| Branch / experiment | Purpose or change | Exact run command | Assessment / outcome | Compute |
| --- | --- | --- | --- | --- |
| [`main`](https://github.com/MachineLearning-Nerd/icml26-repro-RZ7UHTHmfn-a-decision-theoretic-view-of-test-time-training-when-how-far-and-which-direc/tree/main) | Public report, notebook, raw evidence, and release surface | Not run as an experiment (publication surface) | Presentation only | none |
| [`orx/claim-5-full-2000-task-reproduction`](https://github.com/MachineLearning-Nerd/icml26-repro-RZ7UHTHmfn-a-decision-theoretic-view-of-test-time-training-when-how-far-and-which-direc/tree/orx/claim-5-full-2000-task-reproduction) | Full Claim 5 scale/layer sensitivity with an independent pilot | `python -m pip install -r requirements.txt && python -m repro.run` | FALSIFIED: pilot-selected MLE evidence is significantly worse than fixed T=8 | HF `cpu-upgrade`, 36m52s |
| [`orx/claim-6-full-500-task-six-budget-reproduction`](https://github.com/MachineLearning-Nerd/icml26-repro-RZ7UHTHmfn-a-decision-theoretic-view-of-test-time-training-when-how-far-and-which-direc/tree/orx/claim-6-full-500-task-six-budget-reproduction) | Full 500-task, 48-head, six-budget test | `python -m pip install -r requirements.txt && python -m repro.run` | Consistency falsified in pilot-selected primary; prompt-fit distinction supported | HF `cpu-upgrade`, 12m29s |
| [`orx/claim-6-disclosed-seed-confirmation`](https://github.com/MachineLearning-Nerd/icml26-repro-RZ7UHTHmfn-a-decision-theoretic-view-of-test-time-training-when-how-far-and-which-direc/tree/orx/claim-6-disclosed-seed-confirmation) | Change only to the disclosed task seed with separated control RNG | `python -m pip install -r requirements.txt && python -m repro.run` | Seed sensitivity mapped; primary reversal retained | HF `cpu-upgrade`, 10m40s |
| [`orx/claim-6-single-stream-rng-control`](https://github.com/MachineLearning-Nerd/icml26-repro-RZ7UHTHmfn-a-decision-theoretic-view-of-test-time-training-when-how-far-and-which-direc/tree/orx/claim-6-single-stream-rng-control) | Replay the disclosed single NumPy task/control stream | `python -m pip install -r requirements.txt && python -m repro.run` | Independently reproduces the proposed 1-of-6 Query-Aware win pattern | HF `cpu-upgrade`, 12m01s |
| [`orx/claim-5-disclosed-stream-confirmation`](https://github.com/MachineLearning-Nerd/icml26-repro-RZ7UHTHmfn-a-decision-theoretic-view-of-test-time-training-when-how-far-and-which-direc/tree/orx/claim-5-disclosed-stream-confirmation) | Second 2,000-task Claim 5 seed and disclosed-stream cross-check | `python -m pip install -r requirements.txt && python -m repro.run` | FALSIFIED: disclosed configuration significantly favors fixed T=8 | HF `cpu-upgrade`, 33m58s |
| [`orx/publication-and-cumulative-regression-gate`](https://github.com/MachineLearning-Nerd/icml26-repro-RZ7UHTHmfn-a-decision-theoretic-view-of-test-time-training-when-how-far-and-which-direc/tree/orx/publication-and-cumulative-regression-gate) | Verify raw hashes, statistical counterexamples, analytic cross-check, protected files, report, and notebook | `python -m pip install -r requirements.txt && python -m repro.run` | PASSED: all cumulative release checks returned exit zero | HF `cpu-upgrade`, 1m14s |

---

# Original workspace

ICML 2026 agent reproduction workspace for RZ7UHTHmfn.
