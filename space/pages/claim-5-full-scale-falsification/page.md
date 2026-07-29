# Claim 5: full-scale falsification

![Claim 5 result](reports/falsification-campaign/images/headline_claim5.png)

## Exact claim

> On synthetic Gaussian-process benchmarks with evidence-based selection of T,
> MSE improves from 0.0747 (in-context learning) and 0.0734 (fixed T=8) to
> 0.0719 (evidence MLE-sigma), with a mean selected T of 11.2 across 2,000
> tasks (Section 9, Experiment 1).

## Evidence status: FALSIFIED

The source experiment is a `distilgpt2` digit-shift benchmark, not a Gaussian
process benchmark. We reproduced the source contract at its full 2,000-task
scale: ten leave-one-out prompt pairs, clean/noisy mixture
(`p_noise ∈ {0, 0.55}`), two templates, normalized digit regression, Value
projection Jacobians, `T ∈ {0,…,30}`, and the paper's
`c ∈ {0.05, 0.1, 0.2}` pilot.

| Full-scale run | ICL | Fixed T=8 | MLE evidence | Mean selected T | Paired MLE − fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent seed 26061569, pilot-selected all6/c=0.20 | 0.081972 | **0.074265** | 0.076680 | 7.095 | +0.002415, 95% bootstrap CI [+0.000761, +0.004130] |
| Disclosed stream, last4/c=0.10 cross-check | 0.071397 | **0.066393** | 0.067832 | 11.540 | +0.001439, 95% bootstrap CI [+0.000184, +0.002711] |

Both rows contradict the claimed `MLE evidence < fixed T=8` ordering. The
second independently reproduces the proposed peer failure numbers to rounding,
but only after recreating its disclosed single-stream task sampling. It is a
cross-check, not copied evidence.

## Controls and sensitivity

- Positive control: MLE evidence still improves over ICL in every tested
  primary run, so adaptation is active.
- Horizon control: clean and noisy prompts select different horizons, showing
  that the evidence selector responds to prompt quality.
- Ambiguity audit: the paper does not disclose the winning pilot scale or the
  Claim 5 layer set. Both all-six and last-four layer sets and all three stated
  scales are retained in the raw evidence. The pilot independently selects
  `c=0.20`; the fixed-vs-evidence reversal remains the primary result.
- Independent analytic check: the cumulative verifier compares the
  eigendecomposition implementation of `Q_T(K)` with eight explicit gradient
  iterations and requires agreement below `1e-11`.

## Reproduce and inspect

Exact OpenResearch command on every experiment branch:

```bash
python -m pip install -r requirements.txt && python -m repro.run
```

The full runs used Hugging Face `cpu-upgrade`, Python 3.12.13, NumPy 2.3.1,
PyTorch 2.7.1+cpu, Transformers 5.14.1, and
`distilbert/distilgpt2@2290a62682d06624634c1f46a6ad5be0f47f38aa`.

- [Implementation](https://github.com/MachineLearning-Nerd/icml26-repro-RZ7UHTHmfn-a-decision-theoretic-view-of-test-time-training-when-how-far-and-which-direc/blob/main/repro/claim5.py)
- [Deterministic cumulative verifier](https://github.com/MachineLearning-Nerd/icml26-repro-RZ7UHTHmfn-a-decision-theoretic-view-of-test-time-training-when-how-far-and-which-direc/blob/main/repro/release.py)
- [Seed 26061569 summary](evidence/summaries/claim5_seed26061569.json)
- [Seed 26061569 raw task rows](evidence/raw/claim5_seed26061569.jsonl.gz)
- [Disclosed-stream summary](evidence/summaries/claim5_seed2574_disclosed_stream.json)
- [Disclosed-stream raw task rows](evidence/raw/claim5_seed2574_disclosed_stream.jsonl.gz)
- [Illustrated report](reports/falsification-campaign/report.md)

The verifier exits nonzero if row counts or hashes change, if the statistically
supported fixed-vs-evidence reversal disappears, or if protected evidence
regresses.
