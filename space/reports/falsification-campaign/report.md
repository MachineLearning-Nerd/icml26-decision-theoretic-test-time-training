# Full-scale falsification campaign for test-time training

![Headline Claim 5 result](images/headline_claim5.png)

The paper asks two practical questions about test-time training (TTT): how many
gradient steps should a model take on each prompt, and which parameter blocks
should it update? Its answer is to choose the horizon from prompt evidence and
the blocks from query-aware geometry. We tested the two strongest empirical
versions of those answers at the paper's stated scale. Both universal
conclusions admit full-scale counterexamples under the disclosed experimental
contract.

## Evidence at a glance

| Target | Paper result | Observed result | Evidence status |
| --- | --- | --- | --- |
| Claim 5, 2,000 tasks | ICL 0.0747; fixed T=8 0.0734; MLE evidence **0.0719**; mean T 11.2 | Independent pilot-selected run: ICL 0.08197; fixed **0.07427**; MLE evidence 0.07668; mean T 7.095. Disclosed-stream cross-check: fixed **0.06639** vs MLE 0.06783. | **FALSIFIED** |
| Claim 6, 500 tasks × six budgets | Query-Aware consistently beats Trace-TopK on query MSE; Trace fits prompts better | Query-Aware loses query MSE at 5/6 budgets in the disclosed stream; Trace fits prompts better at 6/6. | **FALSIFIED** for consistency; objective distinction supported |

The counterexamples are not toy constructions. Claim 5 uses two independent
2,000-task runs. Claim 6 uses three 500-task runs to separate the scientific
result from seed and random-number-stream effects. Every run stores task-level
canonical JSON, a SHA-256 digest, pinned versions, and paired uncertainty.

## What the implementation actually tests

The paper's Section 9 experiment is a synthetic digit-shift task using
`distilgpt2`; the imported Claim 5 wording calls it a Gaussian-process
benchmark, which does not match the source. Each task samples a hidden shift
`s ∈ {0,…,9}`, ten prompt digits, and one query. Prompt labels are either clean
or independently corrupted with probability 0.55. The model predicts the
expected normalized digit from its next-token distribution.

For each prompt example, the implementation removes that example, computes its
prediction and exact Jacobian with respect to attention Value weights, and
forms the prompt kernel `K` plus prompt-query coupling `k_x`. For horizon `T`,
the linearized query correction is

```text
k_xᵀ Q_T(K) r,  where  Q_T(λ) = [1 - (1 - ρλ)^T] / λ.
```

[claim5.py](../../repro/claim5.py) computes all-six-layer and last-four-layer
variants for the stated `c ∈ {0.05, 0.1, 0.2}` sweep.
[claim6.py](../../repro/claim6.py) scores all 48 Value heads from the last four layers, greedily chooses
Query-Aware heads, ranks Trace-TopK/BottomK heads, and evaluates five Random
selections per task.

The exact OpenResearch run contract is fixed across every node:

```bash
python -m pip install -r requirements.txt && python -m repro.run
```

The model revision is
`distilbert/distilgpt2@2290a62682d06624634c1f46a6ad5be0f47f38aa`.
Remote runs used Hugging Face `cpu-upgrade`, Python 3.12.13, NumPy 2.3.1,
PyTorch 2.7.1+cpu, Transformers 5.14.1, and eight CPU threads. No GPU was used.

## Claim 5: evidence selection can lose to fixed T=8

The paper does not disclose which Claim 5 layer set was adapted or which scale
won its 20-task pilot. We therefore evaluated both plausible layer sets and all
three stated scales on identical tasks. The independent pilot selects
`c=0.20` for both layer sets.

In the primary independent run, MLE evidence is worse than fixed T=8 by
0.002415 MSE. Its paired 95% bootstrap interval is
[+0.000761, +0.004130], excluding zero. Evidence still beats ICL, which is an
important positive control: the adaptation mechanism is active, but its
per-prompt horizon is inferior to the fixed baseline.

The second run advances the disclosed seed-2574 task stream through the Random
controls used by the peer protocol. At the disclosed last-four-layer,
`c=0.10` hypothesis, it independently recovers ICL 0.071397, fixed 0.066393,
MLE evidence 0.067832, and mean T 11.540. The paired MLE-minus-fixed interval
[+0.000184, +0.002711] again excludes zero.

![Claim 5 scale and layer sensitivity](images/claim5_sensitivity.png)

At `c=0.05`, MLE evidence has a small nonsignificant point advantage over
fixed T=8. At `c=0.10` and `c=0.20`, fixed T=8 has the lower point MSE in both
layer sets; the independently selected `c=0.20` result is the primary
counterexample. This sensitivity is reported rather than hidden because the
paper omits its own winning pilot scale.

## Claim 6: “consistently” is the falsified quantifier

![Claim 6 budget comparison](images/claim6_budget.png)

The disclosed single-stream run is especially diagnostic. With the independent
pilot winner `c=0.20`, Query-Aware wins only budget 1. Trace-TopK wins budgets
2, 4, 8, 16, and 32; paired intervals exclude zero at 8, 16, and 32. A single
valid budget reversal is enough to contradict “consistently,” and this run has
five.

The result does not erase the paper's mechanism-level insight. Trace-TopK has
lower prompt MSE at every budget, while the query winner varies:

![Prompt fit and query prediction separate](images/claim6_prompt_query.png)

That is direct evidence that prompt fit and query generalization are distinct
objectives. The compound target therefore has a split assessment: its
consistent-query-superiority clause is falsified; its objective-distinction
clause is supported.

## Controls explain, rather than average away, sensitivity

![RNG sensitivity control](images/claim6_rng_control.png)

The first 500-task run used separate deterministic streams for task generation
and Random controls. A second changed only the task seed. At `c=0.10`,
Query-Aware has lower point query MSE at all six budgets in both runs, though
not significantly at every budget. Replaying the disclosed single NumPy stream
changes which tasks appear because Random selections advance the task stream;
it reproduces the proposed peer pattern—Query-Aware wins budget 1 and loses
2–32.

This is not evidence that one RNG convention is privileged. Both generate
valid independent tasks. It is evidence that the paper's universal
“consistently” wording is not robust to a disclosed, in-domain sampling
protocol. Trace-BottomK and five Random choices remain in every raw row as
negative and neutral controls.

An alternative analytic implementation checks the central spectral operation:
[release.py](../../repro/release.py) computes the `Q_T(K)` correction by
eigendecomposition and by eight explicit gradient iterations on a deterministic
positive-semidefinite kernel. Publication requires absolute agreement below
`1e-11`.

## Raw evidence and deterministic checks

The repository stores five gzip-compressed canonical JSONL files:

| Evidence file | Tasks | Purpose | Canonical row SHA-256 |
| --- | ---: | --- | --- |
| `claim5_seed26061569.jsonl.gz` | 2,000 | independent primary Claim 5 | `2a129e8ddc550589f25b5ce1c97271d2ce1a21b5ae47b6149e7ab56e812a8d92` |
| `claim5_seed2574_disclosed_stream.jsonl.gz` | 2,000 | disclosed-stream Claim 5 confirmation | `18517e1185600c5057f02ffa3652058bbec902a5525b8443b7eb3c4a7465e64b` |
| `claim6_seed26061569_separated_rng.jsonl.gz` | 500 | primary separated-RNG Claim 6 | `d817de5735ff870468b061d9849352128f3d1027d5ae8ede5bea2b17ce052c99` |
| `claim6_seed2574_separated_rng.jsonl.gz` | 500 | seed control | `27159f986992a4efba29baf9c570fbfa8ca734e0a7eb3c5489b55f7c4e22758c` |
| `claim6_seed2574_single_stream.jsonl.gz` | 500 | disclosed-stream control | `558df56b866478b3cb2b6cb0d357b6791342a8a425c3f2f72a27a4611708d000` |

`python -m repro.run` invokes the cumulative release verifier. It exits nonzero
if a row count or digest changes, the statistically supported Claim 5 reversal
disappears, no Claim 6 budget counterexample remains, Trace's prompt-fit
control disappears, the analytic cross-check fails, or protected Space files
regress.

## Preservation and publication gate

The protected judged Space revision is
`DineshAI/RZ7UHTHmfn@c3590049f276fb97143e1fa008cd872e2848b4fe`.
The candidate keeps `pages/overview/page.md` at `#/overview` byte-identical,
including the protected records for non-target Claims 1–4. Every protected
file remains byte-identical at its original path except the two navigation
files that must expose the new pages. The exact old navigation bytes are
preserved under `protected/<revision>/`.

The historical page records `python3 repro/src/verify.py` exiting zero, but the
protected revision and its complete Git history do not contain that script,
its imported `core.py`, its dependencies, or its output file. That command
cannot be honestly rerun. The release gate therefore reports this provenance
gap explicitly, preserves the full recorded page byte-for-byte, and adds a new
executable cumulative verifier. It does not claim to have executed missing
historical code.

## Compute and experiment lineage

The two Claim 5 runs consumed 70m50s total wall time on HF `cpu-upgrade`. The
three Claim 6 runs consumed 35m10s. Each used eight CPU threads; no accelerator
was allocated.

- [Claim 5 full 2,000-task reproduction](https://github.com/MachineLearning-Nerd/icml26-repro-RZ7UHTHmfn-a-decision-theoretic-view-of-test-time-training-when-how-far-and-which-direc/tree/orx/claim-5-full-2000-task-reproduction)
- [Claim 6 full six-budget reproduction](https://github.com/MachineLearning-Nerd/icml26-repro-RZ7UHTHmfn-a-decision-theoretic-view-of-test-time-training-when-how-far-and-which-direc/tree/orx/claim-6-full-500-task-six-budget-reproduction)
- [Claim 6 disclosed-seed confirmation](https://github.com/MachineLearning-Nerd/icml26-repro-RZ7UHTHmfn-a-decision-theoretic-view-of-test-time-training-when-how-far-and-which-direc/tree/orx/claim-6-disclosed-seed-confirmation)
- [Claim 6 single-stream RNG control](https://github.com/MachineLearning-Nerd/icml26-repro-RZ7UHTHmfn-a-decision-theoretic-view-of-test-time-training-when-how-far-and-which-direc/tree/orx/claim-6-single-stream-rng-control)
- [Claim 5 disclosed-stream confirmation](https://github.com/MachineLearning-Nerd/icml26-repro-RZ7UHTHmfn-a-decision-theoretic-view-of-test-time-training-when-how-far-and-which-direc/tree/orx/claim-5-disclosed-stream-confirmation)

## Assessment

Claim 5 is **FALSIFIED**: a full-scale, pilot-selected, assumption-matched run
shows significantly higher MSE for MLE evidence than fixed T=8, and a second
full-scale disclosed-stream run confirms the reversal at the proposed
configuration.

Claim 6 is **FALSIFIED** with respect to its exact consistency quantifier:
Trace-TopK wins query MSE at five of six budgets in a valid 500-task run. The
same evidence supports the narrower conclusion that prompt fit and query
generalization are distinct objectives.
