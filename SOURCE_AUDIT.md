# Source and attribution audit

## Paper

- Title: *A Decision-Theoretic View of Test-Time Training: When, How Far, and Which Directions to Adapt*
- Author: Tomoya Wakayama
- Source: [arXiv:2606.15569](https://arxiv.org/abs/2606.15569), revision `v1`
- Paper anchors: Theorem 5.2; Propositions 6.1–6.2; Theorem 7.2; Table 1; Section 9 Experiments 1–2; Appendix I.1–I.5.

The repository audits the paper surfaces named above. It does not claim that the paper’s conclusions are globally disproved: the current falsifications are protocol-specific and target the exact released quantifiers.

## Protected historical source

The historical evaluator-facing Space is `DineshAI/RZ7UHTHmfn`, protected at revision `c3590049f276fb97143e1fa008cd872e2848b4fe`. The immutable file inventory is [`evidence/protected_space_manifest.json`](evidence/protected_space_manifest.json), and the original shared files are preserved under [`space/protected/c3590049f276fb97143e1fa008cd872e2848b4fe/`](space/protected/c3590049f276fb97143e1fa008cd872e2848b4fe/).

The protected record reports a historical score of `6/12`, but the protected checkout does not contain the original `verify.py`, its imported `core.py`, dependencies, or generated output. Claims 1–4 are therefore labeled `HISTORICAL_PROTECTED`; this repository does not pretend to rerun missing code.

## Reproduction source boundary

The new Claim 5 and Claim 6 audit uses the pinned model `distilbert/distilgpt2@2290a62682d06624634c1f46a6ad5be0f47f38aa`, the task-generation and evaluation code under [`repro/`](repro/), and the raw evidence listed in [`EVIDENCE_MANIFEST.json`](EVIDENCE_MANIFEST.json). Ambiguities disclosed by the paper—especially Claim 5’s layer set and winning step scale—are independently piloted and reported rather than presented as original paper settings.

The repository’s maintenance and documentation authorship is **MachineLearning-Nerd**. Scientific authorship remains with Tomoya Wakayama. No author endorsement is claimed.
