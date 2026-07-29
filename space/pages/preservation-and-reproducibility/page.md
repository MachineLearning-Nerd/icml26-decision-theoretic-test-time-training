# Preservation and reproducibility

## Protected baseline

The exact judged baseline is
`DineshAI/RZ7UHTHmfn@c3590049f276fb97143e1fa008cd872e2848b4fe`.
Its canonical `#/overview` page remains at the same path with SHA-256
`099b090dc9fc43e8e10db861a204adb714b4199856a9adf1ee5c324548c8d5c0`.

All protected files are byte-identical at their original paths except the two
shared navigation files required to expose the new target pages:
`logbook.json` and `pages/index.md`. Their exact protected bytes are preserved
under `protected/c3590049f276fb97143e1fa008cd872e2848b4fe/`.

## Claim-by-claim preservation

| Judge claim | Protected record | Old verdict | Candidate record | Baseline result | Candidate result | Regression |
| --- | --- | --- | --- | --- | --- | --- |
| 1 / embedded C0 | `pages/overview/page.md` | VERIFIED | same path and hash | recorded verifier exit 0 | protected record hash passes | none |
| 2 / embedded C1 | `pages/overview/page.md` | VERIFIED | same path and hash | recorded verifier exit 0 | protected record hash passes | none |
| 3 / embedded C2 | `pages/overview/page.md` | VERIFIED | same path and hash | recorded verifier exit 0 | protected record hash passes | none |
| 4 / embedded C3 | `pages/overview/page.md` | VERIFIED | same path and hash | recorded verifier exit 0 | protected record hash passes | none |

The protected revision embeds `verify.py` and its successful output, but it
does not contain the referenced executable `repro/src/verify.py`, its imported
`core.py`, dependencies, or generated `outputs/verdict.json`. Its Git history
contains only the initial static shell and the logbook export. Consequently,
the historical command cannot be honestly re-executed from either the
protected or candidate checkout. The candidate preserves that complete
record byte-for-byte and adds an executable cumulative verifier; it does not
claim that a missing historical source was run.

## Deterministic release gate

From this Space checkout:

```bash
python -m pip install -r verifiers/requirements.txt
python verifiers/verify_falsifications.py
```

The gate verifies:

1. all five compressed raw task files against their declared row counts and
   canonical SHA-256 digests;
2. the Claim 5 fixed-vs-evidence reversal and Claim 6 budget counterexample;
3. positive, negative, RNG-sensitivity, and prompt-fit controls;
4. an independent spectral-filter versus explicit-iteration cross-check;
5. all unchanged protected file hashes and preserved navigation exceptions;
6. target navigation, report figures, and the tutorial notebook.

- [Protected manifest](evidence/protected_space_manifest.json)
- [Verifier source](verifiers/verify_falsifications.py)
- [Pinned verifier dependency](verifiers/requirements.txt)
- [Tutorial notebook](notebooks/falsification_campaign.py)
