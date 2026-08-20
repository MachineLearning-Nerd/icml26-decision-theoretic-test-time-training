# Reproduction environment

The released full-scale evidence was produced on CPU with the following pinned environment:

| Component | Value |
| --- | --- |
| Python | `3.12.13` |
| NumPy | `2.3.1` |
| PyTorch | `2.7.1+cpu` |
| Transformers | `5.14.1` |
| Model | `distilbert/distilgpt2` |
| Model revision | `2290a62682d06624634c1f46a6ad5be0f47f38aa` |
| Device | CPU; no accelerator |
| Threads | 8 |
| Claim 5 test size | 2,000 tasks per run |
| Claim 6 test size | 500 tasks per run |

Install the pinned dependencies with:

```bash
python -m pip install -r requirements.txt
```

Run the cumulative deterministic release verifier with:

```bash
python3 space/verifiers/verify_falsifications.py
```

Run the repository publication verifier with:

```bash
python3 verify_final.py
```

The release verifier reads committed evidence and performs statistical and analytic checks; it does not silently regenerate the expensive full-scale runs.
