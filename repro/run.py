"""Fixed entry point inherited by every OpenResearch experiment node."""

from __future__ import annotations

import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "repro" / "config.json").read_text())
THREADS = str(CONFIG.get("threads", 1))
for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[name] = THREADS


def main() -> None:
    target = CONFIG["target"]
    if target == "claim2":
        from repro.claim2 import run
    elif target == "claim5":
        from repro.claim5 import run
    elif target == "claim6":
        from repro.claim6 import run
    elif target == "release":
        from repro.release import run
    else:
        raise ValueError(f"Unknown reproduction target: {target}")
    result = run(CONFIG)
    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"{target}.json"
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("EVIDENCE_JSON_BEGIN", flush=True)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    print("EVIDENCE_JSON_END", flush=True)
    if target == "release" and not result["release_ready"]:
        raise SystemExit("Release verification failed")


if __name__ == "__main__":
    main()
