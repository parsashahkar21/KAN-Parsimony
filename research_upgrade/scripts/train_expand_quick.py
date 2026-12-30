#!/usr/bin/env python3
"""Train portfolio + compact fixed on admitted external_expand tasks.

Uses kanstudy train path. Seeds default to {17,43,71,101,137}.
Resumes existing ok runs. Does not overwrite primary*/external_ctr23.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "kan-architecture-study"

QUICK = ["w32x16-g5", "w16x8-g8", "w8-g5", "w16x8-g5"]
SEEDS = [17, 43, 71, 101, 137]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=STUDY / "external_expand")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--archs", nargs="+", default=QUICK)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit-datasets", type=int, default=0)
    args = ap.parse_args()
    work = args.work
    meta = json.loads((work / "meta_split.json").read_text())
    datasets = list(meta["external"])
    if args.limit_datasets:
        datasets = datasets[: args.limit_datasets]
    py = sys.executable
    # Prefer package CLI if available
    cmd_base = [py, "-m", "kanstudy", "--work", str(work), "train"]
    # Fallback inspected from __main__ - check help
    help_out = subprocess.run([py, "-m", "kanstudy", "--help"], cwd=STUDY, capture_output=True, text=True)
    print(help_out.stdout[:1500] or help_out.stderr[:1500])
    if args.dry_run:
        print("datasets", len(datasets), "archs", args.archs, "seeds", args.seeds)
        return
    # Use scripts/run_external style if present
    run_ext = STUDY / "scripts" / "run_external.py"
    if run_ext.exists():
        # adapt: call with env
        print("Delegating incomplete; inspect run_external.py for flags")
        print(run_ext.read_text()[:2000])
    else:
        print("No run_external; will need direct train loop")


if __name__ == "__main__":
    main()
