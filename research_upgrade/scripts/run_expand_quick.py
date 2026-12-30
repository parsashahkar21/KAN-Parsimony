#!/usr/bin/env python3
"""Quick sweep on admitted external_expand: portfolio + compact, 5 seeds."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "kan-architecture-study"
sys.path.insert(0, str(STUDY))

from scripts.parsimony_lib import QUICK_ARCHS, write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=STUDY / "external_expand")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--full31", action="store_true", help="train all 31 arches instead of quick set")
    args = ap.parse_args()
    work = args.work
    if not (work / "meta_split.json").exists():
        raise SystemExit("run admit_external_expand.py first")
    if not (work / "frozen.json").exists() or not (work / "protocol.json").exists():
        raise SystemExit("missing frozen/protocol; re-run admit_external_expand.py")

    from scripts.parsimony_lib import WIDE31

    archs = list(WIDE31 if args.full31 else QUICK_ARCHS)
    write_json(
        work / "paper_runs" / "expand_quick_request.json",
        dict(architectures=archs, device=args.device, jobs=args.jobs, threads=args.threads, seeds="from config.json"),
    )
    from kanstudy.train import build_table, sweep

    sweep(
        work,
        "external",
        args.device,
        args.jobs,
        args.threads,
        False,
        args.limit,
        args.datasets,
        archs,
    )
    build_table(work)
    print(f"expand sweep complete ({len(archs)} arches).", flush=True)


if __name__ == "__main__":
    main()
