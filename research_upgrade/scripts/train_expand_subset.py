#!/usr/bin/env python3
"""Train a dataset subset on external_expand (fit_item; respects locks)."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "kan-architecture-study"
sys.path.insert(0, str(STUDY))

from kanstudy.train import device_info, fit_item  # noqa: E402
from scripts.parsimony_lib import QUICK_ARCHS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=STUDY / "external_expand")
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--archs", nargs="+", default=list(QUICK_ARCHS))
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    work = args.work.resolve()
    seeds = list(json.loads((work / "config.json").read_text())["seeds"])
    device_info(args.device)
    jobs = []
    for ds in args.datasets:
        for a in args.archs:
            for s in seeds:
                jobs.append((work, ds, a, int(s), args.device, args.threads, False))
    print(f"planned {len(jobs)}", flush=True)
    counts: Counter[str] = Counter()
    if args.jobs == 1:
        for i, job in enumerate(jobs, 1):
            counts[fit_item(job)] += 1
            if i % 20 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} {dict(counts)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futs = [pool.submit(fit_item, j) for j in jobs]
            for i, fut in enumerate(as_completed(futs), 1):
                counts[fut.result()] += 1
                if i % 20 == 0 or i == len(jobs):
                    print(f"{i}/{len(jobs)} {dict(counts)}", flush=True)
    print(dict(counts), flush=True)


if __name__ == "__main__":
    main()
