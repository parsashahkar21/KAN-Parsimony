#!/usr/bin/env python3
"""Train additional seeds on existing external_ctr23 without touching frozen protocol.

Does NOT modify config.json / protocol.json / meta_split.json.
Writes only new runs/<ds>/<arch>/<seed>/ cells for missing seeds.
Default: confirmatory_clean_v2 × QUICK_ARCHS × {71,101,137}.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "kan-architecture-study"
sys.path.insert(0, str(STUDY))

from kanstudy.train import device_info, fit_item  # noqa: E402
from scripts.parsimony_lib import QUICK_ARCHS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=STUDY / "external_ctr23")
    ap.add_argument("--seeds", type=int, nargs="+", default=[71, 101, 137])
    ap.add_argument("--archs", nargs="+", default=list(QUICK_ARCHS))
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--retry", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    work = args.work.resolve()
    if args.datasets:
        datasets = args.datasets
    else:
        datasets = json.loads(
            (ROOT / "research_upgrade" / "artifacts" / "overlap" / "confirmatory_clean_v2.json").read_text()
        )["ids"]

    device_info(args.device)
    tasks = []
    for ds in datasets:
        for aid in args.archs:
            for seed in args.seeds:
                # fit_item expects Path for root (uses root / 'prepared')
                tasks.append((work, ds, aid, int(seed), args.device, args.threads, args.retry))
    if args.limit:
        tasks = tasks[: args.limit]
    print(f"planned jobs: {len(tasks)} datasets={len(datasets)} archs={len(args.archs)} seeds={args.seeds}", flush=True)
    if args.dry_run:
        for t in tasks[:30]:
            print(t[1], t[2], t[3])
        return

    from collections import Counter

    counts: Counter[str] = Counter()
    if args.jobs == 1:
        for i, job in enumerate(tasks, 1):
            status = fit_item(job)
            counts[status] += 1
            if i % 10 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} {dict(counts)}", flush=True)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futs = {pool.submit(fit_item, job): job for job in tasks}
            done = 0
            for fut in as_completed(futs):
                done += 1
                counts[fut.result()] += 1
                if done % 10 == 0 or done == len(tasks):
                    print(f"{done}/{len(tasks)} {dict(counts)}", flush=True)
    print(dict(counts), flush=True)


if __name__ == "__main__":
    main()
