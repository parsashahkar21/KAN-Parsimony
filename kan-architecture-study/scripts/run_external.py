#!/usr/bin/env python3
"""Run external_quick or external_full KAN sweeps on admitted CTR23 tasks.

Both modes share --work/runs (resume-safe, no duplicate training).
Does not train NN recommenders. Does not modify primary/ or primary_wide/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.parsimony_lib import QUICK_ARCHS, WIDE31, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, default=Path('external_ctr23'))
    p.add_argument('--mode', choices=['external_quick', 'external_full', 'quick', 'full'], required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--retry-failures', action='store_true')
    p.add_argument('--limit', type=int)
    p.add_argument('--datasets', nargs='+')
    a = p.parse_args()
    mode = a.mode.replace('external_', '')
    archs = list(QUICK_ARCHS if mode == 'quick' else WIDE31)
    work = a.work
    if not (work / 'meta_split.json').exists():
        raise SystemExit('run scripts/admit_external.py first')
    if not (work / 'frozen.json').exists():
        raise SystemExit('missing frozen.json parsimony stub; re-run admit_external.py')

    write_json(
        work / 'paper_runs' / f'{a.mode}_request.json',
        dict(mode=a.mode, architectures=archs, device=a.device, jobs=a.jobs, threads=a.threads),
    )
    from kanstudy.train import build_table, sweep
    sweep(
        work,
        'external',
        a.device,
        a.jobs,
        a.threads,
        a.retry_failures,
        a.limit,
        a.datasets,
        archs,
    )
    build_table(work)
    print(f'{a.mode} sweep complete under {work} ({len(archs)} architectures).')


if __name__ == '__main__':
    main()
