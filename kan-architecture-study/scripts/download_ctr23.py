#!/usr/bin/env python3
"""Download OpenML Curated Tabular Regression Benchmark 2023 (suite 353).

Writes into --work/raw/ctr23 and sources/*. Does not audit or train.
Completed tasks are cached; incomplete downloads are listed in
sources/ctr23_acquisition.csv for retry.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, default=Path('external_ctr23'))
    a = p.parse_args()
    work = a.work
    work.mkdir(parents=True, exist_ok=True)
    cfg_src = ROOT / 'kanstudy' / 'configs' / 'external.json'
    cfg_dst = work / 'config.json'
    if not cfg_dst.exists():
        shutil.copy2(cfg_src, cfg_dst)
        print(f'wrote {cfg_dst}')
    from kanstudy.acquire import ctr23
    ctr23(work)
    print(f'CTR23 acquisition finished under {work}. Check sources/ctr23_acquisition.csv.')


if __name__ == '__main__':
    main()
