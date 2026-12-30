#!/usr/bin/env python3
"""Recompute primary tables on confirmatory_clean_v2 (= CTR23-13) and TALENT-18.

Uses existing baseline detail if present; otherwise replays from checkpoints.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "research_upgrade" / "artifacts" / "baselines"
STATS = ROOT / "research_upgrade" / "artifacts" / "stats"
OUT = ROOT / "research_upgrade" / "artifacts" / "stats"
STUDY = ROOT / "kan-architecture-study"
sys.path.insert(0, str(STUDY))

from kanstudy.common import table, write  # noqa: E402
from scripts.parsimony_lib import bootstrap_ci  # noqa: E402


def main():
    clean = json.loads((ROOT / "research_upgrade" / "artifacts" / "overlap" / "confirmatory_clean_v2.json").read_text())
    clean_ids = set(clean["ids"])
    detail = list(csv.DictReader(open(BASE / "policy_detail_seed.csv")))
    rows_out = []
    for cohort_name, pred in (
        ("CLEAN-CTR23-v2", lambda r: r["cohort"] == "CTR23-13" and r["dataset_id"] in clean_ids),
        ("TALENT-18", lambda r: r["cohort"] == "TALENT-18"),
        ("CTR23-13-historical", lambda r: r["cohort"] == "CTR23-13"),
    ):
        sub = [r for r in detail if pred(r)]
        policies = sorted({r["policy"] for r in sub})
        for pol in policies:
            items = [r for r in sub if r["policy"] == pol]
            by = {}
            for r in items:
                by.setdefault(r["dataset_id"], []).append(r)
            S, T, succ, cov = [], [], [], []
            for ds, outs in by.items():
                S.append(100 * float(np.nanmean([float(o["saving"]) for o in outs if o["saving"] not in ("", None)])))
                tt = [float(o["test"]) for o in outs if o["test"] not in ("", None)]
                if tt:
                    T.append(float(np.mean(tt)))
                succ.append(float(np.mean([float(o["successful"]) for o in outs])))
                cov.append(float(np.mean([float(o["compressed"]) for o in outs])))
            ciS = bootstrap_ci(S, seed=7919, n_boot=10000)
            ciT = bootstrap_ci(T, seed=7919, n_boot=10000) if T else dict(mean=None, lo=None, hi=None, n=0)
            rows_out.append(
                dict(
                    cohort=cohort_name,
                    policy=pol,
                    n_tasks=len(by),
                    S_mean=ciS["mean"],
                    S_lo=ciS["lo"],
                    S_hi=ciS["hi"],
                    T_mean=ciT["mean"],
                    T_lo=ciT["lo"],
                    T_hi=ciT["hi"],
                    successful_rate=float(np.mean(succ)) if succ else None,
                    coverage=float(np.mean(cov)) if cov else None,
                )
            )
    table(OUT / "clean_cohort_policy_summaries.csv", rows_out)
    # equality check
    write(
        OUT / "clean_cohort_note.json",
        dict(
            clean_equals_ctr23_13=bool(clean.get("equals_historical_ctr23_13")),
            note="CLEAN-CTR23-v2 summaries should match CTR23-13-historical when membership identical.",
        ),
    )
    print(f"Wrote {OUT/'clean_cohort_policy_summaries.csv'}", flush=True)


if __name__ == "__main__":
    main()
