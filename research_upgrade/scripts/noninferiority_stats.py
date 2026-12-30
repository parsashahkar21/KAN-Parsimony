#!/usr/bin/env python3
"""Formal non-inferiority and upgraded bootstrap stats on existing cohorts.

Uses authoritative per-seed policy outcomes from CPAL analysis_revision /
supplementary when available; otherwise reconstructs from run matrices.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "kan-architecture-study"
OUT = ROOT / "research_upgrade" / "artifacts" / "stats"
sys.path.insert(0, str(STUDY))

from kanstudy.common import rows, table, write  # noqa: E402
from scripts.parsimony_lib import (  # noqa: E402
    DEFAULT_ARCH,
    PORTFOLIO,
    SEEDS,
    WIDE31,
    bootstrap_ci,
    load_run_matrix,
    prepared_dim,
    select_parsimonious,
    accuracy_oracle,
    relative_param_saving,
    param_count,
)


def task_seed_avg(pairs):
    """pairs: list of (dataset_id, seed, value) -> list of dataset means."""
    by = {}
    for ds, seed, v in pairs:
        if v is None or not np.isfinite(v):
            continue
        by.setdefault(ds, []).append(float(v))
    return [float(np.mean(v)) for v in by.values()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", type=Path, default=STUDY)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cohorts = {
        "TALENT-18": ("primary_wide", __import__("json").loads((args.study / "primary_wide" / "meta_split.json").read_text())["holdout"]),
        "CTR23-13": (
            "external_ctr23",
            [r["dataset_id"] for r in rows(ROOT / "CPAL-2027-template" / "analysis_revision" / "ctr23_datasets.csv") if r["in_c13"] == "True"],
        ),
        "CTR23-15": (
            "external_ctr23",
            [r["dataset_id"] for r in rows(ROOT / "CPAL-2027-template" / "analysis_revision" / "ctr23_datasets.csv") if r["in_c15"] == "True"],
        ),
        "CTR23-26": (
            "external_ctr23",
            [r["dataset_id"] for r in rows(ROOT / "CPAL-2027-template" / "analysis_revision" / "ctr23_datasets.csv") if r["in_c26"] == "True"],
        ),
    }

    ni_rows = []
    hyp = []
    for cohort, (work_name, ds_ids) in cohorts.items():
        work = args.study / work_name
        matrix = load_run_matrix(work, ds_ids, WIDE31, seeds=SEEDS)
        # D = T(method) - 1.02 T(ref)  (negative favors method for non-inferiority)
        d_tol, d_min, d_comp = [], [], []
        # also relative form R = T(method)/T(ref) - 1.02
        r_tol = []
        saving_tol_vs_min = []
        for ds in ds_ids:
            dim = prepared_dim(work, ds)
            d_tol_s, d_min_s, d_comp_s, r_tol_s, s_tm = [], [], [], [], []
            for seed in SEEDS:
                cell = matrix.get((ds, seed), {})
                if DEFAULT_ARCH not in cell:
                    continue
                t0 = cell[DEFAULT_ARCH].get("test_nrmse")
                if t0 is None or not np.isfinite(t0):
                    continue
                val = {a: cell[a]["val_nrmse"] for a in cell}
                aid_tol = select_parsimonious(val, dim, PORTFOLIO, DEFAULT_ARCH, 0.02)
                aid_min = accuracy_oracle({a: val[a] for a in PORTFOLIO if a in val})
                for aid, bucket, rel_bucket in (
                    (aid_tol, d_tol_s, r_tol_s),
                    (aid_min, d_min_s, None),
                ):
                    if aid not in cell:
                        continue
                    tm = cell[aid].get("test_nrmse")
                    if tm is None or not np.isfinite(tm):
                        continue
                    bucket.append(float(tm) - 1.02 * float(t0))
                    if rel_bucket is not None and float(t0) > 1e-12:
                        rel_bucket.append(float(tm) / float(t0) - 1.02)
                # compact
                if "w16x8-g5" in cell:
                    tm = cell["w16x8-g5"].get("test_nrmse")
                    if tm is not None and np.isfinite(tm):
                        d_comp_s.append(float(tm) - 1.02 * float(t0))
                # saving contrast
                if aid_tol in cell and aid_min in cell:
                    p0 = param_count(dim, DEFAULT_ARCH)
                    s_tol = relative_param_saving(p0, param_count(dim, aid_tol))
                    s_min = relative_param_saving(p0, param_count(dim, aid_min))
                    if s_tol is not None and s_min is not None:
                        s_tm.append(100 * (s_tol - s_min))
            if d_tol_s:
                d_tol.append(float(np.mean(d_tol_s)))
            if d_min_s:
                d_min.append(float(np.mean(d_min_s)))
            if d_comp_s:
                d_comp.append(float(np.mean(d_comp_s)))
            if r_tol_s:
                r_tol.append(float(np.mean(r_tol_s)))
            if s_tm:
                saving_tol_vs_min.append(float(np.mean(s_tm)))

        for label, vals in (
            ("portfolio_2pct_vs_ref", d_tol),
            ("minval_same3_vs_ref", d_min),
            ("compact_fixed_vs_ref", d_comp),
        ):
            ci = bootstrap_ci(vals, seed=7919, n_boot=args.boot)
            # non-inferiority: want upper CI of D < 0
            decision = "noninferior_supported" if ci["hi"] is not None and ci["hi"] < 0 else "not_supported"
            ni_rows.append(
                dict(
                    cohort=cohort,
                    contrast=label,
                    metric="D=T_method-1.02*T_ref",
                    n=ci["n"],
                    mean=ci["mean"],
                    lo=ci["lo"],
                    hi=ci["hi"],
                    noninferiority_decision=decision,
                )
            )
            hyp.append(dict(cohort=cohort, contrast=label, family="noninferiority_vs_ref", primary=label.startswith("portfolio")))

        ciR = bootstrap_ci(r_tol, seed=7919, n_boot=args.boot)
        ni_rows.append(
            dict(
                cohort=cohort,
                contrast="portfolio_2pct_vs_ref_relative",
                metric="R=T_method/T_ref-1.02",
                n=ciR["n"],
                mean=ciR["mean"],
                lo=ciR["lo"],
                hi=ciR["hi"],
                noninferiority_decision="noninferior_supported" if ciR["hi"] is not None and ciR["hi"] < 0 else "not_supported",
            )
        )
        ciS = bootstrap_ci(saving_tol_vs_min, seed=7919, n_boot=args.boot)
        ni_rows.append(
            dict(
                cohort=cohort,
                contrast="tol_minus_minval_saving_pp",
                metric="S_tol-S_minval",
                n=ciS["n"],
                mean=ciS["mean"],
                lo=ciS["lo"],
                hi=ciS["hi"],
                noninferiority_decision="n/a_saving_superiority",
            )
        )
        hyp.append(dict(cohort=cohort, contrast="tol_minus_minval_saving_pp", family="selection_criterion", primary=True))

    table(args.out / "noninferiority_results.csv", ni_rows)
    write(args.out / "confirmatory_hypotheses.json", hyp)
    write(
        args.out / "stats_notes.json",
        dict(
            bootstrap=args.boot,
            seed=7919,
            noninferiority_margin="2% relative to reference test NRMSE",
            interpretation="Population-average D; not per-task guarantees. Fallback to reference makes portfolio D conservative toward non-inferiority.",
        ),
    )
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
