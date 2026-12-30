#!/usr/bin/env python3
"""Five-seed robustness analysis on confirmatory_clean_v2 (CTR23-13).

Uses validation scores for selection; scores test NRMSE from checkpoints.
Compares seeds {17,43} vs {17,43,71,101,137} for portfolio 2% vs min-val.
Writes artifacts under research_upgrade/artifacts/stats/.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "kan-architecture-study"
OUT = ROOT / "research_upgrade" / "artifacts" / "stats"
sys.path.insert(0, str(STUDY))

from kanstudy.common import checksum, read, rows, table, write  # noqa: E402
from kanstudy.data import read_split, transform  # noqa: E402
from kanstudy.evaluate import test_checkpoint  # noqa: E402
from scripts.parsimony_lib import (  # noqa: E402
    DEFAULT_ARCH,
    PORTFOLIO,
    PRIMARY_TOLERANCE,
    QUICK_ARCHS,
    SMALL_FIXED,
    bootstrap_ci,
    load_run_matrix,
    param_count,
    prepared_dim,
    relative_param_saving,
    select_parsimonious,
)


def score_needed(work, needed, device="cpu"):
    """needed: list of (ds, aid, seed)."""
    manifest = {r["dataset_id"]: r for r in rows(work / "data_manifest.csv")}
    by_ds = collections.defaultdict(set)
    for ds, aid, seed in needed:
        by_ds[ds].add((aid, int(seed)))
    scores = {}
    errors = []
    for ds, pairs in by_ds.items():
        path = work / manifest[ds]["raw_dir"]
        meta = read(work / "prepared" / ds / "prep.json")
        try:
            if any(checksum(path / f) != h for f, h in meta["source_hashes"].items() if "_test." in f):
                raise ValueError("test bytes changed")
            n, c, y = read_split(path, "test")
            inputs = (transform(n, c, meta["encoder"]), y, meta)
            for aid, s in sorted(pairs):
                scores[ds, aid, s] = float(test_checkpoint(work, ds, aid, s, inputs, device)["test_nrmse"])
        except Exception as exc:
            errors.append(dict(dataset_id=ds, reason=str(exc)))
    return scores, errors


def policy_rows(work, datasets, seeds, scores):
    matrix = load_run_matrix(work, datasets, list(QUICK_ARCHS), list(seeds))
    out = []
    for ds in datasets:
        dim = prepared_dim(work, ds)
        pref = param_count(dim, DEFAULT_ARCH)
        for seed in seeds:
            cell = matrix.get((ds, int(seed)), {})
            if not all(a in cell for a in PORTFOLIO):
                continue
            val = {a: float(cell[a]["val_nrmse"]) for a in QUICK_ARCHS if a in cell}
            # min-val over portfolio
            min_a = min(PORTFOLIO, key=lambda a: (val[a], param_count(dim, a), a))
            # tolerance portfolio
            tol_a = select_parsimonious(val, dim, list(PORTFOLIO), DEFAULT_ARCH, PRIMARY_TOLERANCE)
            compact = SMALL_FIXED if SMALL_FIXED in val else None
            for method, sel in [
                ("portfolio_min_val", min_a),
                ("portfolio_tol_2pct", tol_a),
                ("fixed_compact", compact),
                ("reference", DEFAULT_ARCH),
            ]:
                if sel is None:
                    continue
                t = scores.get((ds, sel, int(seed)))
                out.append(
                    dict(
                        dataset_id=ds,
                        seed=int(seed),
                        method=method,
                        selected=sel,
                        val_nrmse=val.get(sel),
                        test_nrmse=t,
                        parameter_count=param_count(dim, sel),
                        relative_param_saving=relative_param_saving(pref, param_count(dim, sel)),
                        noninferior_2pct_test=(
                            None
                            if t is None or scores.get((ds, DEFAULT_ARCH, int(seed))) is None
                            else float(t <= 1.02 * scores[(ds, DEFAULT_ARCH, int(seed))])
                        ),
                    )
                )
    return out


def summarize(rows_list, seeds_label):
    by_method = collections.defaultdict(list)
    for r in rows_list:
        by_method[r["method"]].append(r)
    # average within dataset across seeds, then across datasets
    summaries = []
    for method, items in by_method.items():
        by_ds = collections.defaultdict(list)
        for r in items:
            by_ds[r["dataset_id"]].append(r)
        savings = []
        tests = []
        ni = []
        compress = []
        for ds, rs in by_ds.items():
            savings.append(float(np.mean([r["relative_param_saving"] for r in rs])))
            tt = [r["test_nrmse"] for r in rs if r["test_nrmse"] is not None]
            if tt:
                tests.append(float(np.mean(tt)))
            nis = [r["noninferior_2pct_test"] for r in rs if r["noninferior_2pct_test"] is not None]
            if nis:
                ni.append(float(np.mean(nis)))
            compress.append(float(np.mean([r["selected"] != DEFAULT_ARCH for r in rs])))
        s_ci = bootstrap_ci(np.asarray(savings), seed=7919, n_boot=10000)
        summaries.append(
            dict(
                seeds=seeds_label,
                method=method,
                n_datasets=len(by_ds),
                mean_relative_param_saving=s_ci["mean"],
                saving_ci_lo=s_ci["lo"],
                saving_ci_hi=s_ci["hi"],
                mean_test_nrmse=float(np.mean(tests)) if tests else None,
                mean_ni_rate=float(np.mean(ni)) if ni else None,
                compression_coverage=float(np.mean(compress)) if compress else None,
            )
        )
    # paired contrast tol vs min
    tol = {r["dataset_id"]: [] for r in rows_list if r["method"] == "portfolio_tol_2pct"}
    mn = {r["dataset_id"]: [] for r in rows_list if r["method"] == "portfolio_min_val"}
    for r in rows_list:
        if r["method"] == "portfolio_tol_2pct":
            tol[r["dataset_id"]].append(r["relative_param_saving"])
        if r["method"] == "portfolio_min_val":
            mn[r["dataset_id"]].append(r["relative_param_saving"])
    deltas = []
    for ds in sorted(set(tol) & set(mn)):
        if tol[ds] and mn[ds]:
            deltas.append(float(np.mean(tol[ds]) - np.mean(mn[ds])))
    if deltas:
        d_ci = bootstrap_ci(np.asarray(deltas), seed=7919, n_boot=10000)
        summaries.append(
            dict(
                seeds=seeds_label,
                method="paired_tol_minus_minval_pp",
                n_datasets=len(deltas),
                mean_relative_param_saving=d_ci["mean"],
                saving_ci_lo=d_ci["lo"],
                saving_ci_hi=d_ci["hi"],
                mean_test_nrmse=None,
                mean_ni_rate=None,
                compression_coverage=None,
            )
        )
    return summaries


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=STUDY / "external_ctr23")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip-test", action="store_true")
    args = ap.parse_args()
    work = args.work
    OUT.mkdir(parents=True, exist_ok=True)
    datasets = json.loads(
        (ROOT / "research_upgrade" / "artifacts" / "overlap" / "confirmatory_clean_v2.json").read_text()
    )["ids"]
    seeds5 = [17, 43, 71, 101, 137]
    # check coverage
    matrix = load_run_matrix(work, datasets, list(QUICK_ARCHS), seeds5)
    missing = []
    for ds in datasets:
        for s in seeds5:
            for a in QUICK_ARCHS:
                if a not in matrix.get((ds, s), {}):
                    missing.append((ds, a, s))
    write(OUT / "five_seed_coverage.json", dict(n_missing=len(missing), missing_sample=missing[:40]))
    if missing:
        print(f"WARNING: {len(missing)} missing cells; analysis uses available seeds only", flush=True)

    available_seeds = [s for s in seeds5 if any((ds, s) in matrix and all(a in matrix[(ds, s)] for a in PORTFOLIO) for ds in datasets)]
    # prefer full five if every seed has >=1 complete portfolio cell across all datasets
    complete_seeds = []
    for s in seeds5:
        if all(all(a in matrix.get((ds, s), {}) for a in PORTFOLIO) for ds in datasets):
            complete_seeds.append(s)
    print(f"complete seeds: {complete_seeds}", flush=True)

    scores = {}
    errors = []
    if not args.skip_test and complete_seeds:
        needed = []
        for ds in datasets:
            for s in complete_seeds:
                for a in QUICK_ARCHS:
                    if a in matrix.get((ds, s), {}):
                        needed.append((ds, a, s))
        print(f"scoring {len(needed)} test checkpoints...", flush=True)
        scores, errors = score_needed(work, needed, args.device)
        table(OUT / "five_seed_test_errors.csv", errors) if errors else None

    all_rows = []
    for label, seeds in [("seeds_2", [17, 43]), ("seeds_5", complete_seeds if len(complete_seeds) >= 5 else complete_seeds)]:
        if not seeds:
            continue
        rs = policy_rows(work, datasets, seeds, scores)
        all_rows.extend([{**r, "seed_set": label} for r in rs])
        summ = summarize(rs, label)
        table(OUT / f"five_seed_summary_{label}.csv", summ)
        print(label, summ, flush=True)

    table(OUT / "five_seed_per_cell.csv", all_rows)
    write(
        OUT / "five_seed_report.json",
        dict(
            complete_seeds=complete_seeds,
            n_test_scores=len(scores),
            n_test_errors=len(errors),
            note="Frozen portfolio; no retuning. Seeds beyond {17,43} are robustness replication.",
        ),
    )
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
