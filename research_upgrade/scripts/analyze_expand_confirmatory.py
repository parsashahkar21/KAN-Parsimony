#!/usr/bin/env python3
"""Confirmatory analysis on frozen expand-33 cohort (run after quick training).

Uses only the frozen portfolio / tolerance / compact baselines.
Does not retune portfolios. Writes artifacts under artifacts/stats/expand_*.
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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=STUDY / "external_expand")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    work = args.work
    OUT.mkdir(parents=True, exist_ok=True)
    split = read(work / "meta_split.json")
    datasets = list(split["external"])
    seeds = list(read(work / "config.json")["seeds"])
    matrix = load_run_matrix(work, datasets, list(QUICK_ARCHS), seeds)
    missing = []
    for ds in datasets:
        for s in seeds:
            for a in QUICK_ARCHS:
                if a not in matrix.get((ds, s), {}):
                    missing.append((ds, a, s))
    write(OUT / "expand_coverage.json", dict(n_datasets=len(datasets), n_seeds=len(seeds), n_missing=len(missing), membership_sha256=split.get("membership_sha256")))
    if missing:
        print(f"WARNING missing {len(missing)} cells", flush=True)

    # score tests for available cells
    manifest = {r["dataset_id"]: r for r in rows(work / "data_manifest.csv")}
    # fallback: admission refined may not be in data_manifest if only admission_manifest_refined
    if not manifest:
        raise SystemExit("data_manifest missing")
    scores = {}
    errors = []
    by_ds = collections.defaultdict(set)
    for ds in datasets:
        for s in seeds:
            for a in QUICK_ARCHS:
                if a in matrix.get((ds, s), {}):
                    by_ds[ds].add((a, int(s)))
    for ds, pairs in by_ds.items():
        raw = work / manifest.get(ds, {}).get("raw_dir", "")
        if not raw or not (work / "prepared" / ds / "prep.json").exists():
            # reconstruct raw_dir
            raw = work / "raw" / "expand" / ds.split("-", 1)[1]
        else:
            raw = work / manifest[ds]["raw_dir"]
        meta = read(work / "prepared" / ds / "prep.json")
        try:
            n, c, y = read_split(raw, "test")
            inputs = (transform(n, c, meta["encoder"]), y, meta)
            for aid, s in sorted(pairs):
                scores[ds, aid, s] = float(test_checkpoint(work, ds, aid, s, inputs, args.device)["test_nrmse"])
        except Exception as exc:
            errors.append(dict(dataset_id=ds, reason=str(exc)))
    table(OUT / "expand_test_errors.csv", errors)

    cells = []
    for ds in datasets:
        if not (work / "prepared" / ds / "prep.json").exists():
            continue
        dim = prepared_dim(work, ds)
        pref = param_count(dim, DEFAULT_ARCH)
        for seed in seeds:
            cell = matrix.get((ds, int(seed)), {})
            if not all(a in cell for a in PORTFOLIO):
                continue
            val = {a: float(cell[a]["val_nrmse"]) for a in QUICK_ARCHS if a in cell}
            min_a = min(PORTFOLIO, key=lambda a: (val[a], param_count(dim, a), a))
            tol_a = select_parsimonious(val, dim, list(PORTFOLIO), DEFAULT_ARCH, PRIMARY_TOLERANCE)
            for method, sel in [
                ("portfolio_min_val", min_a),
                ("portfolio_tol_2pct", tol_a),
                ("fixed_compact", SMALL_FIXED if SMALL_FIXED in val else None),
                ("reference", DEFAULT_ARCH),
            ]:
                if sel is None:
                    continue
                t = scores.get((ds, sel, int(seed)))
                tref = scores.get((ds, DEFAULT_ARCH, int(seed)))
                cells.append(
                    dict(
                        dataset_id=ds,
                        seed=int(seed),
                        method=method,
                        selected=sel,
                        val_nrmse=val.get(sel),
                        test_nrmse=t,
                        relative_param_saving=relative_param_saving(pref, param_count(dim, sel)),
                        noninferior_2pct_test=None if t is None or tref is None else float(t <= 1.02 * tref),
                    )
                )
    table(OUT / "expand_per_cell.csv", cells)

    summaries = []
    for method in ("portfolio_min_val", "portfolio_tol_2pct", "fixed_compact", "reference"):
        items = [c for c in cells if c["method"] == method]
        by = collections.defaultdict(list)
        for c in items:
            by[c["dataset_id"]].append(c)
        sav = [float(np.mean([x["relative_param_saving"] for x in rs])) for rs in by.values()]
        ni = [float(np.mean([x["noninferior_2pct_test"] for x in rs if x["noninferior_2pct_test"] is not None])) for rs in by.values()]
        cov = [float(np.mean([x["selected"] != DEFAULT_ARCH for x in rs])) for rs in by.values()]
        ci = bootstrap_ci(np.asarray(sav), seed=7919, n_boot=10000) if sav else dict(mean=None, lo=None, hi=None)
        summaries.append(
            dict(
                method=method,
                n_datasets=len(by),
                mean_saving=ci["mean"],
                saving_lo=ci["lo"],
                saving_hi=ci["hi"],
                mean_ni_rate=float(np.mean(ni)) if ni else None,
                compression_coverage=float(np.mean(cov)) if cov else None,
            )
        )
    # paired
    tol = collections.defaultdict(list)
    mn = collections.defaultdict(list)
    for c in cells:
        if c["method"] == "portfolio_tol_2pct":
            tol[c["dataset_id"]].append(c["relative_param_saving"])
        if c["method"] == "portfolio_min_val":
            mn[c["dataset_id"]].append(c["relative_param_saving"])
    deltas = [float(np.mean(tol[d]) - np.mean(mn[d])) for d in sorted(set(tol) & set(mn))]
    dci = bootstrap_ci(np.asarray(deltas), seed=7919, n_boot=10000) if deltas else dict(mean=None, lo=None, hi=None)
    summaries.append(dict(method="paired_tol_minus_minval", n_datasets=len(deltas), mean_saving=dci["mean"], saving_lo=dci["lo"], saving_hi=dci["hi"], mean_ni_rate=None, compression_coverage=None))
    table(OUT / "expand_confirmatory_summary.csv", summaries)
    write(OUT / "expand_confirmatory_report.json", dict(summaries=summaries, membership_sha256=split.get("membership_sha256"), n_test_scores=len(scores), n_errors=len(errors)))
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
