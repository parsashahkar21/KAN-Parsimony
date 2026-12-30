#!/usr/bin/env python3
"""Residual-based one-standard-error selection on saved checkpoints.

For each dataset/seed and candidate set, compute paired validation squared
errors per row for (architecture a) vs (reference). Estimate SE of the mean
paired difference of NRMSE via paired bootstrap of rows. Accept smallest a with:
  V(a) <= V(ref) + SE_hat(V(a)-V(ref))
which is the classical one-SE spirit on the paired difference (conservative).

Development/CTR23 replay only; does not retune on expand outcomes.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "kan-architecture-study"
OUT = ROOT / "research_upgrade" / "artifacts" / "baselines"
sys.path.insert(0, str(STUDY))

from kanstudy.common import read, rows, table, write  # noqa: E402
from kanstudy.data import read_split, transform  # noqa: E402
from kanstudy.model import KAN  # noqa: E402
from kanstudy.train import predict  # noqa: E402
from scripts.parsimony_lib import (  # noqa: E402
    DEFAULT_ARCH,
    PORTFOLIO,
    QUICK_ARCHS,
    SEEDS,
    bootstrap_ci,
    load_run_matrix,
    param_count,
    prepared_dim,
    relative_param_saving,
    select_parsimonious,
)


def val_residuals(work, ds, aid, seed, device="cpu"):
    prep = read(work / "prepared" / ds / "prep.json")
    manifest = {r["dataset_id"]: r for r in rows(work / "data_manifest.csv")}
    path = work / manifest[ds]["raw_dir"]
    n, c, y = read_split(path, "val")
    x = transform(n, c, prep["encoder"])
    net = KAN(x.shape[1], aid).to(device)
    net.load_state_dict(torch.load(work / "runs" / ds / aid / str(seed) / "best.pt", map_location=device, weights_only=True))
    pred = predict(net, x, device, 256)
    mu, sd = prep["y_mean"], prep["y_std"]
    yhat = mu + sd * pred
    # per-row squared error in original scale; NRMSE uses sd of y_val
    y_sd = float(np.std(y))
    if y_sd <= 0:
        y_sd = float(sd)
    sq = (yhat - y) ** 2
    return sq, y_sd


def select_one_se_residual(sq_by_arch, y_sd, dim, candidates, default=DEFAULT_ARCH, n_boot=1000, seed=0):
    if default not in sq_by_arch:
        return None
    rng = np.random.default_rng(seed)
    # NRMSE = sqrt(mean sq) / y_sd
    def nrmse(sq):
        return float(np.sqrt(np.mean(sq)) / y_sd)

    v_ref = nrmse(sq_by_arch[default])
    eligible = []
    sq_ref = sq_by_arch[default]
    n = len(sq_ref)
    for a in candidates:
        if a not in sq_by_arch:
            continue
        sq_a = sq_by_arch[a]
        v_a = nrmse(sq_a)
        # bootstrap SE of (NRMSE_a - NRMSE_ref) using paired row resample
        diffs = []
        idx = np.arange(n)
        for _ in range(n_boot):
            b = rng.choice(idx, size=n, replace=True)
            diffs.append(np.sqrt(np.mean(sq_a[b])) / y_sd - np.sqrt(np.mean(sq_ref[b])) / y_sd)
        se = float(np.std(diffs, ddof=1))
        if v_a <= v_ref + se:
            eligible.append((param_count(dim, a), a, v_a, se))
    if not eligible:
        return default, v_ref, 0.0
    eligible.sort(key=lambda t: (t[0], t[2], t[1]))
    return eligible[0][1], eligible[0][2], eligible[0][3]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=STUDY / "external_ctr23")
    ap.add_argument("--cohort", type=Path, default=ROOT / "research_upgrade" / "artifacts" / "overlap" / "confirmatory_clean_v2.json")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit-datasets", type=int, default=0)
    args = ap.parse_args()
    work = args.work
    OUT.mkdir(parents=True, exist_ok=True)
    import json

    datasets = json.loads(args.cohort.read_text())["ids"]
    if args.limit_datasets:
        datasets = datasets[: args.limit_datasets]

    matrix = load_run_matrix(work, datasets, list(QUICK_ARCHS), list(SEEDS))
    cells = []
    for ds in datasets:
        dim = prepared_dim(work, ds)
        pref = param_count(dim, DEFAULT_ARCH)
        for seed in SEEDS:
            cell = matrix.get((ds, int(seed)), {})
            if not all(a in cell for a in PORTFOLIO):
                continue
            sq = {}
            y_sd = None
            for a in PORTFOLIO:
                try:
                    sq_a, y_sd = val_residuals(work, ds, a, seed, args.device)
                    sq[a] = sq_a
                except Exception as exc:
                    cells.append(dict(dataset_id=ds, seed=seed, status="fail", reason=str(exc)))
                    sq = None
                    break
            if not sq:
                continue
            sel, v_sel, se = select_one_se_residual(sq, y_sd, dim, list(PORTFOLIO), seed=7919 + int(seed))
            val = {a: float(cell[a]["val_nrmse"]) for a in PORTFOLIO}
            tol = select_parsimonious(val, dim, list(PORTFOLIO), DEFAULT_ARCH, 0.02)
            cells.append(
                dict(
                    dataset_id=ds,
                    seed=int(seed),
                    selected_one_se=sel,
                    selected_tol2=tol,
                    one_se_saving=relative_param_saving(pref, param_count(dim, sel)),
                    tol2_saving=relative_param_saving(pref, param_count(dim, tol)),
                    se_used=se,
                    status="ok",
                )
            )
            print(ds, seed, "1SE", sel, "tol", tol, flush=True)

    table(OUT / "residual_one_se_cells.csv", cells)
    ok = [c for c in cells if c.get("status") == "ok"]
    # dataset-level means
    by = {}
    for c in ok:
        by.setdefault(c["dataset_id"], []).append(c)
    deltas = []
    for ds, rs in by.items():
        deltas.append(float(np.mean([r["tol2_saving"] - r["one_se_saving"] for r in rs])))
    ci = bootstrap_ci(np.asarray(deltas), seed=7919, n_boot=10000) if deltas else dict(mean=None, lo=None, hi=None)
    write(
        OUT / "residual_one_se_summary.json",
        dict(
            n_datasets=len(by),
            mean_one_se_saving=float(np.mean([np.mean([r["one_se_saving"] for r in rs]) for rs in by.values()])) if by else None,
            mean_tol2_saving=float(np.mean([np.mean([r["tol2_saving"] for r in rs]) for rs in by.values()])) if by else None,
            paired_tol_minus_onese=ci,
            note="Residual paired-bootstrap SE on validation rows; classical one-SE on paired NRMSE difference.",
        ),
    )
    print(ci, flush=True)


if __name__ == "__main__":
    main()
