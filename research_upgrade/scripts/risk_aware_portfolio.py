#!/usr/bin/env python3
"""Development-only risk-aware portfolio construction (Priority 3).

Objective (investigated):
  J_risk(C) = mean_relative_saving(C) - lambda * violation_rate(C)
subject to |C| <= budget, always including the reference.

Uses development (TALENT) validation scores only — never expand/CTR23 confirmatory
test outcomes. Nested group CV over source groups for lambda selection.

Writes artifacts under research_upgrade/artifacts/baselines/risk_aware/.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "kan-architecture-study"
OUT = ROOT / "research_upgrade" / "artifacts" / "baselines" / "risk_aware"
sys.path.insert(0, str(STUDY))

from kanstudy.common import read, rows, table, write  # noqa: E402
from scripts.parsimony_lib import (  # noqa: E402
    DEFAULT_ARCH,
    PORTFOLIO,
    PRIMARY_TOLERANCE,
    QUICK_ARCHS,
    SEEDS,
    WIDE31,
    bootstrap_ci,
    load_run_matrix,
    param_count,
    prepared_dim,
    relative_param_saving,
    select_parsimonious,
)


def evaluate_portfolio(matrix, datasets, seeds, portfolio, dim_of, tolerance=PRIMARY_TOLERANCE):
    """Risk proxy: leave-one-seed-out margin failure.

    Select on seed s using ref-relative tolerance; evaluate whether the *same*
    architecture stays within (1+eps) of the reference on a different seed s'.
    This is a development-only reliability proxy (not confirmatory test NI).
    """
    savings = []
    violations = []
    fallbacks = []
    for ds in datasets:
        dim = dim_of[ds]
        pref = param_count(dim, DEFAULT_ARCH)
        seed_list = [int(s) for s in seeds]
        for seed in seed_list:
            cell = matrix.get((ds, int(seed)), {})
            if DEFAULT_ARCH not in cell or not all(a in cell for a in portfolio):
                continue
            val = {a: float(cell[a]["val_nrmse"]) for a in portfolio}
            sel = select_parsimonious(val, dim, list(portfolio), DEFAULT_ARCH, tolerance)
            savings.append(relative_param_saving(pref, param_count(dim, sel)))
            fallbacks.append(float(sel == DEFAULT_ARCH))
            # transfer check to other seeds
            for s2 in seed_list:
                if s2 == seed:
                    continue
                cell2 = matrix.get((ds, s2), {})
                if sel not in cell2 or DEFAULT_ARCH not in cell2:
                    continue
                v_sel = float(cell2[sel]["val_nrmse"])
                v_ref = float(cell2[DEFAULT_ARCH]["val_nrmse"])
                violations.append(float(v_sel > (1.0 + tolerance) * v_ref))
    if not savings:
        return dict(mean_saving=None, violation_rate=None, fallback_rate=None, n=0)
    return dict(
        mean_saving=float(np.mean(savings)),
        violation_rate=float(np.mean(violations)) if violations else 0.0,
        fallback_rate=float(np.mean(fallbacks)),
        n=len(savings),
    )


def score_objective(stats, lam):
    if stats["mean_saving"] is None:
        return -np.inf
    return stats["mean_saving"] - lam * stats["violation_rate"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=STUDY / "primary_wide")
    ap.add_argument("--budget", type=int, default=3)
    ap.add_argument("--lambdas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0, 2.0, 5.0])
    ap.add_argument("--max-candidates", type=int, default=12, help="shortlist size for enumeration")
    args = ap.parse_args()
    work = args.work
    OUT.mkdir(parents=True, exist_ok=True)

    split = read(work / "meta_split.json")
    datasets = list(split["development"])
    groups = split.get("groups", {})
    seeds = list(SEEDS)
    # Prefer architectures that exist widely in runs
    matrix = load_run_matrix(work, datasets, list(WIDE31), seeds)
    present = {}
    for ds in datasets:
        for s in seeds:
            for a, r in matrix.get((ds, s), {}).items():
                present[a] = present.get(a, 0) + 1
    # shortlist: most complete arches + always include portfolio members
    ranked = sorted(present, key=lambda a: (-present[a], a))
    shortlist = []
    for a in list(PORTFOLIO) + ranked:
        if a not in shortlist:
            shortlist.append(a)
        if len(shortlist) >= args.max_candidates:
            break
    dim_of = {ds: prepared_dim(work, ds) for ds in datasets}

    # Group folds
    uniq_groups = sorted({groups.get(ds, ds) for ds in datasets})
    rng = np.random.default_rng(7919)
    # leave-one-group-out style chunks of ~20% groups
    k = max(1, round(0.2 * len(uniq_groups)))
    folds = []
    g = uniq_groups[:]
    rng.shuffle(g)
    for i in range(0, len(g), k):
        held = set(g[i : i + k])
        if not held:
            continue
        train_ds = [d for d in datasets if groups.get(d, d) not in held]
        val_ds = [d for d in datasets if groups.get(d, d) in held]
        if train_ds and val_ds:
            folds.append((train_ds, val_ds))

    rows_out = []
    # Enumerate portfolios of size budget including reference
    others = [a for a in shortlist if a != DEFAULT_ARCH]
    combos = []
    for r in range(0, args.budget):
        for extra in itertools.combinations(others, r):
            combos.append(tuple([DEFAULT_ARCH] + list(extra)))
    # always include original portfolio for comparison
    if PORTFOLIO not in combos and tuple(PORTFOLIO) not in combos:
        combos.append(tuple(PORTFOLIO))

    best_by_lam = {}
    for lam in args.lambdas:
        fold_scores = {c: [] for c in combos}
        for train_ds, val_ds in folds:
            # select best combo on train fold
            train_best = None
            train_best_j = -np.inf
            for c in combos:
                st = evaluate_portfolio(matrix, train_ds, seeds, c, dim_of)
                j = score_objective(st, lam)
                if j > train_best_j:
                    train_best_j = j
                    train_best = c
            # evaluate that combo on val fold
            stv = evaluate_portfolio(matrix, val_ds, seeds, train_best, dim_of)
            fold_scores[train_best].append(score_objective(stv, lam))
            rows_out.append(
                dict(
                    lambda_=lam,
                    fold_train_n=len(train_ds),
                    fold_val_n=len(val_ds),
                    selected_portfolio="|".join(train_best),
                    val_objective=score_objective(stv, lam),
                    val_saving=stv["mean_saving"],
                    val_violation=stv["violation_rate"],
                )
            )
        # pick combo with best mean fold objective when chosen; also score all combos on full dev
        full_scores = []
        for c in combos:
            st = evaluate_portfolio(matrix, datasets, seeds, c, dim_of)
            full_scores.append((score_objective(st, lam), st["mean_saving"], st["violation_rate"], c))
        full_scores.sort(reverse=True)
        best = full_scores[0]
        best_by_lam[str(lam)] = dict(
            portfolio=list(best[3]),
            objective=best[0],
            mean_saving=best[1],
            violation_rate=best[2],
            original_portfolio=list(PORTFOLIO),
            original_stats=evaluate_portfolio(matrix, datasets, seeds, PORTFOLIO, dim_of),
        )

    table(OUT / "risk_aware_fold_rows.csv", rows_out)
    write(OUT / "risk_aware_selected_by_lambda.json", best_by_lam)
    # Compare original vs lambda=1 selection on full development (reporting only)
    summary = []
    for lam, info in best_by_lam.items():
        summary.append(
            dict(
                lambda_=float(lam),
                portfolio="|".join(info["portfolio"]),
                mean_saving=info["mean_saving"],
                violation_rate=info["violation_rate"],
                objective=info["objective"],
                same_as_original=int(tuple(info["portfolio"]) == tuple(PORTFOLIO)),
            )
        )
    table(OUT / "risk_aware_summary.csv", summary)
    write(
        OUT / "risk_aware_notes.json",
        dict(
            note="Development-only; confirmatory expand/CTR23 not used. Risk proxy is val-margin violation under the selection rule (near-zero by construction for ref-relative rules)—primary value is comparing portfolios under saving–coverage trade-offs. Prefer compression-coverage / fallback rate as richer risk proxies in follow-up.",
            n_datasets=len(datasets),
            n_folds=len(folds),
            shortlist=shortlist,
            n_combos=len(combos),
        ),
    )
    print(best_by_lam, flush=True)


if __name__ == "__main__":
    main()
