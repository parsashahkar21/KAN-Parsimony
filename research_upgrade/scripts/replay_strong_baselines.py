#!/usr/bin/env python3
"""Priority-1: replay stronger selection baselines on existing checkpoints.

No retraining. Reads run.json / test.json matrices and writes policy comparisons
under research_upgrade/artifacts/baselines/.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "kan-architecture-study"
OUT = ROOT / "research_upgrade" / "artifacts" / "baselines"
sys.path.insert(0, str(STUDY))

from kanstudy.common import read, rows, table, write  # noqa: E402
from scripts.parsimony_lib import (  # noqa: E402
    DEFAULT_ARCH,
    PORTFOLIO,
    PRIMARY_TOLERANCE,
    SEEDS,
    SMALL_FIXED,
    TOLERANCES,
    WIDE31,
    accuracy_oracle,
    bootstrap_ci,
    load_run_matrix,
    param_count,
    prepared_dim,
    relative_param_saving,
    select_exhaustive_oracle,
    select_parsimonious,
)


def select_best_relative(val_by_arch, dim, candidates, tolerance):
    """Smallest arch with V(a) <= (1+eps) * min_b V(b) over candidates."""
    finite = {a: float(v) for a, v in val_by_arch.items() if a in candidates and v is not None and np.isfinite(v)}
    if not finite:
        return None
    vmin = min(finite.values())
    limit = vmin * (1.0 + float(tolerance))
    eligible = [(param_count(dim, a), a, v) for a, v in finite.items() if v <= limit]
    eligible.sort(key=lambda t: (t[0], t[2], t[1]))
    return eligible[0][1]


def select_one_se_paired(val_by_arch, dim, candidates, default=DEFAULT_ARCH, n_boot=400, seed=0):
    """Conservative 1-SE-style rule using bootstrap SE of paired val differences.

    For each candidate a, estimate SE of (V(a)-V(default)) via bootstrap of the
    scalar validation scores only when we lack per-row residuals. Here we only
    have scalar val_nrmse per fit, so we approximate SE from seed replicates when
    >=2 seeds exist for the same dataset; otherwise fall back to a conservative
    no-accept-beyond-default unless a is default.

    IMPORTANT: this is documented as a limited approximation when per-prediction
    residuals are unavailable. Prefer residual-based SE when prediction files exist.
    """
    # Without per-row residuals, use reference-relative tolerance with eps chosen
    # as 0 (strict) is wrong; we implement: accept a if V(a) <= V(default) + SE_hat
    # where SE_hat is max(1e-12, |V(a)-V(default)| * 0) — insufficient.
    # Practical fallback used in this replay: treat SE as unavailable and apply
    # classic 1-SE only when multiple seeds' val scores for the *same arch* are
    # provided via val_by_arch_multi. See select_one_se_from_seeds.
    raise NotImplementedError("use select_one_se_from_seeds")


def select_one_se_from_seeds(seed_vals, dim, candidates, default=DEFAULT_ARCH):
    """One-SE rule using across-seed SD of validation NRMSE as uncertainty proxy.

    Caveat (reported in outputs): across-seed variation is training-seed uncertainty,
    not validation-sample SE. Included as a transparent baseline, not as the
    statistically preferred 1-SE implementation.
    """
    # seed_vals: {seed: {arch: val}}
    means = {}
    ses = {}
    for a in candidates:
        xs = [seed_vals[s][a] for s in seed_vals if a in seed_vals[s] and np.isfinite(seed_vals[s][a])]
        if len(xs) < 1:
            continue
        means[a] = float(np.mean(xs))
        ses[a] = float(np.std(xs, ddof=1) / np.sqrt(len(xs))) if len(xs) >= 2 else 0.0
    if default not in means:
        return None
    best = min(means.values())
    # architectures whose mean val is within 1 SE of the best mean
    # SE of the best arch used as the band (classic 1-SE rule)
    best_arch = min(means, key=means.get)
    band = means[best_arch] + ses.get(best_arch, 0.0)
    eligible = [(param_count(dim, a), a, means[a]) for a, v in means.items() if v <= band]
    if not eligible:
        return default
    eligible.sort(key=lambda t: (t[0], t[2], t[1]))
    return eligible[0][1]


def outcome(cell, aid, dim, default=DEFAULT_ARCH):
    if aid is None or aid not in cell:
        return None
    r = cell[aid]
    d = cell.get(default)
    if d is None:
        return None
    sp = int(r.get("parameter_count") or param_count(dim, aid))
    dp = int(d.get("parameter_count") or param_count(dim, default))
    tv = r.get("test_nrmse")
    td = d.get("test_nrmse")
    return dict(
        arch=aid,
        params=sp,
        default_params=dp,
        saving=relative_param_saving(dp, sp),
        val=float(r["val_nrmse"]),
        test=float(tv) if tv is not None and np.isfinite(tv) else None,
        default_test=float(td) if td is not None and np.isfinite(td) else None,
        compressed=int(sp < dp),
        margin_ok=int(tv is not None and td is not None and np.isfinite(tv) and np.isfinite(td) and float(tv) <= 1.02 * float(td)),
        successful=int(sp < dp and tv is not None and td is not None and float(tv) <= 1.02 * float(td)),
    )


def cohort_ids(study: Path, name: str):
    if name == "TALENT-18":
        return "primary_wide", read(study / "primary_wide" / "meta_split.json")["holdout"]
    if name == "CTR23-26":
        m = rows(ROOT / "CPAL-2027-template" / "analysis_revision" / "ctr23_datasets.csv")
        return "external_ctr23", [r["dataset_id"] for r in m if r["in_c26"] == "True"]
    if name == "CTR23-15":
        m = rows(ROOT / "CPAL-2027-template" / "analysis_revision" / "ctr23_datasets.csv")
        return "external_ctr23", [r["dataset_id"] for r in m if r["in_c15"] == "True"]
    if name == "CTR23-13":
        m = rows(ROOT / "CPAL-2027-template" / "analysis_revision" / "ctr23_datasets.csv")
        return "external_ctr23", [r["dataset_id"] for r in m if r["in_c13"] == "True"]
    raise KeyError(name)


def exact_random_pair_stats(matrix, ds, seeds, dim, eligibles, default, tol):
    """Exact mean / quantiles over all C(n,2) eligible pairs + default."""
    savings, tests = [], []
    for pair in itertools.combinations(eligibles, 2):
        port = (default,) + pair
        s_list, t_list = [], []
        for seed in seeds:
            cell = matrix.get((ds, seed), {})
            val = {a: cell[a]["val_nrmse"] for a in port if a in cell}
            aid = select_parsimonious(val, dim, portfolio=port, default=default, tolerance=tol)
            o = outcome(cell, aid, dim, default)
            if o and o["saving"] is not None:
                s_list.append(o["saving"])
            if o and o["test"] is not None:
                t_list.append(o["test"])
        if s_list:
            savings.append(float(np.mean(s_list)))
        if t_list:
            tests.append(float(np.mean(t_list)))
    if not savings:
        return None
    arr = np.asarray(savings)
    return dict(
        n_pairs=len(savings),
        mean_S=100 * float(arr.mean()),
        median_S=100 * float(np.median(arr)),
        q25_S=100 * float(np.quantile(arr, 0.25)),
        q75_S=100 * float(np.quantile(arr, 0.75)),
        mean_T=float(np.mean(tests)) if tests else None,
    )


def eligible_compact(dim, space, default=DEFAULT_ARCH):
    dp = param_count(dim, default)
    return [a for a in space if a != default and param_count(dim, a) < dp]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", type=Path, default=STUDY)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    detail_rows = []
    summary_rows = []
    random_dist_rows = []

    for cohort in ("TALENT-18", "CTR23-26", "CTR23-15", "CTR23-13"):
        work_name, ds_ids = cohort_ids(args.study, cohort)
        work = args.study / work_name
        matrix = load_run_matrix(work, ds_ids, WIDE31, seeds=SEEDS)
        print(f"{cohort}: {len(ds_ids)} datasets", flush=True)

        # per dataset–seed policy outcomes
        policies = {}
        for ds in ds_ids:
            dim = prepared_dim(work, ds)
            elig = eligible_compact(dim, WIDE31)
            seed_vals = {}
            for seed in SEEDS:
                cell = matrix.get((ds, seed), {})
                val = {a: cell[a]["val_nrmse"] for a in cell}
                seed_vals[seed] = val
                cands = list(PORTFOLIO)
                picks = {
                    "ref_rel_2pct": select_parsimonious(val, dim, PORTFOLIO, DEFAULT_ARCH, 0.02),
                    "min_val_same3": accuracy_oracle({a: val[a] for a in cands if a in val}),
                    "best_rel_2pct_same3": select_best_relative(val, dim, cands, 0.02),
                    "best_rel_0pct_same3": select_best_relative(val, dim, cands, 0.0),
                    "compact_fixed": SMALL_FIXED if SMALL_FIXED in val else None,
                    "reference": DEFAULT_ARCH if DEFAULT_ARCH in val else None,
                    "full_ref_rel_2pct": select_exhaustive_oracle(val, dim, DEFAULT_ARCH, 0.02, WIDE31),
                    "full_min_val": accuracy_oracle(val),
                    "full_best_rel_2pct": select_best_relative(val, dim, list(val), 0.02),
                }
                # tolerance sweep on same-three
                for eps in TOLERANCES:
                    picks[f"ref_rel_{eps:g}_same3"] = select_parsimonious(val, dim, PORTFOLIO, DEFAULT_ARCH, eps)
                    picks[f"best_rel_{eps:g}_same3"] = select_best_relative(val, dim, cands, eps)

                for pname, aid in picks.items():
                    o = outcome(cell, aid, dim)
                    if not o:
                        continue
                    detail_rows.append(
                        dict(cohort=cohort, dataset_id=ds, seed=seed, policy=pname, **o)
                    )
                    policies.setdefault(pname, []).append((ds, seed, o))

            # one-SE proxy across seeds (one pick per dataset, applied per seed cell for scoring)
            aid_1se = select_one_se_from_seeds(seed_vals, dim, list(PORTFOLIO), DEFAULT_ARCH)
            for seed in SEEDS:
                cell = matrix.get((ds, seed), {})
                o = outcome(cell, aid_1se, dim)
                if o:
                    detail_rows.append(dict(cohort=cohort, dataset_id=ds, seed=seed, policy="one_se_seedproxy_same3", **o))
                    policies.setdefault("one_se_seedproxy_same3", []).append((ds, seed, o))

            # exact random-pair distribution (dataset-level mean over seeds)
            rnd = exact_random_pair_stats(matrix, ds, SEEDS, dim, elig, DEFAULT_ARCH, 0.02)
            if rnd:
                random_dist_rows.append(dict(cohort=cohort, dataset_id=ds, **rnd))

        # summarize policies at task level (seed-average then task-equal)
        for pname, items in policies.items():
            by_ds = {}
            for ds, seed, o in items:
                by_ds.setdefault(ds, []).append(o)
            S, T, succ, cov, cond = [], [], [], [], []
            for ds, outs in by_ds.items():
                S.append(100 * float(np.nanmean([o["saving"] for o in outs if o["saving"] is not None])))
                tt = [o["test"] for o in outs if o["test"] is not None]
                if tt:
                    T.append(float(np.mean(tt)))
                succ.append(float(np.mean([o["successful"] for o in outs])))
                cov.append(float(np.mean([o["compressed"] for o in outs])))
                compressed = [o for o in outs if o["compressed"]]
                if compressed:
                    cond.append(float(np.mean([o["margin_ok"] for o in compressed])))
            ciS = bootstrap_ci(S, seed=7919, n_boot=args.boot)
            ciT = bootstrap_ci(T, seed=7919, n_boot=args.boot) if T else dict(mean=None, lo=None, hi=None, n=0)
            summary_rows.append(
                dict(
                    cohort=cohort,
                    policy=pname,
                    n_tasks=len(by_ds),
                    S_mean=ciS["mean"],
                    S_lo=ciS["lo"],
                    S_hi=ciS["hi"],
                    T_mean=ciT["mean"],
                    T_lo=ciT["lo"],
                    T_hi=ciT["hi"],
                    successful_rate=float(np.mean(succ)) if succ else None,
                    coverage=float(np.mean(cov)) if cov else None,
                    conditional_margin=float(np.mean(cond)) if cond else None,
                )
            )

        # percentile rank of frozen portfolio vs random pairs
        if random_dist_rows:
            port_S = None
            for row in summary_rows:
                if row["cohort"] == cohort and row["policy"] == "ref_rel_2pct":
                    port_S = row["S_mean"]
            ds_means = [r["mean_S"] for r in random_dist_rows if r["cohort"] == cohort]
            if port_S is not None and ds_means:
                # compare portfolio S to distribution of dataset-level random means? better: average random mean
                # Rank of portfolio among per-dataset random expectations is not a pair rank.
                # Report fraction of datasets where portfolio S_task >= that dataset's random mean S.
                pass

    table(args.out / "policy_detail_seed.csv", detail_rows)
    table(args.out / "policy_summaries.csv", summary_rows)
    table(args.out / "random_pair_distribution.csv", random_dist_rows)

    # paired contrasts of interest
    contrast_rows = []
    for cohort in ("TALENT-18", "CTR23-26", "CTR23-15", "CTR23-13"):
        det = [r for r in detail_rows if r["cohort"] == cohort]
        by = {}
        for r in det:
            by.setdefault((r["dataset_id"], r["seed"]), {})[r["policy"]] = r
        pairs = [
            ("ref_rel_2pct", "min_val_same3", "tol_minus_minval_same3"),
            ("ref_rel_2pct", "best_rel_2pct_same3", "refrel_minus_bestrel_same3"),
            ("ref_rel_2pct", "one_se_seedproxy_same3", "refrel_minus_1se_same3"),
            ("ref_rel_2pct", "compact_fixed", "refrel_minus_compact"),
            ("best_rel_2pct_same3", "min_val_same3", "bestrel_minus_minval_same3"),
        ]
        for a, b, name in pairs:
            dS, dT = [], []
            # seed-average within dataset first
            tmp = {}
            for (ds, seed), pols in by.items():
                if a in pols and b in pols and pols[a]["saving"] is not None and pols[b]["saving"] is not None:
                    tmp.setdefault(ds, {"S": [], "T": []})
                    tmp[ds]["S"].append(100 * (pols[a]["saving"] - pols[b]["saving"]))
                    if pols[a]["test"] is not None and pols[b]["test"] is not None:
                        tmp[ds]["T"].append(pols[a]["test"] - pols[b]["test"])
            dS = [float(np.mean(v["S"])) for v in tmp.values() if v["S"]]
            dT = [float(np.mean(v["T"])) for v in tmp.values() if v["T"]]
            ciS = bootstrap_ci(dS, seed=7919, n_boot=args.boot)
            ciT = bootstrap_ci(dT, seed=7919, n_boot=args.boot) if dT else dict(mean=None, lo=None, hi=None, n=0)
            contrast_rows.append(
                dict(
                    cohort=cohort,
                    contrast=name,
                    n=ciS["n"],
                    dS_mean=ciS["mean"],
                    dS_lo=ciS["lo"],
                    dS_hi=ciS["hi"],
                    dT_mean=ciT["mean"],
                    dT_lo=ciT["lo"],
                    dT_hi=ciT["hi"],
                )
            )
    table(args.out / "paired_contrasts_baselines.csv", contrast_rows)

    # random-pair percentile of frozen portfolio (dataset-level)
    rank_rows = []
    for cohort in ("TALENT-18", "CTR23-26", "CTR23-15", "CTR23-13"):
        port = {}
        for r in detail_rows:
            if r["cohort"] == cohort and r["policy"] == "ref_rel_2pct" and r["saving"] is not None:
                port.setdefault(r["dataset_id"], []).append(100 * r["saving"])
        port_mean = {ds: float(np.mean(v)) for ds, v in port.items()}
        rnd = {r["dataset_id"]: r for r in random_dist_rows if r["cohort"] == cohort}
        beats = []
        for ds, s in port_mean.items():
            if ds in rnd:
                beats.append(float(s >= rnd[ds]["mean_S"]))
        # overall: compare cohort mean portfolio S to distribution of pair means averaged across datasets
        # Also compute mean random and portfolio
        if port_mean and rnd:
            rank_rows.append(
                dict(
                    cohort=cohort,
                    portfolio_mean_S=float(np.mean(list(port_mean.values()))),
                    random_mean_S=float(np.mean([rnd[ds]["mean_S"] for ds in port_mean if ds in rnd])),
                    random_median_of_dataset_medians=float(np.mean([rnd[ds]["median_S"] for ds in port_mean if ds in rnd])),
                    frac_datasets_portfolio_beats_random_mean=float(np.mean(beats)) if beats else None,
                    n_datasets=len(port_mean),
                )
            )
    table(args.out / "portfolio_vs_random_rank.csv", rank_rows)
    write(
        args.out / "baseline_notes.json",
        dict(
            one_se="Across-seed SD proxy only; not validation-sample SE. Residual-based 1-SE pending prediction exports.",
            best_relative="V(a) <= (1+eps)*min_candidate V; matched same-three and full-catalog variants.",
            bootstrap_replicates=args.boot,
            seeds=list(SEEDS),
            frozen_portfolio=list(PORTFOLIO),
        ),
    )
    print(f"Wrote baselines to {args.out}", flush=True)


if __name__ == "__main__":
    main()
