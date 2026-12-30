#!/usr/bin/env python3
"""Frozen three-fit parsimony evaluation on saved runs (no retraining, no NN).

Selection uses validation NRMSE only, separately per seed.
Test metrics are scored after selection is locked.
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kanstudy.common import checksum, config, digest, read, rows, seed_for, table, write
from kanstudy.data import read_split, transform
from kanstudy.evaluate import test_checkpoint
from kanstudy.train import build_table, lock
from scripts.parsimony_lib import (
    ALL18,
    DEFAULT_ARCH,
    PORTFOLIO,
    PRIMARY_TOLERANCE,
    QUICK_ARCHS,
    SEEDS,
    SMALL_FIXED,
    TOLERANCES,
    WIDE31,
    accuracy_oracle,
    bootstrap_ci,
    frozen_policy,
    load_run_matrix,
    param_count,
    prepared_dim,
    relative_param_saving,
    select_exhaustive_oracle,
    select_parsimonious,
    write_json,
)


def score_tests(work, plans, device):
    manifest = {r['dataset_id']: r for r in rows(work / 'data_manifest.csv')}
    score = {}
    errors = []
    by_ds = collections.defaultdict(set)
    for r in plans:
        if r['method'] == 'accuracy_oracle':
            continue
        by_ds[r['dataset_id']].add((r['selected'], int(r['seed'])))
    for ds, chosen in by_ds.items():
        path = work / manifest[ds]['raw_dir']
        meta = read(work / 'prepared' / ds / 'prep.json')
        try:
            if any(checksum(path / f) != h for f, h in meta['source_hashes'].items() if '_test.' in f):
                raise ValueError('test bytes changed')
            n, c, y = read_split(path, 'test')
            inputs = (transform(n, c, meta['encoder']), y, meta)
            for aid, s in sorted(chosen):
                score[ds, aid, s] = test_checkpoint(work, ds, aid, s, inputs, device)['test_nrmse']
        except (ValueError, RuntimeError, OSError, FloatingPointError) as e:
            errors.append(dict(dataset_id=ds, reason=str(e)))
    return score, errors


def random_orders(cfg, ds, n_arch):
    rng = np.random.default_rng(seed_for([cfg['random_seed'], ds]))
    return [rng.permutation(n_arch).tolist() for _ in range(cfg['random_draws'])]


def build_plans(work, part, space, tolerances=TOLERANCES):
    cfg = config(work)
    split = read(work / 'meta_split.json')
    datasets = list(split[part])
    matrix = load_run_matrix(work, datasets, space, cfg.get('seeds', list(SEEDS)))
    plans = []
    coverage = []
    for ds in datasets:
        dim = prepared_dim(work, ds)
        default_p = param_count(dim, DEFAULT_ARCH)
        for seed in cfg.get('seeds', list(SEEDS)):
            cell = matrix.get((ds, int(seed)), {})
            val = {a: float(r['val_nrmse']) for a, r in cell.items()}
            train_sec = {a: float(r.get('training_seconds', r.get('elapsed_seconds', 0.0))) for a, r in cell.items()}
            complete_portfolio = all(a in val for a in PORTFOLIO)
            complete_space = all(a in val for a in space)
            coverage.append(dict(
                dataset_id=ds,
                seed=seed,
                portfolio_complete=int(complete_portfolio),
                space_complete=int(complete_space),
                n_ok=len(val),
                n_expected=len(space),
            ))
            if not complete_portfolio:
                continue
            methods = []
            # Fixed default / small fixed
            methods.append(('fixed_default', 1, 0, DEFAULT_ARCH))
            if SMALL_FIXED in val:
                methods.append(('small_fixed', 1, 0, SMALL_FIXED))
            # Frozen three-fit at primary tolerance + secondary tolerances
            for tol in tolerances:
                aid = select_parsimonious(val, dim, PORTFOLIO, DEFAULT_ARCH, tol)
                tag = 'parsimony_three_fit' if abs(tol - PRIMARY_TOLERANCE) < 1e-12 else f'parsimony_tol_{tol:g}'
                methods.append((tag, 3, 0, aid))
            # Exhaustive parsimony oracle (requires full space for honest comparison)
            if complete_space:
                for tol in tolerances:
                    aid = select_exhaustive_oracle(val, dim, DEFAULT_ARCH, tol, space)
                    tag = 'exhaustive_oracle' if abs(tol - PRIMARY_TOLERANCE) < 1e-12 else f'exhaustive_tol_{tol:g}'
                    methods.append((tag, len(space), 0, aid))
                methods.append(('accuracy_oracle', len(space), 0, accuracy_oracle(val)))
            # Random three-fit over the available space ids
            ids = list(space)
            for j, order in enumerate(random_orders(cfg, ds, len(ids))):
                offered = [ids[k] for k in order[:3] if ids[k] in val]
                if not offered:
                    continue
                winner = min(offered, key=lambda a: (val[a], a))
                methods.append(('random_three_fit', 3, j, winner))

            for method, budget, draw, selected in methods:
                if selected is None or selected not in val:
                    continue
                offered = list(PORTFOLIO) if 'parsimony' in method or method in {'fixed_default', 'small_fixed'} else (
                    list(space) if 'oracle' in method or method == 'accuracy_oracle' else list(space)
                )
                if method == 'random_three_fit':
                    offered = [ids[k] for k in random_orders(cfg, ds, len(ids))[draw][:3]]
                oracle_aid = accuracy_oracle(val)
                plans.append(dict(
                    dataset_id=ds,
                    seed=int(seed),
                    method=method,
                    budget=budget,
                    draw=int(draw),
                    offered='|'.join(offered if method != 'random_three_fit' else offered),
                    selected=selected,
                    val_nrmse=float(val[selected]),
                    default_val_nrmse=float(val[DEFAULT_ARCH]),
                    regret=float(val[selected] - val[oracle_aid]) if oracle_aid else None,
                    within_2pct_of_default=float(val[selected] <= 1.02 * val[DEFAULT_ARCH]),
                    parameter_count=param_count(dim, selected),
                    default_parameter_count=default_p,
                    relative_param_saving=relative_param_saving(default_p, param_count(dim, selected)),
                    training_seconds=float(sum(train_sec.get(a, 0.0) for a in (offered if method != 'fixed_default' else [selected]))),
                    selected_training_seconds=float(train_sec.get(selected, 0.0)),
                ))
    return plans, coverage


def aggregate_per_dataset(plans, cfg):
    by = collections.defaultdict(list)
    for r in plans:
        by[r['dataset_id'], r['method'], r['budget']].append(r)
    per = []
    for (ds, m, b), group in by.items():
        if m == 'random_three_fit':
            # average over draws, then seeds already in group
            draw_means = []
            for draw in sorted({g['draw'] for g in group}):
                sub = [g for g in group if g['draw'] == draw]
                draw_means.append(sub)
            # flatten: mean across all seed×draw rows is the matched definition used elsewhere
            rows_ = group
        else:
            rows_ = group
        rec = dict(dataset_id=ds, method=m, budget=b, n_rows=len(rows_))
        for key in (
            'val_nrmse', 'test_nrmse', 'regret', 'within_2pct_of_default',
            'parameter_count', 'relative_param_saving', 'training_seconds',
            'selected_training_seconds', 'abs_test_delta_vs_default', 'rel_test_delta_vs_default',
        ):
            vals = [x[key] for x in rows_ if x.get(key) is not None]
            rec[key] = float(np.mean(vals)) if vals else None
        # selection frequency raw: most common selected among seed rows (non-random)
        if m != 'random_three_fit':
            selected = [x['selected'] for x in rows_]
            if selected:
                rec['selected_mode'] = max(set(selected), key=selected.count)
                rec['seed_agreement'] = float(selected.count(rec['selected_mode']) / len(selected))
        per.append(rec)
    return per


def summarize(per, cfg, out_prefix):
    grouped = collections.defaultdict(list)
    for r in per:
        grouped[r['method'], r['budget']].append(r)
    summary = []
    for (m, b), rs in grouped.items():
        rec = dict(method=m, budget=b, datasets=len(rs))
        for key in (
            'val_nrmse', 'test_nrmse', 'regret', 'within_2pct_of_default',
            'parameter_count', 'relative_param_saving', 'training_seconds',
            'selected_training_seconds', 'abs_test_delta_vs_default', 'rel_test_delta_vs_default',
        ):
            vals = [r[key] for r in rs if r.get(key) is not None]
            if not vals:
                continue
            ci = bootstrap_ci(vals, cfg['bootstrap_seed'])
            rec.update({
                f'{key}_mean': ci['mean'],
                f'{key}_median': ci['median'],
                f'{key}_lo': ci['lo'],
                f'{key}_hi': ci['hi'],
                f'{key}_n': ci['n'],
            })
        # mean-of-means parameter saving ratio
        p_sel = [r['parameter_count'] for r in rs if r.get('parameter_count') is not None]
        p_def = [r.get('parameter_count') for r in rs]  # placeholder
        # recover default params from relative saving if needed
        defs = []
        sels = []
        for r in rs:
            if r.get('parameter_count') is None or r.get('relative_param_saving') is None:
                continue
            # selected = default * (1 - saving) => default = selected / (1 - saving)
            sav = r['relative_param_saving']
            if sav is None or sav >= 1:
                continue
            sel = r['parameter_count']
            default = sel / (1.0 - sav) if abs(1.0 - sav) > 1e-12 else None
            if default is not None:
                defs.append(default)
                sels.append(sel)
        if defs and sels:
            rec['param_ratio_mean_counts'] = float(1.0 - (np.mean(sels) / np.mean(defs)))
        summary.append(rec)
    table(Path(str(out_prefix) + '_summary.csv'), summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, default=Path('external_ctr23'))
    p.add_argument('--part', default='external', choices=['external', 'holdout', 'development'])
    p.add_argument('--space', choices=['quick', 'full', 'all18'], default='full')
    p.add_argument('--outdir', type=Path, help='defaults to --work/paper_runs/parsimony')
    p.add_argument('--device', default=None)
    a = p.parse_args()
    work = a.work
    out = a.outdir or (work / 'paper_runs' / 'parsimony')
    out.mkdir(parents=True, exist_ok=True)
    space = {'quick': list(QUICK_ARCHS), 'full': list(WIDE31), 'all18': list(ALL18)}[a.space]
    cfg = config(work)
    policy = frozen_policy()
    write_json(out / 'policy.json', policy)

    plans, coverage = build_plans(work, a.part, space)
    identity = [{k: r[k] for k in ('dataset_id', 'seed', 'method', 'budget', 'draw', 'offered', 'selected')} for r in plans]
    lock_payload = dict(protocol=digest(policy), planned=digest(identity), space=space)
    write_json(out / 'selection_lock.json', lock_payload)
    # Keep an additive lock copy inside the work dir only for external studies.
    if a.part == 'external':
        write(work / f'{a.part}_parsimony_selection_lock.json', lock_payload)
    table(out / 'coverage.csv', coverage)
    table(out / 'selections.csv', plans)

    backend = read(work / 'backend.json') if (work / 'backend.json').exists() else dict(device='cpu', threads=1)
    device = a.device or backend.get('device', 'cpu')
    with lock(work / '.parsimony_evaluation.lock') as owned:
        if not owned:
            raise SystemExit('parsimony evaluation already running')
        score, errors = score_tests(work, plans, device)
    table(out / 'test_failures.csv', errors, ['dataset_id', 'reason'])

    # attach test + deltas vs default
    default_test = {}
    for r in plans:
        if r['method'] == 'fixed_default':
            default_test[r['dataset_id'], r['seed']] = score.get((r['dataset_id'], r['selected'], r['seed']))
    for r in plans:
        r['test_nrmse'] = score.get((r['dataset_id'], r['selected'], r['seed'])) if r['method'] != 'accuracy_oracle' else None
        dtest = default_test.get((r['dataset_id'], r['seed']))
        if r['test_nrmse'] is not None and dtest is not None and dtest != 0:
            r['abs_test_delta_vs_default'] = float(r['test_nrmse'] - dtest)
            r['rel_test_delta_vs_default'] = float((r['test_nrmse'] - dtest) / abs(dtest))
        else:
            r['abs_test_delta_vs_default'] = None
            r['rel_test_delta_vs_default'] = None
    table(out / 'outcomes.csv', plans)
    per = aggregate_per_dataset(plans, cfg)
    table(out / 'per_dataset.csv', per)
    summarize(per, cfg, out / 'parsimony')
    build_table(work)
    print(f'parsimony evaluation wrote {out} ({len(plans)} selection rows).')


if __name__ == '__main__':
    main()
