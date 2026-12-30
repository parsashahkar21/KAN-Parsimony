#!/usr/bin/env python3
"""Offline parsimony analysis over saved TALENT and OpenML external results.

Never retrains models. Historical NN metrics are read from existing holdout_* files.
Outputs under paper/analysis/ (separate from historical artifacts).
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

from kanstudy.common import config, read, rows, seed_for, table
from scripts.parsimony_lib import (
    ALL18,
    DEFAULT_ARCH,
    PORTFOLIO,
    PRIMARY_TOLERANCE,
    SEEDS,
    SMALL_FIXED,
    TOLERANCES,
    WIDE31,
    accuracy_oracle,
    arch_depth_width_grid,
    bootstrap_ci,
    corpus_label,
    load_run_matrix,
    param_count,
    prepared_dim,
    relative_param_saving,
    select_exhaustive_oracle,
    select_parsimonious,
    write_json,
)


def part_for(root):
    split = read(root / 'meta_split.json')
    if split.get('holdout'):
        return 'holdout', list(split['holdout'])
    return 'external', list(split.get('external') or [])


def space_for(root_name, root):
    if root_name == 'primary':
        return list(ALL18)
    cfg = config(root)
    return list(cfg.get('architectures') or WIDE31)


def method_rows_for_corpus(root, root_name, out_rows, freq_rows, tol_rows, effect_rows, coverage_rows):
    cfg = config(root)
    part, datasets = part_for(root)
    space = space_for(root_name, root)
    groups = read(root / 'meta_split.json').get('groups', {})
    matrix = load_run_matrix(root, datasets, space, cfg.get('seeds', list(SEEDS)))
    manifest = {r['dataset_id']: r for r in rows(root / 'data_manifest.csv')}

    for ds in datasets:
        dim = prepared_dim(root, ds)
        default_p = param_count(dim, DEFAULT_ARCH)
        n_train = int(float(manifest.get(ds, {}).get('n_train') or 0))
        n_feat = int(float(manifest.get(ds, {}).get('encoded_features') or manifest.get(ds, {}).get('raw_features') or 0))
        seed_selections = collections.defaultdict(list)
        for seed in cfg.get('seeds', list(SEEDS)):
            cell = matrix.get((ds, int(seed)), {})
            val = {a: float(r['val_nrmse']) for a, r in cell.items()}
            test = {a: float(r['test_nrmse']) for a, r in cell.items() if r.get('test_nrmse') is not None}
            train_sec = {a: float(r.get('training_seconds', r.get('elapsed_seconds', 0.0))) for a, r in cell.items()}
            coverage_rows.append(dict(
                corpus=root_name,
                dataset_id=ds,
                seed=seed,
                n_ok=len(val),
                n_expected=len(space),
                portfolio_complete=int(all(a in val for a in PORTFOLIO)),
                space_complete=int(all(a in val for a in space)),
                has_default_test=int(DEFAULT_ARCH in test),
            ))
            if not all(a in val for a in PORTFOLIO):
                continue

            defs = {
                'fixed_default': DEFAULT_ARCH,
                'small_fixed': SMALL_FIXED if SMALL_FIXED in val else None,
                'parsimony_three_fit': select_parsimonious(val, dim, PORTFOLIO, DEFAULT_ARCH, PRIMARY_TOLERANCE),
            }
            if all(a in val for a in space):
                defs['exhaustive_oracle'] = select_exhaustive_oracle(val, dim, DEFAULT_ARCH, PRIMARY_TOLERANCE, space)
                defs['accuracy_oracle'] = accuracy_oracle(val)
            # random three-fit mean over draws
            ids = list(space)
            rng = np.random.default_rng(seed_for([cfg['random_seed'], ds]))
            rand_vals = []
            rand_tests = []
            rand_params = []
            rand_train = []
            for _ in range(cfg.get('random_draws', 128)):
                offered = [ids[i] for i in rng.permutation(len(ids))[:3] if ids[i] in val]
                if not offered:
                    continue
                w = min(offered, key=lambda a: (val[a], a))
                rand_vals.append(val[w])
                rand_params.append(param_count(dim, w))
                rand_train.append(sum(train_sec.get(a, 0.0) for a in offered))
                if w in test and DEFAULT_ARCH in test:
                    rand_tests.append(test[w])
            if rand_vals:
                defs['random_three_fit'] = None  # handled specially below

            for method, selected in defs.items():
                if method == 'random_three_fit':
                    continue
                if selected is None or selected not in val:
                    continue
                sp = param_count(dim, selected)
                row = dict(
                    corpus=root_name,
                    partition=part,
                    dataset_id=ds,
                    source_group=groups.get(ds, ''),
                    seed=int(seed),
                    method=method,
                    selected=selected,
                    val_nrmse=val[selected],
                    default_val_nrmse=val[DEFAULT_ARCH],
                    test_nrmse=test.get(selected),
                    default_test_nrmse=test.get(DEFAULT_ARCH),
                    parameter_count=sp,
                    default_parameter_count=default_p,
                    relative_param_saving=relative_param_saving(default_p, sp),
                    training_seconds_search=float(sum(train_sec.get(a, 0.0) for a in (PORTFOLIO if method == 'parsimony_three_fit' else ([selected] if method in {'fixed_default', 'small_fixed'} else space)))),
                    selected_training_seconds=float(train_sec.get(selected, 0.0)),
                    n_train=n_train,
                    encoded_features=n_feat,
                    **arch_depth_width_grid(selected),
                )
                if row['test_nrmse'] is not None and row['default_test_nrmse'] not in (None, 0):
                    row['abs_test_delta_vs_default'] = float(row['test_nrmse'] - row['default_test_nrmse'])
                    row['rel_test_delta_vs_default'] = float((row['test_nrmse'] - row['default_test_nrmse']) / abs(row['default_test_nrmse']))
                    row['noninferior_2pct_test'] = float(row['test_nrmse'] <= 1.02 * row['default_test_nrmse'])
                else:
                    row['abs_test_delta_vs_default'] = None
                    row['rel_test_delta_vs_default'] = None
                    row['noninferior_2pct_test'] = None
                if 'accuracy_oracle' in defs and defs['accuracy_oracle'] in val:
                    row['recommendation_regret'] = float(val[selected] - val[defs['accuracy_oracle']])
                else:
                    row['recommendation_regret'] = None
                out_rows.append(row)
                seed_selections[method].append(selected)
                freq_rows.append(dict(corpus=root_name, dataset_id=ds, seed=seed, method=method, architecture_id=selected))

            if rand_vals:
                out_rows.append(dict(
                    corpus=root_name,
                    partition=part,
                    dataset_id=ds,
                    source_group=groups.get(ds, ''),
                    seed=int(seed),
                    method='random_three_fit',
                    selected='RANDOM_MEAN',
                    val_nrmse=float(np.mean(rand_vals)),
                    default_val_nrmse=val[DEFAULT_ARCH],
                    test_nrmse=float(np.mean(rand_tests)) if rand_tests else None,
                    default_test_nrmse=test.get(DEFAULT_ARCH),
                    parameter_count=float(np.mean(rand_params)),
                    default_parameter_count=default_p,
                    relative_param_saving=relative_param_saving(default_p, float(np.mean(rand_params))),
                    training_seconds_search=float(np.mean(rand_train)),
                    selected_training_seconds=None,
                    n_train=n_train,
                    encoded_features=n_feat,
                    depth=None, width0=None, widths=None, grid=None,
                    abs_test_delta_vs_default=(float(np.mean(rand_tests) - test[DEFAULT_ARCH]) if rand_tests and DEFAULT_ARCH in test else None),
                    rel_test_delta_vs_default=(float((np.mean(rand_tests) - test[DEFAULT_ARCH]) / abs(test[DEFAULT_ARCH])) if rand_tests and DEFAULT_ARCH in test and test[DEFAULT_ARCH] else None),
                    noninferior_2pct_test=(float(np.mean([t <= 1.02 * test[DEFAULT_ARCH] for t in rand_tests])) if rand_tests and DEFAULT_ARCH in test else None),
                    recommendation_regret=None,
                ))

            # tolerance sweep secondary analysis
            if all(a in val for a in space):
                for tol in TOLERANCES:
                    three = select_parsimonious(val, dim, PORTFOLIO, DEFAULT_ARCH, tol)
                    exh = select_exhaustive_oracle(val, dim, DEFAULT_ARCH, tol, space)
                    for method, selected in (('three_fit', three), ('exhaustive', exh)):
                        if selected is None:
                            continue
                        sp = param_count(dim, selected)
                        ep = param_count(dim, exh) if exh else None
                        tol_rows.append(dict(
                            corpus=root_name,
                            dataset_id=ds,
                            seed=seed,
                            tolerance=tol,
                            method=method,
                            selected=selected,
                            parameter_count=sp,
                            relative_param_saving=relative_param_saving(default_p, sp),
                            oracle_relative_param_saving=relative_param_saving(default_p, ep) if ep else None,
                            recovered_oracle_fraction=(
                                None if ep is None or default_p == ep
                                else float((default_p - sp) / (default_p - ep)) if (default_p - ep) != 0 else None
                            ),
                            val_nrmse=val[selected],
                            test_nrmse=test.get(selected),
                        ))

        # seed stability
        for method, sels in seed_selections.items():
            if len(sels) >= 2:
                effect_rows.append(dict(
                    corpus=root_name,
                    dataset_id=ds,
                    method=method,
                    seed_agreement=float(sels.count(sels[0]) == len(sels)),
                    n_unique=len(set(sels)),
                    selected='|'.join(sels),
                ))


def load_historical_nn(root, root_name, nn_rows):
    path = root / 'holdout_per_dataset.csv'
    if not path.exists():
        return
    for r in rows(path):
        nn_rows.append(dict(
            corpus=root_name,
            dataset_id=r['dataset_id'],
            method=r['method'],
            budget=int(float(r['budget'])),
            val_nrmse=_float(r.get('val_nrmse')),
            test_nrmse=_float(r.get('test_nrmse')),
            regret=_float(r.get('regret')),
            training_seconds=_float(r.get('training_seconds')),
        ))


def _float(x):
    if x is None or x == '':
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def summarize_methods(detail, seed, out):
    # aggregate seeds within dataset first
    by = collections.defaultdict(list)
    for r in detail:
        by[r['corpus'], r['method'], r['dataset_id']].append(r)
    per = []
    for (corpus, method, ds), rs in by.items():
        rec = dict(corpus=corpus, method=method, dataset_id=ds, source_group=rs[0].get('source_group', ''))
        for key in (
            'val_nrmse', 'test_nrmse', 'parameter_count', 'relative_param_saving',
            'training_seconds_search', 'selected_training_seconds',
            'abs_test_delta_vs_default', 'rel_test_delta_vs_default',
            'noninferior_2pct_test', 'recommendation_regret', 'n_train', 'encoded_features',
        ):
            vals = [x[key] for x in rs if x.get(key) is not None]
            rec[key] = float(np.mean(vals)) if vals else None
        per.append(rec)
    table(out / 'per_dataset_methods.csv', per)

    summary = []
    grouped = collections.defaultdict(list)
    for r in per:
        grouped[r['corpus'], r['method']].append(r)
    for (corpus, method), rs in grouped.items():
        rec = dict(corpus=corpus, corpus_label=corpus_label(corpus), method=method, datasets=len(rs))
        for key in (
            'val_nrmse', 'test_nrmse', 'parameter_count', 'relative_param_saving',
            'training_seconds_search', 'selected_training_seconds',
            'abs_test_delta_vs_default', 'rel_test_delta_vs_default',
            'noninferior_2pct_test', 'recommendation_regret',
        ):
            vals = [r[key] for r in rs if r.get(key) is not None]
            if not vals:
                continue
            ci = bootstrap_ci(vals, seed)
            rec[f'{key}_mean'] = ci['mean']
            rec[f'{key}_median'] = ci['median']
            rec[f'{key}_lo'] = ci['lo']
            rec[f'{key}_hi'] = ci['hi']
            rec[f'{key}_n'] = ci['n']
        # mean-count ratio savings
        pairs = [(r['parameter_count'], r['relative_param_saving']) for r in rs if r.get('parameter_count') is not None and r.get('relative_param_saving') is not None]
        if pairs:
            sels = []
            defs = []
            for sel, sav in pairs:
                if sav >= 1:
                    continue
                default = sel / (1.0 - sav) if abs(1.0 - sav) > 1e-12 else sel
                sels.append(sel)
                defs.append(default)
            if defs:
                rec['savings_mean_param_ratio'] = float(1.0 - np.mean(sels) / np.mean(defs))
        # win/tie/loss vs default on test
        w = t = l = 0
        for r in rs:
            d = r.get('abs_test_delta_vs_default')
            if d is None:
                continue
            if d < -1e-12:
                w += 1
            elif d > 1e-12:
                l += 1
            else:
                t += 1
        rec.update(test_wins=w, test_ties=t, test_losses=l)
        summary.append(rec)
    table(out / 'method_summary.csv', summary)
    return per, summary


def pareto_rows(detail, out):
    rows_ = []
    for r in detail:
        if r['method'] not in {'fixed_default', 'small_fixed', 'parsimony_three_fit', 'exhaustive_oracle', 'accuracy_oracle'}:
            continue
        if r.get('val_nrmse') is None or r.get('parameter_count') is None:
            continue
        rows_.append(r)
    # per corpus × dataset × seed: mark Pareto among methods listed using val vs params
    by = collections.defaultdict(list)
    for r in rows_:
        by[r['corpus'], r['dataset_id'], r['seed']].append(r)
    marked = []
    for key, rs in by.items():
        pts = [(r['parameter_count'], r['val_nrmse'], r) for r in rs]
        for p, v, r in pts:
            dominated = any((p2 <= p and v2 <= v) and (p2 < p or v2 < v) for p2, v2, _ in pts)
            marked.append({**r, 'pareto_optimal': int(not dominated)})
    table(out / 'pareto_points.csv', marked)


def width_depth_grid_effects(detail, out):
    rows_ = [r for r in detail if r['method'] == 'parsimony_three_fit' and r.get('grid') is not None]
    table(out / 'selected_arch_traits.csv', rows_)
    summary = []
    for corpus in sorted({r['corpus'] for r in rows_}):
        sub = [r for r in rows_ if r['corpus'] == corpus]
        for trait in ('depth', 'grid', 'width0'):
            counts = collections.Counter(r[trait] for r in sub)
            for k, c in sorted(counts.items()):
                summary.append(dict(corpus=corpus, trait=trait, value=k, count=c, fraction=c / len(sub)))
    table(out / 'arch_trait_frequencies.csv', summary)


def size_relationships(per, out):
    rows_ = [r for r in per if r['method'] == 'parsimony_three_fit' and r.get('relative_param_saving') is not None]
    table(out / 'size_feature_relationships.csv', rows_)
    summary = []
    for corpus in sorted({r['corpus'] for r in rows_}):
        sub = [r for r in rows_ if r['corpus'] == corpus]
        for xk, yk in (('n_train', 'relative_param_saving'), ('encoded_features', 'relative_param_saving'), ('n_train', 'rel_test_delta_vs_default')):
            xs = np.array([r[xk] for r in sub if r.get(xk) is not None and r.get(yk) is not None], float)
            ys = np.array([r[yk] for r in sub if r.get(xk) is not None and r.get(yk) is not None], float)
            if len(xs) < 3:
                continue
            corr = float(np.corrcoef(xs, ys)[0, 1]) if np.std(xs) > 0 and np.std(ys) > 0 else None
            summary.append(dict(corpus=corpus, x=xk, y=yk, n=len(xs), pearson=corr))
    table(out / 'size_feature_correlations.csv', summary)


def source_group_sensitivity(per, out, seed):
    rows_ = [r for r in per if r['method'] == 'parsimony_three_fit' and r.get('source_group')]
    # leave-one-group-out mean saving
    out_rows = []
    for corpus in sorted({r['corpus'] for r in rows_}):
        sub = [r for r in rows_ if r['corpus'] == corpus]
        groups = sorted({r['source_group'] for r in sub})
        overall = bootstrap_ci([r['relative_param_saving'] for r in sub if r.get('relative_param_saving') is not None], seed)
        for g in groups:
            hold = [r for r in sub if r['source_group'] != g]
            ci = bootstrap_ci([r['relative_param_saving'] for r in hold if r.get('relative_param_saving') is not None], seed)
            out_rows.append(dict(
                corpus=corpus,
                held_out_group=g,
                n_remaining=ci['n'],
                saving_mean=ci['mean'],
                saving_lo=ci['lo'],
                saving_hi=ci['hi'],
                overall_mean=overall['mean'],
                delta_vs_overall=None if ci['mean'] is None or overall['mean'] is None else ci['mean'] - overall['mean'],
            ))
    table(out / 'source_group_sensitivity.csv', out_rows)


def tolerance_summary(tol_rows, out, seed):
    by = collections.defaultdict(list)
    for r in tol_rows:
        by[r['corpus'], r['tolerance'], r['method'], r['dataset_id']].append(r)
    per = []
    for (corpus, tol, method, ds), rs in by.items():
        rec = dict(corpus=corpus, tolerance=tol, method=method, dataset_id=ds)
        for key in ('relative_param_saving', 'oracle_relative_param_saving', 'recovered_oracle_fraction', 'val_nrmse', 'test_nrmse'):
            vals = [x[key] for x in rs if x.get(key) is not None]
            rec[key] = float(np.mean(vals)) if vals else None
        per.append(rec)
    table(out / 'tolerance_per_dataset.csv', per)
    summary = []
    grouped = collections.defaultdict(list)
    for r in per:
        grouped[r['corpus'], r['tolerance'], r['method']].append(r)
    for (corpus, tol, method), rs in grouped.items():
        rec = dict(corpus=corpus, tolerance=tol, method=method, datasets=len(rs))
        for key in ('relative_param_saving', 'oracle_relative_param_saving', 'recovered_oracle_fraction', 'val_nrmse', 'test_nrmse'):
            vals = [r[key] for r in rs if r.get(key) is not None]
            if not vals:
                continue
            ci = bootstrap_ci(vals, seed)
            rec[f'{key}_mean'] = ci['mean']
            rec[f'{key}_lo'] = ci['lo']
            rec[f'{key}_hi'] = ci['hi']
        summary.append(rec)
    table(out / 'tolerance_summary.csv', summary)


def selection_frequencies(freq_rows, out):
    by = collections.defaultdict(int)
    tot = collections.defaultdict(int)
    for r in freq_rows:
        by[r['corpus'], r['method'], r['architecture_id']] += 1
        tot[r['corpus'], r['method']] += 1
    rows_ = [
        dict(corpus=c, method=m, architecture_id=a, count=n, fraction=n / tot[c, m])
        for (c, m, a), n in sorted(by.items())
    ]
    table(out / 'selection_frequencies.csv', rows_)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--primary', type=Path, default=Path('primary'))
    p.add_argument('--primary-wide', type=Path, default=Path('primary_wide'))
    p.add_argument('--external', type=Path, default=Path('external_ctr23'))
    p.add_argument('--outdir', type=Path, default=Path('paper/analysis'))
    a = p.parse_args()
    out = a.outdir
    out.mkdir(parents=True, exist_ok=True)

    detail, freq, tol, effect, coverage, nn = [], [], [], [], [], []
    corpora = []
    if a.primary.exists() and (a.primary / 'meta_split.json').exists():
        corpora.append(('primary', a.primary))
    if a.primary_wide.exists() and (a.primary_wide / 'meta_split.json').exists():
        corpora.append(('primary_wide', a.primary_wide))
    if a.external.exists() and (a.external / 'meta_split.json').exists():
        corpora.append(('external_ctr23', a.external))
    if not corpora:
        raise SystemExit('no analyzable corpora found')

    for name, root in corpora:
        method_rows_for_corpus(root, name, detail, freq, tol, effect, coverage)
        load_historical_nn(root, name, nn)

    table(out / 'detail_seed_methods.csv', detail)
    table(out / 'coverage.csv', coverage)
    table(out / 'seed_stability.csv', effect)
    table(out / 'historical_nn_per_dataset.csv', nn)
    per, summary = summarize_methods(detail, 7919, out)
    pareto_rows(detail, out)
    width_depth_grid_effects(detail, out)
    size_relationships(per, out)
    source_group_sensitivity(per, out, 7919)
    tolerance_summary(tol, out, 7919)
    selection_frequencies(freq, out)

    # NN summary passthrough
    if nn:
        by = collections.defaultdict(list)
        for r in nn:
            by[r['corpus'], r['method'], r['budget']].append(r)
        nn_sum = []
        for (corpus, method, budget), rs in by.items():
            rec = dict(corpus=corpus, method=method, budget=budget, datasets=len(rs))
            for key in ('val_nrmse', 'test_nrmse', 'regret', 'training_seconds'):
                vals = [r[key] for r in rs if r.get(key) is not None]
                if not vals:
                    continue
                ci = bootstrap_ci(vals, 7919)
                rec[f'{key}_mean'] = ci['mean']
                rec[f'{key}_lo'] = ci['lo']
                rec[f'{key}_hi'] = ci['hi']
            nn_sum.append(rec)
        table(out / 'historical_nn_summary.csv', nn_sum)

    write_json(out / 'analysis_manifest.json', dict(
        corpora=[dict(name=n, path=str(p), label=corpus_label(n)) for n, p in corpora],
        primary_tolerance=PRIMARY_TOLERANCE,
        portfolio=list(PORTFOLIO),
        default=DEFAULT_ARCH,
        small_fixed=SMALL_FIXED,
        tolerances=list(TOLERANCES),
        n_detail_rows=len(detail),
    ))
    print(f'wrote analysis to {out} ({len(detail)} seed-level rows, {len(corpora)} corpora).')


if __name__ == '__main__':
    main()
