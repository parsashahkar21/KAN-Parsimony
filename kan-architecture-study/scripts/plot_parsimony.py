#!/usr/bin/env python3
"""Publication figures from paper/analysis CSVs. Does not retrain."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kanstudy.common import rows
from scripts.parsimony_lib import corpus_label


def setup_style():
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'figure.dpi': 120,
        'savefig.dpi': 300,
        'font.family': 'serif',
        'font.size': 10,
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'legend.fontsize': 8,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })
    return plt


def save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(path.with_suffix('.' + ext), bbox_inches='tight')


def _f(x):
    try:
        if x is None or x == '':
            return None
        v = float(x)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def plot_savings_vs_tolerance(plt, analysis, figures):
    rows_ = rows(analysis / 'tolerance_summary.csv')
    fig, ax = plt.subplots(figsize=(6.2, 4.0), layout='constrained')
    for corpus in sorted({r['corpus'] for r in rows_}):
        for method, ls in (('three_fit', '-'), ('exhaustive', '--')):
            pts = sorted(
                (float(r['tolerance']), _f(r.get('relative_param_saving_mean')))
                for r in rows_ if r['corpus'] == corpus and r['method'] == method
            )
            pts = [(x, y) for x, y in pts if y is not None]
            if not pts:
                continue
            ax.plot([100 * x for x, _ in pts], [100 * y for _, y in pts], ls=ls,
                    marker='o', label=f'{corpus_label(corpus)} · {method}')
    ax.axvline(2, color='0.5', lw=1, ls=':', label='frozen 2%')
    ax.set_xlabel('Validation NRMSE tolerance (%)')
    ax.set_ylabel('Mean relative parameter savings (%)')
    ax.legend(frameon=False)
    ax.set_title('Parameter savings versus error tolerance')
    save(fig, figures / 'savings_vs_tolerance')
    plt.close(fig)


def plot_three_vs_oracle(plt, analysis, figures):
    rows_ = [r for r in rows(analysis / 'tolerance_summary.csv') if abs(float(r['tolerance']) - 0.02) < 1e-12]
    fig, ax = plt.subplots(figsize=(6.0, 4.0), layout='constrained')
    corpora = sorted({r['corpus'] for r in rows_})
    x = np.arange(len(corpora))
    w = 0.35
    three = [_f(next((r.get('relative_param_saving_mean') for r in rows_ if r['corpus'] == c and r['method'] == 'three_fit'), None)) for c in corpora]
    exh = [_f(next((r.get('relative_param_saving_mean') for r in rows_ if r['corpus'] == c and r['method'] == 'exhaustive'), None)) for c in corpora]
    ax.bar(x - w / 2, [100 * (v or 0) for v in three], w, label='Three-fit portfolio')
    ax.bar(x + w / 2, [100 * (v or 0) for v in exh], w, label='Exhaustive oracle')
    ax.set_xticks(x, [corpus_label(c) for c in corpora], rotation=15, ha='right')
    ax.set_ylabel('Mean relative parameter savings (%)')
    ax.set_title('Three-fit portfolio versus exhaustive oracle (2%)')
    ax.legend(frameon=False)
    save(fig, figures / 'three_fit_vs_oracle')
    plt.close(fig)


def plot_params_vs_error(plt, analysis, figures):
    rows_ = rows(analysis / 'pareto_points.csv')
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0), layout='constrained')
    for ax, metric, title in zip(axes, ('val_nrmse', 'test_nrmse'), ('Validation NRMSE', 'Test NRMSE')):
        for corpus in sorted({r['corpus'] for r in rows_}):
            sub = [r for r in rows_ if r['corpus'] == corpus and _f(r.get(metric)) is not None]
            ax.scatter(
                [float(r['parameter_count']) for r in sub],
                [_f(r[metric]) for r in sub],
                s=12, alpha=0.45, label=corpus_label(corpus),
            )
            pareto = [r for r in sub if str(r.get('pareto_optimal')) in {'1', '1.0', 'True'}]
            if pareto:
                ax.scatter(
                    [float(r['parameter_count']) for r in pareto],
                    [_f(r[metric]) for r in pareto],
                    s=28, facecolors='none', edgecolors='k', linewidths=0.8,
                )
        ax.set_xscale('log')
        ax.set_xlabel('Trainable parameters')
        ax.set_ylabel(title)
        ax.set_title(f'Parameters versus {title.lower()}')
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle('Accuracy–complexity scatter (open circles: Pareto)')
    save(fig, figures / 'params_vs_nrmse')
    plt.close(fig)


def plot_test_deltas(plt, analysis, figures):
    rows_ = [r for r in rows(analysis / 'method_summary.csv') if r['method'] in {
        'parsimony_three_fit', 'small_fixed', 'exhaustive_oracle', 'random_three_fit'
    }]
    fig, ax = plt.subplots(figsize=(7.0, 4.2), layout='constrained')
    labels, means, los, his = [], [], [], []
    for r in sorted(rows_, key=lambda z: (z['corpus'], z['method'])):
        m = _f(r.get('rel_test_delta_vs_default_mean'))
        if m is None:
            continue
        labels.append(f"{corpus_label(r['corpus'])}\n{r['method']}")
        means.append(100 * m)
        los.append(100 * (_f(r.get('rel_test_delta_vs_default_lo')) or m))
        his.append(100 * (_f(r.get('rel_test_delta_vs_default_hi')) or m))
    y = np.arange(len(labels))
    ax.hlines(y, los, his, color='#2c6e8a')
    ax.plot(means, y, 'o', color='#123b4d')
    ax.axvline(0, color='0.5', lw=1)
    ax.set_yticks(y, labels, fontsize=7)
    ax.set_xlabel('Relative test NRMSE change vs default (%)')
    ax.set_title('Test-error changes with 95% dataset bootstrap CIs')
    save(fig, figures / 'test_error_deltas')
    plt.close(fig)


def plot_saving_distributions(plt, analysis, figures):
    rows_ = [r for r in rows(analysis / 'per_dataset_methods.csv') if r['method'] == 'parsimony_three_fit']
    fig, ax = plt.subplots(figsize=(6.2, 4.0), layout='constrained')
    data, labs = [], []
    for corpus in sorted({r['corpus'] for r in rows_}):
        vals = [100 * _f(r['relative_param_saving']) for r in rows_ if r['corpus'] == corpus]
        vals = [v for v in vals if v is not None]
        if vals:
            data.append(vals)
            labs.append(corpus_label(corpus))
    if data:
        ax.boxplot(data, showfliers=False)
        ax.set_xticklabels(labs)
        for i, vals in enumerate(data, 1):
            ax.scatter(np.full(len(vals), i), vals, alpha=0.35, s=14)
    ax.set_ylabel('Per-dataset relative parameter savings (%)')
    ax.set_title('Per-dataset parameter-saving distributions (2% three-fit)')
    save(fig, figures / 'saving_distributions')
    plt.close(fig)


def plot_cost_vs_complexity(plt, analysis, figures):
    rows_ = [r for r in rows(analysis / 'per_dataset_methods.csv') if r['method'] == 'parsimony_three_fit']
    fig, ax = plt.subplots(figsize=(5.8, 4.0), layout='constrained')
    for corpus in sorted({r['corpus'] for r in rows_}):
        sub = [r for r in rows_ if r['corpus'] == corpus]
        ax.scatter(
            [_f(r.get('training_seconds_search')) for r in sub],
            [_f(r.get('parameter_count')) for r in sub],
            s=18, alpha=0.5, label=corpus_label(corpus),
        )
    ax.set_xlabel('Search cost (portfolio training seconds)')
    ax.set_ylabel('Selected model parameters')
    ax.set_yscale('log')
    ax.legend(frameon=False)
    ax.set_title('Search cost versus final model complexity')
    save(fig, figures / 'cost_vs_complexity')
    plt.close(fig)


def plot_selection_freq(plt, analysis, figures):
    rows_ = [r for r in rows(analysis / 'selection_frequencies.csv') if r['method'] == 'parsimony_three_fit']
    fig, ax = plt.subplots(figsize=(7.2, 4.2), layout='constrained')
    arches = sorted({r['architecture_id'] for r in rows_})
    corpora = sorted({r['corpus'] for r in rows_})
    x = np.arange(len(arches))
    w = 0.8 / max(len(corpora), 1)
    for i, corpus in enumerate(corpora):
        heights = []
        for a in arches:
            hit = next((float(r['fraction']) for r in rows_ if r['corpus'] == corpus and r['architecture_id'] == a), 0.0)
            heights.append(100 * hit)
        ax.bar(x + i * w, heights, w, label=corpus_label(corpus))
    ax.set_xticks(x + w * (len(corpora) - 1) / 2, arches, rotation=30, ha='right')
    ax.set_ylabel('Selection frequency (%)')
    ax.set_title('Architecture selection frequencies (three-fit, 2%)')
    ax.legend(frameon=False)
    save(fig, figures / 'selection_frequencies')
    plt.close(fig)


def plot_seed_stability(plt, analysis, figures):
    rows_ = rows(analysis / 'seed_stability.csv')
    fig, ax = plt.subplots(figsize=(6.0, 3.8), layout='constrained')
    for corpus in sorted({r['corpus'] for r in rows_}):
        sub = [r for r in rows_ if r['corpus'] == corpus and r['method'] == 'parsimony_three_fit']
        if not sub:
            continue
        rate = np.mean([float(r['seed_agreement']) for r in sub])
        ax.bar(corpus_label(corpus), 100 * rate)
    ax.set_ylabel('Exact seed agreement (%)')
    ax.set_title('Seed stability of three-fit selections')
    save(fig, figures / 'seed_stability')
    plt.close(fig)


def plot_18_vs_31(plt, analysis, figures):
    rows_ = [r for r in rows(analysis / 'method_summary.csv') if r['method'] == 'parsimony_three_fit' and r['corpus'] in {'primary', 'primary_wide'}]
    fig, ax = plt.subplots(figsize=(5.5, 3.8), layout='constrained')
    for r in rows_:
        ax.errorbar(
            [corpus_label(r['corpus'])],
            [100 * (_f(r.get('relative_param_saving_mean')) or 0)],
            yerr=[[100 * ((_f(r.get('relative_param_saving_mean')) or 0) - (_f(r.get('relative_param_saving_lo')) or 0))],
                  [100 * ((_f(r.get('relative_param_saving_hi')) or 0) - (_f(r.get('relative_param_saving_mean')) or 0))]],
            fmt='o', capsize=4, label=r['corpus'],
        )
    ax.set_ylabel('Mean relative parameter savings (%)')
    ax.set_title('18 versus 31 architecture spaces (TALENT holdout)')
    save(fig, figures / 'space_18_vs_31')
    plt.close(fig)


def plot_talent_vs_external(plt, analysis, figures):
    rows_ = [r for r in rows(analysis / 'method_summary.csv') if r['method'] == 'parsimony_three_fit']
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8), layout='constrained')
    for ax, key, ylab in zip(
        axes,
        ('relative_param_saving_mean', 'rel_test_delta_vs_default_mean'),
        ('Mean param savings (%)', 'Mean rel. test Δ vs default (%)'),
    ):
        for r in rows_:
            v = _f(r.get(key))
            if v is None:
                continue
            ax.bar(corpus_label(r['corpus']), 100 * v)
        ax.tick_params(axis='x', rotation=20)
        ax.set_ylabel(ylab)
    fig.suptitle('TALENT versus OpenML external (frozen 2% three-fit)')
    save(fig, figures / 'talent_vs_external')
    plt.close(fig)


def plot_fixed_random_nn(plt, analysis, figures):
    fig, ax = plt.subplots(figsize=(7.0, 4.2), layout='constrained')
    method_rows = [r for r in rows(analysis / 'method_summary.csv') if r['corpus'] == 'primary' and r['method'] in {
        'fixed_default', 'parsimony_three_fit', 'random_three_fit', 'exhaustive_oracle'
    }]
    nn_path = analysis / 'historical_nn_summary.csv'
    nn_rows = []
    if nn_path.exists():
        nn_rows = [r for r in rows(nn_path) if r['corpus'] == 'primary' and int(float(r['budget'])) == 3 and r['method'] in {
            'rich_neural', 'hybrid_residual', 'portfolio', 'global_rank'
        }]
    labels, vals = [], []
    for r in method_rows:
        v = _f(r.get('test_nrmse_mean'))
        if v is None:
            continue
        labels.append(r['method'])
        vals.append(v)
    for r in nn_rows:
        v = _f(r.get('test_nrmse_mean'))
        if v is None:
            continue
        labels.append(f"hist:{r['method']}")
        vals.append(v)
    ax.barh(labels[::-1], vals[::-1])
    ax.set_xlabel('Mean test NRMSE (TALENT Non-Wide holdout)')
    ax.set_title('Fixed vs random vs historical learned selectors')
    save(fig, figures / 'fixed_random_historical')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--analysis', type=Path, default=Path('paper/analysis'))
    p.add_argument('--figures', type=Path, default=Path('paper/figures'))
    a = p.parse_args()
    if not (a.analysis / 'method_summary.csv').exists():
        raise SystemExit('run scripts/analyze_parsimony.py first')
    plt = setup_style()
    a.figures.mkdir(parents=True, exist_ok=True)
    plot_savings_vs_tolerance(plt, a.analysis, a.figures)
    plot_three_vs_oracle(plt, a.analysis, a.figures)
    plot_params_vs_error(plt, a.analysis, a.figures)
    plot_test_deltas(plt, a.analysis, a.figures)
    plot_saving_distributions(plt, a.analysis, a.figures)
    plot_cost_vs_complexity(plt, a.analysis, a.figures)
    plot_selection_freq(plt, a.analysis, a.figures)
    plot_seed_stability(plt, a.analysis, a.figures)
    plot_18_vs_31(plt, a.analysis, a.figures)
    plot_talent_vs_external(plt, a.analysis, a.figures)
    plot_fixed_random_nn(plt, a.analysis, a.figures)
    print(f'wrote figures under {a.figures}')


if __name__ == '__main__':
    main()
