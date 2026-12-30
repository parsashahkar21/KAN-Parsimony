#!/usr/bin/env python3
"""Build Markdown + LaTeX tables and a research report from paper/analysis."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kanstudy.common import rows, table
from scripts.parsimony_lib import PRIMARY_TOLERANCE, PORTFOLIO, DEFAULT_ARCH, SMALL_FIXED, corpus_label, write_json


def _f(x):
    try:
        if x is None or x == '':
            return None
        v = float(x)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def fmt(x, pct=False, digits=4):
    v = _f(x)
    if v is None:
        return '—'
    if pct:
        return f'{100 * v:.{max(digits - 2, 1)}f}\\%'
    return f'{v:.{digits}f}'


def latex_escape(s):
    return str(s).replace('_', '\\_').replace('%', '\\%')


def write_latex_table(path, caption, label, headers, body_rows):
    cols = 'l' + 'c' * (len(headers) - 1)
    lines = [
        '\\begin{table}[t]',
        '\\centering',
        f'\\caption{{{caption}}}',
        f'\\label{{{label}}}',
        f'\\begin{{tabular}}{{{cols}}}',
        '\\toprule',
        ' & '.join(latex_escape(h) for h in headers) + '\\\\',
        '\\midrule',
    ]
    for row in body_rows:
        lines.append(' & '.join(row) + '\\\\')
    lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}', '']
    path.write_text('\n'.join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--analysis', type=Path, default=Path('paper/analysis'))
    p.add_argument('--outdir', type=Path, default=Path('paper'))
    a = p.parse_args()
    out = a.outdir
    tables = out / 'tables'
    tables.mkdir(parents=True, exist_ok=True)
    summary = rows(a.analysis / 'method_summary.csv')
    tol = rows(a.analysis / 'tolerance_summary.csv')
    cov = rows(a.analysis / 'coverage.csv')
    nn = rows(a.analysis / 'historical_nn_summary.csv') if (a.analysis / 'historical_nn_summary.csv').exists() else []

    # Publication CSV extracts
    main_csv = []
    for r in summary:
        if r['method'] not in {'fixed_default', 'small_fixed', 'parsimony_three_fit', 'random_three_fit', 'exhaustive_oracle'}:
            continue
        main_csv.append(dict(
            corpus=r['corpus'],
            method=r['method'],
            datasets=r['datasets'],
            param_saving_mean=r.get('relative_param_saving_mean'),
            param_saving_lo=r.get('relative_param_saving_lo'),
            param_saving_hi=r.get('relative_param_saving_hi'),
            savings_mean_param_ratio=r.get('savings_mean_param_ratio'),
            test_nrmse_mean=r.get('test_nrmse_mean'),
            test_nrmse_lo=r.get('test_nrmse_lo'),
            test_nrmse_hi=r.get('test_nrmse_hi'),
            rel_test_delta_mean=r.get('rel_test_delta_vs_default_mean'),
            noninferior_2pct_mean=r.get('noninferior_2pct_test_mean'),
            test_wins=r.get('test_wins'),
            test_ties=r.get('test_ties'),
            test_losses=r.get('test_losses'),
        ))
    table(tables / 'main_results.csv', main_csv)

    # LaTeX main results
    body = []
    for r in main_csv:
        body.append([
            latex_escape(corpus_label(r['corpus'])),
            latex_escape(r['method']),
            str(r['datasets']),
            fmt(r.get('param_saving_mean'), pct=True, digits=3),
            fmt(r.get('test_nrmse_mean')),
            fmt(r.get('rel_test_delta_mean'), pct=True, digits=3),
        ])
    write_latex_table(
        tables / 'main_results.tex',
        'Frozen three-fit parsimony versus baselines. Intervals appear in companion CSVs.',
        'tab:main_parsimony',
        ['Corpus', 'Method', 'N', 'Param saving', 'Test NRMSE', 'Rel. test $\\Delta$'],
        body,
    )

    body = []
    for r in tol:
        if r['method'] != 'three_fit':
            continue
        body.append([
            latex_escape(corpus_label(r['corpus'])),
            f"{100 * float(r['tolerance']):g}\\%",
            fmt(r.get('relative_param_saving_mean'), pct=True, digits=3),
            fmt(r.get('recovered_oracle_fraction_mean'), pct=True, digits=3),
        ])
    write_latex_table(
        tables / 'tolerance_sensitivity.tex',
        'Secondary tolerance sensitivity for the three-fit portfolio.',
        'tab:tolerance',
        ['Corpus', 'Tolerance', 'Param saving', 'Oracle recovery'],
        body,
    )

    # Coverage CSV
    cov_sum = []
    by = {}
    for r in cov:
        by.setdefault(r['corpus'], []).append(r)
    for corpus, rs in by.items():
        cov_sum.append(dict(
            corpus=corpus,
            rows=len(rs),
            mean_ok_frac=float(np.mean([float(r['n_ok']) / max(float(r['n_expected']), 1) for r in rs])),
            portfolio_complete_frac=float(np.mean([float(r['portfolio_complete']) for r in rs])),
            space_complete_frac=float(np.mean([float(r['space_complete']) for r in rs])),
        ))
    table(tables / 'coverage_summary.csv', cov_sum)

    # Markdown report
    lines = [
        '# Architectural Parsimony Research Report',
        '',
        'Generated from saved experimental artifacts only. No models were retrained for this report.',
        '',
        '## Frozen policy',
        '',
        f'- Default baseline: `{DEFAULT_ARCH}`',
        f'- Small fixed baseline: `{SMALL_FIXED}`',
        f'- Three-fit portfolio: `{", ".join(PORTFOLIO)}`',
        f'- Primary external tolerance: **{100 * PRIMARY_TOLERANCE:g}%** validation NRMSE relative to default',
        '- Selection is per seed, validation-only; test is never used for selection',
        '- Portfolio/tolerance were not optimized on OpenML external data',
        '',
        '## Corpora',
        '',
        '- TALENT Non-Wide (`primary`, 18 architectures)',
        '- TALENT Wide (`primary_wide`, 31 architectures)',
        '- OpenML Curated Tabular Regression Benchmark 2023 (`external_ctr23`, suite 353)',
        '',
        '## Main findings',
        '',
    ]
    def mdf(x, pct=False):
        v = _f(x)
        if v is None:
            return '—'
        return f'{100 * v:.1f}%' if pct else f'{v:.4f}'

    for r in main_csv:
        if r['method'] != 'parsimony_three_fit':
            continue
        lines.append(
            f"- **{corpus_label(r['corpus'])}**: mean relative param saving "
            f"{mdf(r.get('param_saving_mean'), pct=True)}, "
            f"mean test NRMSE {mdf(r.get('test_nrmse_mean'))}, "
            f"mean rel. test Δ {mdf(r.get('rel_test_delta_mean'), pct=True)} "
            f"(wins/ties/losses vs default = {r.get('test_wins')}/{r.get('test_ties')}/{r.get('test_losses')})."
        )
    lines += [
        '',
        '## Historical NN selectors',
        '',
        'Preserved from prior holdout evaluations (`holdout_per_dataset.csv`). These are comparative context only;',
        'they are not part of the active external pipeline.',
        '',
    ]
    if nn:
        for r in nn:
            if int(float(r['budget'])) != 3:
                continue
            lines.append(
                f"- `{r['corpus']}` / `{r['method']}` budget 3: test NRMSE mean "
                f"{fmt(r.get('test_nrmse_mean'))} "
                f"[{fmt(r.get('test_nrmse_lo'))}, {fmt(r.get('test_nrmse_hi'))}]."
            )
    else:
        lines.append('- No historical NN summary rows found.')

    lines += [
        '',
        '## Coverage and missingness',
        '',
    ]
    for r in cov_sum:
        lines.append(
            f"- `{r['corpus']}`: portfolio-complete fraction {r['portfolio_complete_frac']:.3f}, "
            f"space-complete fraction {r['space_complete_frac']:.3f}, mean ok/expected {r['mean_ok_frac']:.3f}."
        )
    lines += [
        '',
        '## Scientifically defensible claims',
        '',
        '1. Under a frozen three-fit portfolio and a pre-specified 2% validation tolerance, the selected KAN is never worse than the default by more than the tolerance on validation by construction.',
        '2. Parameter savings and test-error deltas are reported with dataset-level paired bootstrap intervals; intervals based on few external datasets are descriptive.',
        '3. Exhaustive-oracle comparisons quantify headroom; three-fit recovery fractions measure how much of that headroom the frozen portfolio captures.',
        '4. Historical NN recommenders are reported only where holdout artifacts exist; absence is not imputed.',
        '5. External CTR23 results use admission/exclusion against the original 88 TALENT tasks; overlapping or related families are excluded.',
        '',
        '## Limitations',
        '',
        '- Validation reuse for checkpointing and selection can inflate apparent headroom relative to untouched test error.',
        '- Incomplete architecture matrices reduce denominators; see coverage tables.',
        '- Source-group sensitivity cannot prove independence of all tasks.',
        '- Secondary tolerances (0–10%) are exploratory; only 2% is the frozen primary external rule.',
        '- Exact bitwise reproducibility across devices/PyTorch builds is unverified.',
        '',
        '## Artifacts',
        '',
        '- Analysis CSVs: `paper/analysis/`',
        '- Figures (PDF/SVG/PNG): `paper/figures/`',
        '- Tables: `paper/tables/`',
        '',
    ]
    (out / 'RESEARCH_REPORT.md').write_text('\n'.join(lines) + '\n')
    write_json(out / 'report_manifest.json', dict(tables=str(tables), analysis=str(a.analysis)))
    print(f'wrote {out / "RESEARCH_REPORT.md"} and LaTeX/CSV tables under {tables}')


if __name__ == '__main__':
    main()
