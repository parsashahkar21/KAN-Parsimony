"""Shared constants and helpers for the architectural-parsimony paper pipeline.

Historical NN recommenders stay in kanstudy.meta / primary*/frozen.json.
This module only implements the frozen three-fit parsimony policy.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kanstudy.common import nparams, parse_arch, read, rows, seed_for

DEFAULT_ARCH = 'w32x16-g5'
SMALL_FIXED = 'w16x8-g5'
PORTFOLIO = (DEFAULT_ARCH, 'w16x8-g8', 'w8-g5')
QUICK_ARCHS = (DEFAULT_ARCH, 'w16x8-g8', 'w8-g5', SMALL_FIXED)
TOLERANCES = (0.0, 0.005, 0.01, 0.02, 0.05, 0.10)
PRIMARY_TOLERANCE = 0.02
SEEDS = (17, 43)
WIDE31 = [
    'w8-g3', 'w8-g5', 'w8-g8',
    'w16-g3', 'w16-g5', 'w16-g8',
    'w32-g3', 'w32-g5', 'w32-g8',
    'w16x8-g3', 'w16x8-g5', 'w16x8-g8', 'w16x8-g12',
    'w32x16-g3', 'w32x16-g5', 'w32x16-g8', 'w32x16-g12',
    'w32x32-g3', 'w32x32-g5', 'w32x32-g8', 'w32x32-g12',
    'w64-g8', 'w64-g12',
    'w64x32-g8', 'w64x32-g12',
    'w64x64-g8', 'w64x64-g12',
    'w32x16x8-g8', 'w32x16x8-g12',
    'w64x32x16-g8', 'w64x32x16-g12',
]
ALL18 = [
    'w8-g3', 'w8-g5', 'w8-g8',
    'w16-g3', 'w16-g5', 'w16-g8',
    'w32-g3', 'w32-g5', 'w32-g8',
    'w16x8-g3', 'w16x8-g5', 'w16x8-g8',
    'w32x16-g3', 'w32x16-g5', 'w32x16-g8',
    'w32x32-g3', 'w32x32-g5', 'w32x32-g8',
]


def frozen_policy(tolerance=PRIMARY_TOLERANCE):
    return dict(
        policy_kind='parsimony',
        selector_version='parsimony-v1',
        global_default=DEFAULT_ARCH,
        small_fixed_baseline=SMALL_FIXED,
        fixed_portfolio=list(PORTFOLIO),
        tolerance=float(tolerance),
        headline='parsimony_three_fit',
        note='Frozen before external inspection. Do not retune on OpenML-CTR23.',
    )


def param_count(dim, aid):
    return int(nparams(int(dim), aid))


def arch_depth_width_grid(aid):
    widths, grid = parse_arch(aid)
    return dict(depth=len(widths), width0=widths[0], widths=list(widths), grid=grid)


def select_parsimonious(val_by_arch, dim, portfolio=PORTFOLIO, default=DEFAULT_ARCH, tolerance=PRIMARY_TOLERANCE):
    """Pick the smallest (by params) portfolio member within (1+tol) of default val NRMSE."""
    if default not in val_by_arch or not np.isfinite(val_by_arch[default]):
        return None
    base = float(val_by_arch[default])
    limit = base * (1.0 + float(tolerance))
    eligible = []
    for aid in portfolio:
        v = val_by_arch.get(aid)
        if v is None or not np.isfinite(v):
            continue
        if float(v) <= limit:
            eligible.append((param_count(dim, aid), aid, float(v)))
    if not eligible:
        return default
    eligible.sort(key=lambda t: (t[0], t[2], t[1]))
    return eligible[0][1]


def select_exhaustive_oracle(val_by_arch, dim, default=DEFAULT_ARCH, tolerance=PRIMARY_TOLERANCE, space=None):
    if default not in val_by_arch or not np.isfinite(val_by_arch[default]):
        return None
    base = float(val_by_arch[default])
    limit = base * (1.0 + float(tolerance))
    space = space or sorted(val_by_arch)
    eligible = []
    for aid in space:
        v = val_by_arch.get(aid)
        if v is None or not np.isfinite(v):
            continue
        if float(v) <= limit:
            eligible.append((param_count(dim, aid), aid, float(v)))
    if not eligible:
        return default
    eligible.sort(key=lambda t: (t[0], t[2], t[1]))
    return eligible[0][1]


def accuracy_oracle(val_by_arch):
    ok = [(float(v), a) for a, v in val_by_arch.items() if v is not None and np.isfinite(v)]
    if not ok:
        return None
    ok.sort()
    return ok[0][1]


def bootstrap_ci(values, seed, n_boot=4000, alpha=0.05):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return dict(n=0, mean=None, median=None, lo=None, hi=None)
    rng = np.random.default_rng(seed)
    boots = rng.choice(values, (n_boot, len(values)), replace=True).mean(1)
    return dict(
        n=int(len(values)),
        mean=float(values.mean()),
        median=float(np.median(values)),
        lo=float(np.quantile(boots, alpha / 2)),
        hi=float(np.quantile(boots, 1 - alpha / 2)),
    )


def load_run_matrix(root, dataset_ids, architectures, seeds=SEEDS):
    """Return {(ds, seed): {aid: run_dict}} for completed ok runs with val_nrmse."""
    root = Path(root)
    out = {}
    for ds in dataset_ids:
        for seed in seeds:
            cell = {}
            for aid in architectures:
                path = root / 'runs' / ds / aid / str(seed) / 'run.json'
                if not path.exists():
                    continue
                r = read(path)
                if r.get('status') != 'ok' or r.get('val_nrmse') is None:
                    continue
                if (root / 'runs' / ds / aid / str(seed) / 'test.json').exists():
                    r = {**r, **{k: v for k, v in read(path.with_name('test.json')).items() if k.startswith('test_')}}
                cell[aid] = r
            out[ds, int(seed)] = cell
    return out


def prepared_dim(root, ds):
    return int(read(Path(root) / 'prepared' / ds / 'prep.json')['encoder']['dim'])


def relative_param_saving(default_params, selected_params):
    if default_params <= 0:
        return None
    return float(1.0 - selected_params / default_params)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def corpus_label(name):
    return {
        'primary': 'TALENT Non-Wide (18)',
        'primary_wide': 'TALENT Wide (31)',
        'external_ctr23': 'OpenML External (CTR23)',
    }.get(name, name)
