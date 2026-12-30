"""CV uses dataset source groups. Held datasets never enter model fitting.

Absolute log-NRMSE regression is a weak target when architecture gaps are small.
The upgraded selectors therefore (1) predict residual validation error versus the
development-chosen global default, (2) fall back to that default unless the
predicted gain clears a CV-tuned threshold, and (3) gate residual ranking with a
classifier that fires only when a meaningful gap is predicted.
"""
import time
import warnings
import numpy as np
import joblib
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import SPACE, candidates, checksum, config, digest, nparams, output, parse_arch, ranks, read, rows, state, table
from .data import SIMPLE
from .train import verify_protocol

IDS = list(SPACE)  # default 18-way space; studies may override via config/bundle

# Pointwise absolute-error baselines (kept for ablation).
GRID = {
    'ridge': [1.0, 100.0],
    'trees': [2, 8],
    'neural': [((32, 16), 0.01, 100), ((64, 32), 0.1, 200)],
}
# Multitarget residual boosters: predict Y_arch - Y_default.
RESIDUAL_GRID = [
    dict(max_depth=2, learning_rate=0.05, max_iter=200),
    dict(max_depth=3, learning_rate=0.05, max_iter=300),
    dict(max_depth=3, learning_rate=0.1, max_iter=200),
]
LEARNED_KEYS = [
    'rich_neural',
    'simple_neural',
    'rich_ridge',
    'rich_trees',
    'rich_residual',
    'hybrid_residual',
    'gated_residual',
    'cost_aware',
]


def architecture(d, aid):
    widths, g = parse_arch(aid)
    return [
        len(widths),
        widths[0] if len(widths) > 0 else 0,
        widths[1] if len(widths) > 1 else 0,
        widths[2] if len(widths) > 2 else 0,
        int(len(widths) > 1),
        int(len(widths) > 2),
        g,
        np.log1p(nparams(d, aid)),
    ]


def design(feat, d, mode, kind, ids=None):
    ids = list(SPACE if ids is None else ids)
    f = np.array(feat[:len(SIMPLE)] if mode == 'simple' else feat)
    v = []
    for aid in ids:
        a = np.array(architecture(d, aid))
        # Explicit interactions allow a linear model to change its rankings across datasets.
        interaction = np.outer(f, a).ravel() if kind == 'ridge' else np.empty(0)
        v.append(np.r_[f, a, interaction])
    return np.array(v)


def folds(groups, k):
    unique = len(set(groups))
    if unique < 2:
        raise ValueError('too few complete independent development groups for CV')
    return list(GroupKFold(n_splits=min(k, unique)).split(np.arange(len(groups)), groups=groups))


def estimator(kind, setting):
    if kind == 'ridge':
        m = Ridge(alpha=setting)
    elif kind == 'trees':
        m = ExtraTreesRegressor(
            n_estimators=96,
            min_samples_leaf=setting,
            max_features=1.0,
            random_state=731,
            n_jobs=1,
        )
    else:
        size, alpha, epochs = setting
        m = MLPRegressor(
            hidden_layer_sizes=size,
            alpha=alpha,
            max_iter=epochs,
            early_stopping=False,
            random_state=731,
            n_iter_no_change=epochs + 1,
            batch_size='auto',
            learning_rate_init=0.001,
        )
    return make_pipeline(StandardScaler(), m)


def residual_estimator(setting):
    return MultiOutputRegressor(
        HistGradientBoostingRegressor(
            max_depth=setting['max_depth'],
            learning_rate=setting['learning_rate'],
            max_iter=setting['max_iter'],
            random_state=731,
        )
    )


def regret_of_order(Y, order):
    pick = Y[np.arange(len(Y)), order]
    return pick - Y.min(1)


def residual_order_from_pred(pred):
    return np.argsort(pred, kind='stable')


def hybrid_order_from_pred(pred, default_index, tau):
    best = int(np.argmin(pred))
    ranked = residual_order_from_pred(pred).tolist()
    if best != default_index and (-pred[best]) > tau:
        return [best] + [j for j in ranked if j != best]
    return [default_index] + [j for j in ranked if j != default_index]


def gated_order_from_pred(pred, default_index, gate_on):
    if not gate_on:
        return [default_index] + [j for j in range(len(pred)) if j != default_index]
    return residual_order_from_pred(pred).tolist()


def choose_tau(oof_resid, Y, default_index):
    """Pick the smallest-regret fallback threshold on out-of-fold residual scores."""
    best_tau, best = 0.0, float('inf')
    for tau in np.linspace(0.0, 0.05, 21):
        order = np.array([
            hybrid_order_from_pred(oof_resid[i], default_index, float(tau))[0]
            for i in range(len(Y))
        ])
        reg = float(regret_of_order(Y, order).mean())
        if reg < best - 1e-15 or (abs(reg - best) <= 1e-15 and tau > best_tau):
            best, best_tau = reg, float(tau)
    return best_tau, best


def validation_matrix(root, part, require_all=True, arch_ids=None):
    split_ids = read(root / 'meta_split.json')[part]
    seeds = config(root)['seeds']
    arch_ids = list(candidates(root) if arch_ids is None else arch_ids)
    matrices = {}
    bad = {}
    for ds in split_ids:
        v = np.full((len(seeds), len(arch_ids)), np.nan)
        for j, aid in enumerate(arch_ids):
            for i, s in enumerate(seeds):
                p = root / 'runs' / ds / aid / str(s) / 'run.json'
                if not p.exists() or read(p)['status'] == 'running':
                    if require_all:
                        raise ValueError(f'{part} sweep unfinished: {ds}/{aid}/{s}')
                    continue
                r = read(p)
                if r['status'] == 'ok':
                    v[i, j] = r['val_nrmse']
        matrices[ds] = v
        if not np.isfinite(v).all():
            bad[ds] = int(np.isnan(v).sum())
    return (matrices, bad, arch_ids)


def fit_models(root):
    verify_protocol(root)
    if (root / 'frozen.json').exists():
        load_models(root)
        print('Selectors already frozen.')
        return
    matrices, bad, arch_ids = validation_matrix(root, 'development')
    names = [d for d in matrices if d not in bad]
    split = read(root / 'meta_split.json')
    cfg = config(root)
    parts = folds([split['groups'][d] for d in names], cfg['cv_folds'])
    Y = np.array([matrices[d].mean(0) for d in names])
    y = np.log(np.maximum(Y, 1e-12))
    train_meta = [read(root / 'prepared' / d / 'prep.json') for d in names]
    F = np.array([m['features'] for m in train_meta])
    dims = [m['encoder']['dim'] for m in train_meta]
    report = []
    models = {}
    chosen = {}
    n_arch = len(arch_ids)

    # --- absolute pointwise baselines (ridge / trees / MLP) ---
    for mode, kind in [('rich', 'ridge'), ('rich', 'trees'), ('rich', 'neural'), ('simple', 'neural')]:
        X = np.array([design(f, d, mode, kind, arch_ids) for f, d in zip(F, dims)])
        key = mode + '_' + kind
        trials = []
        for setting in GRID[kind]:
            oof = np.empty_like(Y)
            for tr, va in parts:
                m = estimator(kind, setting)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', ConvergenceWarning)
                    m.fit(np.concatenate(X[tr]), y[tr].ravel())
                oof[va] = m.predict(np.concatenate(X[va])).reshape(len(va), -1)
            pred = np.argsort(oof, axis=1, kind='stable')
            gap = Y[np.arange(len(Y)), pred[:, 0]] - Y.min(1)
            top3 = np.take_along_axis(Y, pred[:, :3], axis=1).min(1) - Y.min(1)
            row = dict(
                model=key,
                setting=str(setting),
                cv_mean_regret=float(gap.mean()),
                cv_mean_top3_regret=float(top3.mean()),
                cv_log_error_q90=float(np.quantile(np.abs(oof - y), 0.9)),
            )
            report.append(row)
            trials.append((row['cv_mean_regret'], setting, row))
        _, setting, row = min(trials, key=lambda item: item[0])
        chosen[key] = row
        m = estimator(kind, setting)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', ConvergenceWarning)
            m.fit(np.concatenate(X), y.ravel())
        models[key] = m

    # Global default from mean development rank (parameter-count tie-break).
    avg_rank = np.mean([ranks(v) for v in Y], axis=0)
    avg_params = np.mean([[nparams(d, a) for a in arch_ids] for d in dims], axis=0)
    order = sorted(range(n_arch), key=lambda i: (avg_rank[i], avg_params[i], arch_ids[i]))
    default_index = order[0]
    resid = Y - Y[:, [default_index]]

    # --- multitarget residual booster ---
    residual_trials = []
    best_oof = None
    for setting in RESIDUAL_GRID:
        oof = np.empty_like(Y)
        for tr, va in parts:
            m = residual_estimator(setting)
            m.fit(F[tr], resid[tr])
            oof[va] = m.predict(F[va])
        top = residual_order_from_pred(oof)
        gap = regret_of_order(Y, top[:, 0])
        top3 = np.take_along_axis(Y, top[:, :3], axis=1).min(1) - Y.min(1)
        row = dict(
            model='rich_residual',
            setting=str(setting),
            cv_mean_regret=float(gap.mean()),
            cv_mean_top3_regret=float(top3.mean()),
            cv_log_error_q90=float(np.quantile(np.abs(oof - resid), 0.9)),
        )
        report.append(row)
        residual_trials.append((row['cv_mean_regret'], setting, row, oof))
    _, setting, row, best_oof = min(residual_trials, key=lambda item: item[0])
    chosen['rich_residual'] = row
    residual_model = residual_estimator(setting)
    residual_model.fit(F, resid)
    models['rich_residual'] = residual_model

    # Hybrid fallback threshold from the same OOF residual scores.
    hybrid_tau, hybrid_regret = choose_tau(best_oof, Y, default_index)
    hybrid_top3 = np.array([
        hybrid_order_from_pred(best_oof[i], default_index, hybrid_tau)[:3]
        for i in range(len(Y))
    ])
    chosen['hybrid_residual'] = dict(
        model='hybrid_residual',
        setting=f'tau={hybrid_tau:.4f}|{setting}',
        cv_mean_regret=float(hybrid_regret),
        cv_mean_top3_regret=float((np.take_along_axis(Y, hybrid_top3, axis=1).min(1) - Y.min(1)).mean()),
        cv_log_error_q90=chosen['rich_residual']['cv_log_error_q90'],
        hybrid_tau=hybrid_tau,
    )
    report.append({k: chosen['hybrid_residual'][k] for k in (
        'model', 'setting', 'cv_mean_regret', 'cv_mean_top3_regret', 'cv_log_error_q90',
    )})

    # Gate: only trust residual ranking when a >1% absolute gap over default is likely.
    gap_label = (Y[:, default_index] - Y.min(1) > 0.01).astype(int)
    gate_oof = np.zeros(len(Y), dtype=int)
    for tr, va in parts:
        clf = ExtraTreesClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=731,
            n_jobs=1,
        )
        # Degenerate folds with a single class: fall back to default.
        if len(np.unique(gap_label[tr])) < 2:
            gate_oof[va] = 0
            continue
        clf.fit(F[tr], gap_label[tr])
        gate_oof[va] = clf.predict(F[va])
    gated_pick = np.array([
        gated_order_from_pred(best_oof[i], default_index, bool(gate_oof[i]))[0]
        for i in range(len(Y))
    ])
    gated_top3 = np.array([
        gated_order_from_pred(best_oof[i], default_index, bool(gate_oof[i]))[:3]
        for i in range(len(Y))
    ])
    chosen['gated_residual'] = dict(
        model='gated_residual',
        setting='gap>0.01|ExtraTrees+HGBR',
        cv_mean_regret=float(regret_of_order(Y, gated_pick).mean()),
        cv_mean_top3_regret=float((np.take_along_axis(Y, gated_top3, axis=1).min(1) - Y.min(1)).mean()),
        cv_log_error_q90=chosen['rich_residual']['cv_log_error_q90'],
        gate_positive_rate=float(gap_label.mean()),
    )
    report.append({k: chosen['gated_residual'][k] for k in (
        'model', 'setting', 'cv_mean_regret', 'cv_mean_top3_regret', 'cv_log_error_q90',
    )})
    gate_clf = ExtraTreesClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=731,
        n_jobs=1,
    )
    if len(np.unique(gap_label)) < 2:
        gate_clf = None
    else:
        gate_clf.fit(F, gap_label)
    models['gate_classifier'] = gate_clf

    simple = min(['rich_ridge', 'rich_trees'], key=lambda k: chosen[k]['cv_mean_regret'])
    # Forward selection optimizes mean best-in-portfolio validation NRMSE on dev only.
    portfolio = []
    for _ in range(3):
        pool = [i for i in range(n_arch) if i not in portfolio]
        portfolio.append(min(
            pool,
            key=lambda i: (Y[:, portfolio + [i]].min(1).mean(), avg_params[i], arch_ids[i]),
        ))

    # Cost-aware ranking: among near-best residuals, prefer fewer parameters.
    cost = np.log1p(avg_params)
    cost = (cost - cost.min()) / max(cost.max() - cost.min(), 1e-12)
    cost_oof = best_oof + 0.05 * cost
    cost_pick = cost_oof.argmin(1)
    chosen['cost_aware'] = dict(
        model='cost_aware',
        setting='residual+0.05*norm_log_params',
        cv_mean_regret=float(regret_of_order(Y, cost_pick).mean()),
        cv_mean_top3_regret=float((np.take_along_axis(Y, residual_order_from_pred(cost_oof)[:, :3], axis=1).min(1) - Y.min(1)).mean()),
        cv_log_error_q90=chosen['rich_residual']['cv_log_error_q90'],
    )
    report.append({k: chosen['cost_aware'][k] for k in (
        'model', 'setting', 'cv_mean_regret', 'cv_mean_top3_regret', 'cv_log_error_q90',
    )})

    scaler = StandardScaler().fit(F)
    # Proposed policy: residual scores with a CV-tuned fallback to the global default.
    # Absolute pointwise models remain as ablations even if their CV regret looks lower.
    headline = 'hybrid_residual'
    bundle = dict(
        models=models,
        simple=simple,
        chosen=chosen,
        defaults=order,
        default_index=default_index,
        hybrid_tau=hybrid_tau,
        headline=headline,
        portfolio=portfolio,
        arch_ids=arch_ids,
        mean_log_params=cost,
        scaler=scaler,
        dev_features=scaler.transform(F),
        dev_ranks=np.argsort(Y, axis=1, kind='stable'),
        names=names,
        trained_profile=cfg['profile'],
        selector_version='residual-hybrid-v2-wide',
    )
    with output(root / 'selectors.joblib') as p:
        joblib.dump(bundle, p)
    table(root / 'development_cv.csv', report)
    state(
        root,
        'frozen.json',
        dict(
            selector_sha256=checksum(root / 'selectors.joblib'),
            protocol_hash=digest(read(root / 'protocol.json')),
            split_hash=digest(split),
            complete_development=names,
            incomplete_excluded=bad,
            stronger_simple=simple,
            chosen=chosen,
            headline=headline,
            hybrid_tau=hybrid_tau,
            global_default=arch_ids[order[0]],
            fixed_portfolio=[arch_ids[i] for i in portfolio],
            architectures=arch_ids,
            random_seed=cfg['random_seed'],
            random_draws=cfg['random_draws'],
            selector_version='residual-hybrid-v2-wide',
            folds=[dict(train=[names[i] for i in tr], validation=[names[i] for i in va]) for tr, va in parts],
        ),
    )


def load_models(root):
    verify_protocol(root)
    f = read(root / 'frozen.json')
    if checksum(root / 'selectors.joblib') != f['selector_sha256'] or digest(read(root / 'meta_split.json')) != f['split_hash'] or digest(read(root / 'protocol.json')) != f['protocol_hash']:
        raise ValueError('frozen study signature changed')
    # Load only artifacts created by your own study.
    return joblib.load(root / 'selectors.joblib')


def bundle_ids(bundle):
    return list(bundle.get('arch_ids') or IDS)


def model_order(bundle, feat, d, key):
    ids = bundle_ids(bundle)
    if key == 'rich_residual':
        pred = bundle['models']['rich_residual'].predict([feat])[0]
        return (residual_order_from_pred(pred).tolist(), pred)
    if key == 'hybrid_residual':
        pred = bundle['models']['rich_residual'].predict([feat])[0]
        return (
            hybrid_order_from_pred(pred, bundle['default_index'], bundle['hybrid_tau']),
            pred,
        )
    if key == 'gated_residual':
        pred = bundle['models']['rich_residual'].predict([feat])[0]
        clf = bundle['models']['gate_classifier']
        gate_on = bool(clf.predict([feat])[0]) if clf is not None else False
        return (gated_order_from_pred(pred, bundle['default_index'], gate_on), pred)
    if key == 'cost_aware':
        pred = bundle['models']['rich_residual'].predict([feat])[0]
        cost = np.asarray(bundle.get('mean_log_params', np.zeros(len(pred))), float)
        score = pred + 0.05 * cost
        return (residual_order_from_pred(score).tolist(), score)
    mode, kind = key.split('_', 1)
    pred = bundle['models'][key].predict(design(feat, d, mode, kind, ids))
    return (np.argsort(pred, kind='stable').tolist(), pred)


def orders(bundle, feat, d):
    start = time.perf_counter()
    z = bundle['scaler'].transform([feat])[0]
    near = np.argmin(((bundle['dev_features'] - z) ** 2).sum(1))
    seconds = {'nearest': time.perf_counter() - start}
    result = dict(
        global_rank=bundle['defaults'],
        nearest=bundle['dev_ranks'][near].tolist(),
        portfolio=bundle['portfolio'],
    )
    for key in LEARNED_KEYS:
        if key not in bundle['models'] and key not in {'hybrid_residual', 'gated_residual', 'cost_aware'}:
            continue
        if key == 'cost_aware' and 'rich_residual' not in bundle['models']:
            continue
        start = time.perf_counter()
        result[key] = model_order(bundle, feat, d, key)[0]
        seconds[key] = time.perf_counter() - start
    result['simple_surrogate'] = result[bundle['simple']]
    seconds['simple_surrogate'] = seconds[bundle['simple']]
    return (result, seconds)
