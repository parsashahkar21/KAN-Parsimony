import collections
import itertools
import json
import time
import numpy as np
import torch

from .common import checksum, config, digest, output, ranks, read, rows, seed_for, state, table, write
from .data import read_split, transform
from .meta import bundle_ids, load_models, orders, validation_matrix
from .model import KAN
from .train import build_table, lock, metrics, predict


def test_checkpoint(root, ds, aid, seed, inputs, device):
    p = root / 'runs' / ds / aid / str(seed)
    out = p / 'test.json'
    with lock(p / '.test.lock', blocking=True):
        if out.exists():
            return read(out)
        x, y, m = inputs
        sd = m['y_std']
        net = KAN(x.shape[1], aid).to(device)
        net.load_state_dict(torch.load(p / 'best.pt', map_location=device, weights_only=True))
        score = metrics(y, m['y_mean'] + sd * predict(net, x, device, config(root)['batch']), sd)
        result = {'test_' + k: v for k, v in score.items()}
        write(out, result)
        return result


def make_plans(root, part, matrices, bundle, manifest):
    cfg = config(root)
    ids = bundle_ids(bundle)
    plans = []
    fail = []
    wins = []
    for ds, V in matrices.items():
        meta = read(root / 'prepared' / ds / 'prep.json')
        d = meta['encoder']['dim']
        order, seconds = orders(bundle, meta['features'], d)
        rng = np.random.default_rng(seed_for([cfg['random_seed'], ds]))
        random_orders = [rng.permutation(len(ids)).tolist() for _ in range(cfg['random_draws'])]
        complete = np.isfinite(V).all()
        if complete:
            v = V.mean(0)
            w = int(v.argmin())
            wins.append(dict(
                dataset_id=ds,
                best_by_mean_validation=ids[w],
                val_nrmse=float(v[w]),
                runner_up_gap=float(np.sort(v)[1] - v[w]),
                winner_seed_agreement=float(np.mean(V.argmin(1) == w)),
            ))
        for i, s in enumerate(cfg['seeds']):
            observed = V[i]
            valid = np.isfinite(observed)
            if not valid.any():
                oracle = -1
            else:
                oracle = int(np.nanargmin(observed))
            train_cost = []
            for a in ids:
                r = read(root / 'runs' / ds / a / str(s) / 'run.json')
                train_cost.append(r.get('training_seconds', r['elapsed_seconds']))
            actions = [(k, b, 0, v[:b]) for k, v in order.items() for b in (1, 3) if k != 'portfolio' or b == 3]
            actions.extend((('random', b, j, v[:b]) for j, v in enumerate(random_orders) for b in (1, 3)))
            if complete:
                actions.append(('oracle', len(ids), 0, list(range(len(ids)))))
            for method, b, draw, opts in actions:
                ok = [o for o in opts if valid[o]]
                if not complete:
                    fail.append(dict(
                        dataset_id=ds,
                        seed=s,
                        method=method,
                        budget=b,
                        draw=draw,
                        successful_offers=len(ok),
                        all_offers=len(opts),
                        missing_candidates=int((~valid).sum()),
                        available=int(bool(ok)),
                    ))
                    continue
                winner = min(ok, key=lambda j: (observed[j], j))
                uses_meta = method not in {'global_rank', 'portfolio', 'oracle', 'random'}
                plans.append(dict(
                    dataset_id=ds,
                    seed=s,
                    method=method,
                    budget=b,
                    draw=draw,
                    offered='|'.join((ids[j] for j in opts)),
                    selected=ids[winner],
                    val_nrmse=float(observed[winner]),
                    regret=float(observed[winner] - observed[oracle]),
                    rank=float(ranks(observed)[winner]),
                    within_5pct=float(observed[winner] <= 1.05 * observed[oracle]),
                    training_seconds=sum((train_cost[j] for j in opts)),
                    feature_seconds=float(manifest[ds]['feature_seconds']) if uses_meta else 0.0,
                    selector_inference_seconds=seconds.get(method, 0.0),
                ))
    return (plans, fail, wins)


def summarize(per, root, part, cfg):
    grouped = collections.defaultdict(list)
    for r in per:
        grouped[r['method'], r['budget']].append(r)
    summary = []
    paired = []
    for (m, b), rs in grouped.items():
        rec = dict(method=m, budget=b, datasets=len(rs))
        for key in (
            'val_nrmse',
            'test_nrmse',
            'rank',
            'regret',
            'within_5pct',
            'training_seconds',
            'feature_seconds',
            'selector_inference_seconds',
        ):
            values = np.array([r[key] for r in rs if r.get(key) is not None])
            if not len(values):
                continue
            rng = np.random.default_rng(cfg['bootstrap_seed'])
            boots = rng.choice(values, (4000, len(values))).mean(1)
            rec.update({
                f'{key}_mean': float(values.mean()),
                f'{key}_median': float(np.median(values)),
                f'{key}_lo': float(np.quantile(boots, 0.025)),
                f'{key}_hi': float(np.quantile(boots, 0.975)),
            })
            if key == 'test_nrmse':
                rec['test_datasets'] = len(values)
        summary.append(rec)
        headline = read(root / 'frozen.json').get('headline', 'rich_residual')
        if b not in (1, 3) or m == headline:
            continue
        if (headline, b) not in grouped:
            continue
        head = {r['dataset_id']: r for r in grouped[headline, b]}
        for metric in ('regret', 'test_nrmse', 'training_seconds'):
            delta = [head[r['dataset_id']][metric] - r[metric] for r in rs if r.get(metric) is not None and head[r['dataset_id']].get(metric) is not None]
            if not delta:
                continue
            v = np.asarray(delta)
            rng = np.random.default_rng(cfg['bootstrap_seed'])
            boot = rng.choice(v, (4000, len(v))).mean(1)
            paired.append(dict(
                metric=metric,
                budget=b,
                comparison=f'{headline} minus ' + m,
                datasets=len(v),
                mean=float(v.mean()),
                lo=float(np.quantile(boot, 0.025)),
                hi=float(np.quantile(boot, 0.975)),
            ))
    table(root / f'{part}_summary.csv', summary)
    table(root / f'{part}_paired.csv', paired)
    return summary


def evaluate(root, part):
    bundle = load_models(root)
    cfg = config(root)
    manifest = {r['dataset_id']: r for r in rows(root / 'data_manifest.csv')}
    V, bad, _arch_ids = validation_matrix(root, part)
    plans, fail, wins = make_plans(root, part, V, bundle, manifest)
    # Freeze all offered and selected identities, including random draws, before any test read.
    identity = [{k: r[k] for k in (
        'dataset_id',
        'seed',
        'method',
        'budget',
        'draw',
        'offered',
        'selected',
    )} for r in plans]
    state(
        root,
        f'{part}_selection_lock.json',
        dict(protocol=digest(read(root / 'frozen.json')), planned=digest(identity), excluded=bad),
    )
    table(root / f'{part}_selections.csv', plans)
    table(root / f'{part}_availability.csv', fail)
    table(root / f'{part}_empirical_winners.csv', wins)
    device = read(root / 'backend.json')['device']
    torch.set_num_threads(read(root / 'backend.json')['threads'])
    score = {}
    errors = []
    for ds, sub in itertools.groupby(plans, key=lambda r: r['dataset_id']):
        chosen = {(r['selected'], r['seed']) for r in sub if r['method'] != 'oracle'}
        path = root / manifest[ds]['raw_dir']
        meta = read(root / 'prepared' / ds / 'prep.json')
        try:
            if any((checksum(path / f) != h for f, h in meta['source_hashes'].items() if '_test.' in f)):
                raise ValueError('test bytes changed')
            n, c, y = read_split(path, 'test')
            inputs = (transform(n, c, meta['encoder']), y, meta)
            for aid, s in sorted(chosen):
                score[ds, aid, s] = test_checkpoint(root, ds, aid, s, inputs, device)['test_nrmse']
        except (ValueError,RuntimeError,OSError,FloatingPointError) as e:
            errors.append(dict(dataset_id=ds, reason=str(e)))
            score = {key: v for key, v in score.items() if key[0] != ds}
    table(root / f'{part}_test_failures.csv', errors, ['dataset_id', 'reason'])
    by_ds = collections.defaultdict(list)
    for r in plans:
        r['test_nrmse'] = score.get((r['dataset_id'], r['selected'], r['seed'])) if r['method'] != 'oracle' else None
        by_ds[r['dataset_id'], r['method'], r['budget']].append(r)
    table(root / f'{part}_outcomes.csv', plans)
    per = []
    for (ds, m, b), group in by_ds.items():
        r = dict(dataset_id=ds, method=m, budget=b)
        for key in (
            'val_nrmse',
            'regret',
            'rank',
            'within_5pct',
            'training_seconds',
            'feature_seconds',
            'selector_inference_seconds',
            'test_nrmse',
        ):
            vals = [x[key] for x in group if x[key] is not None]
            r[key] = float(np.mean(vals)) if vals else None
        if m == 'random':
            r['random_draw_val_sd'] = float(np.std(
                [np.mean([z['val_nrmse'] for z in group if z['draw'] == i]) for i in range(cfg['random_draws'])],
                ddof=1,
            ))
        per.append(r)
    table(root / f'{part}_per_dataset.csv', per)
    summary = summarize(per, root, part, cfg)
    if summary:
        plot(root, part, summary, per)
    build_table(root)
    print(f'{part}: {len(V) - len(bad)} complete of {len(V)} tasks; {len(errors)} test failures. Results in {root}.')


def plot(root, part, summary, per):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout='constrained')
    labels = {
        'rich_neural': 'Neural',
        'simple_neural': 'Neural, counts only',
        'rich_ridge': 'Ridge',
        'rich_trees': 'Trees',
        'rich_residual': 'Residual HGBR',
        'hybrid_residual': 'Hybrid residual',
        'gated_residual': 'Gated residual',
        'cost_aware': 'Cost-aware residual',
        'simple_surrogate': 'CV-selected simple',
        'global_rank': 'Global rank',
        'portfolio': 'Fixed portfolio',
        'nearest': 'Nearest dataset',
        'random': 'Random',
    }
    for ax, b in zip(axes, (1, 3)):
        points = [r for r in summary if r['budget'] == b and r['method'] != 'simple_surrogate']
        for y, r in enumerate(points):
            ax.plot([r['regret_lo'], r['regret_hi']], [y, y], color='#32867f')
            ax.plot(r['regret_mean'], y, 'o', color='#164a5a')
        ax.set_yticks(range(len(points)), [labels.get(r['method'], r['method']) for r in points])
        ax.set_title(f'{b} candidate fit' + ('s' if b > 1 else ''))
        ax.set_xlabel('Mean validation NRMSE regret')
        ax.grid(axis='x', alpha=0.2)
    fig.suptitle(f"{config(root)['profile']} · {part} · dataset bootstrap 95% intervals")
    fig.savefig(root / f'{part}_regret.png', dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.8), layout='constrained')
    headline = read(root / 'frozen.json').get('headline', 'rich_residual')
    for r in summary:
        if r['method'] not in {
            'global_rank',
            'portfolio',
            headline,
            'simple_surrogate',
            'random',
            'hybrid_residual',
            'gated_residual',
        } or 'test_nrmse_mean' not in r:
            continue
        ax.scatter(r['training_seconds_mean'] + r['feature_seconds_mean'], r['test_nrmse_mean'], label=f"{labels.get(r['method'], r['method'])} ({r['budget']})")
    ax.set_xlabel('Mean training + feature computation (s)')
    ax.set_ylabel('Mean test NRMSE')
    ax.legend(fontsize=8)
    ax.set_title(f"{config(root)['profile']} · {part}")
    ax.grid(alpha=0.2)
    fig.savefig(root / f'{part}_cost.png', dpi=160)
    plt.close(fig)
