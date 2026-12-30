"""Entry point. No work occurs when the package is imported."""
import argparse
import json
import shlex
from pathlib import Path
import numpy as np
from .common import SPACE, array_file, checksum, code_revision, config, digest, nparams, parse_arch, read, state, write


def parse_arch_id(value):
    parse_arch(value)
    return value


def prepare(a):
    from .acquire import ctr23, talent
    from .fixtures import generate
    cfgpath = a.config or Path(__file__).resolve().parent / 'configs' / ('demo.json' if a.source == 'synthetic' else 'primary.json')
    cfg = read(cfgpath)
    if cfg['candidate_set'] != 'all18' or len(set(cfg['seeds'])) != len(cfg['seeds']) or len(cfg['seeds']) < 1:
        raise ValueError('invalid candidate set or seeds')
    if min((cfg[k] for k in (
        'epochs',
        'batch',
        'patience',
        'min_train',
        'min_val',
        'random_draws',
        'cv_folds',
    ))) < 1 or cfg['random_draws'] < 2 or cfg['cv_folds'] < 2:
        raise ValueError('invalid protocol budget')
    if (cfg['profile'] == 'synthetic-demo') != (a.source == 'synthetic'):
        raise ValueError('keep synthetic and real studies in separate work directories')
    if (a.work / 'meta_split.json').exists():
        raise ValueError('data inventory already frozen')
    state(a.work, 'config.json', cfg)
    if a.source == 'synthetic':
        generate(a.work)
        state(
            a.work,
            'sources/synthetic.json',
            dict(
                release='synthetic-v1',
                url='locally generated',
                sha256=checksum(Path(__file__).with_name('fixtures.py')),
            ),
        )
    elif a.source == 'talent':
        talent(a.work, a.archive, a.release, a.url, a.sha256, a.basic_root, a.hf)
    else:
        ctr23(a.work)


def recommend(a):
    from .meta import IDS, load_models, model_order
    from .data import train_input
    bundle = load_models(a.work)
    enc, feat, sec, *_ = train_input(a.dataset_path, config(a.work))
    key = bundle.get('headline', 'hybrid_residual')
    order, pred = model_order(bundle, feat, enc['dim'], key)
    selected = []
    for j in order[:a.budget]:
        aid = IDS[j]
        widths, grid = parse_arch(aid)
        command = [
            'python',
            '-m',
            'kanstudy',
            '--work',
            str(a.work),
            'fit-new',
            '--dataset-path',
            str(a.dataset_path),
            '--arch',
            aid,
            '--device',
            a.device,
        ]
        # Residual models score improvement vs default; MLP scores log NRMSE.
        if key in {'rich_residual', 'hybrid_residual', 'gated_residual'}:
            score = float(pred[j])
            score_name = 'predicted_residual_vs_default'
        else:
            score = float(np.exp(np.clip(pred[j], -50, 50)))
            score_name = 'predicted_validation_nrmse'
        selected.append(dict(
            architecture_id=aid,
            layers_hidden=[enc['dim'], *widths, 1],
            grid_size=grid,
            spline_order=3,
            trainable_parameters=nparams(enc['dim'], aid),
            **{score_name: score},
            command=shlex.join(command),
        ))
    q90_key = key if key in bundle['chosen'] else 'rich_residual'
    result = dict(
        trained_profile=bundle['trained_profile'],
        selector=key,
        selector_version=bundle.get('selector_version', 'v1'),
        development_datasets=len(bundle['names']),
        feature_seconds=sec,
        development_cv_regret=bundle['chosen'][q90_key]['cv_mean_regret'],
        caution='Estimates inherit development-task bias. The descriptive CV error is not a calibrated interval for this new dataset.',
        ranked=selected,
    )
    print(json.dumps(result, indent=2))


def fit_new(a):
    from .data import read_split, train_input, transform
    from .train import device_info, lock, train_one
    device_info(a.device)
    cfg = config(a.work)
    enc, f, _, n, c, y = train_input(a.dataset_path, cfg)
    nv, cv, yv = read_split(a.dataset_path, 'val')
    if len(yv) < cfg['min_val']:
        raise ValueError('too few validation examples')
    source_hash = {p.name: checksum(p) for s in ('train', 'val') for p in a.dataset_path.glob('*_' + s + '.npy')}
    tag = digest([source_hash, enc, cfg, code_revision()])[:20]
    dest = a.work / 'new' / tag / a.arch / str(a.seed) / a.device.replace(':', '-')
    with lock(dest / '.lock', blocking=True):
        if (dest / 'metrics.json').exists():
            print(json.dumps(read(dest / 'metrics.json'), indent=2))
            return
        for split, xx, cc, yy in [('train', n, c, y), ('val', nv, cv, yv)]:
            array_file(dest / f'X_{split}.npy', transform(xx, cc, enc))
            array_file(dest / f'y_{split}.npy', yy)
        write(
            dest / 'prep.json',
            dict(
                encoder=enc,
                features=f,
                y_mean=float(y.mean()),
                y_std=float(y.std()),
                source_hashes=source_hash,
            ),
        )
        result = dict(
            architecture_id=a.arch,
            seed=a.seed,
            checkpoint=str(dest / 'best.pt'),
            **train_one(dest, dest, cfg, a.arch, a.seed, a.device, a.threads),
        )
        write(dest / 'metrics.json', result)
        print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description='Cross-dataset cubic B-spline KAN recommendation')
    parser.add_argument('--work', type=Path, default=Path('study'), help='one immutable study directory')
    sub = parser.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prepare-data')
    p.add_argument('--source', choices=['synthetic', 'talent', 'ctr23'], required=True)
    p.add_argument('--config', type=Path)
    p.add_argument('--archive', type=Path)
    p.add_argument('--release')
    p.add_argument('--url')
    p.add_argument('--sha256')
    p.add_argument('--basic-root', default='')
    p.add_argument('--hf', action='store_true')
    p = sub.add_parser('audit-data')
    p.add_argument('--review', type=Path)
    p = sub.add_parser('run-kan-sweep')
    p.add_argument('--part', choices=['development', 'holdout', 'external'], default='development')
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--device', default='cpu')
    p.add_argument('--limit', type=int)
    p.add_argument('--retry-failures', action='store_true')
    p.add_argument('--datasets', nargs='+', help='optional subset of dataset ids for a pilot sweep')
    p.add_argument('--architectures', nargs='+', type=parse_arch_id, help='optional subset of architecture ids')
    sub.add_parser('build-meta-table')
    sub.add_parser('train-recommenders')
    p = sub.add_parser('evaluate')
    p.add_argument('--part', choices=['holdout', 'external'], default='holdout')
    p = sub.add_parser('recommend')
    p.add_argument('--dataset-path', type=Path, required=True)
    p.add_argument('--budget', type=int, choices=[1, 3], default=3)
    p.add_argument('--device', default='cpu')
    p = sub.add_parser('fit-new')
    p.add_argument('--dataset-path', type=Path, required=True)
    p.add_argument('--arch', type=parse_arch_id, required=True)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=1)
    a = parser.parse_args()
    if a.cmd == 'prepare-data':
        prepare(a)
    elif a.cmd == 'audit-data':
        from .data import audit
        audit(a.work, a.review)
    elif a.cmd == 'run-kan-sweep':
        from .train import sweep
        sweep(
            a.work,
            a.part,
            a.device,
            a.jobs,
            a.threads,
            a.retry_failures,
            a.limit,
            a.datasets,
            a.architectures,
        )
    elif a.cmd == 'build-meta-table':
        from .train import build_table
        build_table(a.work)
    elif a.cmd == 'train-recommenders':
        from .meta import fit_models
        fit_models(a.work)
    elif a.cmd == 'evaluate':
        from .evaluate import evaluate
        from .train import lock
        with lock(a.work / '.evaluation.lock') as owned:
            if not owned:
                raise ValueError('an evaluation is already running')
            evaluate(a.work, a.part)
    elif a.cmd == 'recommend':
        recommend(a)
    else:
        fit_new(a)

if __name__ == '__main__':
    main()
