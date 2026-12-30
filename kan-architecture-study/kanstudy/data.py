import collections
import itertools
import pickle
import re
import time
import warnings
from pathlib import Path

import numpy as np
from .common import array_file, checksum, code_revision, config, digest, read, rows, state, table, write


def np_header(path):
    with open(path, 'rb') as f:
        version = np.lib.format.read_magic(f)
        fn = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
        if version not in fn:
            raise ValueError(f'unsupported NPY header version {version}')
        return fn[version](f)


class CategoryReader(pickle.Unpickler):
    """Legacy categorical NPY payloads may contain pickled NumPy string arrays."""
    def find_class(self, module, name):
        if module in {'numpy.core.multiarray', 'numpy._core.multiarray'} and name in {'_reconstruct', 'scalar'}:
            return getattr(np._core.multiarray, name)
        if module == 'numpy' and name in {'ndarray', 'dtype'}:
            return getattr(np, name)
        raise pickle.UnpicklingError(f'unexpected categorical object {module}.{name}')


def load_cat(path):
    shape, _, dtype = np_header(path)
    if not dtype.hasobject:
        return np.load(path, allow_pickle=False)
    with path.open('rb') as f:
        v = np.lib.format.read_magic(f)
        (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(f)
        a = CategoryReader(f).load()
    if not isinstance(a, np.ndarray) or a.shape != shape:
        raise ValueError('invalid legacy categorical array')
    return a


def read_split(p, split):
    y = np.load(p / f'y_{split}.npy', allow_pickle=False).astype(float)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if y.ndim != 1 or not np.isfinite(y).all():
        raise ValueError(f'nonfinite or multi-target {split}')
    npath, cpath = (p / f'N_{split}.npy', p / f'C_{split}.npy')
    n = np.load(npath, allow_pickle=False).astype(float) if npath.exists() else np.empty((len(y), 0))
    c = load_cat(cpath) if cpath.exists() else np.empty((len(y), 0), dtype=str)
    if n.ndim != 2 or c.ndim != 2 or n.shape[0] != len(y) or (c.shape[0] != len(y)):
        raise ValueError(f'features/target shape mismatch in {split}')
    return (n, c, y)


def token(x):
    if x is None or (isinstance(x, (float, np.floating)) and (not np.isfinite(x))):
        return 'M:'
    if isinstance(x, bytes):
        x = x.decode('utf8')
    return 'M:' if str(x).strip().lower() in {'', 'nan', 'none', 'null', '__nan__'} else 'V:' + str(x)


def fit_encoder(n, c, cap=256):
    clean = np.where(np.isfinite(n), n, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        q = np.nan_to_num(np.nanquantile(clean, [0.01, 0.5, 0.99], axis=0)) if n.shape[1] else np.empty((3, 0))
    vocabs = []
    for col in c.T:
        counts = collections.Counter(map(token, col))
        vocabs.append(sorted(counts, key=lambda k: (-counts[k], k))[:20])
    d = n.shape[1] + sum((len(v) + 1 for v in vocabs))
    if not 0 < d <= cap:
        raise ValueError(f'encoded dimension {d} outside 1..{cap}')
    return dict(bounds=q.tolist(), vocab=vocabs, dim=d)


def transform(n, c, enc):
    lo, med, hi = np.asarray(enc['bounds'])
    if n.shape[1] != len(lo) or c.shape[1] != len(enc['vocab']):
        raise ValueError('schema differs from train')
    fixed = np.where(np.isfinite(n), n, med)
    scaled = 2 * (np.clip(fixed, lo, hi) - lo) / np.where(hi > lo, hi - lo, 1) - 1
    scaled[:, hi <= lo] = 0
    blocks = [scaled.astype('float32')]
    for col, v in zip(c.T, enc['vocab']):
        idx = {s: i for i, s in enumerate(v)}
        a = np.zeros((len(col), len(v) + 1), 'float32')
        a[np.arange(len(col)), [idx.get(token(x), len(v)) for x in col]] = 1.0
        blocks.append(a)
    return np.concatenate(blocks, axis=1)

SIMPLE = ['log_n', 'log_raw', 'log_encoded', 'num_frac', 'cat_frac', 'missing']
RICH = SIMPLE + ['log_target_variance', 'target_skew', 'no_numeric'] + [f'{s}_q{q}' for s in ['var', 'skew', 'outlier'] for q in (25, 50, 75)]


def features(n, c, y, enc):
    d = n.shape[1] + c.shape[1]
    missing = (~np.isfinite(n)).sum() + sum((token(x) == 'M:' for x in c.flat))
    m = [
        np.log(len(y)),
        np.log(d),
        np.log(enc['dim']),
        n.shape[1] / d,
        c.shape[1] / d,
        missing / (len(y) * d),
    ]
    t = (y - y.mean()) / y.std()
    m += [np.log(max(y.var(), 1e-30)), np.mean(t ** 3), float(n.shape[1] == 0)]
    stats = []
    for col in n.T:
        f = col[np.isfinite(col)]
        if len(f):
            a, b = np.quantile(f, [0.25, 0.75])
            gap = 1.5 * (b - a)
            stats.append([
                np.log1p(f.var()),
                np.mean(((f - f.mean()) / max(f.std(), 1e-12)) ** 3),
                np.mean((f < a - gap) | (f > b + gap)),
            ])
    for col in np.array(stats or [[0.0, 0.0, 0.0]]).T:
        m.extend(np.quantile(col, [0.25, 0.5, 0.75]))
    if not np.isfinite(m).all():
        raise ValueError('nonfinite train descriptors')
    return list(map(float, m))


def train_input(path, cfg):
    n, c, y = read_split(path, 'train')
    if len(y) < cfg['min_train'] or y.std() <= cfg['min_target_std']:
        raise ValueError('too few training examples or near-constant target')
    if len(np.unique(y)) <= 2:
        raise ValueError('binary/constant target')
    for col in n.T:
        mask = np.isfinite(col)
        if mask.sum() > 10 and np.std(col[mask]) > 0 and (abs(np.corrcoef(col[mask], y[mask])[0, 1]) > 1 - 1e-12):
            raise ValueError('possible affine copy of target in numeric features')
    start = time.perf_counter()
    enc = fit_encoder(n, c, cfg['max_dim'])
    feat = features(n, c, y, enc)
    return (enc, feat, time.perf_counter() - start, n, c, y)


def slug(s):
    return re.sub('[^a-z0-9]+', '', str(s).lower())


def signature(n, c, y):
    # Stable across row reordering. Quantization tolerates float32/64 conversions.
    import hashlib
    h = []
    for a, b, t in zip(n, c, y):
        key = (
            [format(v, '.6g') if np.isfinite(v) else '?' for v in a],
            list(map(token, b)),
            format(t, '.6g'),
        )
        h.append(digest(key))
    return (hashlib.sha256(''.join(sorted(h)).encode()).hexdigest(), sorted(set(h))[:128])


def inspect_task(root, p, cfg):
    info = read(p / 'info.json')
    source = p.relative_to(root / 'raw').parts[0]
    name = info.get('name', p.name)
    identifier = source + '-' + re.sub('[^A-Za-z0-9._-]', '_', p.name)
    rec = dict(
        dataset_id=identifier,
        source=source,
        original_name=name,
        original_id=info.get('openml_id', info.get('openml_dataset_id', '')),
        target=info.get('target', 'unspecified'),
        source_group=info.get('group', '') or slug(name),
        raw_dir=str(p.relative_to(root)),
        task_type=info.get('task_type', ''),
        status='pending',
        reason='',
    )
    prov_path = root / 'sources' / (source + '.json')
    prov = read(prov_path)
    rec.update(
        release=prov.get('release', 'synthetic-v1'),
        url=prov.get('url', 'generated'),
        archive_sha256=prov['sha256'] if source == 'talent' else '',
        source_fingerprint=prov['sha256'],
        task_id=info.get('task_id', ''),
        data_version=info.get('data_version', ''),
        source_md5=info.get('data_md5', ''),
        outer_inner_split_hash=info.get('split_hash', ''),
    )
    if rec['task_type'] != 'regression':
        rec.update(status='excluded', reason='source task_type is not regression')
        return rec
    try:
        # Headers only for test; test responses/feature values do not enter the audit.
        for split in ('train', 'val', 'test'):
            shape = np_header(p / f'y_{split}.npy')[0]
            rec['n_' + split] = shape[0]
            for prefix, key in [('N', 'n_num_features'), ('C', 'n_cat_features')]:
                path = p / f'{prefix}_{split}.npy'
                cols = np_header(path)[0] if path.exists() else (shape[0], 0)
                if len(cols) != 2 or cols[0] != shape[0] or cols[1] != int(info.get(key, cols[1])):
                    raise ValueError(f'{split} {prefix} schema mismatch')
        if rec['n_val'] < cfg['min_val'] or rec['n_test'] < 1:
            raise ValueError('insufficient validation/test examples')
        n, c, y = read_split(p, 'train')
        rec.update(
            raw_features=n.shape[1] + c.shape[1],
            categorical_columns=c.shape[1],
            categorical_column_names='|'.join(info.get(
                'categorical_names',
                [f'C{j}' for j in range(c.shape[1])],
            )),
            target_variance=float(y.var()),
        )
        rec['train_fingerprint'], rec['row_sketch'] = signature(n, c, y)
        enc, feat, sec, n, c, y = train_input(p, cfg)
        nval, cval, yval = read_split(p, 'val')
        # Save only development/selection arrays; test gets transformed later.
        dest = root / 'prepared' / identifier
        for split, xx, cc, yy in [('train', n, c, y), ('val', nval, cval, yval)]:
            array_file(dest / f'X_{split}.npy', transform(xx, cc, enc))
            array_file(dest / f'y_{split}.npy', yy)
        rec.update(encoded_features=enc['dim'], missing_fraction=feat[5], feature_seconds=sec)
        hashes = {f.name: checksum(f) for f in p.glob('*.npy')}
        ph = digest([hashes, enc, feat, cfg['max_dim']])
        write(
            dest / 'prep.json',
            dict(
                encoder=enc,
                features=feat,
                y_mean=float(y.mean()),
                y_std=float(y.std()),
                preprocess_hash=ph,
                source_hashes=hashes,
                prepared_hashes={a.name: checksum(a) for a in dest.glob('*.npy')},
            ),
        )
        rec['preprocess_hash'] = ph
    except (ValueError,OSError,EOFError,pickle.UnpicklingError) as e:
        rec.update(status='excluded', reason=str(e))
    return rec


def overlap(a, b):
    if a['original_id'] and str(a['original_id']) == str(b['original_id']):
        return 'OpenML data ID'
    if slug(a['original_name']) == slug(b['original_name']):
        return 'normalized name'
    if a.get('train_fingerprint') and a['train_fingerprint'] == b.get('train_fingerprint'):
        return 'training rows fingerprint'
    if len(set(a.get('row_sketch', [])) & set(b.get('row_sketch', []))) >= 5:
        return 'shared rows in training sketch'
    if a.get('raw_features') and a.get('raw_features') == b.get('raw_features') and (sum((a.get('n_' + s, 0) for s in ('train', 'val', 'test'))) == sum((b.get('n_' + s, 0) for s in ('train', 'val', 'test')))):
        return 'same total rows and feature count'
    return ''


def partition(records, seed):
    primary = [r for r in records if r['source'] != 'ctr23' and r['status'] == 'admitted']
    groups = sorted({r['source_group'] for r in primary})
    if len(groups) < 4:
        raise ValueError('need at least four admitted independent groups')
    k = max(1, round(0.2 * len(groups)))
    rng = np.random.default_rng(seed)
    x = np.array([[
        np.log(r['n_train']),
        np.log(r['raw_features']),
        r['categorical_columns'] / r['raw_features'],
    ] for r in primary])
    z = (x - x.mean(0)) / np.maximum(x.std(0), 1e-08)
    best = float('inf')
    for _ in range(512):
        chosen = set(rng.choice(groups, k, replace=False))
        mask = np.array([r['source_group'] in chosen for r in primary])
        gap = np.mean(z[mask].mean(0) ** 2) + 4 * (mask.mean() - 0.2) ** 2
        if gap < best:
            best, hold = (gap, chosen)
    return dict(
        seed=seed,
        development=sorted((r['dataset_id'] for r in primary if r['source_group'] not in hold)),
        holdout=sorted((r['dataset_id'] for r in primary if r['source_group'] in hold)),
        external=sorted((r['dataset_id'] for r in records if r['source'] == 'ctr23' and r['status'] == 'admitted')),
        groups={r['dataset_id']: r['source_group'] for r in records if r['status'] == 'admitted'},
    )


def audit(root, review=None):
    if (root / 'meta_split.json').exists():
        raise ValueError('audit is already frozen; use a new work directory for a new protocol')
    cfg = config(root)
    records = [inspect_task(root, p.parent, cfg) for p in sorted((root / 'raw').rglob('info.json')) if '__MACOSX' not in p.parts]
    if not records:
        raise ValueError('no source datasets prepared')
    if cfg['profile'] != 'synthetic-demo' and (not any((r['source'] == 'talent' for r in records))):
        raise ValueError('prepare the primary TALENT source before freezing a real study')
    if len({r['dataset_id'] for r in records}) != len(records):
        raise ValueError('duplicate task folder IDs')
    decisions = {r['dataset_id']: r for r in rows(review)} if review else {}
    flags = []
    for a, b in itertools.combinations(records, 2):
        why = overlap(a, b)
        if why:
            flags.append(dict(first=a['dataset_id'], second=b['dataset_id'], reason=why))
    template = []
    for r in records:
        i = r['dataset_id']
        dec = decisions.get(i, {})
        template.append(dict(
            dataset_id=i,
            source_group=r['source_group'],
            decision='',
            reason='',
            original_id=r['original_id'],
            target=r['target'],
        ))
        if dec.get('source_group'):
            r['source_group'] = dec['source_group']
        for key in ('original_id', 'target'):
            if dec.get(key):
                r[key] = dec[key]
        if r['status'] == 'pending':
            if r['source'] == 'synthetic':
                r['status'] = 'admitted'
            elif dec.get('decision') in {'admit', 'exclude'} and dec.get('reason') and dec.get('source_group'):
                r.update(
                    status='admitted' if dec['decision'] == 'admit' else 'excluded',
                    reason=dec['reason'],
                )
            else:
                r['reason'] = 'review source lineage, IID status, target and overlap'
    pairs = {(r['first'], r['second']): r['reason'] for r in flags}
    for a, b in itertools.combinations(records, 2):
        why = overlap(a, b)
        if a['source_group'] == b['source_group']:
            why = why or 'source group'
        if not why:
            continue
        pairs[a['dataset_id'], b['dataset_id']] = why
        if {a['source'], b['source']} == {'talent', 'ctr23'}:
            ext = a if a['source'] == 'ctr23' else b
            ext.update(status='excluded', reason='possible primary overlap: ' + why)
        elif a['status'] == b['status'] == 'admitted':
            if why in {'training rows fingerprint', 'OpenML data ID'} or (a.get('train_fingerprint') and a['train_fingerprint'] == b.get('train_fingerprint')):
                b.update(status='excluded', reason='duplicate of ' + a['dataset_id'])
            elif a['source_group'] != b['source_group']:
                raise ValueError(f"resolve flagged pair in review (common group or exclusion): {a['dataset_id']} and {b['dataset_id']}")
    table(
        root / 'overlap.csv',
        [dict(first=a, second=b, reason=v) for (a, b), v in pairs.items()],
        ['first', 'second', 'reason'],
    )
    table(root / 'review-template.csv', template)
    for r in records:
        r.pop('row_sketch', None)
    table(root / 'data_manifest.csv', records)
    if any((r['status'] == 'pending' for r in records)):
        print('Review data_manifest.csv and overlap.csv. Complete review-template.csv as review.csv, then rerun audit-data --review PATH.')
        return
    state(root, 'meta_split.json', partition(records, cfg['split_seed']))
    state(
        root,
        'protocol.json',
        dict(
            config=cfg,
            code_revision=code_revision(),
            split_hash=digest(read(root / 'meta_split.json')),
            inputs={r['dataset_id']: checksum(root / 'prepared' / r['dataset_id'] / 'prep.json') for r in records if r['status'] == 'admitted'},
        ),
    )
