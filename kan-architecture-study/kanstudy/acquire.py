"""Explicit, content-pinned sources; archives are ingested once per workspace."""
import collections
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path
import numpy as np
from .common import HF_REV, HF_SHA, HF_URL, array_file, checksum, digest, output, read, state, table, write


def talent(root, archive, release, url, sha256, basic_root, hf):
    if hf:
        if archive or release or url or sha256:
            raise ValueError('--hf uses its own immutable source')
        release, url, sha256 = (HF_REV, HF_URL, HF_SHA)
        archive = root / 'downloads' / 'talent.zip'
        if not archive.exists():
            with output(archive) as tmp, urllib.request.urlopen(url, timeout=120) as fin, tmp.open('wb') as fout:
                shutil.copyfileobj(fin, fout)
    if not archive or not release or (not url):
        raise ValueError('supply --archive, --release and --url, or --hf')
    archive = Path(archive)
    actual = checksum(archive)
    if sha256 and sha256.lower() != actual:
        raise ValueError('archive SHA-256 mismatch')
    dest = root / 'raw' / 'talent'
    if dest.exists():
        raise ValueError('TALENT already installed in this work directory')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp, zipfile.ZipFile(archive) as z:
        prefix = basic_root.strip('/')
        selected = [n for n in z.namelist() if n.endswith('/info.json') and '__MACOSX' not in n.split('/') and (not prefix or n.startswith(prefix + '/'))]
        counts = collections.Counter()
        names = []
        stage = Path(tmp) / 'talent'
        stage.mkdir()
        for name in sorted(selected):
            info = json.loads(z.read(name))
            counts[info.get('task_type', 'unknown')] += 1
            base = name.rsplit('/', 1)[0]
            short = base.rsplit('/', 1)[-1]
            if short in {'.', '..', ''} or short in names:
                raise ValueError('ambiguous dataset names; select --basic-root')
            names.append(short)
            p = stage / short
            p.mkdir()
            for f in ['info.json'] + [f'{s}_{t}.npy' for s in ('N', 'C', 'y') for t in ('train', 'val', 'test')]:
                member = base + '/' + f
                if member in z.NameToInfo:
                    with z.open(member) as a, (p / f).open('wb') as b:
                        shutil.copyfileobj(a, b)
        evidence = dict(
            release=release,
            url=url,
            sha256=actual,
            basic_root=prefix,
            task_type_counts=dict(counts),
            names=names,
        )
        write(root / 'sources' / 'talent_inventory.json', evidence)
        if counts != {'regression': 100, 'binclass': 120, 'multiclass': 80}:
            raise ValueError(f'source inventory {dict(counts)} does not match corrected basic release. See sources/talent_inventory.json. Select the basic subtree or obtain corrected basic archive from the maintainers.')
        # Count alone cannot prove provenance. The source URL, revision and checksum travel together.
        state(root, 'sources/talent.json', evidence)
        stage.rename(dest)


def ctr23(root):
    import openml
    from sklearn.model_selection import train_test_split
    import pandas as pd
    suite = openml.study.get_suite(353)
    source_ids = list(map(int, suite.tasks))
    state(
        root,
        'sources/ctr23-suite.json',
        dict(suite_id=353, tasks=source_ids, repeat=0, fold=0, sample=0, inner_seed=3847),
    )
    dest = root / 'raw' / 'ctr23'
    dest.mkdir(parents=True, exist_ok=True)
    inventory = []
    for tid in source_ids:
        p = dest / str(tid)
        if p.exists():
            inventory.append(read(p / 'info.json'))
            continue
        try:
            t = openml.tasks.get_task(tid)
            ds = t.get_dataset()
            X, y = t.get_X_and_y(dataset_format='dataframe')
            outer, te = t.get_train_test_split_indices(repeat=0, fold=0, sample=0)
            tr, va = train_test_split(np.asarray(outer), test_size=0.2, random_state=3847)
            if set(tr) & set(va) or set(outer) & set(te):
                raise ValueError('overlapping source split')
            nums = list(X.select_dtypes(include=np.number).columns)
            cats = [c for c in X if c not in nums]
            info = dict(
                name=ds.name,
                openml_id=int(ds.dataset_id),
                data_version=int(ds.version),
                task_id=tid,
                task_type='regression',
                target=str(t.target_name),
                feature_names=list(map(str, X.columns)),
                n_num_features=len(nums),
                n_cat_features=len(cats),
                categorical_names=list(map(str, cats)),
                url=f'https://www.openml.org/t/{tid}',
                data_md5=getattr(ds, 'md5_checksum', None),
                split_hash=digest([list(map(int, s)) for s in (tr, va, te)]),
            )
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                stage = Path(tmp) / 'task'
                stage.mkdir()
                for s, idx in [('train', tr), ('val', va), ('test', te)]:
                    a = X.iloc[idx]
                    if nums:
                        array_file(stage / f'N_{s}.npy', a[nums].to_numpy(dtype=float, na_value=np.nan))
                    if cats:
                        cc = a[cats].astype(object).where(pd.notna(a[cats]), '').astype(str)
                        array_file(stage / f'C_{s}.npy', cc.to_numpy(dtype=str))
                    array_file(stage / f'y_{s}.npy', np.asarray(y.iloc[idx], dtype=float))
                write(stage / 'info.json', info)
                stage.rename(p)
            inventory.append(info)
        except Exception as exc:
            inventory.append(dict(task_id=tid, download_error=f'{type(exc).__name__}: {exc}'))
    table(root / 'sources' / 'ctr23_acquisition.csv', inventory)
    state(
        root,
        'sources/ctr23.json',
        dict(
            release='OpenML-CTR23 suite 353 / repeat0-fold0-sample0',
            url='https://www.openml.org/s/353',
            sha256=digest(source_ids),
            checksum_kind='task-list JSON; per-task versions, source checksums and split hashes in acquisition CSV',
        ),
    )
    if any(('download_error' in r for r in inventory)):
        print('Incomplete CTR23 acquisition. See sources/ctr23_acquisition.csv and retry prepare-data --source ctr23 before audit.')
