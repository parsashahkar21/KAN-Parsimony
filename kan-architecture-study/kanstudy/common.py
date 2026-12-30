import csv
import fcntl
import hashlib
import json
import os
import tempfile
from pathlib import Path
from contextlib import contextmanager

import numpy as np

WIDTHS = [(8,), (16,), (32,), (16, 8), (32, 16), (32, 32)]
GRIDS = (3, 5, 8)


def arch_id(widths, grid):
    return f"w{'x'.join(map(str, widths))}-g{grid}"


def make_space(widths, grids):
    return {arch_id(w, g): (tuple(w), int(g)) for w in widths for g in grids}


def parse_arch(aid):
    """Parse architecture ids like w32x16-g5 or w64x32x16-g12."""
    if not isinstance(aid, str) or '-g' not in aid or not aid.startswith('w'):
        raise ValueError(f'invalid architecture id: {aid}')
    body, _, grid = aid.partition('-g')
    widths = tuple(int(x) for x in body[1:].split('x'))
    if not widths or any(w < 1 for w in widths) or int(grid) < 1:
        raise ValueError(f'invalid architecture id: {aid}')
    return (widths, int(grid))


SPACE = make_space(WIDTHS, GRIDS)


def candidates(root=None):
    """Return ordered architecture ids for a study; config may expand the default 18."""
    if root is None:
        return list(SPACE)
    cfg = config(Path(root))
    if cfg.get('architectures'):
        ids = list(cfg['architectures'])
        for aid in ids:
            parse_arch(aid)
        return ids
    widths = cfg.get('widths')
    grids = cfg.get('grids')
    if widths is not None or grids is not None:
        widths = [tuple(w) for w in (widths or WIDTHS)]
        grids = list(grids or GRIDS)
        return list(make_space(widths, grids))
    return list(SPACE)


HF_REV = '7bd276bcb7f6b4c0998025855528bd76bd88f13d'
HF_SHA = '9de7e892fa887b17cd83e51d1e57809ce73a614f9fa4c758274a2dcc57fb43a1'
HF_URL = f'https://huggingface.co/datasets/LAMDA-Tabular/TALENT/resolve/{HF_REV}/benchmark_dataset.zip'
DRIVE = 'https://drive.google.com/drive/folders/1j1zt3zQIo8dO6vkO-K-WE6pSrl71bf0z'
PACKAGE = Path(__file__).resolve().parent


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def checksum(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def code_revision():
    return digest([(p.name, checksum(p)) for p in sorted(PACKAGE.glob('*.py'))])


@contextmanager
def output(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, suffix='.partial')
    os.close(fd)
    try:
        yield Path(temp)
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def write(path, value):
    with output(path) as tmp:
        tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def table(path, data, fields=()):
    keys = list(dict.fromkeys([*fields, *(k for row in data for k in row)]))
    with output(path) as tmp, tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(data)


def config(root):
    return read(root / 'config.json')


def state(root, name, value):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + '.lock').open('a+') as lockfile:
        fcntl.flock(lockfile, fcntl.LOCK_EX)
        if path.exists():
            if read(path) != value:
                raise ValueError(f'{name} is already frozen with a different value. Use a fresh work directory.')
            return
        write(path, value)


def array_file(path, arr):
    with output(path) as tmp, tmp.open('wb') as f:
        np.save(f, arr, allow_pickle=False)


def nparams(d, aid):
    widths, grid = parse_arch(aid)
    dims = [d, *widths, 1]
    return sum((a * b * (grid + 4) for a, b in zip(dims, dims[1:])))


def seed_for(s):
    return int(digest(s)[:8], 16)


def ranks(values):
    v = np.asarray(values)
    return 1 + (v[:, None] > v).sum(axis=1) + 0.5 * ((v[:, None] == v).sum(axis=1) - 1)
