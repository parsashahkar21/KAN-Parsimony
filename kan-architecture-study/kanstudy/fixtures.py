"""Twelve distinct synthetic response mechanisms; for instrumentation only."""
import numpy as np
from .common import array_file, write

NAMES = [
    'additive',
    'quadratic',
    'periodic',
    'product',
    'step',
    'radial',
    'ratio',
    'maxima',
    'gated',
    'saturating',
    'oscillatory-product',
    'heteroscedastic',
]


def generate(root):
    for i, name in enumerate(NAMES):
        p = root / 'raw' / 'synthetic' / name
        rng = np.random.default_rng(5500 + i)
        d = 3 + i % 5
        for split, n in [('train', 224 + 8 * i), ('val', 68), ('test', 85)]:
            x = rng.normal(size=(n, d))
            a, b, c = x[:, :3].T
            funcs = [
                a + b * 0.6 - c * 0.2,
                a * a + 0.4 * b + c,
                np.sin(2 * a) + np.cos(b),
                a * b + c * 0.2,
                (a > 0).astype(float) + 0.5 * (b > c),
                np.exp(-a * a - b * b),
                a / (1 + b * b),
                np.maximum(a, b) + c * 0.3,
                np.where(c > 0, a * b, a - b),
                np.tanh(a + b),
                np.sin(2 * a * b) + 0.2 * c,
                a + b + rng.normal(size=n) * abs(c) * 0.4,
            ]
            y = funcs[i] + rng.normal(0, 0.12, n)
            if i % 3 == 0:
                cats = rng.choice(['red', 'green', 'blue', ''], size=(n, 1))
                y += 0.45 * (cats[:, 0] == 'green')
                array_file(p / f'C_{split}.npy', cats)
            x[rng.random(x.shape) < 0.025] = np.nan
            array_file(p / f'N_{split}.npy', x.astype('float32'))
            array_file(p / f'y_{split}.npy', y.astype('float32'))
        write(
            p / 'info.json',
            dict(
                task_type='regression',
                n_num_features=d,
                n_cat_features=int(i % 3 == 0),
                target='synthetic_y',
                group=name,
            ),
        )
