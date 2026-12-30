"""Run locally with python -m unittest discover -s tests -v."""
import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from kanstudy import common
from kanstudy.__main__ import main
from kanstudy.data import audit, fit_encoder, overlap, partition, signature, transform
from kanstudy.fixtures import generate
from kanstudy.meta import folds
from kanstudy.model import KAN, SplineLayer


class Invariants(unittest.TestCase):
    def test_train_fitted_encoder(self):
        num = np.array([[0, 1], [1, 1], [2, 1], [np.nan, 1.0]])
        cat = np.array([['a'], ['a'], ['b'], ['']])
        enc = fit_encoder(num, cat)
        before = json.dumps(enc, sort_keys=True)
        x = transform(
            np.array([[-1e+20, 20], [1e+20, 30], [np.nan, 100]]),
            np.array([['never'], ['a'], ['b']]),
            enc,
        )
        np.testing.assert_array_equal(x[:2, 0], [-1, 1])
        np.testing.assert_array_equal(x[:, 1], 0)
        self.assertEqual(x[0, -1], 1)
        self.assertEqual(before, json.dumps(enc, sort_keys=True))
        self.assertAlmostEqual(x[2, 0], 0.0, places=5)

    def test_basis_and_parameter_count(self):
        self.assertEqual(len(common.SPACE), 18)
        for aid in common.SPACE:
            net = KAN(7, aid)
            self.assertEqual(sum((p.numel() for p in net.parameters())), common.nparams(7, aid))
            x = torch.zeros(3, 7, requires_grad=True)
            y = net(x)
            self.assertEqual(tuple(y.shape), (3,))
            y.sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
        layer = SplineLayer(1, 2, 5)
        x = torch.linspace(-1, 1, 51)[:, None]
        torch.testing.assert_close(layer.basis(x).sum(-1), torch.ones_like(x), atol=2e-06, rtol=0)

    def test_reordered_duplicate(self):
        x = np.arange(21, dtype=float).reshape(7, 3)
        c = np.empty((7, 0), str)
        y = np.arange(7)
        a, b = signature(x, c, y)
        h, k = signature(x[::-1], c, y[::-1])
        def record(name, fingerprint, sketch):
            return dict(original_name=name, original_id='', train_fingerprint=fingerprint, row_sketch=sketch)
        self.assertEqual(
            overlap(record('first', a, b), record('different', h, k)),
            'training rows fingerprint',
        )

    def test_meta_holdout_and_grouped_cv(self):
        records = [dict(
            dataset_id=str(i),
            source='talent',
            status='admitted',
            source_group=str(i // 2),
            n_train=200 + i * 50,
            raw_features=2 + i,
            categorical_columns=i % 3,
        ) for i in range(20)]
        s = partition(records, 4)
        g = lambda names: {s['groups'][n] for n in names}
        self.assertFalse(g(s['holdout']) & g(s['development']))
        ds = s['development']
        for tr, va in folds([s['groups'][d] for d in ds], 3):
            self.assertFalse(g([ds[i] for i in tr]) & g([ds[i] for i in va]))


class Pipeline(unittest.TestCase):
    def test_unseen_task_through_public_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'study'
            cfg = common.read(common.PACKAGE / 'configs' / 'demo.json')
            cfg.update(epochs=1, seeds=[17], random_draws=4, cv_folds=2)
            cfgpath = Path(tmp) / 'fixture.json'
            common.write(cfgpath, cfg)
            def cli(*args):
                out = io.StringIO()
                with patch(
                    'sys.argv',
                    ['kanstudy', '--work', str(root), *map(str, args)],
                ), contextlib.redirect_stdout(out):
                    main()
                return out.getvalue()
            cli('prepare-data', '--source', 'synthetic', '--config', cfgpath)
            # Five independent fixture groups, one held out. The primary catalog remains intact.
            directories = sorted((root / 'raw' / 'synthetic').iterdir())
            for path in directories[5:]:
                shutil.rmtree(path)
            directories = directories[:5]
            canaries = []
            for path in directories:
                p = path / 'y_test.npy'
                y = np.load(p)
                y[:] = np.nan
                # A nonfinite test target must not influence preprocessing, fitting or selection.
                common.array_file(p, y)
                canaries.append(p)
            cli('audit-data')
            split = common.read(root / 'meta_split.json')
            with self.assertRaisesRegex(ValueError, 'freeze'):
                cli('run-kan-sweep', '--part', 'holdout')
            cli('run-kan-sweep')
            with patch('kanstudy.meta.GRID', {'ridge': [1.0], 'trees': [2], 'neural': [((4, 3), 0.01, 4)]}):
                cli('train-recommenders')
            cli('run-kan-sweep', '--part', 'holdout')
            rec = next((r for r in common.rows(root / 'data_manifest.csv') if r['dataset_id'] == split['holdout'][0]))
            result = json.loads(cli('recommend', '--budget', '3', '--dataset-path', root / rec['raw_dir']))
            self.assertEqual(len({r['architecture_id'] for r in result['ranked']}), 3)
            self.assertTrue(all((r['architecture_id'] in common.SPACE for r in result['ranked'])))
            self.assertFalse(list((root / 'runs').rglob('test.json')))
            cli('evaluate')
            self.assertTrue((root / 'holdout_selection_lock.json').exists())
            self.assertEqual(len(common.rows(root / 'holdout_test_failures.csv')), 1)
            self.assertTrue((root / 'kan_runs.parquet').exists())

    def test_selected_checkpoint_on_clean_data(self):
        from kanstudy.evaluate import test_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            common.write(root / 'config.json', {'batch': 2})
            p = root / 'runs' / 'locked' / 'w8-g3' / '17'
            p.mkdir(parents=True)
            m = KAN(2, 'w8-g3')
            torch.save(m.state_dict(), p / 'best.pt')
            x = np.zeros((4, 2), dtype='float32')
            y = np.arange(4, dtype=float)
            inputs = (x, y, dict(y_mean=1.0, y_std=2.0))
            first = test_checkpoint(root, 'locked', 'w8-g3', 17, inputs, 'cpu')
            self.assertTrue(np.isfinite(first['test_nrmse']))
            self.assertEqual(first, test_checkpoint(root, 'locked', 'w8-g3', 17, inputs, 'cpu'))

if __name__ == '__main__':
    unittest.main()
