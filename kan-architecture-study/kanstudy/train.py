import concurrent.futures
import contextlib
import fcntl
import json
import platform
import time
import numpy as np
import torch

from .common import candidates, checksum, code_revision, config, digest, nparams, output, read, state, table, write
from .model import KAN


def device_info(device):
    if device == 'mps' and (not torch.backends.mps.is_available()):
        raise ValueError('MPS unavailable; use --device cpu')
    if device.startswith('cuda') and (not torch.cuda.is_available()):
        raise ValueError('CUDA unavailable; use --device cpu')
    return dict(
        device=device,
        hardware=torch.cuda.get_device_name(device) if device.startswith('cuda') else f'{platform.system()} {platform.machine()} {platform.processor()}',
        python=platform.python_version(),
        torch_version=str(torch.__version__),
        numpy_version=np.__version__,
        os_version=platform.platform(),
    )


def sync(device):
    if device == 'mps':
        torch.mps.synchronize()
    if device.startswith('cuda'):
        torch.cuda.synchronize(device)


@contextlib.contextmanager
def lock(path, blocking=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


@torch.no_grad()
def predict(net, X, device, batch):
    net.eval()
    return torch.cat([net(torch.as_tensor(X[start:start + batch], device=device)).cpu() for start in range(0, len(X), batch)]).numpy().astype('float64')


def metrics(y, pred, sd):
    err = pred - y
    rmse = float(np.sqrt(np.mean(err ** 2)))
    if not np.isfinite(rmse):
        raise FloatingPointError('nonfinite prediction metric')
    return dict(nrmse=rmse / sd, rmse=rmse, mae=float(np.mean(np.abs(err))))


def train_one(prep, dest, cfg, aid, seed, device, threads):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    train = np.load(prep / 'X_train.npy')
    val = np.load(prep / 'X_val.npy')
    meta = read(prep / 'prep.json')
    mu, sd = (meta['y_mean'], meta['y_std'])
    yt = (np.load(prep / 'y_train.npy') - mu) / sd
    yv = np.load(prep / 'y_val.npy')
    net = KAN(train.shape[1], aid).to(device)
    params = sum((p.numel() for p in net.parameters()))
    if params != nparams(train.shape[1], aid):
        raise RuntimeError('analytic parameter count mismatch')
    opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    order = np.random.default_rng(seed)
    batch = cfg['batch']
    best = float('inf')
    start = time.perf_counter()
    for epoch in range(1, cfg['epochs'] + 1):
        net.train()
        ids = order.permutation(len(train))
        for begin in range(0, len(ids), batch):
            if cfg['timeout_seconds'] and time.perf_counter() - start > cfg['timeout_seconds']:
                raise TimeoutError('per-fit training time budget')
            ix = ids[begin:begin + batch]
            x = torch.from_numpy(train[ix]).to(device)
            y = torch.as_tensor(yt[ix], dtype=torch.float32, device=device)
            opt.zero_grad(set_to_none=True)
            loss = (net(x) - y).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite training loss')
            loss.backward()
            opt.step()
        score = metrics(yv, mu + sd * predict(net, val, device, batch), sd)
        if score['nrmse'] < best:
            best = score['nrmse']
            best_epoch = epoch
            best_metrics = score
            weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        elif epoch - best_epoch >= cfg['patience']:
            break
    sync(device)
    seconds = time.perf_counter() - start
    net.load_state_dict(weights)
    with output(dest / 'best.pt') as p:
        torch.save(weights, p)
    # Fixed training-only prefix, including all rows for small tasks.
    grid = net.grid_stats(torch.from_numpy(train[:4096]).to(device), min(batch, 256))
    t = time.perf_counter()
    predict(net, val, device, batch)
    sync(device)
    return dict(
        **{'val_' + k: v for k, v in best_metrics.items()},
        training_seconds=seconds,
        inference_seconds_per_1000=(time.perf_counter() - t) * 1000 / len(val),
        epochs=epoch,
        best_epoch=best_epoch,
        parameter_count=params,
        hidden_grid_json=json.dumps(grid),
    )


def fit_item(job):
    root, ds, aid, seed, device, threads, retry = job
    cfg = config(root)
    prep = root / 'prepared' / ds
    meta = read(prep / 'prep.json')
    dest = root / 'runs' / ds / aid / str(seed)
    path = dest / 'run.json'
    rec = dict(
        dataset_id=ds,
        architecture_id=aid,
        seed=seed,
        preprocess_hash=meta['preprocess_hash'],
        code_revision=code_revision(),
        recipe_hash=digest(cfg),
        parameter_count=nparams(meta['encoder']['dim'], aid),
        **device_info(device),
    )
    with lock(dest / '.lock') as owned:
        if not owned:
            return 'busy'
        if path.exists():
            old = read(path)
            if any((old.get(k) != rec[k] for k in (
                'preprocess_hash',
                'recipe_hash',
                'code_revision',
                'device',
            ))):
                raise ValueError('run signature changed; use a fresh work directory')
            if old['status'] == 'ok':
                if not (dest / 'best.pt').exists():
                    raise ValueError('cached fit lacks checkpoint')
                return 'cached'
            if old['status'] == 'failed' and (not retry):
                return 'failed-cached'
        start = time.perf_counter()
        write(path, {**rec, 'status': 'running', 'failure_reason': ''})
        try:
            outcome = train_one(prep, dest, cfg, aid, seed, device, threads)
            rec.update(outcome, status='ok', failure_reason='')
        except (RuntimeError,MemoryError,FloatingPointError,ValueError,TimeoutError,OSError) as exc:
            rec.update(status='failed', failure_reason=f'{type(exc).__name__}: {exc}')
        rec['elapsed_seconds'] = time.perf_counter() - start
        write(path, rec)
        return rec['status']


def verify_protocol(root):
    p = read(root / 'protocol.json')
    if p['config'] != config(root) or p['code_revision'] != code_revision() or p['split_hash'] != digest(read(root / 'meta_split.json')):
        raise ValueError('protocol/code changed since audit; start a new work directory')
    return p


def sweep(root, part, device, jobs=1, threads=1, retry=False, limit=None, datasets=None, architectures=None):
    if jobs < 1 or threads < 1:
        raise ValueError('jobs and threads must be positive')
    protocol = verify_protocol(root)
    cfg = config(root)
    device_info(device)
    split = read(root / 'meta_split.json')
    if part != 'development' and (not (root / 'frozen.json').exists()):
        raise ValueError('train and freeze selectors before the held-dataset sweep')
    if device != 'cpu' and jobs != 1:
        raise ValueError('use one worker per accelerator')
    state(
        root,
        'backend.json',
        dict(device=device, threads=threads, **{k: v for k, v in device_info(device).items() if k != 'device'}),
    )
    dataset_ids = list(split[part])
    if datasets:
        wanted = set(datasets)
        unknown = wanted - set(dataset_ids)
        if unknown:
            raise ValueError(f'unknown {part} datasets: {sorted(unknown)[:5]}')
        dataset_ids = [d for d in dataset_ids if d in wanted]
    for ds in dataset_ids:
        prep = root / 'prepared' / ds
        if checksum(prep / 'prep.json') != protocol['inputs'][ds]:
            raise ValueError(f'{ds}: preprocessing state changed')
        if any((checksum(prep / name) != h for name, h in read(prep / 'prep.json')['prepared_hashes'].items())):
            raise ValueError(f'{ds}: prepared data changed')
    if part == 'development' and (root / 'frozen.json').exists() and retry:
        raise ValueError('development labels already frozen; use a new study for changed labels')
    if part != 'development' and (root / f'{part}_selection_lock.json').exists() and retry:
        raise ValueError('held-task choices already frozen; use a new study for changed labels')
    archs = list(architectures) if architectures else candidates(root)
    missing = [a for a in archs if a not in set(candidates(root))]
    if missing:
        raise ValueError(f'architectures not in study space: {missing[:5]}')
    tasks = [(root, ds, aid, s, device, threads, retry) for ds in dataset_ids for aid in archs for s in cfg['seeds']]
    if limit is not None:
        if limit < 1:
            raise ValueError('--limit must be positive')
        tasks = tasks[:limit]
    result = {}
    guard = lock(root / (device.replace(':', '-') + '.lock')) if device != 'cpu' else contextlib.nullcontext(True)
    with guard as owned:
        if not owned:
            raise ValueError('another worker is using this accelerator in this work directory')
        with contextlib.ExitStack() as stack:
            seq = map(fit_item, tasks) if jobs == 1 else stack.enter_context(concurrent.futures.ProcessPoolExecutor(jobs)).map(fit_item, tasks)
            for i, s in enumerate(seq, 1):
                result[s] = result.get(s, 0) + 1
                if i % 36 == 0:
                    print(f'{part}: {i}/{len(tasks)} {result}', flush=True)
    print(result, flush=True)


def build_table(root):
    import pyarrow as pa
    import pyarrow.parquet as pq
    cfg = config(root)
    split = read(root / 'meta_split.json')
    records = []
    scores = []
    coverage = []
    for part in ('development', 'holdout', 'external'):
        for ds in split[part]:
            for aid in candidates(root):
                runs = []
                for s in cfg['seeds']:
                    p = root / 'runs' / ds / aid / str(s) / 'run.json'
                    if not p.exists():
                        continue
                    r = read(p)
                    test = p.with_name('test.json')
                    if test.exists():
                        r.update({k: v for k, v in read(test).items() if k.startswith('test_')})
                    records.append({**r, 'partition': part})
                    if r['status'] == 'ok':
                        runs.append(r)
                if len(runs) == len(cfg['seeds']):
                    v = np.array([r['val_nrmse'] for r in runs])
                    scores.append(dict(
                        dataset_id=ds,
                        partition=part,
                        architecture_id=aid,
                        mean_val_nrmse=float(v.mean()),
                        sd_val_nrmse=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                        seeds=len(runs),
                    ))
                coverage.append(dict(
                    dataset_id=ds,
                    architecture_id=aid,
                    partition=part,
                    expected=len(cfg['seeds']),
                    successful=len(runs),
                ))
    table(root / 'coverage.csv', coverage)
    table(root / 'candidate_means.csv', scores)
    table(root / 'kan_runs.csv', records)
    if records:
        keys = sorted(set().union(*(r.keys() for r in records)))
        with output(root / 'kan_runs.parquet') as path:
            pq.write_table(pa.Table.from_pylist([{k: r.get(k) for k in keys} for r in records]), path)
    return records
