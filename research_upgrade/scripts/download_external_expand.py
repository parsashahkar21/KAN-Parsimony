#!/usr/bin/env python3
"""Download OpenML regression suites for Priority-2 external expansion.

Default suites (documented, frozen candidate sources):
  - 455: New_OpenML_Suite_2025_regression (43 tasks)
  - 269: AutoML Benchmark Regression (33 tasks)
  - 297: Tabular benchmark numerical regression (Grinsztajn-style)
  - 335: Tabular benchmark categorical regression

Writes into --work/raw/oml_<task_id>/ using the same N/C/y split layout as CTR23.
Does NOT admit or train. Overlap audit is a separate step.

Split protocol (frozen before outcomes):
  - Prefer OpenML task outer split repeat0/fold0/sample0 when available
  - Else: 64/16/20 random split with seed 3847 (same inner seed as CTR23 val holdout)
  - Inner val from outer train with test_size=0.2, random_state=3847 when using OpenML outer
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "kan-architecture-study"
sys.path.insert(0, str(STUDY))

from kanstudy.common import array_file, digest, read, rows, state, table, write  # noqa: E402


DEFAULT_SUITES = (455, 269, 297, 335)
# Pre-download size gate (Amendment A4): keep tasks near CTR23 scale.
# Hard skip avoids multi-GB text dumps that blow disk before admission.
MAX_QUALITY_ROWS = 150_000
MAX_FEATURES_HINT = 512


def download_task(tid: int, dest: Path, inner_seed: int = 3847, skip_log: Path | None = None):
    import openml
    from sklearn.model_selection import train_test_split
    import pandas as pd

    p = dest / f"oml_{tid}"
    if (p / "info.json").exists():
        return read(p / "info.json")
    if skip_log and skip_log.exists():
        skipped = {int(r["task_id"]) for r in rows(skip_log) if r.get("task_id")}
        if int(tid) in skipped:
            raise ValueError(f"previously skipped task {tid}")

    t = openml.tasks.get_task(tid)
    ttype = str(getattr(t, "task_type", "") or getattr(t, "task_type_id", "") or "")
    if "classif" in ttype.lower():
        raise ValueError(f"non-regression task type: {ttype}")
    ds = t.get_dataset()
    # Metadata gate before materializing full tables
    n_meta = getattr(ds, "qualities", None) or {}
    n_rows = None
    for key in ("NumberOfInstances", "number_of_instances"):
        if key in n_meta:
            try:
                n_rows = int(float(n_meta[key]))
            except Exception:
                n_rows = None
            break
    if n_rows is None:
        n_rows = getattr(ds, "n_instances", None) or getattr(ds, "nrows", None)
        try:
            n_rows = int(n_rows) if n_rows is not None else None
        except Exception:
            n_rows = None
    n_feat = None
    for key in ("NumberOfFeatures", "number_of_features"):
        if key in n_meta:
            try:
                n_feat = int(float(n_meta[key]))
            except Exception:
                n_feat = None
            break
    if n_rows is not None and n_rows > MAX_QUALITY_ROWS:
        raise ValueError(f"too many rows ({n_rows}>{MAX_QUALITY_ROWS}); skip before download")
    if n_feat is not None and n_feat > MAX_FEATURES_HINT:
        raise ValueError(f"too many features ({n_feat}>{MAX_FEATURES_HINT}); skip before download")

    X, y, _, _ = ds.get_data(target=t.target_name, dataset_format="dataframe")
    if len(X) > MAX_QUALITY_ROWS:
        raise ValueError(f"materialized rows {len(X)}>{MAX_QUALITY_ROWS}")
    # Ensure series
    if hasattr(y, "iloc"):
        y_ser = y
    else:
        y_ser = pd.Series(y)

    try:
        outer, te = t.get_train_test_split_indices(repeat=0, fold=0, sample=0)
        outer = np.asarray(outer)
        te = np.asarray(te)
        tr, va = train_test_split(outer, test_size=0.2, random_state=inner_seed)
        split_mode = "openml_outer_r0f0s0_inner3847"
    except Exception:
        idx = np.arange(len(X))
        tr_te, te = train_test_split(idx, test_size=0.2, random_state=inner_seed)
        tr, va = train_test_split(tr_te, test_size=0.2, random_state=inner_seed)
        split_mode = "random_64_16_20_seed3847"

    if set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te):
        raise ValueError("overlapping split indices")

    nums = list(X.select_dtypes(include=np.number).columns)
    cats = [c for c in X.columns if c not in nums]
    ver = getattr(ds, "version", None)
    try:
        ver_i = int(ver) if ver is not None else -1
    except Exception:
        ver_i = -1
    info = dict(
        name=str(ds.name),
        openml_id=int(ds.dataset_id),
        data_version=ver_i,
        task_id=int(tid),
        task_type="regression",
        openml_task_type=ttype,
        target=str(t.target_name),
        feature_names=list(map(str, X.columns)),
        n_num_features=len(nums),
        n_cat_features=len(cats),
        categorical_names=list(map(str, cats)),
        url=f"https://www.openml.org/t/{tid}",
        data_md5=getattr(ds, "md5_checksum", None),
        split_hash=digest([list(map(int, s)) for s in (tr, va, te)]),
        split_mode=split_mode,
        suite_source="external_expand",
    )
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp) / "task"
        stage.mkdir()
        for s, ix in [("train", tr), ("val", va), ("test", te)]:
            a = X.iloc[ix]
            if nums:
                array_file(stage / f"N_{s}.npy", a[nums].to_numpy(dtype=float, na_value=np.nan))
            if cats:
                cc = a[cats].astype(object).where(pd.notna(a[cats]), "").astype(str)
                array_file(stage / f"C_{s}.npy", cc.to_numpy(dtype=str))
            array_file(stage / f"y_{s}.npy", np.asarray(y_ser.iloc[ix], dtype=float))
        write(stage / "info.json", info)
        if p.exists():
            shutil.rmtree(p)
        stage.rename(p)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=STUDY / "external_expand")
    ap.add_argument("--suites", type=int, nargs="+", default=list(DEFAULT_SUITES))
    ap.add_argument("--limit", type=int, default=0, help="optional max tasks (0=all)")
    args = ap.parse_args()
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    cfg_src = STUDY / "kanstudy" / "configs" / "external.json"
    cfg_dst = work / "config.json"
    if not cfg_dst.exists():
        shutil.copy2(cfg_src, cfg_dst)
        # bump seeds in a sidecar note; keep training config identical to CTR23
        note = json.loads(cfg_dst.read_text())
        note["profile"] = "external-expand-v1"
        note["seeds"] = [17, 43, 71, 101, 137]
        write(cfg_dst, note)

    import openml

    all_tasks = []
    suite_map = {}
    for sid in args.suites:
        suite = openml.study.get_suite(int(sid))
        tids = list(map(int, suite.tasks))
        suite_map[str(sid)] = dict(name=getattr(suite, "name", str(sid)), tasks=tids)
        all_tasks.extend(tids)
    # unique preserve order
    seen = set()
    tasks = []
    for t in all_tasks:
        if t not in seen:
            seen.add(t)
            tasks.append(t)
    if args.limit:
        tasks = tasks[: args.limit]

    # Do not re-freeze expand_suites.json if it already exists; append gate note.
    suites_path = work / "sources" / "expand_suites.json"
    payload = dict(
        suites=suite_map,
        tasks=tasks,
        inner_seed=3847,
        max_quality_rows=MAX_QUALITY_ROWS,
        max_features_hint=MAX_FEATURES_HINT,
    )
    if suites_path.exists():
        write(work / "sources" / "expand_suites_gate_note.json", payload)
    else:
        state(work, "sources/expand_suites.json", payload)
    dest = work / "raw" / "expand"
    dest.mkdir(parents=True, exist_ok=True)
    # clear incomplete tempfile stages from prior interrupted runs
    for tmp in dest.glob("tmp*"):
        shutil.rmtree(tmp, ignore_errors=True)
    skip_log = work / "sources" / "expand_skipped.csv"
    inventory = []
    skipped_rows = list(rows(skip_log)) if skip_log.exists() else []
    skipped_ids = {int(r["task_id"]) for r in skipped_rows if r.get("task_id")}
    for i, tid in enumerate(tasks, 1):
        print(f"[{i}/{len(tasks)}] task {tid}", flush=True)
        if int(tid) in skipped_ids:
            inventory.append(dict(task_id=tid, download_error="previously skipped"))
            print("  SKIP previously recorded", flush=True)
            continue
        try:
            info = download_task(tid, dest, skip_log=skip_log)
            inventory.append(info)
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            inventory.append(dict(task_id=tid, download_error=msg))
            skipped_rows.append(dict(task_id=tid, reason=msg))
            skipped_ids.add(int(tid))
            table(skip_log, skipped_rows)
            print("  ERROR", exc, flush=True)
    table(work / "sources" / "expand_acquisition.csv", inventory)
    ok = sum(1 for r in inventory if "download_error" not in r)
    print(f"Downloaded OK {ok}/{len(inventory)} under {work}", flush=True)


if __name__ == "__main__":
    main()
