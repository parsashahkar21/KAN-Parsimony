#!/usr/bin/env python3
"""Admit/exclude OpenML-CTR23 tasks against the frozen 88 TALENT primary corpus.

Applies the same automatic regression admission checks as kanstudy.data.inspect_task,
then excludes OpenML overlaps, duplicates, and shared source-group families with the
original TALENT study. Writes manifests, meta_split (external-only), protocol, and a
parsimony frozen policy stub. Never touches primary/ or primary_wide/.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kanstudy.common import checksum, code_revision, config, digest, rows, state, table, write
from kanstudy.data import inspect_task, overlap, slug
from scripts.parsimony_lib import frozen_policy, write_json


def talent_reference(manifest_path):
    rows_ = [r for r in rows(manifest_path) if r.get('status') == 'admitted' and r.get('source') == 'talent']
    if len(rows_) != 88:
        raise ValueError(f'expected 88 admitted TALENT tasks, found {len(rows_)} in {manifest_path}')
    return rows_


def related_group(a_group, b_group):
    a, b = slug(a_group), slug(b_group)
    if not a or not b:
        return False
    if a == b:
        return True
    # primary uses prefixes like related:2dplanes
    return a.replace('related', '') == b.replace('related', '') and a.replace('related', '') != ''


def decide(records, talent):
    decisions = []
    talent_by_id = {str(r.get('original_id', '')): r for r in talent if r.get('original_id')}
    for r in records:
        rec = dict(r)
        if rec.get('status') == 'excluded':
            decisions.append(rec)
            continue
        reason = ''
        oid = str(rec.get('original_id') or '')
        if oid and oid in talent_by_id:
            reason = f"OpenML data ID overlap with {talent_by_id[oid]['dataset_id']}"
        if not reason:
            for t in talent:
                why = overlap(
                    {**rec, 'row_sketch': rec.get('row_sketch', [])},
                    {**t, 'row_sketch': []},
                )
                if why:
                    reason = f'{why} vs {t["dataset_id"]}'
                    break
                if related_group(rec.get('source_group', ''), t.get('source_group', '')):
                    reason = f'source-group family vs {t["dataset_id"]} ({t["source_group"]})'
                    break
                if slug(rec.get('original_name', '')) == slug(t.get('original_name', '')):
                    reason = f'normalized name vs {t["dataset_id"]}'
                    break
        if reason:
            rec.update(status='excluded', reason=reason)
        else:
            rec.update(status='admitted', reason='CTR23 regression; passes size/schema; no TALENT overlap')
        decisions.append(rec)

    # Within-CTR23 duplicates
    admitted = [r for r in decisions if r['status'] == 'admitted']
    for a, b in itertools.combinations(admitted, 2):
        why = overlap(a, b) or (related_group(a['source_group'], b['source_group']) and 'source group')
        if not why:
            continue
        for r in decisions:
            if r['dataset_id'] == b['dataset_id'] and r['status'] == 'admitted':
                r.update(status='excluded', reason=f'duplicate of {a["dataset_id"]}: {why}')
    return decisions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, default=Path('external_ctr23'))
    p.add_argument('--talent-manifest', type=Path, default=Path('primary/data_manifest.csv'))
    p.add_argument('--force', action='store_true', help='rebuild manifests even if meta_split exists')
    a = p.parse_args()
    work = a.work
    if (work / 'meta_split.json').exists() and not a.force:
        raise SystemExit('meta_split already frozen; pass --force to rebuild in this work directory')
    if not (work / 'raw' / 'ctr23').exists():
        raise SystemExit('run scripts/download_ctr23.py first')
    if not (work / 'config.json').exists():
        raise SystemExit('missing config.json; run download_ctr23.py first')
    if a.force:
        for name in ('meta_split.json', 'protocol.json', 'frozen.json', 'parsimony_policy.json'):
            (work / name).unlink(missing_ok=True)

    cfg = config(work)
    talent = talent_reference(a.talent_manifest)
    raw_tasks = sorted((work / 'raw' / 'ctr23').glob('*/info.json'))
    if not raw_tasks:
        raise SystemExit('no CTR23 tasks under raw/ctr23')
    inspected = [inspect_task(work, p.parent, cfg) for p in raw_tasks]
    decided = decide(inspected, talent)

    pairs = []
    for x, y in itertools.combinations(decided, 2):
        why = overlap(x, y)
        if why:
            pairs.append(dict(first=x['dataset_id'], second=y['dataset_id'], reason=why))
    for t in talent:
        for r in decided:
            why = overlap(r, t) or (
                'source-group family' if related_group(r.get('source_group', ''), t.get('source_group', '')) else ''
            )
            if why:
                pairs.append(dict(first=r['dataset_id'], second=t['dataset_id'], reason=why))

    for r in decided:
        r.pop('row_sketch', None)

    table(work / 'data_manifest.csv', decided)
    table(work / 'overlap.csv', pairs, ['first', 'second', 'reason'])
    admission = [
        dict(
            dataset_id=r['dataset_id'],
            openml_id=r.get('original_id', ''),
            task_id=r.get('task_id', ''),
            name=r.get('original_name', ''),
            status=r['status'],
            reason=r.get('reason', ''),
            n_train=r.get('n_train', ''),
            n_val=r.get('n_val', ''),
            n_test=r.get('n_test', ''),
            raw_features=r.get('raw_features', ''),
            encoded_features=r.get('encoded_features', ''),
        )
        for r in decided
    ]
    table(work / 'admission_manifest.csv', admission)
    admitted = sorted(r['dataset_id'] for r in decided if r['status'] == 'admitted')
    excluded = [r for r in decided if r['status'] == 'excluded']
    split = dict(
        seed=cfg['split_seed'],
        development=[],
        holdout=[],
        external=admitted,
        groups={r['dataset_id']: r['source_group'] for r in decided if r['status'] == 'admitted'},
    )
    state(work, 'meta_split.json', split)
    policy = frozen_policy()
    state(work, 'frozen.json', policy)
    write_json(work / 'parsimony_policy.json', policy)
    state(
        work,
        'protocol.json',
        dict(
            config=cfg,
            code_revision=code_revision(),
            split_hash=digest(split),
            inputs={
                r['dataset_id']: checksum(work / 'prepared' / r['dataset_id'] / 'prep.json')
                for r in decided
                if r['status'] == 'admitted'
            },
            talent_reference=str(a.talent_manifest),
            n_talent_reference=len(talent),
            n_ctr23_inspected=len(decided),
            n_external_admitted=len(admitted),
            n_external_excluded=len(excluded),
        ),
    )
    summary = dict(
        inspected=len(decided),
        admitted=len(admitted),
        excluded=len(excluded),
        admitted_ids=admitted,
    )
    write(work / 'admission_summary.json', summary)
    print(json_dumps(summary))


def json_dumps(obj):
    import json
    return json.dumps(obj, indent=2)


if __name__ == '__main__':
    main()
