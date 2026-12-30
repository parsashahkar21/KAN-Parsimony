#!/usr/bin/env python3
"""Admit/exclude external_expand tasks against TALENT + CTR23 with full sketches.

Frozen before confirmatory outcomes. Does not touch primary*/external_ctr23 freezes.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "kan-architecture-study"
OUT = ROOT / "research_upgrade" / "artifacts" / "overlap"
sys.path.insert(0, str(STUDY))

from kanstudy.common import checksum, code_revision, config, digest, rows, state, table, write  # noqa: E402
from kanstudy.data import inspect_task, overlap, slug  # noqa: E402
from scripts.parsimony_lib import frozen_policy, write_json  # noqa: E402


def related_group(a_group, b_group):
    a, b = slug(a_group), slug(b_group)
    if not a or not b:
        return False
    if a == b:
        return True
    return a.replace("related", "") == b.replace("related", "") and a.replace("related", "") != ""


def load_reference(manifest_paths):
    ref = []
    for p in manifest_paths:
        for r in rows(p):
            if r.get("status") == "admitted":
                ref.append(r)
    return ref


def decide(records, refs):
    by_oid = {str(r.get("original_id", "")): r for r in refs if r.get("original_id")}
    decisions = []
    for r in records:
        rec = dict(r)
        if rec.get("status") == "excluded":
            decisions.append(rec)
            continue
        reason = ""
        oid = str(rec.get("original_id") or "")
        if oid and oid in by_oid:
            reason = f"OpenML data ID overlap with {by_oid[oid]['dataset_id']}"
        if not reason:
            for t in refs:
                why = overlap(
                    {**rec, "row_sketch": rec.get("row_sketch", [])},
                    {**t, "row_sketch": t.get("row_sketch", [])},
                )
                if why:
                    reason = f"{why} vs {t['dataset_id']}"
                    break
                if related_group(rec.get("source_group", ""), t.get("source_group", "")):
                    reason = f"source-group family vs {t['dataset_id']}"
                    break
                if slug(rec.get("original_name", "")) == slug(t.get("original_name", "")):
                    reason = f"normalized name vs {t['dataset_id']}"
                    break
        if reason:
            rec.update(status="excluded", reason=reason)
        else:
            rec.update(status="admitted", reason="passes size/schema; no reference overlap detected")
        decisions.append(rec)

    admitted = [r for r in decisions if r["status"] == "admitted"]
    for a, b in itertools.combinations(admitted, 2):
        why = overlap(a, b) or (related_group(a.get("source_group", ""), b.get("source_group", "")) and "source group")
        if not why:
            continue
        for r in decisions:
            if r["dataset_id"] == b["dataset_id"] and r["status"] == "admitted":
                r.update(status="excluded", reason=f"duplicate of {a['dataset_id']}: {why}")
    return decisions


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=STUDY / "external_expand")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    work = args.work
    if (work / "meta_split.json").exists() and not args.force:
        raise SystemExit("meta_split frozen; pass --force to rebuild")
    if args.force:
        for name in ("meta_split.json", "protocol.json", "frozen.json", "parsimony_policy.json"):
            (work / name).unlink(missing_ok=True)

    cfg = config(work)
    # Prefer manifests that still may lack sketches; inspect_task recomputes sketches for expand tasks.
    refs = load_reference(
        [
            STUDY / "primary_wide" / "data_manifest.csv",
            STUDY / "external_ctr23" / "data_manifest.csv",
        ]
    )
    raw_tasks = sorted((work / "raw" / "expand").glob("*/info.json"))
    if not raw_tasks:
        raise SystemExit("no expand tasks; run download_external_expand.py first")

    inspected = []
    for info in raw_tasks:
        # inspect_task expects identifier source-name; raw layout expand/oml_TID
        rec = inspect_task(work, info.parent, cfg)
        inspected.append(rec)

    decided = decide(inspected, refs)
    pairs = []
    for x, y in itertools.combinations(decided, 2):
        why = overlap(x, y)
        if why:
            pairs.append(dict(first=x["dataset_id"], second=y["dataset_id"], reason=why))
    for t in refs:
        for r in decided:
            why = overlap(r, {**t, "row_sketch": t.get("row_sketch", [])}) or (
                "source-group family" if related_group(r.get("source_group", ""), t.get("source_group", "")) else ""
            )
            if why:
                pairs.append(dict(first=r["dataset_id"], second=t["dataset_id"], reason=why))

    for r in decided:
        r.pop("row_sketch", None)
    table(work / "data_manifest.csv", decided)
    table(work / "overlap.csv", pairs, ["first", "second", "reason"])
    admission = [
        dict(
            dataset_id=r["dataset_id"],
            openml_id=r.get("original_id", ""),
            task_id=r.get("task_id", ""),
            name=r.get("original_name", ""),
            status=r["status"],
            reason=r.get("reason", ""),
            n_train=r.get("n_train", ""),
            n_val=r.get("n_val", ""),
            n_test=r.get("n_test", ""),
            raw_features=r.get("raw_features", ""),
            encoded_features=r.get("encoded_features", ""),
        )
        for r in decided
    ]
    table(work / "admission_manifest.csv", admission)
    admitted = sorted(r["dataset_id"] for r in decided if r["status"] == "admitted")
    excluded = [r for r in decided if r["status"] == "excluded"]
    split = dict(
        seed=cfg["split_seed"],
        development=[],
        holdout=[],
        external=admitted,
        groups={r["dataset_id"]: r.get("source_group", "") for r in decided if r["status"] == "admitted"},
        note="Confirmatory expand cohort; membership frozen before training outcomes.",
    )
    state(work, "meta_split.json", split)
    policy = frozen_policy()
    # Keep historical frozen portfolio; do not retune on expand outcomes.
    state(work, "frozen.json", policy)
    write_json(work / "parsimony_policy.json", policy)
    state(
        work,
        "protocol.json",
        dict(
            config=cfg,
            code_revision=code_revision(),
            split_hash=digest(split),
            inputs={
                r["dataset_id"]: checksum(work / "prepared" / r["dataset_id"] / "prep.json")
                for r in decided
                if r["status"] == "admitted"
            },
            n_inspected=len(decided),
            n_external_admitted=len(admitted),
            n_external_excluded=len(excluded),
            note="Expand confirmatory cohort frozen before training outcomes.",
        ),
    )
    write(
        work / "admission_summary.json",
        dict(n_inspected=len(decided), n_admitted=len(admitted), n_excluded=len(excluded), admitted=admitted),
    )
    # also copy summary into research_upgrade artifacts
    OUT.mkdir(parents=True, exist_ok=True)
    table(OUT / "expand_admission_manifest.csv", admission)
    write(OUT / "expand_admission_summary.json", dict(n_admitted=len(admitted), admitted=admitted, n_excluded=len(excluded)))
    print(f"Admitted {len(admitted)} / {len(decided)}; excluded {len(excluded)}", flush=True)


if __name__ == "__main__":
    main()
