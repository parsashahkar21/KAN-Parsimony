#!/usr/bin/env python3
"""Pre-outcome refinement of external_expand admissions.

Removes verified source variants / partial overlaps missed by the first pass.
Does NOT inspect any expand training/test model outcomes.
Writes Amendment A5 artifacts and rewrites meta_split / protocol / frozen.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "kan-architecture-study"
OUT = ROOT / "research_upgrade" / "artifacts" / "overlap"
sys.path.insert(0, str(STUDY))

from kanstudy.common import checksum, code_revision, config, digest, read, state, table, write  # noqa: E402
from scripts.parsimony_lib import frozen_policy, write_json  # noqa: E402


def slug(s: str) -> str:
    return re.sub("[^a-z0-9]+", "", str(s).lower())


def y_all(root: Path, raw_rel: str) -> np.ndarray:
    p = root / raw_rel
    return np.sort(np.concatenate([np.load(p / f"y_{s}.npy") for s in ("train", "val", "test")]))


def sizes(root: Path, raw_rel: str):
    p = root / raw_rel
    return {s: int(np.load(p / f"y_{s}.npy").shape[0]) for s in ("train", "val", "test")}


FAMILY_DENY = {
    # verified or strongly evidenced related to development/CTR23
    "superconduct": "exact target multiset match vs CTR23 superconductivity",
    "superconductivity": "CTR23/TALENT family",
    "california": "same split sizes / features as CTR23 california_housing (target transform variant)",
    "californiahousing": "CTR23 california_housing family",
    "winequality": "partial row-sketch overlap with TALENT Wine_Quality_*",
    "housesales": "related to TALENT house_sales_reduced / houses family",
    "bikesharingdemand": "related to TALENT Kaggle_bike_sharing_demand_challange",
    "boston": "classic Boston housing; exclude as UCI legacy duplicate risk",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=STUDY / "external_expand")
    args = ap.parse_args()
    work = args.work
    OUT.mkdir(parents=True, exist_ok=True)

    adm = list(csv.DictReader(open(work / "admission_manifest.csv")))
    ctr = {r["dataset_id"]: r for r in csv.DictReader(open(STUDY / "external_ctr23" / "data_manifest.csv"))}

    evidence = []
    keep = []
    drop = []

    # Explicit deep checks for known expand ids
    deep = [
        ("expand-oml_361088", "ctr23-361242", "superconduct_vs_ctr23"),
        ("expand-oml_361089", "ctr23-361255", "california_vs_ctr23"),
    ]
    deep_drop = set()
    for eid, cid, tag in deep:
        eraw = f"raw/expand/{eid.split('-', 1)[1]}"
        craw = ctr[cid]["raw_dir"]
        ya, yb = y_all(work, eraw), y_all(STUDY / "external_ctr23", craw)
        sa, sb = sizes(work, eraw), sizes(STUDY / "external_ctr23", craw)
        same_y = len(ya) == len(yb) and np.allclose(ya, yb, rtol=0, atol=1e-5)
        same_split = sa == sb
        reason = None
        if same_y:
            reason = f"verified exact target multiset vs {cid}"
        elif same_split:
            reason = f"verified identical split sizes vs {cid} (source variant / transform)"
        if reason:
            deep_drop.add(eid)
            evidence.append(dict(dataset_id=eid, tag=tag, reason=reason, same_y=int(same_y), same_split=int(same_split)))

    for r in adm:
        if r["status"] != "admitted":
            drop.append({**r, "refine_status": "already_excluded"})
            continue
        did = r["dataset_id"]
        sn = slug(r["name"])
        reason = None
        if did in deep_drop:
            reason = next(e["reason"] for e in evidence if e["dataset_id"] == did)
        else:
            for key, why in FAMILY_DENY.items():
                if sn == key or key in sn:
                    reason = why
                    break
        if reason:
            drop.append({**r, "refine_status": "excluded_preoutcome", "refine_reason": reason})
            evidence.append(dict(dataset_id=did, name=r["name"], reason=reason))
        else:
            keep.append(r)

    admitted_ids = sorted(r["dataset_id"] for r in keep)
    # rewrite admission table
    refined = []
    for r in adm:
        if r["dataset_id"] in {x["dataset_id"] for x in keep}:
            refined.append({**r, "status": "admitted", "reason": r.get("reason", "") + " | refine_keep"})
        elif r["status"] == "admitted":
            why = next(d.get("refine_reason", "refined out") for d in drop if d["dataset_id"] == r["dataset_id"] and d.get("refine_status") == "excluded_preoutcome")
            refined.append({**r, "status": "excluded", "reason": f"pre-outcome refine: {why}"})
        else:
            refined.append(r)

    table(work / "admission_manifest_refined.csv", refined)
    table(OUT / "expand_admission_refined.csv", refined)
    write(OUT / "expand_refine_evidence.json", dict(evidence=evidence, n_keep=len(admitted_ids), n_dropped=len(adm) - len(admitted_ids) - sum(1 for r in adm if r["status"] != "admitted")))

    # Rebuild frozen split/protocol (still pre-outcome)
    for name in ("meta_split.json", "protocol.json", "frozen.json", "parsimony_policy.json"):
        (work / name).unlink(missing_ok=True)

    cfg = config(work)
    groups = {}
    for r in keep:
        groups[r["dataset_id"]] = slug(r["name"])
    split = dict(
        seed=cfg["split_seed"],
        development=[],
        holdout=[],
        external=admitted_ids,
        groups=groups,
        note="Confirmatory expand cohort after pre-outcome refine A5; frozen before training outcomes.",
        membership_sha256=hashlib.sha256(json.dumps(admitted_ids, separators=(",", ":")).encode()).hexdigest(),
    )
    state(work, "meta_split.json", split)
    policy = frozen_policy()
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
                for r in keep
                if (work / "prepared" / r["dataset_id"] / "prep.json").exists()
            },
            n_external_admitted=len(admitted_ids),
            note="Expand confirmatory cohort frozen after A5 refine; before training outcomes.",
            membership_sha256=split["membership_sha256"],
        ),
    )
    write(
        work / "admission_summary.json",
        dict(n_admitted=len(admitted_ids), admitted=admitted_ids, n_excluded_total=len(refined) - len(admitted_ids)),
    )
    write(OUT / "expand_admission_summary.json", dict(n_admitted=len(admitted_ids), admitted=admitted_ids, membership_sha256=split["membership_sha256"]))
    print(json.dumps(dict(n_admitted=len(admitted_ids), membership_sha256=split["membership_sha256"], dropped=[e for e in evidence]), indent=2))


if __name__ == "__main__":
    main()
