#!/usr/bin/env python3
"""Phase A: comprehensive dataset overlap / family audit for CPAL upgrade.

Recomputes fingerprints and row multisets from raw arrays. Does not modify
primary/, primary_wide/, or external_ctr23/ frozen manifests.

Outputs under research_upgrade/artifacts/overlap/.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "kan-architecture-study"
OUT = ROOT / "research_upgrade" / "artifacts" / "overlap"
sys.path.insert(0, str(STUDY))

from kanstudy.common import digest, rows, table, write  # noqa: E402
from kanstudy.data import load_cat, read_split, signature, slug, token  # noqa: E402


FAMILY_RULES = [
    # (family_id, predicate on lowered name+group string)
    ("synthetic_friedman", lambda s: any(x in s for x in ("2dplanes", "fried", " mv", "/mv", "talent-mv", "bng(mv)", "bng_mv"))),
    ("bng", lambda s: "bng" in s),
    ("wave_energy", lambda s: "wave" in s and "energy" in s),
    ("housing", lambda s: any(x in s for x in ("house", "housing", "kings_county", "california_housing", "miami", "brazilian"))),
    ("puma", lambda s: "puma" in s),
    ("bank_delve", lambda s: bool(re.search(r"\bbank\d", s)) or "bank8fm" in s or "bank32nh" in s),
    ("kin_delve", lambda s: "kin8nm" in s),
    ("cpu", lambda s: "cpu_act" in s or "cpu_activity" in s or "cpu_small" in s or "cpuact" in s),
    ("parkinson", lambda s: "parkinson" in s),
    ("health_insurance", lambda s: "health" in s and "insurance" in s),
    ("wine", lambda s: "wine" in s),
    ("student", lambda s: "student" in s or "portuguese" in s or "archive_r56" in s),
    ("superconduct", lambda s: "superconduct" in s),
    ("protein", lambda s: "protein" in s or "physiochemical" in s or "physicochemical" in s),
    ("abalone", lambda s: "abalone" in s),
    ("cps_wages", lambda s: "cps" in s and "wage" in s.replace(" ", "")),
]


def pool_splits(raw_dir: Path):
    """Concatenate train/val/test for provenance matching (keeps duplicates)."""
    blocks = []
    for split in ("train", "val", "test"):
        if not (raw_dir / f"y_{split}.npy").exists():
            continue
        blocks.append(read_split(raw_dir, split))
    if not blocks:
        raise FileNotFoundError(raw_dir)
    n = np.concatenate([b[0] for b in blocks], axis=0)
    c = np.concatenate([b[1] for b in blocks], axis=0) if blocks[0][1].size or any(b[1].size for b in blocks) else np.empty((len(blocks[0][2]), 0), dtype=str)
    # categorical concat can fail if empty schemas differ — normalize
    cats = []
    for b in blocks:
        cc = b[1]
        if cc.size == 0:
            cc = np.empty((len(b[2]), 0), dtype=object)
        cats.append(cc.astype(object))
    c = np.concatenate(cats, axis=0)
    y = np.concatenate([b[2] for b in blocks], axis=0)
    return n, c, y


def row_keys(n, c, y, round_ndigits=5):
    """Order-independent multiset of row keys; numeric rounding for float variants."""
    keys = []
    for i in range(len(y)):
        nums = tuple(
            "?" if not np.isfinite(v) else format(round(float(v), round_ndigits), f".{round_ndigits}f")
            for v in n[i]
        )
        cats = tuple(token(v) for v in c[i]) if c.shape[1] else ()
        tgt = format(round(float(y[i]), round_ndigits), f".{round_ndigits}f") if np.isfinite(y[i]) else "?"
        keys.append(digest([nums, cats, tgt]))
    return keys


def feature_names(info, n_cols, c_cols):
    names = info.get("feature_names") or info.get("column_names")
    if names and len(names) == n_cols + c_cols:
        return [str(x) for x in names]
    num = [f"N{i}" for i in range(n_cols)]
    cat = info.get("categorical_names") or [f"C{j}" for j in range(c_cols)]
    return num + list(cat)


def assign_families(name: str, group: str):
    s = f"{name} {group}".lower()
    hits = [fid for fid, pred in FAMILY_RULES if pred(s)]
    return hits or ["singleton"]


def load_task(dataset_id: str, source: str, raw_dir: Path, partition: str, meta: dict):
    info = json_load(raw_dir / "info.json") if (raw_dir / "info.json").exists() else {}
    n_tr, c_tr, y_tr = read_split(raw_dir, "train")
    fp, sketch = signature(n_tr, c_tr, y_tr)
    n_all, c_all, y_all = pool_splits(raw_dir)
    keys5 = row_keys(n_all, c_all, y_all, 5)
    keys6 = row_keys(n_all, c_all, y_all, 6)
    counter5 = collections.Counter(keys5)
    name = str(info.get("name") or meta.get("original_name") or raw_dir.name)
    group = str(info.get("group") or meta.get("source_group") or slug(name))
    families = assign_families(name, group)
    feat = feature_names(info, n_tr.shape[1], c_tr.shape[1])
    return dict(
        dataset_id=dataset_id,
        source=source,
        partition=partition,
        original_name=name,
        source_group=group,
        families="|".join(families),
        primary_family=families[0],
        openml_id=str(info.get("openml_id") or info.get("openml_dataset_id") or meta.get("openml_id") or meta.get("original_id") or ""),
        task_id=str(info.get("task_id") or meta.get("task_id") or ""),
        target=str(info.get("target") or meta.get("target") or ""),
        n_train=int(len(y_tr)),
        n_val=int(np_header_rows(raw_dir / "y_val.npy")),
        n_test=int(np_header_rows(raw_dir / "y_test.npy")),
        n_total=int(len(y_all)),
        n_num=int(n_tr.shape[1]),
        n_cat=int(c_tr.shape[1]),
        raw_features=int(n_tr.shape[1] + c_tr.shape[1]),
        feature_names="|".join(feat),
        feature_name_slug="|".join(slug(x) for x in feat),
        train_fingerprint=fp,
        row_sketch="|".join(sketch[:64]),
        pool_fingerprint_r5=hashlib.sha256("".join(sorted(keys5)).encode()).hexdigest(),
        pool_fingerprint_r6=hashlib.sha256("".join(sorted(keys6)).encode()).hexdigest(),
        rowkey_multiset_r5=counter5,
        raw_dir=str(raw_dir),
        url=str(info.get("url") or meta.get("url") or ""),
        data_version=str(info.get("data_version") or ""),
        source_md5=str(info.get("data_md5") or meta.get("source_md5") or ""),
    )


def np_header_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        fn = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
        shape, _, _ = fn[version](f)
    return int(shape[0])


def json_load(path: Path):
    return json.loads(path.read_text())


def classify_pair(a, b, shared_r5: int):
    """Return (classification, evidence_strength, reasons)."""
    reasons = []
    if a["openml_id"] and a["openml_id"] == b["openml_id"]:
        reasons.append("openml_id")
    if slug(a["original_name"]) == slug(b["original_name"]):
        reasons.append("normalized_name")
    if a["train_fingerprint"] == b["train_fingerprint"]:
        reasons.append("train_fingerprint")
    if a["pool_fingerprint_r5"] == b["pool_fingerprint_r5"]:
        reasons.append("pool_fingerprint_r5")
    if a["pool_fingerprint_r6"] == b["pool_fingerprint_r6"]:
        reasons.append("pool_fingerprint_r6")
    if a["source_md5"] and a["source_md5"] == b["source_md5"]:
        reasons.append("source_md5")
    sketch_a = set(a["row_sketch"].split("|")) - {""}
    sketch_b = set(b["row_sketch"].split("|")) - {""}
    sketch_share = len(sketch_a & sketch_b)
    if sketch_share >= 5:
        reasons.append(f"train_sketch_share={sketch_share}")
    if shared_r5 > 0:
        reasons.append(f"pooled_row_multiset_share_r5={shared_r5}")
    # schema
    name_overlap = 0
    if a["feature_name_slug"] and b["feature_name_slug"]:
        sa, sb = set(a["feature_name_slug"].split("|")), set(b["feature_name_slug"].split("|"))
        name_overlap = len(sa & sb)
        if name_overlap >= 3:
            reasons.append(f"feature_name_overlap={name_overlap}")
    same_shape = a["raw_features"] == b["raw_features"] and a["n_total"] == b["n_total"]
    if same_shape:
        reasons.append("same_total_rows_and_features")
    fam_a = set(a["families"].split("|"))
    fam_b = set(b["families"].split("|"))
    shared_fam = (fam_a & fam_b) - {"singleton"}
    if shared_fam:
        reasons.append("family:" + ",".join(sorted(shared_fam)))
    # related groups
    ga, gb = slug(a["source_group"]), slug(b["source_group"])
    if ga and gb and (ga == gb or ga.replace("related", "") == gb.replace("related", "") != ""):
        reasons.append("source_group")

    frac_a = shared_r5 / max(a["n_total"], 1)
    frac_b = shared_r5 / max(b["n_total"], 1)

    if "train_fingerprint" in reasons or "pool_fingerprint_r5" in reasons or "openml_id" in reasons:
        cls, strength = "verified_exact_duplicate", "strong"
    elif shared_r5 >= max(50, int(0.5 * min(a["n_total"], b["n_total"]))):
        cls, strength = "verified_partial_overlap", "strong"
    elif shared_r5 >= 20 or sketch_share >= 20:
        cls, strength = "verified_partial_overlap", "moderate"
    elif shared_r5 >= 5 and (shared_fam or "normalized_name" in reasons or name_overlap >= 3):
        cls, strength = "verified_source_variant", "moderate"
    elif shared_fam or "source_group" in reasons:
        # family without row proof
        if any(x in reasons for x in ("normalized_name", "same_total_rows_and_features")) or name_overlap >= 5:
            cls, strength = "related_dataset_family", "moderate"
        else:
            cls, strength = "related_dataset_family", "weak"
    elif "normalized_name" in reasons or "same_total_rows_and_features" in reasons:
        cls, strength = "suspicious_but_unverified", "weak"
    else:
        cls, strength = "no_detected_overlap", "none"

    return cls, strength, reasons, shared_r5, frac_a, frac_b, name_overlap, sketch_share


def shared_multiset_count(ca: collections.Counter, cb: collections.Counter) -> int:
    if not ca or not cb:
        return 0
    # iterate smaller
    if len(ca) > len(cb):
        ca, cb = cb, ca
    return int(sum(min(v, cb[k]) for k, v in ca.items() if k in cb))


def build_corpus(study: Path):
    tasks = []
    # TALENT from primary_wide meta_split + raw
    meta = json_load(study / "primary_wide" / "meta_split.json")
    groups = meta.get("groups", {})
    talent_manifest = {r["dataset_id"]: r for r in rows(study / "primary_wide" / "data_manifest.csv")}
    for part, key in (("development", "development"), ("holdout", "holdout")):
        for ds in meta[key]:
            raw = study / "primary_wide" / "raw" / "talent" / ds.replace("talent-", "", 1)
            # folder names may match dataset_id without prefix quirks
            if not raw.exists():
                # try original folder from manifest
                m = talent_manifest.get(ds, {})
                rel = m.get("raw_dir", "")
                raw = study / "primary_wide" / rel if rel else raw
            if not raw.exists():
                # fallback: scan
                cand = list((study / "primary_wide" / "raw" / "talent").glob("*"))
                hit = [p for p in cand if ("talent-" + p.name) == ds or p.name == ds.replace("talent-", "")]
                if not hit:
                    raise FileNotFoundError(ds)
                raw = hit[0]
            m = dict(talent_manifest.get(ds, {}))
            m["source_group"] = groups.get(ds, m.get("source_group", ""))
            tasks.append(load_task(ds, "talent", raw, part, m))

    # CTR23 all 35 raw tasks
    adm = {r["dataset_id"]: r for r in rows(study / "external_ctr23" / "admission_manifest.csv")}
    ctr_manifest = {r["dataset_id"]: r for r in rows(study / "external_ctr23" / "data_manifest.csv")}
    for info in sorted((study / "external_ctr23" / "raw" / "ctr23").glob("*/info.json")):
        raw = info.parent
        ds = "ctr23-" + raw.name
        status = adm.get(ds, {}).get("status", "unknown")
        m = dict(ctr_manifest.get(ds, {}))
        m.update(adm.get(ds, {}))
        tasks.append(load_task(ds, "ctr23", raw, f"ctr23_{status}", m))
    return tasks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", type=Path, default=STUDY)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument(
        "--pairs",
        choices=("cross", "all"),
        default="cross",
        help="cross=talent×ctr23 + within-family suspicious; all=all pairs (slow)",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print("Loading tasks and computing fingerprints from raw…", flush=True)
    tasks = build_corpus(args.study)
    # drop heavy counters from manifest export
    manifest_rows = []
    for t in tasks:
        row = {k: v for k, v in t.items() if k != "rowkey_multiset_r5"}
        manifest_rows.append(row)
    table(args.out / "dataset_manifest.csv", manifest_rows)

    # family registry
    fam = collections.defaultdict(list)
    for t in tasks:
        for f in t["families"].split("|"):
            fam[f].append(t["dataset_id"])
    fam_rows = [
        dict(family=f, n_datasets=len(v), dataset_ids="|".join(sorted(v)))
        for f, v in sorted(fam.items())
    ]
    table(args.out / "dataset_family_registry.csv", fam_rows)

    talent = [t for t in tasks if t["source"] == "talent"]
    ctr = [t for t in tasks if t["source"] == "ctr23"]
    print(f"Loaded {len(talent)} TALENT + {len(ctr)} CTR23 tasks", flush=True)

    pairs_to_check = []
    if args.pairs == "all":
        pairs_to_check = list(itertools.combinations(tasks, 2))
    else:
        # always all talent×ctr23
        pairs_to_check.extend(itertools.product(talent, ctr))
        # within talent / within ctr if shared family or similar names/shapes
        for group in (talent, ctr):
            for a, b in itertools.combinations(group, 2):
                fa, fb = set(a["families"].split("|")), set(b["families"].split("|"))
                if (fa & fb) - {"singleton"}:
                    pairs_to_check.append((a, b))
                elif slug(a["original_name"]) == slug(b["original_name"]):
                    pairs_to_check.append((a, b))
                elif a["raw_features"] == b["raw_features"] and abs(a["n_total"] - b["n_total"]) <= 5:
                    pairs_to_check.append((a, b))

    audit_rows = []
    evidence = []
    print(f"Checking {len(pairs_to_check)} pairs…", flush=True)
    for i, (a, b) in enumerate(pairs_to_check):
        shared = shared_multiset_count(a["rowkey_multiset_r5"], b["rowkey_multiset_r5"])
        cls, strength, reasons, shared_r5, frac_a, frac_b, name_overlap, sketch_share = classify_pair(a, b, shared)
        if cls == "no_detected_overlap" and args.pairs == "cross":
            # still keep weak same-shape cross hits? skip clean misses to keep CSV smaller
            if not reasons:
                continue
        row = dict(
            dataset_a=a["dataset_id"],
            dataset_b=b["dataset_id"],
            partition_a=a["partition"],
            partition_b=b["partition"],
            name_a=a["original_name"],
            name_b=b["original_name"],
            family_a=a["families"],
            family_b=b["families"],
            classification=cls,
            evidence_strength=strength,
            reasons="|".join(reasons),
            shared_rows_r5=shared_r5,
            frac_of_a=round(frac_a, 6),
            frac_of_b=round(frac_b, 6),
            feature_name_overlap=name_overlap,
            train_sketch_share=sketch_share,
            target_a=a["target"],
            target_b=b["target"],
            targets_equal=str(slug(a["target"]) == slug(b["target"])),
        )
        audit_rows.append(row)
        if cls != "no_detected_overlap":
            evidence.append(row)
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(pairs_to_check)}", flush=True)

    table(args.out / "dataset_overlap_audit.csv", audit_rows)
    write(args.out / "overlap_evidence.json", evidence)

    # cohort membership proposal (does not overwrite historical cohorts)
    # Flag CTR23 tasks that overlap development OR share non-singleton family with development
    dev_ids = {t["dataset_id"] for t in talent if t["partition"] == "development"}
    hold_ids = {t["dataset_id"] for t in talent if t["partition"] == "holdout"}
    dev_fams = set()
    for t in talent:
        if t["dataset_id"] in dev_ids:
            dev_fams |= set(t["families"].split("|")) - {"singleton"}

    cohort_rows = []
    for t in tasks:
        flags = []
        if t["source"] == "ctr23":
            for e in evidence:
                other = None
                if e["dataset_a"] == t["dataset_id"] and e["dataset_b"] in dev_ids | hold_ids:
                    other = e["dataset_b"]
                elif e["dataset_b"] == t["dataset_id"] and e["dataset_a"] in dev_ids | hold_ids:
                    other = e["dataset_a"]
                if other and e["classification"] not in {"no_detected_overlap"}:
                    flags.append(f"{e['classification']}:{other}")
            fams = set(t["families"].split("|")) - {"singleton"}
            cross_dev_family = sorted(fams & dev_fams)
            if cross_dev_family:
                flags.append("dev_family_cross:" + ",".join(cross_dev_family))
        cohort_rows.append(
            dict(
                dataset_id=t["dataset_id"],
                source=t["source"],
                partition=t["partition"],
                primary_family=t["primary_family"],
                families=t["families"],
                historical_role=t["partition"],
                contamination_flags="|".join(flags),
                proposed_confirmatory_ok=str(
                    t["source"] == "ctr23"
                    and t["partition"].endswith("admitted")
                    and not flags
                ),
            )
        )
    table(args.out / "cohort_membership.csv", cohort_rows)

    # markdown report
    counts = collections.Counter(r["classification"] for r in audit_rows)
    cross = [r for r in evidence if {r["partition_a"].split("_")[0], r["partition_b"].split("_")[0]} >= {"development", "holdout"} or ("ctr23" in r["partition_a"] or "ctr23" in r["partition_b"])]
    lines = [
        "# Dataset Overlap Audit Report",
        "",
        f"Tasks audited: {len(tasks)} ({len(talent)} TALENT + {len(ctr)} CTR23).",
        f"Pairs retained in audit CSV: {len(audit_rows)}.",
        "",
        "## Classification counts",
        "",
    ]
    for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"- `{k}`: {v}")
    lines += ["", "## High-priority cross links (non-clean)", ""]
    interesting = [
        r
        for r in evidence
        if r["classification"] != "no_detected_overlap"
        and (
            ("ctr23" in r["partition_a"] and r["partition_b"] in {"development", "holdout"})
            or ("ctr23" in r["partition_b"] and r["partition_a"] in {"development", "holdout"})
            or (r["partition_a"] in {"development", "holdout"} and r["partition_b"] in {"development", "holdout"})
        )
    ]
    interesting.sort(key=lambda r: (r["classification"], -r["shared_rows_r5"]))
    for r in interesting[:80]:
        lines.append(
            f"- **{r['classification']}** ({r['evidence_strength']}): "
            f"`{r['dataset_a']}` ({r['partition_a']}) ↔ `{r['dataset_b']}` ({r['partition_b']}); "
            f"shared_rows={r['shared_rows_r5']}; reasons={r['reasons']}"
        )
    clean = [r for r in cohort_rows if r["proposed_confirmatory_ok"] == "True"]
    lines += [
        "",
        f"## Proposed clean CTR23 confirmatory candidates (flag-free admitted): {len(clean)}",
        "",
    ]
    for r in clean:
        lines.append(f"- `{r['dataset_id']}` family=`{r['primary_family']}`")
    lines += [
        "",
        "## Caveat",
        "",
        "Absence of detected overlap does **not** prove independence. "
        "Family labels are heuristic and require manual review for ambiguous cases.",
        "",
    ]
    (args.out / "dataset_overlap_report.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote artifacts to {args.out}", flush=True)
    print(f"Clean proposed CTR23 confirmatory count: {len(clean)}", flush=True)


if __name__ == "__main__":
    main()
