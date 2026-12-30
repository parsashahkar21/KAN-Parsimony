#!/usr/bin/env python3
"""Export canonical cohort membership CSVs for the upgrade package."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research_upgrade" / "artifacts" / "overlap"
STUDY = ROOT / "kan-architecture-study"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    # CTR23 clean
    clean = json.loads((OUT / "confirmatory_clean_v2.json").read_text())
    for did in clean["ids"]:
        rows.append(dict(cohort="confirmatory_clean_v2_ctr23", dataset_id=did, role="confirmatory_historical"))
    # Expand
    split = json.loads((STUDY / "external_expand" / "meta_split.json").read_text())
    for did in split["external"]:
        rows.append(
            dict(
                cohort="expand_a5",
                dataset_id=did,
                role="confirmatory_expand",
                membership_sha256=split.get("membership_sha256", ""),
            )
        )
    # TALENT development from primary_wide
    pw = json.loads((STUDY / "primary_wide" / "meta_split.json").read_text())
    for did in pw.get("development", []):
        rows.append(dict(cohort="talent_development", dataset_id=did, role="development"))
    for did in pw.get("holdout", []):
        rows.append(dict(cohort="talent_holdout", dataset_id=did, role="exploratory_holdout"))

    path = OUT / "cohort_membership.csv"
    keys = sorted({k for r in rows for k in r})
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} n={len(rows)} expand={sum(1 for r in rows if r['cohort']=='expand_a5')}")


if __name__ == "__main__":
    main()
