#!/usr/bin/env bash
set -euo pipefail
out="${1:-demo}"
device="${2:-cpu}"
run() { python -m kanstudy --work "$out" "$@"; }
if [[ ! -f "$out/meta_split.json" ]]; then
    run prepare-data --source synthetic
    run audit-data
fi
run run-kan-sweep --part development --device "$device"
run train-recommenders
run run-kan-sweep --part holdout --device "$device"
run evaluate --part holdout
held_path=$(python - "$out" <<'PYTHON'
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
held = json.loads((root / "meta_split.json").read_text())["holdout"][0]
with (root / "data_manifest.csv").open(newline="") as stream:
    record = next(row for row in csv.DictReader(stream) if row["dataset_id"] == held)
print(root / record["raw_dir"])
PYTHON
)
run recommend --dataset-path "$held_path" --budget 3
