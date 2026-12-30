#!/usr/bin/env python3
"""Verify frozen five-seed results against the distributed original run/test records.

Uses only the Python standard library. No data downloads, model retraining,
checkpoint execution, or writes to the released measurements.
"""
import csv
import hashlib
import json
import math
import statistics
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "research_upgrade" / "artifacts"
STUDY = ROOT / "kan-architecture-study"
SEEDS = (17, 43, 71, 101, 137)
REF = "w32x16-g5"
PORTFOLIO = (REF, "w16x8-g8", "w8-g5")
COMPACT = "w16x8-g5"
ARCHS = (*PORTFOLIO, COMPACT)


def load(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b, message):
    require(math.isclose(float(a), float(b), rel_tol=1e-8, abs_tol=1e-10),
            f"{message}: {a} != {b}")


def params(dim, arch):
    widths, grid = arch[1:].split("-g")
    layers = [dim, *map(int, widths.split("x")), 1]
    return sum(a * b * (int(grid) + 4) for a, b in zip(layers, layers[1:]))


def verify_cohort(z, work, datasets, filename, report, expected_n):
    prefix = f"kan-architecture-study/{work}"
    require(len(datasets) == expected_n and len(set(datasets)) == expected_n,
            f"unexpected membership: {work}")
    published = rows(UP / "stats" / filename)
    if work == "external_ctr23":
        published = [r for r in published if r["seed_set"] == "seeds_5"]
    keyed = {(r["dataset_id"], int(r["seed"]), r["method"]): r for r in published}
    require(len(keyed) == len(published) == expected_n * len(SEEDS) * 4,
            f"incomplete or duplicate policy cells: {work}")
    totals = {m: [] for m in ("portfolio_min_val", "portfolio_tol_2pct", "fixed_compact", "reference")}
    test_count = 0
    for ds in datasets:
        dim = json.loads(z.read(f"{prefix}/prepared/{ds}/prep.json"))["encoder"]["dim"]
        vals_by_method = {m: [] for m in totals}
        for seed in SEEDS:
            val, test = {}, {}
            for arch in ARCHS:
                path = f"{prefix}/runs/{ds}/{arch}/{seed}"
                r = json.loads(z.read(path + "/run.json"))
                t = json.loads(z.read(path + "/test.json"))
                require(r["status"] == "ok" and (r["dataset_id"], r["architecture_id"], r["seed"]) == (ds, arch, seed), f"bad run: {path}")
                require(r["parameter_count"] == params(dim, arch), f"parameter mismatch: {path}")
                val[arch] = float(r["val_nrmse"])
                test[arch] = float(t["test_nrmse"])
                require(math.isfinite(val[arch]) and math.isfinite(test[arch]), f"nonfinite outcome: {path}")
                test_count += 1
            min_a = min(PORTFOLIO, key=lambda a: (val[a], params(dim, a), a))
            eligible = [a for a in PORTFOLIO if val[a] <= 1.02 * val[REF]]
            tol_a = min(eligible, key=lambda a: (params(dim, a), val[a], a)) if eligible else REF
            for method, arch in (("portfolio_min_val", min_a), ("portfolio_tol_2pct", tol_a), ("fixed_compact", COMPACT), ("reference", REF)):
                r = keyed[ds, seed, method]
                require(r["selected"] == arch, f"selection mismatch: {work} {ds} {seed} {method}")
                saving = 1 - params(dim, arch) / params(dim, REF)
                ni = float(test[arch] <= 1.02 * test[REF])
                for key, value in (("val_nrmse", val[arch]), ("test_nrmse", test[arch]), ("relative_param_saving", saving), ("noninferior_2pct_test", ni)):
                    close(r[key], value, f"{work}/{ds}/{seed}/{method}/{key}")
                if "parameter_count" in r:
                    require(int(r["parameter_count"]) == params(dim, arch), "incorrect published parameter count")
                vals_by_method[method].append(saving)
        for method, values in vals_by_method.items():
            totals[method].append(statistics.mean(values))
    require(test_count == expected_n * len(SEEDS) * len(ARCHS) == report["n_test_scores"],
            f"test count mismatch: {work}")
    saving = statistics.mean(totals["portfolio_tol_2pct"])
    delta = statistics.mean(a-b for a, b in zip(totals["portfolio_tol_2pct"], totals["portfolio_min_val"]))
    print(f"{work}: {len(datasets)} tasks × {len(SEEDS)} seeds × {len(ARCHS)} candidates = {test_count} scored runs; all policy cells match")
    print(f"  2% portfolio parameter saving: {saving:.2%}; paired advantage: {delta*100:.2f} pp")
    return test_count, saving, delta


def main():
    ctr = load(UP / "overlap" / "confirmatory_clean_v2.json")["ids"]
    split = load(STUDY / "external_expand" / "meta_split.json")
    expand = split["external"]
    digest = hashlib.sha256(json.dumps(expand, separators=(",", ":")).encode()).hexdigest()
    require(digest == split["membership_sha256"], "expand frozen membership hash mismatch")
    require(tuple(load(STUDY / "external_expand" / "config.json")["seeds"]) == SEEDS, "expand seeds mismatch")
    fs = load(UP / "stats" / "five_seed_report.json")
    ex = load(UP / "stats" / "expand_confirmatory_report.json")
    require(tuple(fs["complete_seeds"]) == SEEDS and fs["n_test_errors"] == ex["n_errors"] == 0, "test errors or missing seeds")
    require(load(UP / "stats" / "five_seed_coverage.json")["n_missing"] == load(UP / "stats" / "expand_coverage.json")["n_missing"] == 0, "reported missing cells")
    require(ex["membership_sha256"] == digest, "report membership hash mismatch")
    with zipfile.ZipFile(ROOT / "artifacts" / "saved_run_metadata.zip") as z:
        a, s1, d1 = verify_cohort(z, "external_ctr23", ctr, "five_seed_per_cell.csv", fs, 13)
        b, s2, d2 = verify_cohort(z, "external_expand", expand, "expand_per_cell.csv", ex, 33)
    by1 = {r["method"]:r for r in rows(UP/"stats"/"five_seed_summary_seeds_5.csv")}
    by2 = {r["method"]:r for r in rows(UP/"stats"/"expand_confirmatory_summary.csv")}
    close(s1, by1["portfolio_tol_2pct"]["mean_relative_param_saving"], "CTR23 summary")
    close(d1, by1["paired_tol_minus_minval_pp"]["mean_relative_param_saving"], "CTR23 paired summary")
    close(s2, by2["portfolio_tol_2pct"]["mean_saving"], "expand summary")
    close(d2, by2["paired_tol_minus_minval"]["mean_saving"], "expand paired summary")
    print(f"PASS: {a+b} saved test records, no missing cells; frozen results verified.")


if __name__ == "__main__":
    main()
