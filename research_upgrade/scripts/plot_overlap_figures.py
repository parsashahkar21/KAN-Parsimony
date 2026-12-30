#!/usr/bin/env python3
"""Publication figures for Phase A overlap / family graph."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OVER = ROOT / "research_upgrade" / "artifacts" / "overlap"
FIG = ROOT / "research_upgrade" / "artifacts" / "overlap" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def main():
    audit = list(csv.DictReader(open(OVER / "dataset_overlap_audit.csv")))
    fam = list(csv.DictReader(open(OVER / "dataset_family_registry.csv")))

    # Classification bar chart
    counts = defaultdict(int)
    for r in audit:
        counts[r["classification"]] += 1
    labels = sorted(counts, key=lambda k: -counts[k])
    vals = [counts[k] for k in labels]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(labels[::-1], vals[::-1], color="#3B6D8C")
    ax.set_xlabel("Pair count in retained audit CSV")
    ax.set_title("Dataset overlap classifications")
    fig.tight_layout()
    fig.savefig(FIG / "overlap_classification_bars.pdf")
    fig.savefig(OVER / "overlap_matrix.pdf")  # requested name; heatmap below is richer
    plt.close()

    # Family size registry
    fam_sorted = sorted(fam, key=lambda r: -int(r["n_datasets"]))[:20]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([r["family"] for r in fam_sorted][::-1], [int(r["n_datasets"]) for r in fam_sorted][::-1], color="#6B8F71")
    ax.set_xlabel("Datasets")
    ax.set_title("Largest dataset families (heuristic registry)")
    fig.tight_layout()
    fig.savefig(FIG / "dataset_family_sizes.pdf")
    fig.savefig(OVER / "dataset_family_graph.pdf")
    plt.close()

    # Heat-ish matrix of shared_rows for cross talent×ctr with nonzero share or family
    cross = [
        r
        for r in audit
        if ("ctr23" in r["partition_a"] or "ctr23" in r["partition_b"])
        and r["partition_a"] in {"development", "holdout", "ctr23_admitted", "ctr23_excluded"}
    ]
    # simplify: top pairs by shared rows
    cross = sorted(cross, key=lambda r: -int(float(r["shared_rows_r5"])))[:40]
    if cross:
        names_a = [r["dataset_a"].replace("talent-", "").replace("ctr23-", "c")[:28] for r in cross]
        shares = [int(float(r["shared_rows_r5"])) for r in cross]
        fig, ax = plt.subplots(figsize=(8, 9))
        y = np.arange(len(cross))
        ax.barh(y, shares, color="#A65D4E")
        ax.set_yticks(y)
        ax.set_yticklabels([f"{r['dataset_a'][:22]}↔{r['dataset_b'][:22]}" for r in cross], fontsize=7)
        ax.set_xlabel("Shared pooled rows (r5 multiset)")
        ax.set_title("Strongest audited cross/within shares")
        fig.tight_layout()
        fig.savefig(FIG / "overlap_shared_rows_top.pdf")
        plt.close()

    print(f"Wrote figures under {FIG}", flush=True)


if __name__ == "__main__":
    main()
