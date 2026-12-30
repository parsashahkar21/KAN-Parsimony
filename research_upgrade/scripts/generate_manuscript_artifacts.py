#!/usr/bin/env python3
"""Generate LaTeX fragments and PDF figures for the CPAL manuscript."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
UP = ROOT / "research_upgrade" / "artifacts"
TPL = ROOT / "CPAL-2027-template"
FIG = TPL / "figures"
FRAG = TPL / "analysis_revision" / "latex_fragments"
SUPP = TPL / "supplementary"
FRAG.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
SUPP.mkdir(parents=True, exist_ok=True)

# Publication style aligned with existing CPAL figures
# Match existing Fig. 1 (controlled objective): min-val blue, 2% orange
COL_MIN = "#4C72B0"
COL_TOL = "#E47A2A"
COL_COMP = "#55A868"
COL_EDGE = "0.15"
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    }
)

RNG = np.random.default_rng(7919)
N_BOOT = 10_000


def pct(x, d=1):
    return f"{100 * float(x):.{d}f}"


def fmt_t(x, d=4):
    v = float(x)
    s = f"{v:.{d}f}"
    if s.startswith("0"):
        s = s[1:]
    elif s.startswith("-0"):
        s = "-" + s[2:]
    return s


def bootstrap_mean(values, n=N_BOOT):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    means = np.empty(n)
    for i in range(n):
        means[i] = values[RNG.choice(len(values), size=len(values), replace=True)].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)


def task_level(df, method, col):
    sub = df[df["method"] == method]
    return sub.groupby("dataset_id")[col].mean().sort_index()


def reliability(df, method, ref_t):
    sub = df[df["method"] == method].copy()
    compressed = sub["relative_param_saving"] > 1e-12
    margin = sub["noninferior_2pct_test"].astype(float) >= 0.5
    coverage = float(compressed.mean())
    emp_margin = float(margin.mean())
    if compressed.any():
        cond = float(margin[compressed].mean())
    else:
        cond = float("nan")
    success = float((compressed & margin).mean())
    fallback = 1.0 - coverage
    t_task = task_level(df, method, "test_nrmse")
    d_task = t_task - 1.02 * ref_t.reindex(t_task.index)
    d_mean, d_lo, d_hi = bootstrap_mean(d_task.values)
    ni_supported = bool(d_hi < 0)
    t_mean, t_lo, t_hi = bootstrap_mean(t_task.values)
    s_task = task_level(df, method, "relative_param_saving")
    s_mean, s_lo, s_hi = bootstrap_mean(s_task.values)
    return dict(
        n_datasets=int(t_task.shape[0]),
        n_runs=int(len(sub)),
        mean_saving=s_mean,
        saving_lo=s_lo,
        saving_hi=s_hi,
        mean_t=t_mean,
        t_lo=t_lo,
        t_hi=t_hi,
        emp_margin=emp_margin,
        coverage=coverage,
        cond_margin=cond,
        success=success,
        fallback=fallback,
        d_mean=d_mean,
        d_lo=d_lo,
        d_hi=d_hi,
        ni_supported=ni_supported,
    )


def paired_delta(df, m_a, m_b, col):
    a = task_level(df, m_a, col)
    b = task_level(df, m_b, col)
    idx = a.index.intersection(b.index)
    return bootstrap_mean((a.loc[idx] - b.loc[idx]).values)


def main():
    fs = pd.read_csv(UP / "stats" / "five_seed_per_cell.csv")
    if "seed_set" in fs.columns:
        fs5 = fs[fs["seed_set"] == "seeds_5"].copy()
    else:
        fs5 = fs[fs["seed"].isin([17, 43, 71, 101, 137])].copy()

    exp = pd.read_csv(UP / "stats" / "expand_per_cell.csv")
    fs5_sum = pd.read_csv(UP / "stats" / "five_seed_summary_seeds_5.csv")
    exp_sum = pd.read_csv(UP / "stats" / "expand_confirmatory_summary.csv")

    def sum_row(df, method):
        return df[df["method"] == method].iloc[0]
    res1se = json.loads((UP / "baselines" / "residual_one_se_summary.json").read_text())
    paired_base = pd.read_csv(UP / "baselines" / "paired_contrasts_baselines.csv")
    fcore = pd.read_csv(UP / "stats" / "expand_core50k_summary.csv")
    ni_hist = pd.read_csv(UP / "stats" / "noninferiority_results.csv")

    ctr_ref_t = task_level(fs5, "reference", "test_nrmse")
    exp_ref_t = task_level(exp, "reference", "test_nrmse")

    ctr = {m: reliability(fs5, m, ctr_ref_t) for m in ["portfolio_min_val", "portfolio_tol_2pct", "fixed_compact", "reference"]}
    exr = {m: reliability(exp, m, exp_ref_t) for m in ["portfolio_min_val", "portfolio_tol_2pct", "fixed_compact", "reference"]}

    ctr_ds, ctr_ds_lo, ctr_ds_hi = paired_delta(fs5, "portfolio_tol_2pct", "portfolio_min_val", "relative_param_saving")
    ctr_dt, ctr_dt_lo, ctr_dt_hi = paired_delta(fs5, "portfolio_tol_2pct", "portfolio_min_val", "test_nrmse")
    exp_ds, exp_ds_lo, exp_ds_hi = paired_delta(exp, "portfolio_tol_2pct", "portfolio_min_val", "relative_param_saving")
    exp_dt, exp_dt_lo, exp_dt_hi = paired_delta(exp, "portfolio_tol_2pct", "portfolio_min_val", "test_nrmse")

    # Macros
    ctol, cmin, ccomp = ctr["portfolio_tol_2pct"], ctr["portfolio_min_val"], ctr["fixed_compact"]
    etol, emin, ecomp = exr["portfolio_tol_2pct"], exr["portfolio_min_val"], exr["fixed_compact"]

    # Authoritative S / paired ΔS from frozen summary CSVs; reliability from per-cell.
    cs_tol = sum_row(fs5_sum, "portfolio_tol_2pct")
    cs_min = sum_row(fs5_sum, "portfolio_min_val")
    cs_d = sum_row(fs5_sum, "paired_tol_minus_minval_pp")
    es_tol = sum_row(exp_sum, "portfolio_tol_2pct")
    es_min = sum_row(exp_sum, "portfolio_min_val")
    es_d = sum_row(exp_sum, "paired_tol_minus_minval")
    es_comp = sum_row(exp_sum, "fixed_compact")
    cs_comp = sum_row(fs5_sum, "fixed_compact")

    tex = rf"""% Auto-generated: S/CIs from summary CSVs; T/reliability from per-cell tables.
\newcommand{{\CtrFiveTolS}}{{{pct(cs_tol['mean_relative_param_saving'])}}}
\newcommand{{\CtrFiveTolLo}}{{{pct(cs_tol['saving_ci_lo'])}}}
\newcommand{{\CtrFiveTolHi}}{{{pct(cs_tol['saving_ci_hi'])}}}
\newcommand{{\CtrFiveMinS}}{{{pct(cs_min['mean_relative_param_saving'])}}}
\newcommand{{\CtrFiveDeltaPP}}{{{pct(cs_d['mean_relative_param_saving'])}}}
\newcommand{{\CtrFiveDeltaLo}}{{{pct(cs_d['saving_ci_lo'])}}}
\newcommand{{\CtrFiveDeltaHi}}{{{pct(cs_d['saving_ci_hi'])}}}
\newcommand{{\CtrFiveT}}{{{fmt_t(ctol['mean_t'])}}}
\newcommand{{\CtrFiveDT}}{{{fmt_t(ctr_dt)}}}
\newcommand{{\CtrFiveDTlo}}{{{fmt_t(ctr_dt_lo)}}}
\newcommand{{\CtrFiveDThi}}{{{fmt_t(ctr_dt_hi)}}}
\newcommand{{\CtrFiveEmp}}{{{pct(ctol['emp_margin'])}}}
\newcommand{{\CtrFiveCov}}{{{pct(ctol['coverage'])}}}
\newcommand{{\CtrFiveCond}}{{{pct(ctol['cond_margin'])}}}
\newcommand{{\CtrFiveSucc}}{{{pct(ctol['success'])}}}
\newcommand{{\CtrFiveFall}}{{{pct(ctol['fallback'])}}}
\newcommand{{\CtrFiveCompactS}}{{{pct(cs_comp['mean_relative_param_saving'])}}}
\newcommand{{\CtrFiveCompactEmp}}{{{pct(ccomp['emp_margin'])}}}
\newcommand{{\CtrFiveCompactSucc}}{{{pct(ccomp['success'])}}}
\newcommand{{\CtrFiveDmean}}{{{fmt_t(ctol['d_mean'])}}}
\newcommand{{\CtrFiveDlo}}{{{fmt_t(ctol['d_lo'])}}}
\newcommand{{\CtrFiveDhi}}{{{fmt_t(ctol['d_hi'])}}}
\newcommand{{\ExpandNTolS}}{{{pct(es_tol['mean_saving'])}}}
\newcommand{{\ExpandNTolLo}}{{{pct(es_tol['saving_lo'])}}}
\newcommand{{\ExpandNTolHi}}{{{pct(es_tol['saving_hi'])}}}
\newcommand{{\ExpandNMinS}}{{{pct(es_min['mean_saving'])}}}
\newcommand{{\ExpandNDeltaPP}}{{{pct(es_d['mean_saving'])}}}
\newcommand{{\ExpandNDeltaLo}}{{{pct(es_d['saving_lo'])}}}
\newcommand{{\ExpandNDeltaHi}}{{{pct(es_d['saving_hi'])}}}
\newcommand{{\ExpandNT}}{{{fmt_t(etol['mean_t'])}}}
\newcommand{{\ExpandNDT}}{{{fmt_t(exp_dt)}}}
\newcommand{{\ExpandNDTlo}}{{{fmt_t(exp_dt_lo)}}}
\newcommand{{\ExpandNDThi}}{{{fmt_t(exp_dt_hi)}}}
\newcommand{{\ExpandNEmp}}{{{pct(etol['emp_margin'])}}}
\newcommand{{\ExpandNCov}}{{{pct(etol['coverage'])}}}
\newcommand{{\ExpandNCond}}{{{pct(etol['cond_margin'])}}}
\newcommand{{\ExpandNSucc}}{{{pct(etol['success'])}}}
\newcommand{{\ExpandNFall}}{{{pct(etol['fallback'])}}}
\newcommand{{\ExpandNCompactS}}{{{pct(es_comp['mean_saving'])}}}
\newcommand{{\ExpandNCompactEmp}}{{{pct(ecomp['emp_margin'])}}}
\newcommand{{\ExpandNCompactSucc}}{{{pct(ecomp['success'])}}}
\newcommand{{\ExpandNDmean}}{{{fmt_t(etol['d_mean'])}}}
\newcommand{{\ExpandNDlo}}{{{fmt_t(etol['d_lo'])}}}
\newcommand{{\ExpandNDhi}}{{{fmt_t(etol['d_hi'])}}}
\newcommand{{\ExpandNTasks}}{{33}}
"""
    (FRAG / "upgrade_numbers.tex").write_text(tex)

    def ni_cell(r):
        return "yes" if r["ni_supported"] else "no"

    lines = [
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Cohort & Policy & $S$ (\%) & $T$ & Emp.\ margin (\%) & Cov.\ (\%) & Succ.\ (\%) & Fall.\ (\%) \\",
        r"\midrule",
        rf"CTR23-13 (5 seeds) & Same three, min.\ val. & {pct(cs_min['mean_relative_param_saving'])} & {fmt_t(cmin['mean_t'])} & {pct(cmin['emp_margin'])} & {pct(cmin['coverage'])} & {pct(cmin['success'])} & {pct(cmin['fallback'])} \\",
        rf"CTR23-13 (5 seeds) & Same three, 2\% & {pct(cs_tol['mean_relative_param_saving'])} & {fmt_t(ctol['mean_t'])} & {pct(ctol['emp_margin'])} & {pct(ctol['coverage'])} & {pct(ctol['success'])} & {pct(ctol['fallback'])} \\",
        rf"CTR23-13 (5 seeds) & Compact fixed & {pct(cs_comp['mean_relative_param_saving'])} & {fmt_t(ccomp['mean_t'])} & {pct(ccomp['emp_margin'])} & {pct(ccomp['coverage'])} & {pct(ccomp['success'])} & {pct(ccomp['fallback'])} \\",
        r"\midrule",
        rf"Expand-33 (5 seeds) & Same three, min.\ val. & {pct(es_min['mean_saving'])} & {fmt_t(emin['mean_t'])} & {pct(emin['emp_margin'])} & {pct(emin['coverage'])} & {pct(emin['success'])} & {pct(emin['fallback'])} \\",
        rf"Expand-33 (5 seeds) & Same three, 2\% & {pct(es_tol['mean_saving'])} & {fmt_t(etol['mean_t'])} & {pct(etol['emp_margin'])} & {pct(etol['coverage'])} & {pct(etol['success'])} & {pct(etol['fallback'])} \\",
        rf"Expand-33 (5 seeds) & Compact fixed & {pct(es_comp['mean_saving'])} & {fmt_t(ecomp['mean_t'])} & {pct(ecomp['emp_margin'])} & {pct(ecomp['coverage'])} & {pct(ecomp['success'])} & {pct(ecomp['fallback'])} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (FRAG / "tab_expand_confirmatory.tex").write_text("\n".join(lines) + "\n")

    # Formal NI table (five-seed D plus historical two-seed excerpt)
    ni_lines = [
        r"\begin{tabular}{llrrl}",
        r"\toprule",
        r"Cohort & Policy & $D$ & 95\% CI & Formal NI \\",
        r"\midrule",
        rf"CTR23-13 (5 seeds) & Same three, 2\% & {fmt_t(ctol['d_mean'])} & [{fmt_t(ctol['d_lo'])}, {fmt_t(ctol['d_hi'])}] & {ni_cell(ctol)} \\",
        rf"CTR23-13 (5 seeds) & Compact fixed & {fmt_t(ccomp['d_mean'])} & [{fmt_t(ccomp['d_lo'])}, {fmt_t(ccomp['d_hi'])}] & {ni_cell(ccomp)} \\",
        rf"Expand-33 (5 seeds) & Same three, 2\% & {fmt_t(etol['d_mean'])} & [{fmt_t(etol['d_lo'])}, {fmt_t(etol['d_hi'])}] & {ni_cell(etol)} \\",
        rf"Expand-33 (5 seeds) & Compact fixed & {fmt_t(ecomp['d_mean'])} & [{fmt_t(ecomp['d_lo'])}, {fmt_t(ecomp['d_hi'])}] & {ni_cell(ecomp)} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (FRAG / "tab_formal_ni.tex").write_text("\n".join(ni_lines) + "\n")

    # Combined five-seed figure
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.55))
    ax = axes[0]
    labels = ["CTR23-13\n(5 seeds)", "Expand-33\n(5 seeds)"]
    x = np.arange(2)
    w = 0.36
    min_s = [100 * float(cs_min["mean_relative_param_saving"]), 100 * float(es_min["mean_saving"])]
    tol_s = [100 * float(cs_tol["mean_relative_param_saving"]), 100 * float(es_tol["mean_saving"])]
    ax.bar(x - w / 2, min_s, w, label="Min-val (same three)", color=COL_MIN, edgecolor=COL_EDGE, linewidth=0.5)
    ax.bar(x + w / 2, tol_s, w, label="2% rule", color=COL_TOL, edgecolor=COL_EDGE, linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean relative saving $S$ (%)")
    ax.set_ylim(0, 85)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Selection rule (five seeds)")

    ax2 = axes[1]
    deltas = [100 * float(cs_d["mean_relative_param_saving"]), 100 * float(es_d["mean_saving"])]
    err_lo = [
        100 * float(cs_d["mean_relative_param_saving"]) - 100 * float(cs_d["saving_ci_lo"]),
        100 * float(es_d["mean_saving"]) - 100 * float(es_d["saving_lo"]),
    ]
    err_hi = [
        100 * float(cs_d["saving_ci_hi"]) - 100 * float(cs_d["mean_relative_param_saving"]),
        100 * float(es_d["saving_hi"]) - 100 * float(es_d["mean_saving"]),
    ]
    ax2.bar(x, deltas, color=COL_TOL, edgecolor=COL_EDGE, linewidth=0.5, yerr=[err_lo, err_hi], capsize=3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel(r"Paired $\Delta S$ (pp)")
    ax2.axhline(0, color="0.35", linewidth=0.6)
    ax2.set_ylim(0, 50)
    ax2.set_title("2% minus min-val")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG / "fig_upgrade_saving_compare.pdf")
    fig.savefig(FIG / "fig_upgrade_saving_compare.png", dpi=300)
    plt.close(fig)

    # Expand-33 admitted manifest
    man = pd.read_csv(UP / "overlap" / "expand_admission_refined.csv")
    adm = man[man["status"].astype(str).str.lower() == "admitted"].copy()
    adm = adm.sort_values("task_id")
    rows = [
        r"\scriptsize",
        r"\begin{longtable}{@{}r>{\raggedright\arraybackslash}p{0.42\linewidth}rrrr@{}}",
        r"\caption{Expand-33 admitted tasks (OpenML task IDs). Splits use the same 20\% validation holdout from outer training (seed 3847) as CTR23. Membership SHA-256 prefix \texttt{d5177dfe}.}",
        r"\label{tab:expand33_manifest}\\",
        r"\toprule",
        r"Task ID & Name & $n_{\mathrm{train}}$ & $n_{\mathrm{val}}$ & $n_{\mathrm{test}}$ & Enc.\ dim. \\",
        r"\midrule",
        r"\endfirsthead",
        r"\caption[]{Expand-33 admitted tasks (continued).}\\",
        r"\toprule",
        r"Task ID & Name & $n_{\mathrm{train}}$ & $n_{\mathrm{val}}$ & $n_{\mathrm{test}}$ & Enc.\ dim. \\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
    ]
    for _, r in adm.iterrows():
        name = str(r["name"]).replace("_", r"\_")
        rows.append(
            rf"{int(r['task_id'])} & {name} & {int(r['n_train'])} & {int(r['n_val'])} & {int(r['n_test'])} & {int(r['encoded_features'])} \\"
        )
    rows.append(r"\end{longtable}")
    (FRAG / "tab_expand33_manifest.tex").write_text("\n".join(rows) + "\n")
    adm.to_csv(SUPP / "expand33_admitted_manifest.csv", index=False)
    man.to_csv(SUPP / "expand_admission_refined.csv", index=False)

    fs5.to_csv(SUPP / "five_seed_per_cell.csv", index=False)
    exp.to_csv(SUPP / "expand_per_cell.csv", index=False)

    out = {
        "ctr23_13_five_seed": ctr,
        "expand_33_five_seed": exr,
        "paired": {
            "ctr_dS": [ctr_ds, ctr_ds_lo, ctr_ds_hi],
            "ctr_dT": [ctr_dt, ctr_dt_lo, ctr_dt_hi],
            "exp_dS": [exp_ds, exp_ds_lo, exp_ds_hi],
            "exp_dT": [exp_dt, exp_dt_lo, exp_dt_hi],
        },
        "residual_1se": res1se,
        "core50k_tol_S": float(fcore.loc[fcore["method"] == "portfolio_tol_2pct", "mean_saving"].iloc[0]),
        "historical_ni_rows": int(len(ni_hist)),
        "n_expand_admitted": int(len(adm)),
        "best_rel_ctr13": paired_base[
            (paired_base["cohort"] == "CTR23-13") & (paired_base["contrast"] == "refrel_minus_bestrel_same3")
        ]
        .iloc[0]
        .to_dict(),
    }
    (UP / "stats" / "manuscript_numbers.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
    print("CTR5 tol S", pct(ctol["mean_saving"]), "dS", pct(ctr_ds), "T", fmt_t(ctol["mean_t"]), "dT", fmt_t(ctr_dt))
    print("CTR5 emp", pct(ctol["emp_margin"]), "cov", pct(ctol["coverage"]), "succ", pct(ctol["success"]), "cond", pct(ctol["cond_margin"]))
    print("CTR5 D", fmt_t(ctol["d_mean"]), fmt_t(ctol["d_hi"]), "NI", ctol["ni_supported"])
    print("EXP tol S", pct(etol["mean_saving"]), "compact", pct(ecomp["mean_saving"]), "dS", pct(exp_ds))
    print("EXP T", fmt_t(etol["mean_t"]), "dT", fmt_t(exp_dt), "emp", pct(etol["emp_margin"]), "succ", pct(etol["success"]))
    print("EXP D", fmt_t(etol["d_mean"]), fmt_t(etol["d_hi"]), "NI", etol["ni_supported"], "compact NI", ecomp["ni_supported"])
    print("admitted", len(adm))


if __name__ == "__main__":
    main()
