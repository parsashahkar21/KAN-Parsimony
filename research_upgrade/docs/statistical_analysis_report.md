# Statistical Analysis Report (upgrade Priority 1–2)

**Protocol:** `docs/frozen_experiment_protocol.md`  
**Bootstrap:** paired task-level percentile, seed 7919, **10 000** replicates  
**Artifacts:** `artifacts/baselines/`, `artifacts/stats/`

## Expand-33 confirmatory (primary frozen membership A5; complete)

**Seeds:** `{17,43,71,101,137}`. Artifacts: `artifacts/stats/expand_confirmatory_summary.csv`.

| Method | Mean \(S\) [95% CI] | NI rate | Coverage |
|---|---:|---:|---:|
| Portfolio min-val | 34.8% [28.6, 41.3] | 93.3% | 62.4% |
| Portfolio tol 2% | **67.4% [59.3, 74.9]** | 89.7% | 94.5% |
| Fixed compact | 57.5% [55.9, 59.3] | 82.4% | 100% |
| Paired Δ (tol − min-val) | **+32.6 pp [25.3, 39.9]** | — | — |

## Expand-core50k confirmatory (nested size cohort; complete)

**Cohort:** 25 independent expand tasks with \(n_{\mathrm{train}}\le 50\mathrm{k}\) (Amendment A5b).  
**Seeds:** `{17,43,71,101,137}`. Frozen \(Q^\star\), \(\epsilon=0.02\).  
Artifacts: `artifacts/stats/expand_core50k_*.csv`.

| Method | Mean \(S\) [95% CI] | NI rate | Compression coverage |
|---|---:|---:|---:|
| Portfolio min-val | 33.7% [26.9, 40.6] | 91.2% | 60.0% |
| Portfolio tol 2% | **69.2% [60.5, 76.8]** | 86.4% | 95.2% |
| Fixed compact | 56.9% [55.0, 58.9] | 80.8% | 100% |
| Paired Δ (tol − min-val) | **+35.5 pp [27.4, 43.3]** | — | — |

Selection-criterion effect **replicates** on the new audited cohort and is larger than on CTR23-13. Full expand-33 still finishing 2 large-\(n\) tasks.

### Risk-aware λ=1 vs historical \(Q^\star\) (expand-core50k)

Development-selected risk portfolio `{w32x16-g5, w8-g5, w16-g8}` vs frozen \(Q^\star\):

| Contrast | Result |
|---|---|
| Mean \(S\) (risk) | 67.6% [56.5, 76.9] |
| Mean \(S\) (\(Q^\star\)) | 69.2% [60.5, 76.8] |
| Paired Δ (risk − \(Q^\star\)) | **−1.6 pp [−4.7, +1.5]** (CI includes 0) |
| NI rate | risk 92.0% vs \(Q^\star\) 86.4% |

Interpretation: risk-aware trades a small, nonsignificant saving decrease for a modest NI-rate gain. Do **not** claim dominance.

## Five-seed robustness (CTR23-13 / confirmatory_clean_v2)

Frozen portfolio; seeds `{17,43,71,101,137}`; quick architectures only.  
Source: `artifacts/stats/five_seed_summary_seeds_{2,5}.csv`.

| Seed set | Portfolio 2% mean \(S\) | Min-val mean \(S\) | Paired Δ pp [95% CI] | Tol NI rate | Compact NI rate |
|---|---:|---:|---:|---:|---:|
| `{17,43}` | 42.1% | 22.8% | **+19.2 [4.6, 36.7]** | 96.2% | 57.7% |
| `{17,43,71,101,137}` | 42.5% | 25.4% | **+17.1 [5.1, 31.8]** | 87.7% | 60.0% |

Interpretation: the selection-criterion advantage remains positive with CI excluding 0 after adding three seeds. Point estimate of Δ decreases slightly; unconditional NI rate for the portfolio softens (fallback still present—report with coverage). Compact remains high-saving / weaker NI.

## Co-primary analyses (existing checkpoints)

### 1. Selection-criterion effect (same three architectures)

| Cohort | Mean ΔS (2% − min-val), pp | 95% CI |
|---|---:|---|
| TALENT-18 | +40.14 | [+23.40, +57.16] |
| CTR23-13 (= clean v2) | +19.24 | [+4.64, +36.72] |

Source: `artifacts/baselines/paired_contrasts_baselines.csv` (`tol_minus_minval_same3`).

### 2. Population-average non-inferiority vs reference

Contrast \(D = T(\mathrm{method}) - 1.02\,T(a_0)\). Non-inferiority supported if upper CI \(< 0\).

| Cohort | Method | Decision |
|---|---|---|
| TALENT-18 | portfolio 2% | **supported** |
| TALENT-18 | same-three min-val | **supported** |
| TALENT-18 | compact fixed | **not supported** |
| CTR23-13 | portfolio 2% | **supported** |
| CTR23-13 | same-three min-val | **supported** |
| CTR23-13 | compact fixed | **not supported** |

Source: `artifacts/stats/noninferiority_results.csv`.

**Caveats:** (i) population-average, not per-task guarantees; (ii) portfolio fallback to \(a_0\) makes NI easier; always report with coverage / successful compression.

## Stronger baselines (matched candidates)

| Contrast (CTR23-13) | ΔS pp [CI] | Interpretation |
|---|---|---|
| ref-rel 2% − best-rel 2% | +1.56 [0.00, 4.68] | Small; CI touches 0 |
| ref-rel 2% − 1-SE seed-proxy | +18.68 [1.96, 37.72] | Seed-proxy 1-SE is much more conservative |
| ref-rel 2% − **residual** 1-SE | +2.91 [−5.3, +14.0] | Residual paired-bootstrap 1-SE ≈ tol (88% arch agreement); seed-proxy was overly conservative |

Residual 1-SE artifacts: `artifacts/baselines/residual_one_se_{cells.csv,summary.json}`.
| best-rel 2% − min-val | +17.68 [3.08, 35.54] | Tolerance (either form) drives most of the gain |
| ref-rel 2% − compact fixed | −17.02 [−36.55, 2.51] | Compact saves more params; interval includes 0 for saving |

**1-SE limitation:** current implementation uses across-seed SD of scalar validation NRMSE, **not** validation-sample SE from residuals. Residual-based 1-SE remains outstanding.

## Random-pair context

On CTR23-13, frozen portfolio mean \(S\) beats dataset-level random-pair means on **61.5%** of tasks; mean advantage remains compatible with prior CI spanning zero when aggregated as in the original paper.

## Multiplicity

Confirmatory hypothesis list: `artifacts/stats/confirmatory_hypotheses.json`. Holm adjustment across the predeclared family will be applied in the final manuscript table once Priority-2 confirmatory outcomes exist; nested CTR cohorts are not treated as independent replications.

## Power / precision note

With \(n=13\) independent tasks, a ~3–5 pp advantage over random pairs remains imprecisely estimated. Expanding independent families (Priority 2) is the primary precision lever; adding seeds alone is secondary.
