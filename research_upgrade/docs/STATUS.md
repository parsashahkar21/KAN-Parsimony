# Upgrade status (2026-12-13)

## Confirmed headline numbers

| Cohort | Seeds | Tol \(S\) | Δ(tol−min) [95% CI] |
|---|---:|---:|---:|
| CTR23-13 | 2 / 5 | 42.1% / 42.5% | +19.2 / **+17.1** pp |
| **expand-33** | **5** | **67.4%** | **+32.6 pp [25.3, 39.9]** |
| expand-core50k (nested) | 5 | 69.2% | +35.5 pp [27.4, 43.3] |

Risk-aware λ=1 vs \(Q^\star\) on core50k: ΔS **−1.6 pp [−4.7, +1.5]**; NI 92% vs 86% — small reliability trade, not a saving win.

## Frozen expand membership
- expand-33 (A5) `membership_sha256=d5177dfe…`
- Nested expand-core50k (25) complete and analyzed
- Remaining large-\(n\) quick cells: see incomplete list in compute logs

## Artifacts
`docs/frozen_experiment_protocol.md` · `docs/statistical_analysis_report.md` · `docs/dataset_overlap_report.md` · `docs/novelty_assessment.md` · `artifacts/stats/` · `artifacts/baselines/` · `artifacts/overlap/` · `artifacts/mlp/`
