# Frozen Confirmatory Experiment Protocol

**Protocol ID:** `cpal2027-upgrade-v1`  
**Frozen at (UTC):** 2026-12-13T13:40:00Z  
**Immutable original snapshot:** `immutable_snapshots/original_cpal_20261213T133743Z`  
**Status:** Confirmatory decisions below are frozen *before* inspecting new confirmatory outcomes on any newly admitted external datasets.

## 1. Separation of evidence classes

| Class | Meaning | Allowed uses |
|---|---|---|
| Original experiments | Existing TALENT / CTR23 fits (seeds 17, 43) | Historical reporting; replay baselines |
| Retrospective exploratory | Overlap audits, influence diagnostics, nested CTR cohorts | Sensitivity only; not primary confirmatory claims |
| Development-only construction | Portfolio / reference / tolerance / risk hyperparameters | Method building; never use external test outcomes |
| Frozen-method replication | Same frozen policy on new seeds/splits of *existing* tasks | Secondary robustness |
| New confirmatory | Strictly audited external cohort, frozen before outcomes | Primary upgrade claims |

## 2. Frozen original policy (historical comparator; never retuned on targets)

- Reference: `w32x16-g5`
- Portfolio \(Q^\star\): `{w32x16-g5, w16x8-g8, w8-g5}`
- Compact fixed: `w16x8-g5`
- Tolerance: \(\epsilon = 0.02\) (reference-relative validation NRMSE)
- Seeds (original): `{17, 43}`
- Catalogs: 18-arch and 31-arch as in the original manuscript
- Primary historical transfer cohort: **CTR23-13** (as defined in the original paper)

## 3. Frozen endpoints (confirmatory)

### Co-primary (predeclared)

1. **Selection-criterion effect:** paired task-level difference in mean relative parameter saving \(S\) between reference-relative 2% selection and minimum-validation-error selection on identical trained candidate sets.
2. **Predictive non-inferiority vs reference:** for the designated method, analyze dataset-level contrasts based on  
   \(D = T(\mathrm{method}) - 1.02\, T(a_0)\)  
   and report whether an appropriate upper confidence bound is below zero.  
   Aggregation: equal task weight after within-task seed averaging.  
   This is **population-average** non-inferiority, not a per-task guarantee.

### Secondary

- Advantage vs exact random eligible-pair expectation  
- Advantage vs best-relative tolerance and one-standard-error rules (matched candidates)  
- Successful compression / coverage / conditional & unconditional margin rates  
- Headroom recovery vs exhaustive tolerance catalog  
- Search cost (replay + actual sequential when measured)  
- Inference latency / serialized size when measured  

### Multiplicity

Holm correction over the predeclared confirmatory contrast family listed in `artifacts/stats/confirmatory_hypotheses.json` (written when analysis lands). Nested CTR cohorts are **not** independent replications.

## 4. Frozen bootstrap / uncertainty settings

- Task-level paired percentile bootstrap, seed `7919`
- Confirmatory summaries: **10_000** replicates (original paper used 4_000; both will be reported)
- Seeds are **not** treated as independent datasets
- Family-cluster bootstrap when family registry is available

## 5. Dataset admission rules (frozen before new external outcomes)

Consistent with the original scope unless explicitly amended below:

1. Scalar regression target  
2. \(\ge 200\) training and \(\ge 50\) validation rows after the study split  
3. Nonempty test split  
4. Compatible numeric/categorical schemas  
5. \(>2\) distinct training responses; training-target SD \(>10^{-10}\)  
6. Encoded features \(\le 256\)  
7. No numeric predictor that is an affine copy of the training target  
8. **No verified exact duplicate / partial overlap / source variant** with development or with other confirmatory tasks (per Phase A audit)  
9. Related **families** may not cross development ↔ confirmatory partitions when independence is required for confirmatory claims  

**Amendment A1 (documented, pre-outcome):** confirmatory membership uses the Phase A family graph; historical CTR23-13 remains reported as a nested retrospective cohort.

## 6. Expanded seeds (for new / extended runs only)

Priority set: `{17, 43, 71, 101, 137}`  
Extended set (if compute allows): add `{173, 211, 251, 293, 337}`  

Reuse valid existing checkpoints for 17 and 43.

## 7. Amendments recorded before new external outcomes

### Amendment A2 — Confirmatory clean CTR23 membership (v2)

**Frozen at (UTC):** 2026-12-13T13:50:00Z  

After Phase A automated audit + targeted row audits + merging the original manuscript’s verified overlaps (some housing matches were missed by float row-hashing):

- `confirmatory_clean_v2` equals the historical **CTR23-13** task set (17 automated-clean candidates minus historically verified housing/source-variant overlaps).  
- Artifact: `research_upgrade/artifacts/overlap/cohort_membership_refined_v2.csv`  
- **Implication:** CTR23 cannot alone supply a 30–50 dataset independent confirmatory cohort. Priority 2 must admit new external families under Section 5 rules, frozen before outcome inspection.

Historical CTR23-26/15/14/13 remain nested retrospective comparators.

### Amendment A3 — External expand candidate sources (pre-outcome)

**Frozen at (UTC):** 2026-12-13T13:50:00Z  

Candidate OpenML suites for Priority-2 expansion (download + admit before any expand training outcomes):

| Suite ID | Name |
|---:|---|
| 455 | New_OpenML_Suite_2025_regression |
| 269 | AutoML Benchmark Regression |
| 297 | Tabular benchmark numerical regression |
| 335 | Tabular benchmark categorical regression |

Work directory: `kan-architecture-study/external_expand/`  
Split protocol: OpenML outer r0/f0/s0 + inner val seed 3847 when available; else 64/16/20 seed 3847.  
Training seeds for expand: `{17,43,71,101,137}`.  
Policy: original frozen \(Q^\star\), \(\epsilon=0.02\), compact `w16x8-g5` (no retune on expand).  

Exact admitted membership is frozen in `external_expand/meta_split.json` **after** admission and **before** inspecting expand test results.

### Amendment A4 — Pre-download size gate (pre-outcome)

**Frozen at (UTC):** 2026-12-13T14:10:00Z  

Before materializing OpenML tables, skip tasks with OpenML quality  
`NumberOfInstances > 150_000` or `NumberOfFeatures > 512`, and reject materialized frames with `len(X) > 150_000`.  
Rationale: CTR23 training partitions peak near ~52k rows; multi-GB text/NLP dumps in suite 455 exhaust disk before admission can apply `max_dim=256`.  
Skipped tasks are logged in `external_expand/sources/expand_skipped.csv` and are **not** treated as outcome-based exclusions.

**Implementation (documented for transparency, pre-outcome):** `download_external_expand.py` returns early when `raw/expand/oml_<task_id>/info.json` is already present and therefore does **not** retroactively enforce A4 on cached tables. Four tasks in the frozen expand-33 cohort (OpenML 361086, 361103, 361104, 363389) exceed 150k total instances on disk and in current OpenML metadata; they were materialized in `expand_download_v2.log` before A4 blocked fresh downloads (`expand_download_v3.log` cache hits vs. rejection of duplicate-scale task 361294). Membership was fixed under Amendment A5 without re-fetching these tables.

### Amendment A5 — Expand membership freeze (pre-outcome)

**Frozen at (UTC):** 2026-12-13T14:25:00Z  

Pipeline: download (86 OK / 106) → first admit (39/86) → **pre-outcome refine** removing verified CTR23/TALENT contaminants and related families:

- `superconduct`: exact target multiset match vs `ctr23-361242`
- `california`: identical split sizes vs `ctr23-361255` (transform variant)
- `wine_quality`: partial sketch overlap with TALENT Wine_Quality_*
- `house_sales`, `Bike_Sharing_Demand`, `boston`: related-family / legacy-duplicate risk

**Final confirmatory expand membership:** **33** datasets  
**membership_sha256:** `d5177dfe226f60cb41cd411c20b15f4335645f57a76f66e89957ae01bfa0d139`  
Artifacts: `external_expand/meta_split.json`, `artifacts/overlap/expand_admission_summary.json`, `expand_refine_evidence.json`.

No expand model outcomes were inspected before this freeze.

### Amendment A5b — Nested expand size cohorts (pre-outcome)

**Frozen at (UTC):** 2026-12-13T15:00:00Z  

Primary frozen membership remains **expand-33** (A5).  
For compute-aware reporting (CPU KAN fits on multi-100k-row tasks are slow), define nested cohorts by **training size only** (no model outcomes):

| Cohort | Rule | Approx. n |
|---|---|---:|
| expand-core50k | \(n_{\mathrm{train}} \le 50\,000\) | see `expand_core50k.json` |
| expand-33 | full A5 membership | 33 |

Large-\(n\) tasks remain in expand-33; their results are reported when fits complete. Nested cohorts are **not** independent replications.

### Amendment A6 — Risk-aware construction (development-only; pre-confirmatory-test)

**Frozen at (UTC):** 2026-12-13T14:55:00Z  

Risk-aware portfolio search uses TALENT **development** validation only (leave-one-seed-out margin-transfer risk).  
λ grid `{0, 0.25, 0.5, 1, 2, 5}`. Empirical note: λ≤0.5 recovers historical \(Q^\star\); λ≥1 yields more conservative portfolios.  
**Confirmatory rule:** evaluate risk-aware portfolios on expand-33 / CTR23 only after this amendment; do not retune λ using confirmatory test scores.  
Artifacts: `artifacts/baselines/risk_aware/`.

## 8. What is *not* frozen yet (must freeze before confirmatory evaluation)

- Final λ for the primary risk-aware confirmatory contrast (choose on development CV before expand test inspection; currently λ=1 candidate `{w32x16-g5,w8-g5,w16-g8}` vs historical \(Q^\star\))  
- Uncertainty-aware tolerance hyperparameters  
- MLP reference/portfolio (catalog frozen in `artifacts/mlp/mlp_catalog.json`; fits pending)  

These will be appended with timestamps **before** looking at confirmatory test outcomes.

## 9. Integrity rules

- Never optimize on final target test results  
- Never drop hard datasets to raise averages  
- Never redefine the primary confirmatory cohort after inspecting its outcomes  
- Never fabricate or impute missing test scores  
- Negative and null results are retained  
- Original snapshot remains read-only  

## 10. Artifact roots

- Upgrade workspace: `research_upgrade/`  
- Original snapshot: `immutable_snapshots/original_cpal_20261213T133743Z/`  
- Training corpora: `kan-architecture-study/{primary,primary_wide,external_ctr23}/`  
