# Anonymous supplementary artifacts

Machine-readable tables backing the CPAL 2027 technical appendices.

| File | Description |
|---|---|
| `talent_development_datasets.csv` | All 70 development tasks with sizes, dimensions, source groups |
| `per_seed_all_policies.csv` | Per-dataset, per-seed outcomes for comparison policies (from analysis pipeline) |
| `per_seed_portfolio.csv` | Per-seed frozen 2% portfolio outcomes including CTR subsets |
| `main_summaries.csv` | Cohort-level means/CIs for all policies |
| `paired_contrasts.csv` | Paired bootstrap contrasts |
| `tolerance_sweep.csv` | Tolerance sensitivity with test NRMSE |
| `selection_counts.csv` | Selection frequencies and margin rates |
| `cohort_ranges.csv` | Observed size/dimension ranges by cohort |
| `five_seed_summary_seeds_2.csv` | CTR23-13 three-architecture summaries (two seeds) |
| `five_seed_summary_seeds_5.csv` | CTR23-13 confirmatory summaries (five seeds) |
| `expand_confirmatory_summary.csv` | Expand-33 confirmatory summaries (five seeds) |
| `expand_core50k_summary.csv` | Nested expand-core50k sensitivity (not independent replication) |

| `expand33_admitted_manifest.csv` | Expand-33 admitted tasks with OpenML IDs and split sizes |
| `expand_admission_refined.csv` | Full admit/exclude log with reasons |
| `expand_download_skipped.csv` | Amendment A4 pre-download skips (OpenML metadata gate) |
| `noninferiority_results.csv` | Two-seed formal population-average non-inferiority decisions |
| `five_seed_per_cell.csv` | CTR23-13 five-seed per dataset--seed cells |
| `expand_per_cell.csv` | Expand-33 five-seed per dataset--seed cells |

Upgrade artifacts: `../../research_upgrade/artifacts/`. Figure/table regeneration: `../../research_upgrade/scripts/generate_manuscript_artifacts.py`.

Regeneration: see `../REPRODUCIBILITY.md`.
