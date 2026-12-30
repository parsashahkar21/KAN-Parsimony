# Architectural Parsimony Research Report

Generated from saved experimental artifacts only. No models were retrained for this report.

## Frozen policy

- Default baseline: `w32x16-g5`
- Small fixed baseline: `w16x8-g5`
- Three-fit portfolio: `w32x16-g5, w16x8-g8, w8-g5`
- Primary external tolerance: **2%** validation NRMSE relative to default
- Selection is per seed, validation-only; test is never used for selection
- Portfolio/tolerance were not optimized on OpenML external data

## Corpora

- TALENT Non-Wide (`primary`, 18 architectures)
- TALENT Wide (`primary_wide`, 31 architectures)
- OpenML Curated Tabular Regression Benchmark 2023 (`external_ctr23`, suite 353)

## Main findings

- **TALENT Non-Wide (18)**: mean relative param saving 65.7%, mean test NRMSE 0.4041, mean rel. test Δ -0.2% (wins/ties/losses vs default = 7/2/9).
- **TALENT Wide (31)**: mean relative param saving 65.7%, mean test NRMSE 0.4041, mean rel. test Δ -0.2% (wins/ties/losses vs default = 7/2/9).
- **OpenML External (CTR23)**: mean relative param saving 55.3%, mean test NRMSE 0.5689, mean rel. test Δ -1.1% (wins/ties/losses vs default = 11/4/11).

## Historical NN selectors

Preserved from prior holdout evaluations (`holdout_per_dataset.csv`). These are comparative context only;
they are not part of the active external pipeline.

- `primary` / `global_rank` budget 3: test NRMSE mean 0.4007 [0.2744, 0.5359].
- `primary` / `nearest` budget 3: test NRMSE mean 0.4000 [0.2757, 0.5334].
- `primary` / `portfolio` budget 3: test NRMSE mean 0.4014 [0.2771, 0.5357].
- `primary` / `rich_neural` budget 3: test NRMSE mean 0.4000 [0.2759, 0.5328].
- `primary` / `simple_neural` budget 3: test NRMSE mean 0.4051 [0.2796, 0.5400].
- `primary` / `rich_ridge` budget 3: test NRMSE mean 0.4008 [0.2747, 0.5368].
- `primary` / `rich_trees` budget 3: test NRMSE mean 0.4011 [0.2751, 0.5360].
- `primary` / `rich_residual` budget 3: test NRMSE mean 0.4002 [0.2735, 0.5361].
- `primary` / `hybrid_residual` budget 3: test NRMSE mean 0.4002 [0.2735, 0.5361].
- `primary` / `gated_residual` budget 3: test NRMSE mean 0.4001 [0.2746, 0.5343].
- `primary` / `simple_surrogate` budget 3: test NRMSE mean 0.4011 [0.2751, 0.5360].
- `primary` / `random` budget 3: test NRMSE mean 0.4022 [0.2770, 0.5361].
- `primary_wide` / `global_rank` budget 3: test NRMSE mean 0.4007 [0.2744, 0.5359].
- `primary_wide` / `nearest` budget 3: test NRMSE mean 0.4024 [0.2772, 0.5369].
- `primary_wide` / `portfolio` budget 3: test NRMSE mean 0.4009 [0.2763, 0.5349].
- `primary_wide` / `rich_neural` budget 3: test NRMSE mean 0.3992 [0.2757, 0.5319].
- `primary_wide` / `simple_neural` budget 3: test NRMSE mean 0.4056 [0.2804, 0.5389].
- `primary_wide` / `rich_ridge` budget 3: test NRMSE mean 0.4054 [0.2806, 0.5394].
- `primary_wide` / `rich_trees` budget 3: test NRMSE mean 0.4035 [0.2771, 0.5380].
- `primary_wide` / `rich_residual` budget 3: test NRMSE mean 0.4010 [0.2767, 0.5349].
- `primary_wide` / `hybrid_residual` budget 3: test NRMSE mean 0.4004 [0.2749, 0.5345].
- `primary_wide` / `gated_residual` budget 3: test NRMSE mean 0.3998 [0.2753, 0.5341].
- `primary_wide` / `cost_aware` budget 3: test NRMSE mean 0.4041 [0.2783, 0.5396].
- `primary_wide` / `simple_surrogate` budget 3: test NRMSE mean 0.4035 [0.2771, 0.5380].
- `primary_wide` / `random` budget 3: test NRMSE mean 0.4021 [0.2770, 0.5365].

## Coverage and missingness

- `primary`: portfolio-complete fraction 1.000, space-complete fraction 1.000, mean ok/expected 1.000.
- `primary_wide`: portfolio-complete fraction 1.000, space-complete fraction 1.000, mean ok/expected 1.000.
- `external_ctr23`: portfolio-complete fraction 1.000, space-complete fraction 1.000, mean ok/expected 1.000.

## Scientifically defensible claims

1. Under a frozen three-fit portfolio and a pre-specified 2% validation tolerance, the selected KAN is never worse than the default by more than the tolerance on validation by construction.
2. Parameter savings and test-error deltas are reported with dataset-level paired bootstrap intervals; intervals based on few external datasets are descriptive.
3. Exhaustive-oracle comparisons quantify headroom; three-fit recovery fractions measure how much of that headroom the frozen portfolio captures.
4. Historical NN recommenders are reported only where holdout artifacts exist; absence is not imputed.
5. External CTR23 results use admission/exclusion against the original 88 TALENT tasks; overlapping or related families are excluded.

## Limitations

- Validation reuse for checkpointing and selection can inflate apparent headroom relative to untouched test error.
- Incomplete architecture matrices reduce denominators; see coverage tables.
- Source-group sensitivity cannot prove independence of all tasks.
- Secondary tolerances (0–10%) are exploratory; only 2% is the frozen primary external rule.
- Exact bitwise reproducibility across devices/PyTorch builds is unverified.

## Artifacts

- Analysis CSVs: `paper/analysis/`
- Figures (PDF/SVG/PNG): `paper/figures/`
- Tables: `paper/tables/`

