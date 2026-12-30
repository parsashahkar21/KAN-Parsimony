# Dataset Overlap Audit Report

Tasks audited: 123 (88 TALENT + 35 CTR23).
Pairs retained in audit CSV: 104.

## Classification counts

- `related_dataset_family`: 89
- `verified_exact_duplicate`: 11
- `suspicious_but_unverified`: 3
- `verified_partial_overlap`: 1

## High-priority cross links (non-clean)

- **related_dataset_family** (weak): `talent-Wine_Quality_red` (development) ↔ `ctr23-361249` (ctr23_admitted); shared_rows=2; reasons=pooled_row_multiset_share_r5=2|family:wine
- **related_dataset_family** (weak): `talent-Wine_Quality_white` (development) ↔ `ctr23-361250` (ctr23_admitted); shared_rows=2; reasons=pooled_row_multiset_share_r5=2|family:wine
- **related_dataset_family** (moderate): `talent-Wine_Quality_red` (development) ↔ `talent-Wine_Quality_white` (development); shared_rows=2; reasons=pooled_row_multiset_share_r5=2|feature_name_overlap=11|family:wine
- **related_dataset_family** (moderate): `talent-concrete_compressive_strength` (development) ↔ `ctr23-361237` (ctr23_excluded); shared_rows=1; reasons=normalized_name|pooled_row_multiset_share_r5=1|same_total_rows_and_features|source_group
- **related_dataset_family** (weak): `talent-Large-scale_Wave_Energy_Farm_Perth_100` (development) ↔ `ctr23-361253` (ctr23_admitted); shared_rows=0; reasons=family:wave_energy
- **related_dataset_family** (weak): `talent-MiamiHousing2016` (development) ↔ `ctr23-361255` (ctr23_admitted); shared_rows=0; reasons=family:housing
- **related_dataset_family** (weak): `talent-MiamiHousing2016` (development) ↔ `ctr23-361260` (ctr23_admitted); shared_rows=0; reasons=family:housing
- **related_dataset_family** (weak): `talent-MiamiHousing2016` (development) ↔ `ctr23-361266` (ctr23_admitted); shared_rows=0; reasons=family:housing
- **related_dataset_family** (weak): `talent-MiamiHousing2016` (development) ↔ `ctr23-361267` (ctr23_admitted); shared_rows=0; reasons=family:housing
- **related_dataset_family** (weak): `talent-archive_r56_Portuguese` (development) ↔ `ctr23-361619` (ctr23_admitted); shared_rows=0; reasons=family:student
- **related_dataset_family** (weak): `talent-cpu_small` (development) ↔ `ctr23-361256` (ctr23_admitted); shared_rows=0; reasons=family:cpu
- **related_dataset_family** (moderate): `talent-fifa` (development) ↔ `ctr23-361272` (ctr23_excluded); shared_rows=0; reasons=normalized_name|source_group
- **related_dataset_family** (weak): `talent-house_16H_reg` (development) ↔ `ctr23-361255` (ctr23_admitted); shared_rows=0; reasons=family:housing
- **related_dataset_family** (weak): `talent-house_16H_reg` (development) ↔ `ctr23-361260` (ctr23_admitted); shared_rows=0; reasons=family:housing
- **related_dataset_family** (weak): `talent-house_16H_reg` (development) ↔ `ctr23-361266` (ctr23_admitted); shared_rows=0; reasons=family:housing
- **related_dataset_family** (weak): `talent-house_16H_reg` (development) ↔ `ctr23-361267` (ctr23_admitted); shared_rows=0; reasons=family:housing
- **related_dataset_family** (weak): `talent-house_sales_reduced` (development) ↔ `ctr23-361255` (ctr23_admitted); shared_rows=0; reasons=family:housing
- **related_dataset_family** (weak): `talent-house_sales_reduced` (development) ↔ `ctr23-361260` (ctr23_admitted); shared_rows=0; reasons=family:housing
- **related_dataset_family** (weak): `talent-house_sales_reduced` (development) ↔ `ctr23-361266` (ctr23_admitted); shared_rows=0; reasons=family:housing
- **related_dataset_family** (weak): `talent-house_sales_reduced` (development) ↔ `ctr23-361267` (ctr23_admitted); shared_rows=0; reasons=family:housing
- **related_dataset_family** (moderate): `talent-houses` (development) ↔ `ctr23-361255` (ctr23_admitted); shared_rows=0; reasons=same_total_rows_and_features|family:housing
- **related_dataset_family** (weak): `talent-houses` (development) ↔ `ctr23-361260` (ctr23_admitted); shared_rows=0; reasons=family:housing
- **related_dataset_family** (weak): `talent-houses` (development) ↔ `ctr23-361266` (ctr23_admitted); shared_rows=0; reasons=family:housing
- **related_dataset_family** (weak): `talent-houses` (development) ↔ `ctr23-361267` (ctr23_admitted); shared_rows=0; reasons=family:housing
- **related_dataset_family** (moderate): `talent-puma32H` (development) ↔ `ctr23-361259` (ctr23_admitted); shared_rows=0; reasons=same_total_rows_and_features|family:puma
- **related_dataset_family** (weak): `talent-puma8NH` (development) ↔ `ctr23-361259` (ctr23_admitted); shared_rows=0; reasons=family:puma
- **related_dataset_family** (moderate): `talent-qsar_fish_toxicity` (development) ↔ `ctr23-361621` (ctr23_excluded); shared_rows=0; reasons=normalized_name|same_total_rows_and_features|source_group
- **related_dataset_family** (weak): `talent-Brazilian_houses_reproduced` (holdout) ↔ `ctr23-361255` (ctr23_admitted); shared_rows=0; reasons=family:housing
- **related_dataset_family** (weak): `talent-Brazilian_houses_reproduced` (holdout) ↔ `ctr23-361260` (ctr23_admitted); shared_rows=0; reasons=family:housing
- **related_dataset_family** (weak): `talent-Brazilian_houses_reproduced` (holdout) ↔ `ctr23-361266` (ctr23_admitted); shared_rows=0; reasons=family:housing
- **related_dataset_family** (weak): `talent-Brazilian_houses_reproduced` (holdout) ↔ `ctr23-361267` (ctr23_admitted); shared_rows=0; reasons=family:housing
- **related_dataset_family** (weak): `talent-Large-scale_Wave_Energy_Farm_Sydney_100` (holdout) ↔ `ctr23-361253` (ctr23_admitted); shared_rows=0; reasons=family:wave_energy
- **related_dataset_family** (weak): `talent-Large-scale_Wave_Energy_Farm_Sydney_49` (holdout) ↔ `ctr23-361253` (ctr23_admitted); shared_rows=0; reasons=family:wave_energy
- **related_dataset_family** (moderate): `talent-auction_verification` (holdout) ↔ `ctr23-361236` (ctr23_excluded); shared_rows=0; reasons=normalized_name|same_total_rows_and_features|source_group
- **related_dataset_family** (weak): `talent-healthcare_insurance_expenses` (holdout) ↔ `ctr23-361269` (ctr23_admitted); shared_rows=0; reasons=family:health_insurance
- **related_dataset_family** (weak): `talent-house_8L` (holdout) ↔ `ctr23-361255` (ctr23_admitted); shared_rows=0; reasons=family:housing
- **related_dataset_family** (weak): `talent-house_8L` (holdout) ↔ `ctr23-361260` (ctr23_admitted); shared_rows=0; reasons=family:housing
- **related_dataset_family** (weak): `talent-house_8L` (holdout) ↔ `ctr23-361266` (ctr23_admitted); shared_rows=0; reasons=family:housing
- **related_dataset_family** (weak): `talent-house_8L` (holdout) ↔ `ctr23-361267` (ctr23_admitted); shared_rows=0; reasons=family:housing
- **related_dataset_family** (moderate): `talent-BNG_lowbwt_` (development) ↔ `talent-BNG_mv_` (development); shared_rows=0; reasons=feature_name_overlap=5|family:bng
- **related_dataset_family** (weak): `talent-BNG_lowbwt_` (development) ↔ `talent-BNG_stock_` (development); shared_rows=0; reasons=family:bng
- **related_dataset_family** (moderate): `talent-BNG_lowbwt_` (development) ↔ `talent-BNG_echoMonths_` (holdout); shared_rows=0; reasons=feature_name_overlap=5|family:bng
- **related_dataset_family** (moderate): `talent-BNG_mv_` (development) ↔ `talent-BNG_stock_` (development); shared_rows=0; reasons=feature_name_overlap=7|family:bng
- **related_dataset_family** (moderate): `talent-BNG_mv_` (development) ↔ `talent-2dplanes` (holdout); shared_rows=0; reasons=feature_name_overlap=7|family:synthetic_friedman
- **related_dataset_family** (moderate): `talent-BNG_mv_` (development) ↔ `talent-BNG_echoMonths_` (holdout); shared_rows=0; reasons=feature_name_overlap=8|family:bng
- **related_dataset_family** (moderate): `talent-BNG_mv_` (development) ↔ `talent-fried` (holdout); shared_rows=0; reasons=feature_name_overlap=7|family:synthetic_friedman
- **related_dataset_family** (moderate): `talent-BNG_mv_` (development) ↔ `talent-mv` (holdout); shared_rows=0; reasons=feature_name_overlap=10|family:synthetic_friedman
- **related_dataset_family** (moderate): `talent-BNG_stock_` (development) ↔ `talent-BNG_echoMonths_` (holdout); shared_rows=0; reasons=feature_name_overlap=5|family:bng
- **related_dataset_family** (moderate): `talent-Bias_correction_r` (development) ↔ `talent-Bias_correction_r_2` (development); shared_rows=0; reasons=feature_name_overlap=21|same_total_rows_and_features|source_group
- **related_dataset_family** (moderate): `talent-Large-scale_Wave_Energy_Farm_Perth_100` (development) ↔ `talent-Large-scale_Wave_Energy_Farm_Sydney_100` (holdout); shared_rows=0; reasons=feature_name_overlap=201|family:wave_energy
- **related_dataset_family** (moderate): `talent-Large-scale_Wave_Energy_Farm_Perth_100` (development) ↔ `talent-Large-scale_Wave_Energy_Farm_Sydney_49` (holdout); shared_rows=0; reasons=feature_name_overlap=99|family:wave_energy
- **related_dataset_family** (moderate): `talent-MiamiHousing2016` (development) ↔ `talent-house_16H_reg` (development); shared_rows=0; reasons=feature_name_overlap=16|family:housing
- **related_dataset_family** (moderate): `talent-MiamiHousing2016` (development) ↔ `talent-house_sales_reduced` (development); shared_rows=0; reasons=feature_name_overlap=16|family:housing
- **related_dataset_family** (moderate): `talent-MiamiHousing2016` (development) ↔ `talent-houses` (development); shared_rows=0; reasons=feature_name_overlap=8|family:housing
- **related_dataset_family** (moderate): `talent-MiamiHousing2016` (development) ↔ `talent-Brazilian_houses_reproduced` (holdout); shared_rows=0; reasons=feature_name_overlap=8|family:housing
- **related_dataset_family** (moderate): `talent-MiamiHousing2016` (development) ↔ `talent-house_8L` (holdout); shared_rows=0; reasons=feature_name_overlap=8|family:housing
- **related_dataset_family** (moderate): `talent-Parkinsons_Telemonitoring` (development) ↔ `talent-Parkinson_Multiple_Sound_Recording` (holdout); shared_rows=0; reasons=feature_name_overlap=18|family:parkinson
- **related_dataset_family** (moderate): `talent-bank32nh` (development) ↔ `talent-bank8FM` (development); shared_rows=0; reasons=feature_name_overlap=8|family:bank_delve
- **related_dataset_family** (moderate): `talent-bank32nh` (development) ↔ `talent-kin8nm` (development); shared_rows=0; reasons=feature_name_overlap=8|family:bank_delve
- **related_dataset_family** (moderate): `talent-bank32nh` (development) ↔ `talent-puma32H` (development); shared_rows=0; reasons=feature_name_overlap=32|same_total_rows_and_features|family:bank_delve|source_group
- **related_dataset_family** (moderate): `talent-bank32nh` (development) ↔ `talent-puma8NH` (development); shared_rows=0; reasons=feature_name_overlap=8|family:bank_delve
- **related_dataset_family** (moderate): `talent-bank8FM` (development) ↔ `talent-kin8nm` (development); shared_rows=0; reasons=feature_name_overlap=8|same_total_rows_and_features|family:bank_delve|source_group
- **related_dataset_family** (moderate): `talent-bank8FM` (development) ↔ `talent-puma32H` (development); shared_rows=0; reasons=feature_name_overlap=8|family:bank_delve
- **related_dataset_family** (moderate): `talent-bank8FM` (development) ↔ `talent-puma8NH` (development); shared_rows=0; reasons=feature_name_overlap=8|same_total_rows_and_features|family:bank_delve|source_group
- **related_dataset_family** (moderate): `talent-cpu_small` (development) ↔ `talent-cpu_act` (holdout); shared_rows=0; reasons=feature_name_overlap=12|family:cpu
- **related_dataset_family** (moderate): `talent-house_16H_reg` (development) ↔ `talent-house_sales_reduced` (development); shared_rows=0; reasons=feature_name_overlap=16|family:housing
- **related_dataset_family** (moderate): `talent-house_16H_reg` (development) ↔ `talent-houses` (development); shared_rows=0; reasons=feature_name_overlap=8|family:housing
- **related_dataset_family** (moderate): `talent-house_16H_reg` (development) ↔ `talent-Brazilian_houses_reproduced` (holdout); shared_rows=0; reasons=feature_name_overlap=8|family:housing
- **related_dataset_family** (moderate): `talent-house_16H_reg` (development) ↔ `talent-house_8L` (holdout); shared_rows=0; reasons=feature_name_overlap=8|family:housing
- **related_dataset_family** (moderate): `talent-house_sales_reduced` (development) ↔ `talent-houses` (development); shared_rows=0; reasons=feature_name_overlap=8|family:housing
- **related_dataset_family** (moderate): `talent-house_sales_reduced` (development) ↔ `talent-Brazilian_houses_reproduced` (holdout); shared_rows=0; reasons=feature_name_overlap=8|family:housing
- **related_dataset_family** (moderate): `talent-house_sales_reduced` (development) ↔ `talent-house_8L` (holdout); shared_rows=0; reasons=feature_name_overlap=8|family:housing
- **related_dataset_family** (moderate): `talent-houses` (development) ↔ `talent-Brazilian_houses_reproduced` (holdout); shared_rows=0; reasons=feature_name_overlap=8|family:housing
- **related_dataset_family** (moderate): `talent-houses` (development) ↔ `talent-house_8L` (holdout); shared_rows=0; reasons=feature_name_overlap=8|family:housing
- **related_dataset_family** (moderate): `talent-kin8nm` (development) ↔ `talent-puma32H` (development); shared_rows=0; reasons=feature_name_overlap=8|family:bank_delve
- **related_dataset_family** (moderate): `talent-kin8nm` (development) ↔ `talent-puma8NH` (development); shared_rows=0; reasons=feature_name_overlap=8|same_total_rows_and_features|family:bank_delve|source_group
- **related_dataset_family** (moderate): `talent-puma32H` (development) ↔ `talent-puma8NH` (development); shared_rows=0; reasons=feature_name_overlap=8|family:bank_delve,puma
- **related_dataset_family** (moderate): `talent-2dplanes` (holdout) ↔ `talent-fried` (holdout); shared_rows=0; reasons=feature_name_overlap=10|same_total_rows_and_features|family:synthetic_friedman|source_group
- **related_dataset_family** (moderate): `talent-2dplanes` (holdout) ↔ `talent-mv` (holdout); shared_rows=0; reasons=feature_name_overlap=7|same_total_rows_and_features|family:synthetic_friedman|source_group
- **related_dataset_family** (moderate): `talent-Brazilian_houses_reproduced` (holdout) ↔ `talent-house_8L` (holdout); shared_rows=0; reasons=feature_name_overlap=8|family:housing

## Proposed clean CTR23 confirmatory candidates (flag-free admitted): 11

- `ctr23-361243` family=`singleton`
- `ctr23-361244` family=`singleton`
- `ctr23-361247` family=`singleton`
- `ctr23-361251` family=`singleton`
- `ctr23-361252` family=`singleton`
- `ctr23-361254` family=`singleton`
- `ctr23-361268` family=`singleton`
- `ctr23-361616` family=`singleton`
- `ctr23-361617` family=`singleton`
- `ctr23-361618` family=`singleton`
- `ctr23-361622` family=`singleton`

## Caveat

Absence of detected overlap does **not** prove independence. Family labels are heuristic and require manual review for ambiguous cases.


## Targeted deep audit highlights

- `talent-cpu_act` ↔ `ctr23-361256` (cpu): shared_full=8192, numeric_only=8192, subset=
- `talent-Wine_Quality_red` ↔ `ctr23-361250` (wine_cross): shared_full=1599, numeric_only=1599, subset=
- `talent-Wine_Quality_white` ↔ `ctr23-361249` (wine_cross): shared_full=4898, numeric_only=4898, subset=
- `talent-Abalone_reg` ↔ `ctr23-361234` (abalone): shared_full=4177, numeric_only=4177, subset=
- `talent-Physicochemical_r` ↔ `ctr23-361241` (protein): shared_full=45730, numeric_only=45730, subset=
- `talent-Superconductivty` ↔ `ctr23-361242` (super): shared_full=21197, numeric_only=21197, subset=
- `talent-CPS1988` ↔ `ctr23-361261` (cps): shared_full=28155, numeric_only=28155, subset=

## Refined clean confirmatory CTR23 (v1): 17

- `ctr23-361243` geographical_origin_of_music
- `ctr23-361244` solar_flare
- `ctr23-361247` naval_propulsion_plant
- `ctr23-361251` grid_stability
- `ctr23-361252` video_transcoding
- `ctr23-361253` wave_energy
- `ctr23-361254` sarcos
- `ctr23-361255` california_housing
- `ctr23-361260` miami_housing
- `ctr23-361266` kings_county
- `ctr23-361267` brazilian_houses
- `ctr23-361268` fps_benchmark
- `ctr23-361269` health_insurance
- `ctr23-361616` Moneyball
- `ctr23-361617` energy_efficiency
- `ctr23-361618` forest_fires
- `ctr23-361622` cars

## Confirmatory clean v2 (automated + historical verified)

Count: **13** (matches historical CTR23-13 membership).

- `ctr23-361243` geographical_origin_of_music
- `ctr23-361244` solar_flare
- `ctr23-361247` naval_propulsion_plant
- `ctr23-361251` grid_stability
- `ctr23-361252` video_transcoding
- `ctr23-361253` wave_energy
- `ctr23-361254` sarcos
- `ctr23-361268` fps_benchmark
- `ctr23-361269` health_insurance
- `ctr23-361616` Moneyball
- `ctr23-361617` energy_efficiency
- `ctr23-361618` forest_fires
- `ctr23-361622` cars

**Implication:** CTR23 alone cannot supply a 30–50 dataset independent confirmatory cohort after contamination controls. Priority 2 must add audited external sources.
