# Reproducibility: revised five-seed release

## 1. Verify and replay saved evidence

```bash
python tools/verify_saved_results.py
```

This recalculates the frozen selections and verifies 920 scored cells (260 CTR23-13 and 660 Expand-33). The archive also includes historical run/test records for the original catalog analyses. Extract in a disposable checkout with `python -m zipfile -e artifacts/saved_run_metadata.zip .` for metadata-only baseline analysis. The projected `prep.json` files retain the encoded dimension, not the data, full encoder state, or train/test examples.

Install from the repository root with `python -m pip install -e ./kan-architecture-study`. Rebuild revised supplementary tables and figures with `python research_upgrade/scripts/generate_manuscript_artifacts.py`. Use the saved original CSVs in `CPAL-2027-template/analysis_revision/` for historical manuscript tables; the earlier ad-hoc `revise_paper_stats.py` named in the original reproducibility note is not present in the supplied project. No missing code has been synthesized.

The immutable historical results, archived run records, and original protocol documents are snapshots of the existing study. Some intermediate reports/logs describe unfinished work at earlier timestamps; `five_seed_report.json`, `expand_confirmatory_report.json` and `expand_coverage.json` are the final completion evidence.

## 2. Reconstruct data and retrain (requires upstream datasets)

Use the original data loaders and acquisition instructions. In a separate fresh working checkout, follow the TALENT and CTR23 acquisition/curation in `kan-architecture-study/README.md` and `kan-architecture-study/PARSIMONY.md`; copy original config and review decisions as appropriate. Confirm exact dataset membership, split hashes, encoder dimensions and versions against the released frozen manifests. Never silently rewrite the original recorded outcomes.

### CTR23 extra seeds

After the original CTR23 directory has been reacquired, audited, prepared and trained for 17 and 43, the following commands (from the checkout root) add the missing 156 four-candidate fits on the 13 frozen tasks:

```bash
python research_upgrade/scripts/train_extra_seeds_ctr23.py \
    --work /path/to/fresh/external_ctr23 --device cpu --seeds 71 101 137 --jobs 1 --threads 1
python research_upgrade/scripts/analyze_five_seeds.py \
    --work /path/to/fresh/external_ctr23 --device cpu
```

The original CTR23 configuration deliberately remains frozen with seeds 17 and 43; the extra-seed trainer explicitly requests 71, 101, 137. Changing the original config to five seeds would break original recipe hashes. Use the released `confirmatory_clean_v2.json` for the frozen 13-task membership.

### Expand-33

The historical acquisition scripts use OpenML suites 455, 269, 297 and 335, a deterministic outer OpenML split (repeat 0, fold 0, sample 0) plus inner validation seed 3847, or the documented deterministic fallback. Download/admission/refinement scripts are included in `research_upgrade/scripts/`. The saved `external_expand/meta_split.json` identifies the exact 33 frozen tasks; the membership SHA-256 is `d5177dfe226f60cb41cd411c20b15f4335645f57a76f66e89957ae01bfa0d139`.

The final frozen cohort includes four OpenML tasks (361086, 361103, 361104, 363389) downloaded **before** the 150,000-instance gate was introduced. A fresh run of the final acquisition script will skip these tasks. Restore those original cached splits from authorized sources or reconstruct those four documented exceptions using the original split procedure; verify dataset versions and split hashes against the saved source and admission manifests before training. The complete historical data reconstruction was not tested in this release. Do not drop them or relax the size gate for arbitrary new tasks.

After reproducing the exact admission/preparation and frozen protocol in a fresh work directory, run:

```bash
python research_upgrade/scripts/run_expand_quick.py \
    --work /path/to/fresh/external_expand --device cpu --jobs 1 --threads 1
python research_upgrade/scripts/analyze_expand_confirmatory.py \
    --work /path/to/fresh/external_expand --device cpu
```

The working `run_expand_quick.py` reads the five seeds from the frozen config and trains four candidates by default. `train_expand_subset.py` handles resume/subset fits; `train_expand_quick.py` is a historical unfinished launcher and is retained for transparency, not recommended for execution. The original residual one-SE analysis requires raw validation data and learned weights. The MLP catalog is exploratory; no completed MLP training is claimed.

## 3. Statistical and methodological boundaries

The same task receives equal weight after averaging its runs across seeds; five seeds are not five independent datasets. Confidence intervals use the documented 10,000 task-level bootstrap resamples for the confirmatory cohorts. Frozen membership, candidate order, 2% tolerance and test split must remain fixed. Expand-core50k is nested within Expand-33. The 920 verified test measurements are saved outcomes, not newly executed model inference.

The archived package exposes original analysis, code and exact reported results. Reconstructing the full training dataset, regenerating all historical analyses from scratch and bitwise reproduction on different hardware remain unverified.
