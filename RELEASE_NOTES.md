# Release preparation and validation

Source: the supplied local KAN research project, newest revised manuscript/artifacts dated 2026-12-13. This archive is a portable code-and-results release rather than a full copy of the experiment workstation.

## Packaging changes

- All 39 original Python source/test files are present, including all 19 upgrade scripts. All 10 original `kanstudy/*.py` implementation modules are byte-identical to the source; the core source revision is `5351991f83bcf4015e9c5ca71c8b9d91a7f6bf479ab7c1fd1cdc9188cc4b649b`, matching the confirmed run records.
- Fixed one pre-existing defect in the synthetic integration test: after deleting extra fixture directories, the test now iterates only over the remaining five. This is a test-only fix, not an algorithm, data, seed, or experiment change.
- Replaced a machine-specific interpreter location in the historical, unfinished `train_expand_quick.py` launcher with `sys.executable`. It remains an obsolete draft launcher; the recommended working entry point is `run_expand_quick.py`.
- Removed personal absolute workstation paths from textual logs/docs and overlap provenance (replaced with the repository-root placeholder). Corrected the working-directory example in PARSIMONY.md.
- Materialized small source provenance manifests instead of copying workstation symlinks. The archive stores all original run/test measurements; dimension-only prep metadata permits offline architectural selection without distributing fitted encoder vocabularies, raw datasets, checkpoints, or individual data rows.
- Included final revised supplementary tables and generated analysis fragments/figures. The full manuscript files, previous submission bundles, internal review notes and incomplete planning drafts are omitted. The original source file `revise_paper_stats.py` referenced in an old reproduction note was absent from the source project, so the existing historical analysis tables are distributed without inventing that missing script.
- Added root README, release-specific reproduction guide, verifier, .gitignore, requirements entry point, release checksum manifests and a GitHub Actions verification workflow. The package includes no newly assigned license.
- Preserved original historical reports and computed results rather than silently updating their narrative or values. Earlier logs include incomplete-run snapshots; final reports confirm completion.

## Local validation

- All 39 original Python source/test files parsed successfully, plus the added verifier.
- 6/6 supplied unit and synthetic integration tests passed after the fixture-test correction (actual local Python/PyTorch environment).
- Verified each of the 920 confirmatory architecture/seed test records, all final five-seed policy selections and per-cell outcomes, the frozen Expand-33 membership hash, and summary point estimates. No missing confirmatory cells or recorded scoring errors.
- Executed the upgraded manuscript artifact generator in a disposable copy. The regenerated headline LaTeX macro file is byte-identical to the released macro file; underlying JSON contains minor floating-point representation differences.
- Executed historical baseline and non-inferiority replay in the disposable copy after extracting saved metadata. The replayed policy summaries, paired baseline contrasts and non-inferiority results CSVs are byte-identical to the original saved outputs.
- The archived test/run records support results replay; the full compute-heavy original training corpus has not been downloaded and retrained, historical ad-hoc manuscript assembly was not re-created, and the proposed GitHub-hosted CI has not yet been run on GitHub.

The original working tree was not edited. Review public release timing (including any anonymous review requirements), dataset terms, and software licensing before publishing.
