# KAN architectural parsimony — CPAL 2027 research code

Research implementation and reproducibility artifacts for the **13 December 2026 revised, five-seed** study. This is the upgraded research version, not the earlier two-seed submission archive.

The study implements a cubic B-spline KAN in PyTorch and a frozen validation-only architecture selector. Its three-fit portfolio uses a 2% reference-relative validation NRMSE tolerance to choose a smaller architecture. The fixed compact architecture is an additional comparator.

## Final experimental scope

| Cohort | Datasets | Seeds | Scored architecture/seed cells | Mean parameter saving (2% selector) | Paired advantage vs. minimum-validation selector |
|---|---:|---:|---:|---:|---:|
| CTR23-13 | 13 | 5 | 260 | 42.5% | +17.1 pp [5.1, 31.8] |
| Expand-33 | 33 | 5 | 660 | 67.4% | +32.6 pp [25.3, 39.9] |

Seeds: **17, 43, 71, 101, 137**. The audited five-seed runs cover the frozen portfolio (reference, w16x8-g8, w8-g5) and fixed compact w16x8-g5. They do not constitute a five-seed exhaustive 31-architecture sweep. Historical TALENT and CTR23 full-catalog analyses remain two-seed experiments. The 25-task Expand-core50k cohort is a nested sensitivity analysis, not an independent replication. Results are parameter-count savings, not directly measured memory or deployment-latency savings.

See [frozen protocol](research_upgrade/docs/frozen_experiment_protocol.md), [statistical report](research_upgrade/docs/statistical_analysis_report.md), [limitations](research_upgrade/docs/limitations_and_open_issues.md) and [supplementary tables](CPAL-2027-template/supplementary/README.md).

## Quick verification (no dependencies, network, or datasets)

From the repository root:

```bash
python3 tools/verify_saved_results.py
```

The checker reads the archived original run/test measurements; verifies every frozen dataset × architecture × seed record, status, parameter count, selected architecture, validation/test NRMSE, saving and empirical margin indicator; checks cohort membership and summary point estimates. It is not a re-training or checkpoint-inference test.

## Install and test the code

Python 3.11 or 3.12, macOS or Linux (the implementation uses POSIX file locks). Python 3.12 is recommended.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ./kan-architecture-study
(cd kan-architecture-study && python -m unittest discover -s tests -v)
```

Pinned portable dependencies are in [requirements.txt](kan-architecture-study/requirements.txt). The original run records preserve the actual recorded runtime versions, including PyTorch 2.6.0, Python 3.12.16 and NumPy 2.4.6 in the final expansion. The pinned reference requirements are not an exact lock of the original machine.

A small end-to-end synthetic CLI demo (instrumentation only; not a paper experiment):

```bash
cd kan-architecture-study
bash demo.sh demo cpu
cd ..
```

## Repository layout

| Path | Purpose |
|---|---|
| `kan-architecture-study/kanstudy/` | KAN implementation, preprocessing, acquisition, fitting, selectors, scoring, CLI and frozen configurations |
| `kan-architecture-study/scripts/` | Original dataset admission, full-catalog/portfolio evaluation, tables and plots |
| `kan-architecture-study/tests/` | Unit and synthetic integration tests |
| `kan-architecture-study/primary*/`, `external_ctr23/`, `external_expand/` | Saved experiment configuration, frozen memberships, provenance, coverage and summary tables |
| `research_upgrade/scripts/` | Additional-seed fitting, expansion, overlap audit, stronger baselines, non-inferiority, statistical analysis, manuscript artifacts |
| `research_upgrade/artifacts/` | Saved reports, CSVs, logs and figures from the revised study |
| `artifacts/saved_run_metadata.zip` | Original run/test JSON records for historical and confirmatory experiments plus encoded-dimension metadata for offline replay |
| `CPAL-2027-template/analysis_revision/` | Historical manuscript analysis data and generated LaTeX table fragments |
| `CPAL-2027-template/supplementary/` | Final machine-readable supplementary data |
| `CPAL-2027-template/figures/` | Saved figures required by the artifact-generation workflow |

## Reproduce the reported numbers and figures

Run the verification command above. To rebuild the revised manuscript tables and figures from the saved measurements (no fitting):

```bash
python research_upgrade/scripts/generate_manuscript_artifacts.py
```

This writes into the existing artifact directories. Use a disposable checkout if you wish to preserve the originally released outputs unchanged. The generator is for the upgraded artifacts, **not** a full manuscript builder. The complete manuscript PDF and main manuscript LaTeX source are deliberately not distributed in this code release.

For additional baseline replay, extract the compact archive into a disposable checkout:

```bash
python -m zipfile -e artifacts/saved_run_metadata.zip .
python research_upgrade/scripts/replay_strong_baselines.py
python research_upgrade/scripts/noninferiority_stats.py
```

The extracted records preserve the paths expected by the legacy metadata replay scripts. They are **not trainable work directories**: no best.pt, original raw arrays or fitted full preprocessing metadata are included. In particular do not run the checkpoint-based `analyze_five_seeds.py` / `analyze_expand_confirmatory.py` against score-only directories; use the checker for stored outcomes instead.

## Full training / data reconstruction

The original acquisition and training code is provided. Data and checkpoints are intentionally excluded: obtain data under the upstream source licenses and reconstruct the official splits before running a new experiment. Use separate **fresh** work directories rather than overwriting the archived run metadata or changing frozen protocol files.

- [Original study instructions](kan-architecture-study/README.md) describe TALENT acquisition, correction/version, data curation, audit, fitting and scoring; original review decisions and source manifests are included.
- [External CTR23 workflow](kan-architecture-study/PARSIMONY.md) describes the two-seed catalog and external admission.
- [Revised workflow](REPRODUCIBILITY.md) identifies the actual extra-seed and expansion commands and known reconstruction constraints.
- Actual dataset IDs, task IDs and frozen memberships are in the released manifests. Do not silently substitute datasets or drop difficult tasks.

## Scope and distribution

No raw or prepared example arrays, fitted weights, virtual environment, original ZIP backups, personal machine paths, internal reviewer assessments, or full manuscript files are included. The original source includes an exploratory MLP catalog but no completed MLP replication. Multi-split testing and measured deployment latency were not completed. See [release notes](RELEASE_NOTES.md) for precise packaging changes and validation. No software license has been assigned by the packager; the project owner must choose release terms and verify third-party dataset terms before public distribution.
