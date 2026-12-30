# Architectural Parsimony Paper Pipeline

Active study path for the parsimony paper. Historical NN recommenders in `kanstudy/meta.py` and `primary*/` artifacts are preserved and read-only for analysis.

**Do not delete or overwrite `primary/` or `primary_wide/`.** New outputs go to `external_ctr23/` and `paper/`.

Frozen policy (locked before external use):

| Role | Architecture |
|---|---|
| Default baseline | `w32x16-g5` |
| Medium | `w16x8-g8` |
| Small | `w8-g5` |
| Small fixed baseline (comparison) | `w16x8-g5` |

Selection: per seed, pick the **smallest** portfolio member (by trainable parameters) whose validation NRMSE is ≤ **2%** worse than the default; otherwise keep the default. Test is never used for selection.

## 1. Install dependencies

```bash
conda activate kanstudy
cd kan-architecture-study
python -m pip install -r requirements.txt
python -m pip install -e .
```

## 2. Download OpenML-CTR23 (suite 353)

```bash
python scripts/download_ctr23.py --work external_ctr23
# Retry the same command if sources/ctr23_acquisition.csv lists download errors.
```

## 3. Validate, admit/exclude, check overlap vs 88 TALENT tasks

```bash
python scripts/admit_external.py --work external_ctr23 --talent-manifest primary/data_manifest.csv
# Inspect: external_ctr23/admission_manifest.csv, overlap.csv, admission_summary.json
```

## 4. Run `external_quick` (4 architectures)

```bash
python scripts/run_external.py --work external_ctr23 --mode external_quick --device cpu --jobs 4 --threads 1
```

Architectures: `w32x16-g5`, `w16x8-g8`, `w8-g5`, `w16x8-g5`.

## 5. Run `external_full` (all 31 wide architectures)

```bash
python scripts/run_external.py --work external_ctr23 --mode external_full --device cpu --jobs 4 --threads 1
```

Shares `external_ctr23/runs/` with quick mode (completed fits are skipped).

## 6. Resume interrupted experiments

Re-run the same `run_external.py` command. Completed `runs/.../run.json` rows are cached. To retry recorded failures:

```bash
python scripts/run_external.py --work external_ctr23 --mode external_full --device cpu --jobs 4 --threads 1 --retry-failures
```

## 7. Parsimony evaluation (validation selection → test score)

```bash
# OpenML external (writes under external_ctr23/paper_runs/parsimony and scores missing test.json)
python scripts/evaluate_parsimony.py --work external_ctr23 --part external --space full \
  --outdir paper/runs/external_parsimony

# Optional: apply the same frozen policy to existing TALENT holdout checkpoints
python scripts/evaluate_parsimony.py --work primary --part holdout --space all18 \
  --outdir paper/runs/primary_parsimony
python scripts/evaluate_parsimony.py --work primary_wide --part holdout --space full \
  --outdir paper/runs/primary_wide_parsimony
```

After quick-only external sweeps you may use `--space quick`.

## 8. Statistical analyses (TALENT Non-Wide, TALENT Wide, OpenML External)

```bash
python scripts/analyze_parsimony.py \
  --primary primary \
  --primary-wide primary_wide \
  --external external_ctr23 \
  --outdir paper/analysis
```

## 9. Figures, tables, research report

```bash
python scripts/plot_parsimony.py --analysis paper/analysis --figures paper/figures
python scripts/report_parsimony.py --analysis paper/analysis --outdir paper
```

Outputs:

- `paper/analysis/*.csv`
- `paper/figures/*.{pdf,svg,png}`
- `paper/tables/*.{csv,tex}`
- `paper/RESEARCH_REPORT.md`

## Historical NN path (do not use for new external work)

```bash
# Kept only to reproduce prior selector artifacts inside an already-frozen TALENT study.
python -m kanstudy --work primary train-recommenders
python -m kanstudy --work primary evaluate --part holdout
```
