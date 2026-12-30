# Which B-spline KAN should I train?

A reproducible, source-only study of architecture recommendation for unseen tabular regression datasets. The search space contains 18 width/grid combinations for one fixed cubic B-spline KAN. The source includes the acquisition, curation, training, meta-learning, evaluation and plotting pipelines. No experiment or test was run for this delivery. There are no pretrained weights, measured runtimes or benchmark scores in the ZIP.

## Architectural parsimony paper (active pipeline)

For the frozen three-fit parsimony study, OpenML-CTR23 external benchmark, analyses, and paper figures, use **[`PARSIMONY.md`](PARSIMONY.md)**. That path does not retrain historical NN recommenders and must not overwrite `primary/` or `primary_wide/`.

## Start on an M3 MacBook Air

Use a native arm64 Python 3.11 or 3.12 environment. The default CPU path uses no CUDA or Metal operations. The MPS path is optional and its operator coverage and speed for this implementation are unverified. Run from the extracted project directory.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

With a native Python 3.11 installation, replace `python3.12` by `python3.11`. If neither is installed, an arm64 build from python.org or Homebrew is suitable. The package can also be installed with `python -m pip install -e .`. Commands below use Python's module entry point so editable installation is optional. The file pins direct dependencies. For publication, record the resolved environment with `python -m pip freeze > environment.txt`.

**Fastest meaningful laptop check.** The following commands generate small fixtures, freeze the dataset split and fit exactly one candidate on CPU. The output row includes training and inference time, parameter count and grid diagnostics. This is a timing probe, not a trained recommender.

```bash
python -m kanstudy --work demo prepare-data --source synthetic
python -m kanstudy --work demo audit-data
python -m kanstudy --work demo run-kan-sweep --part development --limit 1 --device cpu
```

**End-to-end demo.** From either an empty or partially completed demo directory:

```bash
bash demo.sh demo cpu
```

The demo generates 12 small synthetic regression problems with distinct mechanisms. It evaluates all 18 configurations and two seeds for up to 12 epochs, nominally 432 fits. One invocation trains the selectors, evaluates locked tasks and creates the tables and figures. The smaller integration test uses five tasks and a one-epoch recipe. Demo weights are for checking the interface only.

**M3 capacity.** Start with one CPU worker and one thread. Use a separate directory for an MPS comparison and select `--device mps` from the first fit. The code errors on an unavailable device. It keeps training data on CPU, transfers batches of up to 256, scores validation in batches, and runs one worker per accelerator within a study. Large archives and preprocessing still use RAM and disk. Fit time varies with rows, encoded dimension, widths, early stopping and device. Use representative small, medium and large *development* datasets before estimating total time. The nominal primary study takes 36 fits per admitted dataset. For 100 tasks this is 3,600 fits; illustrative arithmetic at 1 or 5 minutes per fit yields 60 or 300 serial hours, excluding overhead. These are scenarios. No M3 runtime, memory requirement or full-study throughput was measured. For concurrency on CPU use `--jobs N --threads 1`. GPU timing synchronizes the backend before stopping the timer. File locking currently targets macOS and Linux.

## Primary data and provenance

1. Obtain the **January 2025 corrected basic TALENT collection** via the maintainers' dataset link. Choose the basic 300-task archive or the corresponding subtree. The project keeps the archive out of the source distribution. [TALENT release notes](https://github.com/LAMDA-Tabular/TALENT) · [Maintainers' download folder](https://drive.google.com/drive/folders/1j1zt3zQIo8dO6vkO-K-WE6pSrl71bf0z)
2. Use the archive's actual local path, source URL and release identifier. The example uses the maintainers' release month; retain any finer version metadata available. Capture an independent SHA-256 if the source provides one and pass it with `--sha256`. Otherwise the importer computes and records the received hash as a local content pin. The corrected archive bytes and their checksum could not be independently verified for this distribution.
3. Optionally add OpenML-CTR23 **before** the audit. It uses suite 353, task-provided repeat 0/fold 0/sample 0, and a deterministic 20% validation split from the outer training rows. Review the per-task acquisition ledger for failed downloads and rerun that command to retry. Completed tasks are cached. Its suite membership, data versions, splits, available checksums and IDs are written as manifests. The nominal suite has 35 tasks. [Suite](https://www.openml.org/s/353) · [OpenML benchmark API](https://docs.openml.org/benchmark/)

```bash
python -m kanstudy --work primary prepare-data --source talent \
  --archive /path/to/corrected-basic.zip --release TALENT-basic-2025-01 \
  --url 'https://drive.google.com/drive/folders/1j1zt3zQIo8dO6vkO-K-WE6pSrl71bf0z'

# If the archive also contains a large/extended collection, add --basic-root PATH_INSIDE_ZIP.
python -m kanstudy --work primary prepare-data --source ctr23
python -m kanstudy --work primary audit-data
```

**Hugging Face alternative.** `prepare-data --source talent --hf` uses immutable revision `7bd276bcb7f6b4c0998025855528bd76bd88f13d`, file `benchmark_dataset.zip`, published SHA-256 `9de7e892fa887b17cd83e51d1e57809ce73a614f9fa4c758274a2dcc57fb43a1`. The loader checks the digest and inspects all info files before admitting the source. It stops with a saved inventory if the basic 120 binary / 80 multiclass / 100 regression composition differs. Matching counts are a sanity check; also verify the task roster and source lineage. Source labels and other-model learning curves never serve as KAN outcomes. [File metadata](https://huggingface.co/datasets/LAMDA-Tabular/TALENT/blob/main/benchmark_dataset.zip)

**Curation.** Inspect `data_manifest.csv`, `overlap.csv`, source inventory, original metadata and the upstream task pages. Copy `review-template.csv` to `review.csv`. For each eligible real task record `admit` or `exclude`, a reason and a canonical `source_group` for the underlying data source. Fill unknown target names and original OpenML **data** IDs when recoverable. Record evidence or a URL in the reason. Check target derivation, temporal/grouped sampling, aliases, transformations, twins and source licenses. The automated checks cover target copies, IDs, normalized names, row fingerprints, shared rows and size/schema collisions. Those checks cannot establish independence by themselves. Relatives must share a source group. A possible primary/external overlap is conservatively excluded from external evaluation, including matches to excluded primary tasks. Resolve within-source candidates with common provenance groups or exclusions. The optional debugging suite 336 is outside the primary and external pipelines.

```bash
cp primary/review-template.csv primary/review.csv
# Edit primary/review.csv with your source audit.
python -m kanstudy --work primary audit-data --review primary/review.csv
```

TALENT split folders contain `info.json`, `y_{train,val,test}.npy`, and one or both feature families `N_{train,val,test}.npy` and `C_{train,val,test}.npy`. Rows keep their official partition. Continuous single targets require at least 200 train and 50 validation rows, finite responses, at least three distinct train values, and train SD above 1e-10. Manually exclude discrete target problems that pass the automatic check. The dense dimension cap is 256. The audit checks test structure and source byte hashes, without using test values in transformations, fitting or selection. Invalid test responses are surfaced only at final evaluation.

Numerical preprocessing uses training medians, 1st/99th percentiles and clipping into [-1,1]. Constant columns become zero. Categorical columns use the 20 most common train tokens and one other category. Missing values use their own token if retained in the training vocabulary. Validation and test always reuse the encoder. Schema and numeric column order must match the source training split.

## Run the study

```bash
python -m kanstudy --work primary run-kan-sweep --part development --device cpu
python -m kanstudy --work primary build-meta-table
python -m kanstudy --work primary train-recommenders
python -m kanstudy --work primary run-kan-sweep --part holdout --device cpu
python -m kanstudy --work primary evaluate --part holdout

# If independently admitted CTR23 tasks are present:
python -m kanstudy --work primary run-kan-sweep --part external --device cpu
python -m kanstudy --work primary evaluate --part external
```

The same command resumes interrupted fits. Completed fits retain their best checkpoint. Explicitly retry recorded errors with `--retry-failures` before freezing the relevant stage. Run keys include task, architecture and seed. Per-fit advisory locks and atomic result/checkpoint writes avoid double counting concurrent jobs. Failures are recorded separately from scores. A hard-killed process can leave a `running` row; the next invocation reacquires the OS lock and retries. CPU and accelerator results use separate study directories. Simultaneous independent studies on the same GPU share physical memory; schedule those separately.

**Protocol.** Adjust a copy of `kanstudy/configs/primary.json` before `prepare-data --config PATH`. Use a fresh directory for a changed recipe. The primary space has hidden widths [8], [16], [32], [16,8], [32,16], [32,32] crossed with grids 3, 5 and 8. Cubic order, SiLU base branch, shared preprocessing, AdamW (lr 0.001, decay 0.01), batch 256, max 100 epochs and patience 15 are fixed. Seeds 17 and 43 repeat initialization and ordering. Training minimizes squared error on train-standardized targets. A validation-best checkpoint supplies all metrics, with RMSE and MAE in original units and NRMSE divided by training-target SD. Timeout in seconds is configurable before the sweep, with 0 meaning unlimited; the check occurs at batch boundaries. Exact bitwise agreement across different PyTorch builds and devices is unverified.

**Implementation identity.** This project contains an independent PyTorch implementation of a uniform cardinal cubic B-spline KAN. Every edge learns a SiLU coefficient and G+3 spline coefficients; adjacent layer sizes a,b contribute a×b×(G+4) parameters. Matrix products aggregate edge outputs. There are no bias terms, standalone spline scalers, symbolic operations, adaptive grids or auxiliary activation penalties. The spline coefficients use a normal initialization. This differs from upstream efficient-kan initialization, optional spline scalers, grid updates and its weight-level regularization approximation. All candidates use only this version. Source SHA-256 and per-run hashes pin the included implementation; no mutable Git dependency is required. Hidden grid excursions are logged by layer on up to 4,096 training rows at the best checkpoint. Out-of-grid fractions use the nominal [-1,1] range; the padded cubic support extends farther. [Upstream implementation](https://github.com/Blealtan/efficient-kan/blob/master/src/efficient_kan/kan.py)

**Meta-learning.** The split is selected before KAN labels from 512 seeded candidate group partitions, balancing training size, raw dimension and categorical fraction; the closest roughly 80/20 split is frozen. Grouped CV fits all scalers inside each development fold. Targets are log seed-mean validation NRMSE. Only complete development matrices enter training, so each included dataset contributes exactly 18 rows. The neural grid compares two 2-layer MLP settings. Competitors include ridge with explicit task×architecture interactions, extra trees, nearest dataset, default by mean development rank with a parameter-count tie break, random search with 128 frozen draws, and a greedy development-only portfolio of three. Ridge and trees compete by grouped-CV top-1 regret. A second neural model uses counts/fractions/missingness only. Rich inputs add numeric variance/skew/outlier summaries, target moments and a missing-numerics flag. Dataset IDs, source, validation outcomes and test outcomes are absent from predictor inputs.

**What “best” means.** For a new task the recommender returns the predicted lowest-error configurations. Each replicated deployment gets one or three fits at one seed. A top-three policy picks its winner on that task's validation split, separately for each seed. The two seeds are replicates, not an ensemble and not six fits available to one deployment. Random uses the same budget. The retrospective oracle is the lowest observed validation NRMSE across the 18 candidates at that seed. The empirical winners file separately reports the best seed-mean architecture, runner-up gap and seed agreement. Validation reuse for checkpointing and the oracle can exaggerate apparent headroom. The selected-checkpoint test comparison is the independent endpoint. No test ranking is used to claim an optimum.

## Use your own task

```bash
python -m kanstudy --work primary recommend --dataset-path /path/to/task --budget 3
```

Supply a TALENT-format task directory with `y_train.npy` and matching `N_train.npy` and/or `C_train.npy`. This command needs only training data and a frozen selector trained in the specified work directory. Its JSON lists full dimensions, grid size, parameter count, predicted validation NRMSE, descriptive development-CV error and a command for each candidate. Run the returned `fit-new` commands on the same task with its separate validation split, and select the lowest observed validation NRMSE. Preserve a final untouched test split for reporting. One generated command has this form:

```bash
python -m kanstudy --work primary fit-new --dataset-path /path/to/task --arch w16x8-g5 --device cpu
```

That architecture ID illustrates command syntax. It is not a recommendation from measured data.

## Outputs

| File in the study directory | Contents |
|---|---|
| `sources/`, `data_manifest.csv`, `overlap.csv` | Actual inventory, checksums, task lineage, dimensions, exclusions and matching evidence |
| `meta_split.json`, `protocol.json`, `backend.json` | Frozen dataset names/groups, settings, code and hardware/runtime metadata |
| `prepared/<task>/prep.json` | Train-fitted encoder, target scaling, descriptors and hashes |
| `runs/<task>/<architecture>/<seed>/` | Status, cost, epochs, grid profile and validation-best weights |
| `kan_runs.parquet`, `kan_runs.csv` | One row per attempted task/architecture/seed; test fields appear for scored selected checkpoints |
| `candidate_means.csv`, `coverage.csv` | Seed means/SD, expected and successful counts |
| `development_cv.csv`, `selectors.joblib`, `frozen.json` | CV candidates, fitted policies, fold membership, default and portfolio |
| `holdout_selections.csv`, `holdout_outcomes.csv` | All offered candidates, chosen winners and random draws; freeze precedes test scoring |
| `holdout_empirical_winners.csv` | Empirical best by validation across both seeds, with gap and agreement |
| `holdout_per_dataset.csv`, `holdout_summary.csv`, `holdout_paired.csv` | Equal-task metrics and 95% bootstrap intervals, including budget-matched paired differences |
| `holdout_availability.csv`, `holdout_test_failures.csv` | Incomplete task/architecture coverage, policy offer success and test-data failures |
| `holdout_regret.png`, `holdout_cost.png` | Validation regret and held-task test error versus measured cost |

External evaluation uses a separate `external_` prefix. Seeds and random draws are averaged inside each task before the 4,000-resample dataset bootstrap. Cost fields distinguish training, feature computation, selector inference and prediction latency. Training time includes validation during early stopping. Feature time includes encoder fitting and descriptor computation, excludes disk I/O, and conservatively charges the same extraction path to the counts-only ablation. Oracle has no post-selection test score. Random repetitions can collectively select most or all architectures; all identities are frozen first, and each unique checkpoint is scored on test once and cached.

The headline comparison uses only complete matrices to keep the 18-way oracle and method denominators comparable. This can favor easy datasets if failures correlate with difficulty. Use the failure and availability ledgers alongside every summary. A test failure also reduces the test-score denominator. Intervals based on very few datasets are descriptive; related groups still present within holdout may warrant group-cluster sensitivity analysis. The runtime cannot automate upstream lineage review or establish that a zero-shot ranking transfers outside this corpus.

See `RESEARCH.md` for prior work, publication potential and the decision rule for interpreting results. Never load a third party's selector joblib checkpoint into this workflow.
