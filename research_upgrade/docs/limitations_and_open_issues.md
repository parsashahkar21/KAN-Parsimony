# Limitations and open issues (post-manuscript revision)

## Confirmed limitations (still binding)

- TALENT-18 holdout inspection remains retrospective; family flags are not record-verified for all tasks.
- Single supplied splits; validation reused for early stopping and architecture selection.
- CTR23 cohorts are nested (26→15→14→13); not independent replications.
- On expand-33, only four architectures are trained (reference, portfolio members, compact fixed): **no** full 31-arch catalog or exhaustive headroom on that cohort.
- **expand-core50k** is a nested size subset of expand-33, not an independent replication.
- Advantage over random eligible pairs on CTR23-13 remains imprecise (two-seed CI includes zero).
- Replay timings are not measured sequential deployment latency.
- Parameter count is not measured memory or inference cost.
- MLP replication, pruning, multi-split robustness, and measured latency: **not completed**.

## Addressed by the research upgrade (reported in revised manuscript)

- Five-seed replication on CTR23-13 (three-architecture protocol) and expand-33 confirmatory cohort (33 tasks, frozen membership hash).
- Overlap audit confirming CTR23-13 clean set; expand admission before outcomes.
- Strong baseline replay, 10k bootstrap CIs, NI rates, compression coverage on confirmatory cohorts.
- Residual-based one-SE on CTR23 (two seeds): exploratory null/small gain.
- Risk-aware portfolio: development-only search; exploratory core50k contrast (no saving win).

## Open issues (optional future work, not in this revision)

- MLP training against frozen KAN portfolio protocol.
- Multi-split or cross-validation for selection (would change the experimental design).
- Measured wall-clock and memory at deployment.
- Automated regression tests for overlap/parsimony pipelines (partial scripts only).

## Scientific integrity notes

- Do not treat nested CTR23 or expand-core50k as independent replications.
- Do not claim portfolio dominance over compact fixed on CTR23 for mean saving.
- Report NI rate, coverage, and fallback alongside mean saving.
- Immutable original manuscript: `immutable_snapshots/original_cpal_20261213T133743Z/`.