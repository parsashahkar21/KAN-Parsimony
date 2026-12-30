# Computational Cost Report (inventory)

## Existing reusable fits (status=ok)

| Corpus | OK runs | Seeds present | Mean train s | Total CPU-h (recorded) |
|---|---:|---|---:|---:|
| `primary_wide` (31 arch × 88 tasks) | 5456 | 17, 43 | 8.90 | 13.49 |
| `external_ctr23` (31 arch × 26 tasks) | 1612 | 17, 43 | 17.37 | 7.78 |
| `primary` (18 arch space) | 3168 | 17, 43 | — | — |

Original portfolio / baselines on these cells can be **replayed without retraining**.

## Estimated new training (not yet executed)

| Expansion | Approx. new fits | Rough CPU-h @ historical means |
|---|---:|---:|
| +seeds {71,101,137} on TALENT 88 × 31 | 8184 | ~20.2 |
| +seeds {71,101,137} on CTR23-26 × 31 | 2418 | ~11.7 |
| **Subtotal existing corpora → 5 seeds** | **10602** | **~32** |
| +30 new external datasets × 31 × 5 seeds | 4650 | highly-dependent (often > CTR mean) |
| MLP catalog ~31 × same data × 5 seeds | same order | separate family tuning cost |

## Priority recommendation

1. Finish Priority-1 analysis on existing checkpoints (done for overlap, strong baselines, NI).  
2. Before spending ~10k fits, freeze a **≥30-family external cohort** from new sources; otherwise seed expansion mainly re-estimates the same contaminated/small transfer set.  
3. Prefer 5 seeds on a large clean external cohort over 10 seeds on CTR23-13 alone.
