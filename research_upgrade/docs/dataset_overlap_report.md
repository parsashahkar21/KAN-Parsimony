# Dataset Overlap Report (upgrade)

## Historical CTR23 vs TALENT (Priority 1)

See `artifacts/overlap/` (automated + targeted deep audits). After merge with historical verified overlaps, **confirmatory_clean_v2 = CTR23-13**.

## External expand (Priority 2, pre-outcome)

### Acquisition
- Suites 455, 269, 297, 335 → 106 unique tasks
- Downloaded OK: **86** (Amendment A4 skipped oversized tables)
- First admit: **39/86**
- Pre-outcome refine A5: **33** kept

### Verified contaminants removed in A5
| Expand task | Finding |
|---|---|
| `superconduct` (oml_361088) | Exact target multiset match vs `ctr23-361242` |
| `california` (oml_361089) | Identical split sizes vs `ctr23-361255` (transform variant) |
| `wine_quality` | Partial sketch overlap with TALENT Wine_Quality_* |
| `house_sales`, `Bike_Sharing_Demand`, `boston` | Related-family / legacy-duplicate risk |

### Frozen membership
- **n = 33**
- `membership_sha256 = d5177dfe226f60cb41cd411c20b15f4335645f57a76f66e89957ae01bfa0d139`
- Files: `external_expand/meta_split.json`, `artifacts/overlap/expand_admission_summary.json`, `expand_refine_evidence.json`

Absence of detected overlap does **not** prove absolute independence.
