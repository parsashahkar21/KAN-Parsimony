# CPAL 2027 manuscript revision changelog

**A4 / Appendix C transparency:** Verified OpenML metadata and on-disk splits; corrected Appendix C to document that the 150k gate is bypassed for cached downloads and that four expand-33 members (361086, 361103, 361104, 363389) exceed the cap because they were fetched in \texttt{expand\_download\_v2} before A4 blocked fresh downloads---not because $n_{\mathrm{train}}$ may exceed total instance counts. Cohort and results unchanged.

**Minimal consistency pass:** Section 5.3 portfolio $14/26$ vs compact $15/26$ successful compression; tolerance sweep holds $Q^\star$ fixed without re-optimization; formal NI appendix pointer fixed (Appendix C / \texttt{tab:formal\_ni}); supplementary adds \texttt{noninferiority\_results.csv} and \texttt{expand\_download\_skipped.csv}.

**Final editorial pass:** main body is **8 pages** (CPAL limit 9, excluding references and appendices). Compact-fixed saving on expand-33 corrected (57.5\% vs 67.4\%). Five-seed tables include $T$, paired $\Delta T$, coverage, successful compression, fallback, and empirical margin rates; formal NI is a separate appendix table. Expand-33 manifest, residual 1-SE, best-relative 2\%, and risk-aware (`w16-g8` extra architecture on core50k only) are in Appendix C. Two-seed vs five-seed labels are explicit. Figure 2 colors match Figure 1 (min-val blue, 2\% orange).

---

# Prior revision changelog

**Baseline (immutable):** `immutable_snapshots/original_cpal_20261213T133743Z/`  
**Revised source:** `CPAL-2027-template/cpal_2027.tex`  
**Compiled PDF:** `CPAL-2027-template/cpal_2027.pdf` (2025-12-13 revision build)

## Narrative and structure

- Title, section order, notation, propositions, and core methodology unchanged.
- Scientific story preserved: selection rule vs. portfolio transfer; empirical strength increased via audited cohorts, five-seed replication, and expand-33 confirmatory evidence.

## Text updates

| Section | Change |
|---------|--------|
| Abstract | Two-seed CTR23-13 retained; added five-seed CTR23-13 and expand-33 paired gains, CIs, and reliability framing. |
| Introduction | Confirmatory upgrade scope; expand-33; clarified full-catalog claims limited to TALENT/CTR23. |
| Experimental protocol | Overlap audit cross-ref; expand-33 / expand-core50k definitions; five-seed training scope; no full-catalog expand claims. |
| Results | New §Confirmatory expansion cohort; Table `tab:confirmatory_upgrade`; Figures `fig_upgrade_saving`, `fig_upgrade_delta`; five-seed CTR23-13 contrast linked to historical two-seed table. |
| Discussion / Conclusion / Limitations | Expand-33 alignment; five-seed NI softening; expand training limits; exploratory residual 1-SE and risk-aware relegated to appendix. |
| Appendix | New `app:upgrade_confirmatory` (protocol, membership hash, core50k sensitivity, residual 1-SE, risk-aware); bootstrap note updated for 10k resamples. |

## Numbers (verified against CSV artifacts)

| Claim | Source |
|-------|--------|
| CTR23-13 five-seed tol S 42.5%, min-val 25.4%, paired +17.1 pp [5.1, 31.8] | `research_upgrade/artifacts/stats/five_seed_summary_seeds_5.csv` |
| Expand-33 tol S 67.4% [59.3, 74.9], paired +32.6 pp [25.3, 39.9], NI 89.7%, coverage 94.5% | `expand_confirmatory_summary.csv` |
| Expand-core50k tol S 69.2%, paired +35.5 pp [27.4, 43.3] (nested sensitivity) | `expand_core50k_summary.csv` |
| Residual 1-SE vs tol on CTR23 (2 seeds): +2.9 pp [-5.3, 14.0] | `residual_one_se_summary.json` |
| Risk λ=1 vs Q* on core50k: ΔS −1.6 pp [-4.7, +1.5] | `expand_core50k_risk_aware_report.json` |
| Historical two-seed tables/figures | Unchanged pipeline outputs in `analysis_revision/` |

LaTeX macros: `analysis_revision/latex_fragments/upgrade_numbers.tex` (auto-generated).

## Figures and tables

- **New:** `figures/fig_upgrade_saving_compare.pdf`, `figures/fig_upgrade_paired_delta.pdf`
- **New:** `analysis_revision/latex_fragments/tab_expand_confirmatory.tex`
- **Regenerated via** `research_upgrade/scripts/generate_manuscript_artifacts.py`

## Not claimed in this revision

- Full 31-arch catalog or exhaustive headroom on expand-33.
- expand-core50k as independent replication of expand-33.
- MLP training, multi-split robustness, or measured deployment latency.
- Dominance of risk-aware or residual 1-SE selectors (exploratory only).

## Reproducibility

```bash
python3 -m venv .venv_manuscript && .venv_manuscript/bin/pip install matplotlib pandas
.venv_manuscript/bin/python research_upgrade/scripts/generate_manuscript_artifacts.py
cd CPAL-2027-template && latexmk -pdf cpal_2027.tex
```