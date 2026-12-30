# Reproducibility

This directory contains manuscript analysis data, supplementary CSV files and figures from the revised five-seed research version. The code release does not distribute the full manuscript PDF or main manuscript LaTeX document. For release-specific verification, regeneration and training instructions, see [the repository reproducibility guide](../REPRODUCIBILITY.md).

From the repository root:
```bash
python tools/verify_saved_results.py
python research_upgrade/scripts/generate_manuscript_artifacts.py
```
