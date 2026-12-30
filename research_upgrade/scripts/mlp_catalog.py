#!/usr/bin/env python3
"""MLP architecture catalog for Phase F generalization (KAN → MLP).

Catalog designed for comparable parameter-count spread to the KAN WIDE31 /
QUICK sets. Development-only reference/portfolio selection must use TALENT
checkpoints once trained — never expand outcomes.

Architecture ID format: mlp-w{widths}-act{relu|gelu}
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research_upgrade" / "artifacts" / "mlp"

# ~24 MLP architectures spanning width/depth
MLP_CATALOG = [
    "mlp-w32-actrelu",
    "mlp-w64-actrelu",
    "mlp-w128-actrelu",
    "mlp-w256-actrelu",
    "mlp-w32x32-actrelu",
    "mlp-w64x32-actrelu",
    "mlp-w64x64-actrelu",
    "mlp-w128x64-actrelu",
    "mlp-w128x128-actrelu",
    "mlp-w256x128-actrelu",
    "mlp-w64x32x16-actrelu",
    "mlp-w128x64x32-actrelu",
    "mlp-w256x128x64-actrelu",
    "mlp-w32-actgelu",
    "mlp-w64-actgelu",
    "mlp-w128-actgelu",
    "mlp-w64x64-actgelu",
    "mlp-w128x64-actgelu",
    "mlp-w128x128-actgelu",
    "mlp-w64x32x16-actgelu",
    "mlp-w128x64x32-actgelu",
    "mlp-w256x128x64-actgelu",
]

# Provisional reference (largest mid-tier); will be re-selected on development only.
MLP_REFERENCE_PROVISIONAL = "mlp-w128x64-actrelu"
MLP_QUICK = (
    MLP_REFERENCE_PROVISIONAL,
    "mlp-w64x32-actrelu",
    "mlp-w32-actrelu",
    "mlp-w64x64-actrelu",  # compact-ish fixed candidate
)


def mlp_nparams(n_in: int, arch_id: str, n_out: int = 1) -> int:
    """Analytic dense MLP parameter count (bias included)."""
    body = arch_id.replace("mlp-", "")
    act = "relu"
    if "-act" in body:
        body, act = body.rsplit("-act", 1)
    widths = [int(x) for x in body.replace("w", "").split("x") if x]
    dims = [n_in] + widths + [n_out]
    total = 0
    for a, b in zip(dims, dims[1:]):
        total += a * b + b  # weight + bias
    return int(total)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    demo_in = 16
    rows = []
    for a in MLP_CATALOG:
        rows.append(dict(architecture_id=a, nparams_demo_in16=mlp_nparams(demo_in, a), family="mlp"))
    (OUT / "mlp_catalog.json").write_text(
        json.dumps(
            dict(
                catalog=MLP_CATALOG,
                quick=list(MLP_QUICK),
                reference_provisional=MLP_REFERENCE_PROVISIONAL,
                note="Reference/portfolio must be frozen from development-only fits before expand evaluation.",
                rows=rows,
            ),
            indent=2,
        )
        + "\n"
    )
    print(f"catalog={len(MLP_CATALOG)} quick={MLP_QUICK} demo_params={[mlp_nparams(16,a) for a in MLP_QUICK]}")


if __name__ == "__main__":
    main()
