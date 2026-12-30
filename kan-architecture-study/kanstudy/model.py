"""Fixed uniform cubic cardinal splines and a SiLU base branch on every edge."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .common import parse_arch


class SplineLayer(nn.Module):
    def __init__(self, nin, nout, grid):
        super().__init__()
        self.grid = grid
        self.register_buffer('centres', torch.arange(-1, grid + 2, dtype=torch.float32) * 2 / grid - 1)
        self.base = nn.Parameter(torch.empty(nout, nin))
        self.coeff = nn.Parameter(torch.empty(nout, nin * (grid + 3)))
        nn.init.uniform_(self.base, -1 / math.sqrt(nin), 1 / math.sqrt(nin))
        nn.init.normal_(self.coeff, std=0.1 / math.sqrt(nin))

    def basis(self, x):
        u = ((x.unsqueeze(-1) - self.centres) * (self.grid / 2)).abs()
        # Positive-part cardinal cubic in a compact, stable piecewise form.
        inner = (4 - 6 * u.clamp(max=1).square() + 3 * u.clamp(max=1).pow(3)) / 6
        outer = (2 - u).clamp(min=0, max=1).pow(3) / 6
        return torch.where(u < 1, inner, outer)

    def forward(self, x):
        return F.linear(F.silu(x), self.base) + F.linear(self.basis(x).flatten(1), self.coeff)


class KAN(nn.Module):
    def __init__(self, nin, aid):
        super().__init__()
        widths, grid = parse_arch(aid)
        dims = [nin, *widths, 1]
        self.layers = nn.ModuleList((SplineLayer(a, b, grid) for a, b in zip(dims, dims[1:])))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x.squeeze(-1)

    @torch.no_grad()
    def grid_stats(self, inputs, batch=256):
        counts = [[0, 0, float('inf'), float('-inf')] for _ in self.layers[1:]]
        for x in inputs.split(batch):
            for i, layer in enumerate(self.layers):
                if i:
                    row = counts[i - 1]
                    row[0] += int((x.abs() > 1).sum())
                    row[1] += x.numel()
                    row[2] = min(row[2], float(x.min()))
                    row[3] = max(row[3], float(x.max()))
                x = layer(x)
        return [dict(fraction=n / d, minimum=lo, maximum=hi) for n, d, lo, hi in counts]
