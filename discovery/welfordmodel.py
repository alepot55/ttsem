"""The variance program's worst first-order error in the rounding model, on perfect trees.

The IR program ``variance-welford`` (a block's mean and centred sum of squares, Chan's merge,
the output q / n) in the model of ``Discovery.Rounding``: every addition and product rounded as
x(1 + δ) with |δ| ≤ u, each δ free (the model rounds the two copies of x − μ and of R.μ − L.μ
separately, and the products of counts too). At first order the error is linear in the δ, so
the largest error the model allows is u·Σ|∂w/∂δ|, computed here by reverse mode in float64.

Against the first-order part of the bound the discovery loop proved for this program
(``results/t4/welford-loop2.json``, round 2, candidate 1), the ratio B₁ / worst says how far
the bound is from what the model can reach on a row: a lower face "some run reaches B₁ / 2"
holds on a row only if the ratio is at most 2 there. Writes ``results/t4/welford-model-ratio.json``.

    python -m discovery.welfordmodel
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent / "results" / "t4"
U = 2.0**-24
B1 = "6*(D+d+2)*u*W12avg + 2*d*(2*d+1)*(D+d+2)*u*Rng*Labs"


def _leaf(shape) -> torch.Tensor:
    return torch.zeros(shape, dtype=torch.float64, requires_grad=True)


def _pairwise(v: torch.Tensor, leaves: list) -> torch.Tensor:
    """The sum of the last axis along a balanced tree, every addition rounded."""
    while v.shape[-1] > 1:
        dl = _leaf(v[..., 0::2].shape)
        leaves.append(dl)
        v = (v[..., 0::2] + v[..., 1::2]) * (1 + dl)
    return v[..., 0]


def worst(x: np.ndarray, D: int) -> tuple[float, float]:
    """Exact variance and the largest first-order error of the program on row x, blocks of
    2^D summed along balanced trees, merged along the perfect tree over the blocks."""
    leaves: list = []
    A = torch.tensor(x.reshape(-1, 2**D), dtype=torch.float64)
    nb = A.shape[0]
    n_b = torch.full((nb,), float(2**D), dtype=torch.float64)

    def r(t: torch.Tensor) -> torch.Tensor:
        dl = _leaf(t.shape)
        leaves.append(dl)
        return t * (1 + dl)

    mu = r(_pairwise(A, leaves) / n_b)
    q1 = r(A - mu[:, None])
    q2 = r(A - mu[:, None])
    q = _pairwise(r(q1 * q2), leaves)
    n = n_b
    while mu.shape[0] > 1:
        Ln, Rn, Lmu, Rmu, Lq, Rq = n[0::2], n[1::2], mu[0::2], mu[1::2], q[0::2], q[1::2]
        nn = Ln + Rn
        r1 = r(Rmu - Lmu)
        r2 = r(Rn / nn)
        mu = r(Lmu + r(r1 * r2))
        r5, r6 = r(Rmu - Lmu), r(Rmu - Lmu)
        r8 = r(r(Ln * Rn) / nn)
        q = r(r(Lq + Rq) + r(r(r5 * r6) * r8))
        n = nn
    w = r(q / n)[0]
    w.backward()
    # the last merge's mean does not reach the output: its roundings have no gradient
    g = sum(float(dl.grad.abs().sum()) for dl in leaves if dl.grad is not None)
    return float(w.detach()), U * g


def rows(D: int, d: int, rng) -> dict[str, np.ndarray]:
    n, nb = 2 ** (D + d), 2**d
    c = 1000.0
    blocks = np.repeat(np.arange(nb), 2**D)
    return {
        "centred ±1": rng.choice([-1.0, 1.0], size=n),
        "level, alternate blocks": c + (blocks % 2).astype(float),
        "level, two halves": c + (blocks >= nb // 2).astype(float),
        "level, ramp of blocks": c + blocks / max(nb - 1, 1),
        "level, random elements": c + rng.integers(0, 2, size=n).astype(float),
    }


def table() -> dict:
    rng = np.random.default_rng(0)
    out = []
    for D in (4, 7):
        for d in (0, 1, 2, 3, 5):
            for name, x in rows(D, d, rng).items():
                var, wst = worst(x, D)
                ex = float(np.mean((x - x.mean()) ** 2))
                Rng, Labs = float(x.max() - x.min()), float(np.abs(x).max())
                b1 = 6 * (D + d + 2) * U * ex + 2 * d * (2 * d + 1) * (D + d + 2) * U * Rng * Labs
                out.append(
                    {
                        "D": D,
                        "d": d,
                        "n": 2 ** (D + d),
                        "row": name,
                        "variance": ex,
                        "variance_at_delta_0": var,
                        "Rng": Rng,
                        "Labs": Labs,
                        "B1_u": b1 / U,
                        "worst_first_order_u": wst / U,
                        "ratio": b1 / wst if wst > 0 else math.inf,
                    }
                )
    return {"B1": B1, "u": "2^-24", "rows": out}


if __name__ == "__main__":
    rec = table()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "welford-model-ratio.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    for r_ in rec["rows"]:
        print(
            r_["D"],
            r_["d"],
            f"{r_['row']:24s}",
            f"B1 {r_['B1_u']:12.1f}u",
            f"worst {r_['worst_first_order_u']:10.2f}u",
            f"ratio {r_['ratio']:8.2f}",
        )
