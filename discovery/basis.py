"""The fixed basis of data functionals: the same for every program, fixed before any run.

A bound B is a sum of products of nonnegative numbers, the rounding constants (u, ue, ul, η, ηe),
the depths (D, d, and for a policy τ and the right depth ρ) and the functionals of the data
below (the grammar of :mod:`discovery.bound`). Since the plan of 28 Nov 2026 (the review of PR 13
by the person who set the task) no functional is chosen by hand for one program: a statement may
use the functionals of this list that `bound.EXTRA` gives its problem: n, R and M to every problem;
G and ln n to the softmax and the policy; G of the scores, S and V to the attention; S2 and Q to
the variance.

=========  ============================================  ======================================
atom       meaning                                       origin
=========  ============================================  ======================================
n          the number of elements of a row               the first sessions
R          max − min of the row (``hi − lo``)            the first sessions
M          max |x| over the row (``max |lo| |hi|``)      the first sessions
G          Σ p_i (max − x_i), p = softmax(x): the        the conjecture of the plan of 28 Nov
           softmax-weighted distance to the maximum      2026, given from outside (not the model)
lnn        ln n                                          the same plan (the corollary G ≤ ln n)
S2, Q      a variance row's variance and mean square     the variance sessions; declared, kept
S, V       the attention's Σ p|v| and the bound on |v|   the attention sessions; declared, kept
=========  ============================================  ======================================

G = H(p) − (log Z − max) ≤ H(p) ≤ ln n, with Z = Σ exp x_i and H the entropy of p.
"""

from __future__ import annotations

import math

import numpy as np

LOGIT_ATOMS = ("n", "R", "M", "G", "lnn")

# the Lean definitions a statement needs for an atom, beyond the statement's own binders
LEAN_DEFS = {
    "G": """/-- The softmax-weighted distance to the maximum, `Σ p_i (max − x_i)`,
`p = softmax x` (the fixed basis, `discovery/basis.py`). -/
noncomputable def gapG (X : List ℝ) : ℝ :=
  (X.map fun x => Real.exp x * (lmax X - x)).sum / (X.map Real.exp).sum
""",
}


def gap(x) -> float:
    """G of a row: Σ p_i (max − x_i), p = softmax(x), in float64 with a shifted exponent."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    m = float(x.max())
    w = np.exp(x - m)
    return float(math.fsum((w * (m - x)).tolist()) / math.fsum(w.tolist()))


def logit_atoms(x) -> dict[str, float]:
    """The values of G and ln n on a row (n, R and M are computed where the runs are measured)."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    return {"G": gap(x), "lnn": math.log(x.size)}
