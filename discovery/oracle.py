# ruff: noqa: E501
"""The exact first-order oracle of the rounding model (the oracle plan of 29 Nov, evening; T1).

In ``Discovery.Rounding`` every rounded operation returns its exact result times (1 + δ_k), with
|δ_k| ≤ u for + − × /, ue for exp and ul for log; the absolute errors η, ηe of subnormal results are
left out here (they are not first order in the units). For a fixed input, blocking and merge tree,
and a fixed evaluation order inside the blocks (``inner``: the Lean ``fsum`` admits any tree of
depth at most D) and, for the kernel, a fixed rescale schedule, the quantity a statement bounds is,
at first order, linear in the δ:

    Q(δ) − Q(0) = Σ_k s_k·δ_k + O(δ²),

so the largest first-order error of that evaluation is exact and computable, Σ_k |s_k|·unit_k: no
search, no noise; the model's largest is the maximum over those choices (``dp_max`` takes it over
merge trees). The s_k are taken by reverse mode in float64 (torch). Grouped by unit the oracle is
u·S_u + ue·S_ue + ul·S_ul (for the kernel ueE, ueP and ueR: the hardware's exp2, the polynomial's,
the rescale's; ``kfold.KFold`` has one ueE for every position, so with ueP ≠ ueE the kernel's oracle
is that of a finer model, which KFold covers with ueE = max(ueE, ueP)), each S a sum of |s_k|: a
functional of the input and the trees, dimensionless for the logs (the softmax, the fold, the
kernel), with the dimension of v for the attention and of x² for the variance. The validation
evaluates the same model in mpmath with δ_k = unit_k·sign(s_k): the error it reaches must equal
the oracle up to second order.

The quantities are the statements': for the softmax the log of the normalizer the final state
encodes, read exactly (the logits and their maximum exact); for the attention its output, the final
division rounded; for the variance its output, the division rounded. The models are those of the
Lean statements: the IR read as ``fp_export`` reads it (one rounding per + − × / exp log, a count
exact, max and min exact, a block's sum along a tree), and the hand-written models: N3's fold
(``fa4.py``), the kernel read from FlashAttention-4's source (``kfold.py``), the attention with one
exp per key shared by both sums (``discover.py``).

    python -m discovery.oracle --validate      # results/o1/validation.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from collections.abc import Callable, Iterator
from pathlib import Path

import mpmath
import numpy as np
import torch

from discovery import fp_export, fptable, ir

OUT = Path(__file__).resolve().parent / "results" / "o1"
UNIT_NAMES = ("u", "ue", "ul", "ueE", "ueP", "ueR")

# --------------------------------------------------------------------------- merge trees

Tree = int | tuple  # a block index, or (left, right)


def left_tree(nb: int) -> Tree:
    t: Tree = 0
    for b in range(1, nb):
        t = (t, b)
    return t


def right_tree(nb: int) -> Tree:
    t: Tree = nb - 1
    for b in range(nb - 2, -1, -1):
        t = (b, t)
    return t


def balanced_tree(nb: int, lo: int = 0) -> Tree:
    """fsem's ``balanced``: the split at (lo + hi + 1) // 2."""

    def go(a: int, b: int) -> Tree:
        if b - a == 1:
            return a
        k = (a + b + 1) // 2
        return (go(a, k), go(k, b))

    return go(lo, lo + nb)


def random_tree(nb: int, rng: np.random.Generator) -> Tree:
    def go(a: int, b: int) -> Tree:
        if b - a == 1:
            return a
        k = int(rng.integers(a + 1, b))
        return (go(a, k), go(k, b))

    return go(0, nb)


def all_trees(a: int, b: int) -> Iterator[Tree]:
    """Every binary tree over the blocks a .. b−1 in order (Catalan many)."""
    if b - a == 1:
        yield a
        return
    for k in range(a + 1, b):
        for left in all_trees(a, k):
            for right in all_trees(k, b):
                yield (left, right)


def leaf_depths(t: Tree, depth: int = 0) -> dict[int, int]:
    if isinstance(t, int):
        return {t: depth}
    return {**leaf_depths(t[0], depth + 1), **leaf_depths(t[1], depth + 1)}


def tree_depth(t: Tree) -> int:
    return 0 if isinstance(t, int) else 1 + max(tree_depth(t[0]), tree_depth(t[1]))


def tree_text(t: Tree) -> str:
    return str(t) if isinstance(t, int) else f"({tree_text(t[0])} {tree_text(t[1])})"


# --------------------------------------------------------------------------- arithmetic


class TorchArith:
    """float64 tensors; every rounded operation multiplies by (1 + δ) with a fresh leaf δ = 0."""

    def __init__(self) -> None:
        self.leaves: list[tuple[torch.Tensor, str, str]] = []

    def const(self, v) -> torch.Tensor:
        return torch.as_tensor(np.asarray(v, dtype=np.float64))

    def rnd(self, x: torch.Tensor, unit: str, tag: str = "") -> torch.Tensor:
        d = torch.zeros(x.shape, dtype=torch.float64, requires_grad=True)
        self.leaves.append((d, unit, tag))
        return x * (1 + d)

    exp = staticmethod(torch.exp)
    log = staticmethod(torch.log)
    sqrt = staticmethod(torch.sqrt)
    abs = staticmethod(torch.abs)

    def maximum(self, a, b):
        return torch.maximum(torch.as_tensor(a), torch.as_tensor(b))

    def minimum(self, a, b):
        return torch.minimum(torch.as_tensor(a), torch.as_tensor(b))

    def gt(self, a, b):
        return torch.as_tensor(a).detach() > torch.as_tensor(b).detach()

    def where(self, c, a, b):
        return torch.where(c, torch.as_tensor(a), torch.as_tensor(b))

    def rmax(self, x):
        return x.max()

    def rmin(self, x):
        return x.min()

    def cat(self, xs):
        return torch.cat([x.reshape(-1) for x in xs])

    def size(self, x) -> int:
        return int(x.shape[0])

    def full(self, x, n: int):
        return x.reshape(()).expand(n) if x.ndim == 0 else x

    def value(self, x) -> float:
        return float(torch.as_tensor(x).detach())


class MpArith:
    """mpmath values (vectors as numpy object arrays); the δ of the k-th rounding is taken from
    ``deltas`` in order (none: the exact evaluation)."""

    def __init__(self, deltas: list | None = None, prec: int = 220) -> None:
        mpmath.mp.prec = prec
        self.deltas = deltas
        self.i = 0

    @staticmethod
    def _ap(f: Callable, x):
        return np.vectorize(f, otypes=[object])(x) if isinstance(x, np.ndarray) else f(x)

    def const(self, v):
        a = np.asarray(v, dtype=np.float64)
        if a.ndim == 0:
            return mpmath.mpf(float(a))
        return np.array([mpmath.mpf(float(t)) for t in a.reshape(-1)], dtype=object).reshape(
            a.shape
        )

    def rnd(self, x, unit: str, tag: str = ""):
        if self.deltas is None:
            return x
        d = self.deltas[self.i]
        self.i += 1
        return x * (1 + d)

    def exp(self, x):
        return self._ap(mpmath.exp, x)

    def log(self, x):
        return self._ap(mpmath.log, x)

    def sqrt(self, x):
        return self._ap(mpmath.sqrt, x)

    def abs(self, x):
        return self._ap(abs, x)

    def maximum(self, a, b):
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return np.vectorize(lambda p, q: p if p >= q else q, otypes=[object])(a, b)
        return a if a >= b else b

    def minimum(self, a, b):
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return np.vectorize(lambda p, q: p if p <= q else q, otypes=[object])(a, b)
        return a if a <= b else b

    def gt(self, a, b):
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return np.vectorize(lambda p, q: bool(p > q), otypes=[bool])(a, b)
        return bool(a > b)

    def where(self, c, a, b):
        if isinstance(c, np.ndarray):
            return np.where(c, a, b)
        return a if c else b

    def rmax(self, x):
        return max(x.tolist())

    def rmin(self, x):
        return min(x.tolist())

    def cat(self, xs):
        return np.concatenate([np.asarray(x, dtype=object).reshape(-1) for x in xs])

    def size(self, x) -> int:
        return int(len(x))

    def full(self, x, n: int):
        return x if isinstance(x, np.ndarray) else np.array([x] * n, dtype=object)

    def value(self, x) -> float:
        return float(x)


# --------------------------------------------------------------------------- the IR, rounded as fp_export reads it


def tree_sum(A, a, inner: str = "pairwise", unit: str = "u"):
    """A block's sum along fsem's tree (pairwise: adjacent pairs level by level, an odd one passes
    through; sequential: left to right), every addition rounded."""
    n = A.size(a)
    if n == 1:
        return a[0]
    if inner == "sequential":
        acc = a[0]
        for i in range(1, n):
            acc = A.rnd(acc + a[i], unit, "add")
        return acc
    while A.size(a) > 1:
        m = A.size(a)
        h = m // 2
        s = A.rnd(a[0 : 2 * h : 2] + a[1 : 2 * h : 2], unit, "add")
        a = A.cat([s, a[2 * h :]]) if m % 2 else s
    return a[0]


def additions_on_path(b: int, inner: str = "pairwise") -> list[int]:
    """a_i: the number of rounded additions on element i's path in a block of b terms."""
    if b == 1:
        return [0]
    if inner == "sequential":
        return [b - 1] + [b - i for i in range(1, b)]
    groups = [[i] for i in range(b)]
    a = [0] * b
    while len(groups) > 1:
        h = len(groups) // 2
        new = []
        for k in range(h):
            g = groups[2 * k] + groups[2 * k + 1]
            for i in g:
                a[i] += 1
            new.append(g)
        if len(groups) % 2:
            new.append(groups[-1])
        groups = new
    return a


def ir_eval(e: ir.Expr, env: dict, elems: dict | None, A, inner: str, rounded: bool = True):
    if isinstance(e, ir.Num):
        return A.const(e.value)
    if isinstance(e, ir.Var):
        if elems is not None and e.name in elems:
            return elems[e.name]
        return env[e.name]
    if isinstance(e, ir.Reduce):
        assert elems is not None
        n = A.size(next(iter(elems.values())))
        if fp_export._is_count(e):
            return A.const(float(n))  # a count is exact
        body = A.full(ir_eval(e.body, env, elems, A, inner, rounded), n)
        if e.op == "sum":
            return tree_sum(A, body, inner) if rounded else _exact_sum(A, body)
        return A.rmax(body) if e.op == "rmax" else A.rmin(body)
    assert isinstance(e, ir.Call)
    args = [ir_eval(a, env, elems, A, inner, rounded) for a in e.args]
    op = e.op
    if op == "ifgt":
        return A.where(A.gt(args[0], args[1]), args[2], args[3])
    if op == "max":
        return A.maximum(args[0], args[1])
    if op == "min":
        return A.minimum(args[0], args[1])
    if op == "neg":
        return -args[0]
    if op == "abs":
        return A.abs(args[0])
    if op in ("+", "*"):
        acc = args[0]
        for a in args[1:]:  # left to right, one rounding each
            acc = acc + a if op == "+" else acc * a
            if rounded:
                acc = A.rnd(acc, "u", op)
        return acc
    if op in ("-", "/"):
        v = args[0] - args[1] if op == "-" else args[0] / args[1]
        return A.rnd(v, "u", op) if rounded else v
    if op == "exp":
        v = A.exp(args[0])
        return A.rnd(v, "ue", "exp") if rounded else v
    if op == "log":
        v = A.log(args[0])
        return A.rnd(v, "ul", "log") if rounded else v
    if op == "sqrt":
        v = A.sqrt(args[0])
        return A.rnd(v, "u", "sqrt") if rounded else v
    raise ValueError(op)


def _exact_sum(A, a):
    acc = a[0]
    for i in range(1, A.size(a)):
        acc = acc + a[i]
    return acc


def combine(t: Tree, states: list, merge: Callable):
    if isinstance(t, int):
        return states[t]
    return merge(combine(t[0], states, merge), combine(t[1], states, merge))


def ir_run(prog: ir.Program, A, elems: dict, cuts: list[tuple[int, int]], t: Tree,
           inner: str = "pairwise") -> dict:  # fmt: skip
    """Every pass of ``prog`` along the merge tree ``t``; the final state's fields."""
    finished = {k: A.const(v) for k, v in prog.params.items()}
    for p in prog.passes:
        counts = fp_export._counts(p)
        states = []
        for s, e in cuts:
            blk = {k: v[s:e] for k, v in elems.items()}
            out: dict = {}
            for name, ex in p.block:
                out[name] = ir_eval(ex, {**finished, **out}, blk, A, inner)
            states.append({f: out[f] for f in p.fields})

        def merge(L: dict, R: dict, p=p, counts=counts) -> dict:
            env = dict(finished)
            env.update({f"L.{k}": v for k, v in L.items()})
            env.update({f"R.{k}": v for k, v in R.items()})
            out: dict = {}
            for name, ex in p.merge:
                if name in counts:  # a count: exact, as the statement reads it
                    out[name] = L[name] + R[name]
                else:
                    out[name] = ir_eval(ex, {**env, **out}, None, A, inner)
            return {f: out[f] for f in p.fields}

        final = combine(t, states, merge)
        for f, v in final.items():
            finished[f"{p.name}.{f}"] = v
    return finished


def ir_quantity(problem: str, prog: ir.Program, A, elems: dict, cuts, t: Tree,
                inner: str = "pairwise"):  # fmt: skip
    """The quantity the statement bounds, as a function of the δ."""
    fin = ir_run(prog, A, elems, cuts, t, inner)
    if problem == "softmax":
        x = elems[prog.inputs[0]]
        M = A.rmax(x)
        y = ir_eval(prog.output.exprs[0][1], fin, {prog.inputs[0]: A.full(M, 1)}, A, inner, False)
        return -A.log(y[0])  # log of the normalizer relative to e^M, read exactly
    exprs = dict(prog.output.exprs)
    name = "o" if problem == "attention" else "var"
    return ir_eval(exprs[name], fin, None, A, inner)


# --------------------------------------------------------------------------- the hand-written models


def fold_n3(A, x, cuts, tau: float, inner: str = "pairwise"):
    """N3's fold (``fa4.FFold``): a left fold; a later block rescales the sum when its maximum exceeds
    the reference by more than τ (exact values); each element read as exp(fl(x − r)), rounded."""
    blocks = [x[s:e] for s, e in cuts]
    m = A.rmax(blocks[0])
    d = tree_sum(A, A.rnd(A.exp(A.rnd(blocks[0] - m, "u", "sub")), "ue", "exp"), inner)
    for b in blocks[1:]:
        bm = A.rmax(b)
        if A.value(bm) - A.value(m) > tau:
            q = A.rnd(A.exp(A.rnd(m - bm, "u", "sub")), "ue", "exp")
            d = A.rnd(d * q, "u", "*")
            m = bm
        w = tree_sum(A, A.rnd(A.exp(A.rnd(b - m, "u", "sub")), "ue", "exp"), inner)
        d = A.rnd(d + w, "u", "+")
    M = A.rmax(x)
    return A.log(d) + (m - M)  # log of d·e^m relative to e^M (m and M exact)


def fa4_reduce(A, P, init=None, unit: str = "u"):
    """``utils.fadd_reduce`` with every addition rounded: lane L (L < 8) starts at P[L] (lane 0 at
    fl(init + P[0]) when a carried sum is given) and adds P[8m + L] for m = 1, …; then
    ((l0 + l2) + (l4 + l6)) + ((l1 + l3) + (l5 + l7)). The carried sum meets N/8 + 3 additions."""
    n = A.size(P)
    assert n % 8 == 0, n
    if init is None:
        lanes = P[0:8]
    else:
        first = A.rnd(A.full(init, 1) + P[0:1], unit, "add")
        lanes = A.cat([first, P[1:8]])
    for m in range(1, n // 8):
        lanes = A.rnd(lanes + P[8 * m : 8 * m + 8], unit, "add")
    idx_a, idx_b = [0, 4, 1, 5], [2, 6, 3, 7]
    pairs = A.rnd(_take(A, lanes, idx_a) + _take(A, lanes, idx_b), unit, "add")
    ab = A.rnd(_take(A, pairs, [0, 2]) + _take(A, pairs, [1, 3]), unit, "add")
    return A.rnd(ab[0] + ab[1], unit, "add")


def _take(A, x, idx: list[int]):
    if isinstance(A, TorchArith):
        return x[torch.as_tensor(idx)]
    return x[np.asarray(idx)]


def kernel_fa4(A, S, N: int, c: float, tau2: float, emu: np.ndarray | None = None,
               inner: str = "fa4", carried: str = "lane", rescale: str = "rule",
               reverse: bool = True):  # fmt: skip
    """The kernel's model (``kfold.KFold``), base 2, on a row of scores S in blocks of N, visited
    from the last block down when ``reverse`` (as the kernel does): p = fl(m·c) at every block; each
    score's exponent fl(S·c − p) and its exp2, with unit 'ueE' on the hardware's positions and 'ueP'
    on the polynomial's (``emu``, a mask over a block's N columns); the rescale's exponent
    a = fl(fl(m_old − m_new)·c), a rescale when a < −τ₂ (``rescale='rule'``, the fewest the open
    schedule allows; 'always': at every block), its exp2 with unit 'ueR' and the product rounded.
    The block's terms add along ``fadd_reduce`` (``inner='fa4'``) or pairwise; the carried sum is
    a leaf of that tree (``carried='lane'``, the kernel: it enters lane 0) or is added once after it
    (``carried='outside'``, the variant). Returns ln2·p + log l relative to the exact log of
    Σ exp(S·c·ln 2) at its maximum."""
    ln2 = math.log(2.0)
    n = A.size(S)
    order = list(range(0, n, N))
    if reverse:
        order = order[::-1]

    def reduce(P, init):
        if inner == "fa4":
            if carried == "outside" and init is not None:
                return A.rnd(init + fa4_reduce(A, P, None), "u", "carry")
            return fa4_reduce(A, P, init)
        if init is None:
            return tree_sum(A, P, "pairwise")
        if carried == "outside":
            return A.rnd(init + tree_sum(A, P, "pairwise"), "u", "carry")
        return tree_sum(A, A.cat([A.full(init, 1), P]), "pairwise")

    def term(Sb, p):
        ex = A.rnd(Sb * c - p, "u", "fma")
        e2 = A.exp(ex * ln2)
        if emu is None:
            return A.rnd(e2, "ueE", "exp2")
        hw = A.rnd(e2, "ueE", "exp2-hw")
        pl = A.rnd(e2, "ueP", "exp2-poly")
        return A.where(_mask(A, np.asarray(emu, dtype=bool)), pl, hw)

    s0 = order[0]
    m = A.rmax(S[s0 : s0 + N])
    p = A.rnd(m * c, "u", "p")
    lsum = reduce(term(S[s0 : s0 + N], p), None)
    for s in order[1:]:
        Sb = S[s : s + N]
        mn = A.maximum(m, A.rmax(Sb))
        a1 = A.rnd(m - mn, "u", "sub")
        a = A.rnd(a1 * c, "u", "*c")
        a_exact = (A.value(m) - A.value(mn)) * c
        if {"rule": a_exact < -tau2, "always": True}[rescale]:
            alpha = A.rnd(A.exp(a * ln2), "ueR", "exp2-r")
            init = A.rnd(lsum * alpha, "u", "*")
            m = mn
        else:
            init = lsum
        p = A.rnd(m * c, "u", "p")
        lsum = reduce(term(Sb, p), init)
    nat = S * (c * ln2)
    Mn = A.rmax(nat)
    return p * ln2 + A.log(lsum) - Mn


def _mask(A, mask: np.ndarray):
    if isinstance(A, TorchArith):
        return torch.as_tensor(mask)
    return mask


def attention_shared(A, s, v, cuts, t: Tree, inner: str = "pairwise"):
    """The attention with one exp per key shared by both sums (``discover.ATT_SHARED_DEFS``): the
    numerator adds the rounded e·v, the merges compute each side's factor once; the output is the
    rounded o/d."""
    states = []
    for a, b in cuts:
        sb, vb = s[a:b], v[a:b]
        m = A.rmax(sb)
        e = A.rnd(A.exp(A.rnd(sb - m, "u", "sub")), "ue", "exp")
        d = tree_sum(A, e, inner)
        o = tree_sum(A, A.rnd(e * vb, "u", "*"), inner)
        states.append((m, d, o))

    def merge(L, R):
        m = A.maximum(L[0], R[0])
        wl = A.rnd(A.exp(A.rnd(L[0] - m, "u", "sub")), "ue", "exp")
        wr = A.rnd(A.exp(A.rnd(R[0] - m, "u", "sub")), "ue", "exp")
        d = A.rnd(A.rnd(L[1] * wl, "u", "*") + A.rnd(R[1] * wr, "u", "*"), "u", "+")
        o = A.rnd(A.rnd(L[2] * wl, "u", "*") + A.rnd(R[2] * wr, "u", "*"), "u", "+")
        return (m, d, o)

    m, d, o = combine(t, states, merge)
    return A.rnd(o / d, "u", "/")


# --------------------------------------------------------------------------- the oracle and its check


@dataclasses.dataclass
class Oracle:
    Q: float  # the quantity at δ = 0
    S: dict[str, float]  # Σ|s_k| per unit
    signs: list[np.ndarray]  # sign(s_k) per rounding, in order
    units: list[str]
    count: int  # rounding sites (leaves; a leaf of shape k holds k roundings)

    def value(self, units: dict[str, float]) -> float:
        return sum(units.get(k, 0.0) * v for k, v in self.S.items())


def oracle(model: Callable, *args, **kw) -> Oracle:
    A = TorchArith()
    Q = model(A, *[_to_torch(a) for a in args], **kw)
    Q = torch.as_tensor(Q).reshape(())
    Q.backward()
    S: dict[str, float] = {}
    signs, units = [], []
    for d, unit, _tag in A.leaves:
        g = d.grad if d.grad is not None else torch.zeros_like(d)
        S[unit] = S.get(unit, 0.0) + float(g.abs().sum())
        signs.append(np.sign(g.detach().numpy()))
        units.append(unit)
    return Oracle(float(Q.detach()), S, signs, units, len(A.leaves))


def direct(model: Callable, orc: Oracle, units: dict[str, float], *args, scale: float = 1.0,
           prec: int = 220, **kw) -> float:  # fmt: skip
    """The error the model reaches, evaluated in mpmath with δ_k = scale·unit_k·sign(s_k)."""
    mp_args = [_to_mp(a) for a in args]
    exact = model(MpArith(None, prec), *mp_args, **kw)
    deltas = []
    for sg, unit in zip(orc.signs, orc.units, strict=True):
        val = mpmath.mpf(scale) * mpmath.mpf(units.get(unit, 0.0))
        if sg.ndim == 0:
            deltas.append(val * int(sg))
        else:
            deltas.append(np.array([val * int(t) for t in sg.reshape(-1)], dtype=object))
    pert = model(MpArith(deltas, prec), *mp_args, **kw)
    return float(pert - exact)


def _to_mp(a):
    if isinstance(a, np.ndarray) and a.dtype != object:
        return np.array([mpmath.mpf(float(t)) for t in a.reshape(-1)], dtype=object).reshape(
            a.shape
        )
    return a


def _to_torch(a):
    if isinstance(a, np.ndarray) and a.dtype != object:
        return torch.as_tensor(a.astype(np.float64))
    return a


# --------------------------------------------------------------------------- closed forms (hypotheses)


def softmax_closed(x: np.ndarray, cuts, t: Tree, inner: str = "pairwise") -> dict[str, float]:
    """The plan's hypothesis for the online softmax (given from outside, 29 Nov evening):
    oracle = u·G + u·Σ p_i(a_i + 2 d_i) + ue·(1 + Σ p_i d_i), a_i the additions on i's path in its
    block, d_i its block's depth in the merge tree."""
    x = np.asarray(x, dtype=np.float64)
    M = float(x.max())
    w = np.exp(x - M)
    p = w / w.sum()
    G = float(np.sum(p * (M - x)))
    dep = leaf_depths(t)
    a = np.zeros_like(x)
    d = np.zeros_like(x)
    for b, (s, e) in enumerate(cuts):
        a[s:e] = additions_on_path(e - s, inner)
        d[s:e] = dep[b]
    return {"u": G + float(np.sum(p * (a + 2 * d))), "ue": 1.0 + float(np.sum(p * d))}


def _pair_nodes(a: np.ndarray, inner: str = "pairwise") -> list[float]:
    """The partial sums at the internal nodes of a block's addition tree (exact, float64)."""
    a = list(np.asarray(a, dtype=np.float64))
    out: list[float] = []
    if inner == "sequential":
        acc = a[0]
        for t in a[1:]:
            acc = acc + t
            out.append(acc)
        return out
    while len(a) > 1:
        h = len(a) // 2
        s = [a[2 * k] + a[2 * k + 1] for k in range(h)]
        out.extend(s)
        a = s + ([a[-1]] if len(a) % 2 else [])
    return out


def _internal(t: Tree, cuts) -> Iterator[tuple[tuple[int, int], tuple[int, int]]]:
    """The merge nodes of ``t`` as (left element range, right element range)."""
    if isinstance(t, int):
        return

    def span(x: Tree) -> tuple[int, int]:
        lv = sorted(leaf_depths(x))
        return cuts[lv[0]][0], cuts[lv[-1]][1]

    yield span(t[0]), span(t[1])
    yield from _internal(t[0], cuts)
    yield from _internal(t[1], cuts)


def welford_closed(x: np.ndarray, cuts, t: Tree, inner: str = "pairwise") -> dict[str, float]:
    """The first-order oracle of ``variance-welford`` in closed form (derived 29 Nov, 16:55 UTC;
    diary): dw/dq_v = 1/n, dw/dmu_v = 2(n_v/n)(mean_v - mean) for every node v."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    mean = float(np.mean(x))

    def stats(a: int, b: int) -> tuple[int, float, float]:
        seg = x[a:b]
        mu = float(np.mean(seg))
        return b - a, mu, float(np.sum((seg - mu) ** 2))

    S = 0.0
    for a, b in cuts:
        nb_, mb, qb = stats(a, b)
        dev = abs(mb - mean)
        S += sum(2 * abs(v) * dev / n for v in _pair_nodes(x[a:b], inner))  # the sum of x
        S += 2 * (nb_ / n) * dev * abs(mb)  # the division by n_b
        sq = (x[a:b] - mb) ** 2
        S += 3 * float(np.sum(sq)) / n  # two subtractions and the product, per element
        S += sum(v / n for v in _pair_nodes(sq, inner))  # the sum of squares
    for (la, lb), (ra, rb) in _internal(t, cuts):
        nL, mL, qL = stats(la, lb)
        nR, mR, qR = stats(ra, rb)
        nv, mv, qv = stats(la, rb)
        dev = abs(mv - mean)
        delta = mR - mL
        X = delta * delta * nL * nR / nv
        S += 3 * 2 * abs(delta) * nR * dev / n  # mu: the subtraction, n_R/n, the product
        S += 2 * (nv / n) * dev * abs(mv)  # mu: the addition
        S += 6 * X / n + (qL + qR) / n + qv / n  # q: six roundings of X, two additions
    S += float(np.sum((x - mean) ** 2)) / n  # the output's division
    return {"u": S}


def attention_shared_closed(s: np.ndarray, v: np.ndarray, cuts, t: Tree,
                            inner: str = "pairwise") -> dict[str, float]:  # fmt: skip
    """The first-order oracle of the attention with one shared exp, exactly (signed partial sums
    over subtrees), and the path-weighted centred form that bounds it by the triangle inequality."""
    s = np.asarray(s, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    M = float(s.max())
    w = np.exp(s - M)
    p = w / w.sum()
    o = float(np.sum(p * v))
    c = p * (v - o)
    Su, Sue = 0.0, 0.0
    a_path = np.zeros_like(s)
    d_path = np.zeros_like(s)
    dep = leaf_depths(t)
    for b, (lo, hi) in enumerate(cuts):
        mb = float(s[lo:hi].max())
        Su += float(np.sum(np.abs(c[lo:hi]) * (mb - s[lo:hi])))  # the leaves' subtractions
        Sue += float(np.sum(np.abs(c[lo:hi])))  # the leaves' exps
        Su += float(np.sum(np.abs(p[lo:hi] * v[lo:hi])))  # the products e·v
        Su += sum(abs(z) for z in _pair_nodes(p[lo:hi] * v[lo:hi], inner))  # the numerator's sum
        Su += abs(o) * sum(_pair_nodes(p[lo:hi], inner))  # the normalizer's sum
        a_path[lo:hi] = additions_on_path(hi - lo, inner)
        d_path[lo:hi] = dep[b]
    for (la, lb), (ra, rb) in _internal(t, cuts):
        m = float(s[la:rb].max())
        for x0, x1 in ((la, lb), (ra, rb)):
            ms = float(s[x0:x1].max())
            cs = float(np.sum(c[x0:x1]))
            Su += abs(cs) * (m - ms)  # the side's subtraction
            Sue += abs(cs)  # the side's exp
            Su += abs(float(np.sum(p[x0:x1] * v[x0:x1])))  # o: the side's product
            Su += abs(o) * float(np.sum(p[x0:x1]))  # d: the side's product
        Su += abs(float(np.sum(p[la:rb] * v[la:rb]))) + abs(o) * float(np.sum(p[la:rb]))  # adds
    Su += abs(o)  # the output's division
    G_c = float(np.sum(np.abs(c) * (M - s)))
    upper_u = G_c + float(np.sum(np.abs(p * v) * (1 + a_path + 2 * d_path)))
    upper_u += abs(o) * (1 + float(np.sum(p * (a_path + 2 * d_path))))
    upper_ue = float(np.sum(np.abs(c) * (1 + d_path)))
    return {"u": Su, "ue": Sue, "upper_u": upper_u, "upper_ue": upper_ue}


# --------------------------------------------------------------------------- the maximum over trees


def dp_max(nb: int, cost: Callable[[int, int, int], float], depth: int | None = None):
    """The largest sum over merge nodes of ``cost(i, k, j)`` (the node over blocks i .. j-1 split at
    k) among the binary trees on nb blocks in order with depth at most ``depth``: an interval
    dynamic program, exact when a node's terms depend on its interval and split only."""
    import functools

    depth = nb - 1 if depth is None else depth

    @functools.cache
    def best(i: int, j: int, dd: int):
        if j - i == 1:
            return 0.0, i
        if dd <= 0 or (j - i) > 2**dd:
            return -math.inf, None
        top: tuple = (-math.inf, None)
        for k in range(i + 1, j):
            a, ta = best(i, k, dd - 1)
            b, tb = best(k, j, dd - 1)
            if a == -math.inf or b == -math.inf:
                continue
            val = cost(i, k, j) + a + b
            if val > top[0]:
                top = (val, (ta, tb))
        return top

    return best(0, nb, depth)


def softmax_node_cost(x: np.ndarray, cuts, units: dict[str, float]) -> Callable:
    """A merge node's share of the softmax's oracle: (2u + ue)·P, P the node's mass."""
    x = np.asarray(x, dtype=np.float64)
    w = np.exp(x - x.max())
    p = w / w.sum()
    P = np.array([float(np.sum(p[a:b])) for a, b in cuts])
    cum = np.concatenate([[0.0], np.cumsum(P)])
    k_u = 2 * units["u"] + units["ue"]
    return lambda i, k, j: k_u * float(cum[j] - cum[i])


def welford_node_cost(x: np.ndarray, cuts, units: dict[str, float]) -> Callable:
    """A merge node's share of Welford's oracle (the closed form above), from its interval and
    split."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    mean = float(np.mean(x))

    def st(a: int, b: int):
        seg = x[cuts[a][0] : cuts[b - 1][1]]
        mu = float(np.mean(seg))
        return seg.size, mu, float(np.sum((seg - mu) ** 2))

    def cost(i: int, k: int, j: int) -> float:
        nL, mL, qL = st(i, k)
        nR, mR, qR = st(k, j)
        nv, mv, qv = st(i, j)
        dev = abs(mv - mean)
        delta = mR - mL
        X = delta * delta * nL * nR / nv
        S = 6 * abs(delta) * nR * dev / n + 2 * (nv / n) * dev * abs(mv)
        S += 6 * X / n + (qL + qR) / n + qv / n
        return units["u"] * S

    return cost


# --------------------------------------------------------------------------- the library's programs


def library(module: str) -> tuple[str, ir.Program]:
    for m, prob, prog in fptable.library():
        if m == module:
            return prob, prog
    raise KeyError(module)


def ir_model(problem: str, prog: ir.Program, inner: str = "pairwise") -> Callable:
    """The quantity of an IR program as a model function of (A, inputs, cuts, tree)."""

    def model(A, *fields, cuts, t):
        elems = dict(zip(prog.inputs, fields, strict=True))
        return ir_quantity(problem, prog, A, elems, cuts, t, inner)

    return model


# --------------------------------------------------------------------------- the validation


def _rows(problem: str, n: int, R: float, rng: np.random.Generator) -> tuple:
    """A small random row for a problem: logits in [−R, 0] with one at 0; values N(0, 1);
    variance rows at a level with blocks of different means."""
    if problem in ("softmax", "fold", "kernel"):
        x = np.asarray(np.float32(-R * rng.random(n)), dtype=np.float64)
        x[int(rng.integers(n))] = 0.0
        return (x,)
    if problem == "attention":
        s = np.asarray(np.float32(-R * rng.random(n)), dtype=np.float64)
        s[int(rng.integers(n))] = 0.0
        v = np.asarray(np.float32(rng.standard_normal(n)), dtype=np.float64)
        return (s, v)
    x = R + 3 * rng.standard_normal(n) + np.repeat(rng.random(n // 8 + 1) * 10, 8)[:n]
    return (np.asarray(np.float32(x), dtype=np.float64),)


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-300)


def validate(seed: int = 0) -> dict:
    """The oracle against an mpmath evaluation with δ_k = unit_k·sign(s_k) (at u = 2^-24 and
    2^-44), for every program of the library and every hand model, on small rows, balanced, left
    and random trees; the closed forms against the oracle; perfect trees against T2's face; the
    dynamic program against every tree on 6 and 7 blocks."""
    rng = np.random.default_rng(seed)
    U24, U44 = 2.0**-24, 2.0**-44

    def units(u: float) -> dict[str, float]:
        return {"u": u, "ue": 4 * u, "ul": 5 * u, "ueE": 4 * u, "ueP": 4 * u, "ueR": 4 * u}

    cases = []
    for module, problem, _prog in fptable.library():
        prog = library(module)[1]
        model = ir_model(problem, prog)
        for n, b, tname, R in (
            (64, 8, "balanced", 30.0),
            (64, 8, "left", 4.0),
            (96, 16, "random", 1000.0),
        ):
            if problem == "variance":
                R = {30.0: 1000.0, 4.0: 5.0, 1000.0: 100.0}[R]
            args = _rows(problem, n, R, rng)
            cuts = [(i, min(i + b, n)) for i in range(0, n, b)]
            nb = len(cuts)
            t = {
                "balanced": balanced_tree(nb),
                "left": left_tree(nb),
                "random": random_tree(nb, rng),
            }[tname]
            orc = oracle(model, *args, cuts=cuts, t=t)
            d24 = direct(model, orc, units(U24), *args, cuts=cuts, t=t)
            d44 = direct(model, orc, units(U44), *args, cuts=cuts, t=t)
            row = {
                "model": module, "problem": problem, "n": n, "block": b, "tree": tname,
                "R_or_level": R, "S": orc.S, "rounding_sites": orc.count,
                "direct_over_oracle_minus_1_u24": d24 / orc.value(units(U24)) - 1,
                "direct_over_oracle_minus_1_u44": d44 / orc.value(units(U44)) - 1,
            }  # fmt: skip
            if module == "SoftmaxOnline":
                cf = softmax_closed(args[0], cuts, t)
                row["closed_form_rel"] = {k: _rel(cf[k], orc.S[k]) for k in cf}
            if module == "VarianceWelford":
                cf = welford_closed(args[0], cuts, t)
                row["closed_form_rel"] = {"u": _rel(cf["u"], orc.S["u"])}
            cases.append(row)
    # the hand models
    for n, b, tname, R in (
        (64, 8, "balanced", 30.0),
        (64, 8, "left", 4.0),
        (96, 16, "random", 1000.0),
    ):
        s, v = _rows("attention", n, R, rng)
        cuts = [(i, min(i + b, n)) for i in range(0, n, b)]
        nb = len(cuts)
        t = {"balanced": balanced_tree(nb), "left": left_tree(nb), "random": random_tree(nb, rng)}[
            tname
        ]
        orc = oracle(attention_shared, s, v, cuts, t)
        cf = attention_shared_closed(s, v, cuts, t)
        cases.append({
            "model": "attention-shared", "problem": "attention", "n": n, "block": b, "tree": tname,
            "R_or_level": R, "S": orc.S, "rounding_sites": orc.count,
            "direct_over_oracle_minus_1_u24": direct(attention_shared, orc, units(U24), s, v, cuts, t) / orc.value(units(U24)) - 1,
            "direct_over_oracle_minus_1_u44": direct(attention_shared, orc, units(U44), s, v, cuts, t) / orc.value(units(U44)) - 1,
            "closed_form_rel": {"u": _rel(cf["u"], orc.S["u"]), "ue": _rel(cf["ue"], orc.S["ue"])},
            "centred_path_weighted_over_exact": {"u": cf["upper_u"] / orc.S["u"], "ue": cf["upper_ue"] / orc.S["ue"]},
        })  # fmt: skip
    for n, b, tau, R in ((64, 8, 0.0, 30.0), (64, 8, 8 * math.log(2.0), 30.0), (96, 16, 2.0, 4.0)):
        (x,) = _rows("fold", n, R, rng)
        x = np.sort(x) if tau == 2.0 else x  # rising: rescales happen
        cuts = [(i, min(i + b, n)) for i in range(0, n, b)]
        orc = oracle(fold_n3, x, cuts, tau)
        cases.append({
            "model": "fold-N3", "problem": "fold", "n": n, "block": b, "tau": tau, "R_or_level": R,
            "S": orc.S, "rounding_sites": orc.count,
            "direct_over_oracle_minus_1_u24": direct(fold_n3, orc, units(U24), x, cuts, tau) / orc.value(units(U24)) - 1,
            "direct_over_oracle_minus_1_u44": direct(fold_n3, orc, units(U44), x, cuts, tau) / orc.value(units(U44)) - 1,
        })  # fmt: skip
    c = float(np.float32(0.125 * 1.4426950408889634))
    from discovery import fa4kernel

    for n, N, tau2, R, freq, carried in ((256, 128, 8.0, 30.0, 0, "lane"), (256, 128, 0.0, 4.0, 16, "lane"),
                                         (384, 128, 8.0, 100.0, 16, "outside"), (384, 128, 0.0, 4.0, 0, "outside")):  # fmt: skip
        (S,) = _rows("kernel", n, R, rng)
        # at τ₂ = 0 the row falls, so its maxima rise in the visiting order (last block first)
        S = (np.sort(S)[::-1] if tau2 == 0.0 else S) / (c * math.log(2.0))
        emu = fa4kernel.emulated_positions(N, freq) if freq else None
        kw = {"emu": emu, "carried": carried}
        orc = oracle(kernel_fa4, S, N, c, tau2, **kw)
        cases.append({
            "model": "kernel-FA4", "problem": "kernel", "n": n, "block": N, "tau2": tau2, "freq": freq,
            "carried": carried, "R_or_level": R, "S": orc.S, "rounding_sites": orc.count,
            "rescales": orc.units.count("ueR"),
            "direct_over_oracle_minus_1_u24": direct(kernel_fa4, orc, units(U24), S, N, c, tau2, **kw) / orc.value(units(U24)) - 1,
            "direct_over_oracle_minus_1_u44": direct(kernel_fa4, orc, units(U44), S, N, c, tau2, **kw) / orc.value(units(U44)) - 1,
        })  # fmt: skip
    # the rescale's branch must be checked, with the carried sum in lane 0 and added outside
    for carried in ("lane", "outside"):
        rows = [r for r in cases if r["model"] == "kernel-FA4" and r["carried"] == carried]
        assert any(r["rescales"] for r in rows), carried
    # perfect trees: the softmax's oracle is T2's face u·G + (D + 2d)·u + (d + 1)·ue
    perfect = []
    prog = library("SoftmaxOnline")[1]
    model = ir_model("softmax", prog)
    for D, d, R in ((3, 3, 30.0), (4, 2, 4.0), (2, 4, 1000.0)):
        n = 2 ** (D + d)
        (x,) = _rows("softmax", n, R, rng)
        cuts = [(i, i + 2**D) for i in range(0, n, 2**D)]
        t = balanced_tree(2**d)
        orc = oracle(model, x, cuts=cuts, t=t)
        w = np.exp(x - x.max())
        p = w / w.sum()
        G = float(np.sum(p * (x.max() - x)))
        perfect.append({
            "D": D, "d": d, "n": n, "R": R, "S": orc.S,
            "face_u": G + D + 2 * d, "face_ue": d + 1.0,
            "rel": {"u": _rel(orc.S["u"], G + D + 2 * d), "ue": _rel(orc.S["ue"], d + 1.0)},
        })  # fmt: skip
    # the dynamic program against every tree
    dps = []
    for kind, nb in (("softmax", 6), ("softmax", 7), ("welford", 6), ("welford", 7)):
        b = 8
        n = nb * b
        cuts = [(i, i + b) for i in range(0, n, b)]
        if kind == "softmax":
            (x,) = _rows("softmax", n, 30.0, rng)
            module, cost = "SoftmaxOnline", softmax_node_cost(x, cuts, units(U24))
        else:
            (x,) = _rows("variance", n, 100.0, rng)
            module, cost = "VarianceWelford", welford_node_cost(x, cuts, units(U24))
        prob, prog = library(module)
        md = ir_model(prob, prog)
        vals = [(t, oracle(md, x, cuts=cuts, t=t).value(units(U24))) for t in all_trees(0, nb)]
        for depth in (nb - 1, 3):
            bf = max(v for t, v in vals if tree_depth(t) <= depth)
            _, dpt = dp_max(nb, cost, depth)
            dv = oracle(md, x, cuts=cuts, t=dpt).value(units(U24))
            dps.append({
                "program": module, "blocks": nb, "depth_at_most": depth, "trees": sum(1 for t, _ in vals if tree_depth(t) <= depth),
                "brute_force_max_u": bf / U24, "dp_tree_oracle_u": dv / U24, "rel": _rel(dv, bf), "dp_tree": tree_text(dpt),
            })  # fmt: skip
    return {
        "method": "oracle by reverse mode (torch, float64); direct: mpmath (220 bits) with δ_k = unit_k·sign(s_k); ue = 4u, ul = 5u, the kernel's ueE = ueP = ueR = 4u",
        "cases": cases,
        "perfect_trees": perfect,
        "dynamic_program": dps,
    }  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--validate", action="store_true", help="results/o1/validation.json")
    args = ap.parse_args(argv)
    if args.validate:
        rec = validate()
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "validation.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        worst24 = max(abs(c["direct_over_oracle_minus_1_u24"]) for c in rec["cases"])
        worst44 = max(abs(c["direct_over_oracle_minus_1_u44"]) for c in rec["cases"])
        cf = [v for c in rec["cases"] for v in c.get("closed_form_rel", {}).values()]
        print(
            f"{len(rec['cases'])} cases; |direct/oracle − 1| ≤ {worst24:.2e} at u = 2^-24, ≤ {worst44:.2e} at u = 2^-44"
        )
        print(
            f"closed forms: largest relative gap {max(cf):.2e}; perfect trees: {max(max(p['rel'].values()) for p in rec['perfect_trees']):.2e}"
        )
        print(
            f"DP against brute force: largest relative gap {max(d['rel'] for d in rec['dynamic_program']):.2e}"
        )
        for c in rec["cases"]:
            print(
                c["model"],
                c.get("tree", ""),
                c["n"],
                {k: round(v, 3) for k, v in c["S"].items()},
                f"{c['direct_over_oracle_minus_1_u24']:.1e}",
                f"{c['direct_over_oracle_minus_1_u44']:.1e}",
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
