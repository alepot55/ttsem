"""T1 of the plan of 29 Nov 2026: the constructive adversary, and every tightness table again.

The adversary of M3–N6 climbed by random moves (a few elements nudged by an ulp, a block
shifted, a tie planted), 150 to 300 of them from a few families. The outside review of 29 Nov
built rows by hand that reached a tightness of 2.5–2.9 where the tables said 8–15: with that
adversary a false bound passes and a right one looks wide. This one constructs:

* a structured start (:data:`TEMPLATES`): the mass on the deepest paths, block maxima rising so
  that every merge rescales, the reference of a fold lagging near τ, the mass at distance from
  the maximum (G large), values aligned with the scores, a large mean over a small spread; every
  row spans exactly R (one element at the maximum, one at the maximum − R, both pinned);
* then, element by element, every candidate value of the element is tried at once (a batch of
  rows, one per candidate): its ulp neighbours, and the arguments near its exp's argument where
  numpy's float32 exp errs most on the wanted side (:func:`exp_extremes`). The candidate that
  pushes the signed error over the bound furthest is kept: same-side roundings, and ties where
  the data allow them. Sweeps repeat until one gains nothing; both signs are tried.

The objective is the signed error divided by the bound, both on the same run, with the exact
float32 semantics of the program (``fsem`` for the IR programs, block by block and cached, so a
candidate costs one block and the merges; the loop of :mod:`discovery.fa4` for the fold),
against a float64 reference whose own error is below 10⁻⁴ u; the worst row of a cell is measured
again with mpmath (160 bits) before it is reported, and saved under ``results/t1/rows``. Every
tightness is reported with G (and, for the fold, the largest lag) beside it.

    python -m discovery.construct --table softmax     # results/t1/softmax.json
    python -m discovery.construct --table fold        # FA4's loop as N3 modelled it
    python -m discovery.construct --table attention
    python -m discovery.construct --table welford
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import re
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from discovery import bound, fpbound, fptable, fsem, ir

F32 = np.float32
U = 2.0**-24
HERE = Path(__file__).parent
OUT = HERE / "results" / "t1"
CACHE = HERE / "runs" / "t1"
RANGES = (4.0, 30.0, 100.0, 1000.0)
NS = (256, 1024, 4096, 16384)

# --------------------------------------------------------------------------- numpy's exp


def exp_extremes(thresh: float = 1.5, lo: float = -104.0, hi: float = 89.0) -> dict:
    """Every float32 argument in [lo, hi] whose numpy float32 exp has a relative error of at
    least ``thresh``·u, on each side, sorted by argument (cached under runs/t1): the places
    where an adversary can make an exp err on the side it wants."""
    path = CACHE / f"exp-extremes-{thresh}.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    pos_x, pos_e, neg_x, neg_e = [], [], [], []
    hi_pos = int(np.float32(hi).view(np.uint32)) + 1
    lo_neg = int(np.float32(lo).view(np.uint32)) + 1
    chunk = 1 << 24
    for a, b in ((0, hi_pos), (0x80000000, lo_neg)):
        for s in range(a, b, chunk):
            x = np.arange(s, min(s + chunk, b), dtype=np.uint32).view(np.float32)
            with np.errstate(all="ignore"):
                y = np.exp(x).astype(np.float64)
                r = np.exp(x.astype(np.float64))
            ok = np.isfinite(y) & (r >= 2.0**-126)
            e = np.zeros(x.size)
            e[ok] = (y[ok] - r[ok]) / r[ok] / U
            p, q = e >= thresh, e <= -thresh
            pos_x.append(x[p]), pos_e.append(e[p].astype(np.float32))
            neg_x.append(x[q]), neg_e.append(e[q].astype(np.float32))
    out = {}
    for name, xs, es in (("pos", pos_x, pos_e), ("neg", neg_x, neg_e)):
        x, e = np.concatenate(xs), np.concatenate(es)
        k = np.argsort(x, kind="stable")
        out[f"{name}_x"], out[f"{name}_e"] = x[k], e[k]
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return out


_EXT: dict | None = None


def _extremes() -> dict:
    global _EXT
    if _EXT is None:
        _EXT = exp_extremes()
    return _EXT


def near_extremes(t: float, sign: int, k: int = 3, rel: float = 2.0**-9) -> np.ndarray:
    """Up to ``k`` arguments within ``rel`` (relative) of ``t`` whose exp errs most on side
    ``sign`` (+1: the result too large)."""
    ext = _extremes()
    xs, es = (ext["pos_x"], ext["pos_e"]) if sign > 0 else (ext["neg_x"], ext["neg_e"])
    w = max(abs(t) * rel, 1e-30)
    i0, i1 = np.searchsorted(xs, np.array([t - w, t + w], dtype=F32))  # float32 keys: no copy
    if i1 <= i0:
        return np.zeros(0, dtype=F32)
    sel = np.arange(i0, i1)
    order = np.argsort(-np.abs(es[sel]))[:k]
    return xs[sel[order]]


def ulp_neighbours(v: float, k: int) -> np.ndarray:
    """The ``k`` float32 values on each side of ``v``."""
    out, lo, hi = [], F32(v), F32(v)
    for _ in range(k):
        lo, hi = np.nextafter(lo, F32(-np.inf)), np.nextafter(hi, F32(np.inf))
        out += [lo, hi]
    return np.array(out, dtype=F32)


def ulp_ladder(v: float, near: int = 4, far: int = 12) -> np.ndarray:
    """``v`` moved by ±1..±near ulps and by ±2^k ulps for k up to ``far``: an element steers the
    rounding of an addition whose result is 2^k times larger only by moving about 2^k of its own
    ulps, so a ladder of scales reaches every level of a sum."""
    v32 = F32(v)
    if not np.isfinite(v32) or v32 == 0:
        return ulp_neighbours(v, near)
    bits = np.array([abs(v32)], dtype=F32).view(np.int32)[0].astype(np.int64)
    steps = [*range(1, near + 1), *(2**k for k in range(3, far + 1))]
    cand = []
    for s in steps:
        for sgn in (-1, 1):
            b = bits + sgn * s
            if b <= 0 or b >= 0x7F800000:  # stay positive-finite in the bit order of |v|
                continue
            cand.append(np.array([b], dtype=np.int64).astype(np.int32).view(F32)[0])
    out = np.array(cand, dtype=F32)
    return -out if v32 < 0 else out


# --------------------------------------------------------------------------- targets


@dataclasses.dataclass
class Result:
    signed: np.ndarray  # (K,) signed error of the certified quantity
    env: list[dict]  # the bound's atoms, one per column
    extra: list[dict]  # what is recorded beside (lag, rescales, ...)


class IRTarget:
    """An IR program of the library in float32 (``fsem``'s semantics: one rounding per
    operation, a block's sum along fsem's balanced pairwise tree, the merges along ``order``),
    on one row, with the block summaries cached: a batch of candidates for one element costs
    that block's summary and the merges."""

    def __init__(self, problem: str, prog: ir.Program, block: int, order: str, gatoms: tuple = ()):
        if len(prog.passes) != 1:
            raise ValueError("one pass only")
        self.problem, self.prog, self.block, self.order = problem, prog, block, order
        self.gatoms = tuple(gatoms)  # atoms of the grammar (T4) the bound needs, per column
        self.p = prog.passes[0]
        self.F = fsem.FORMATS["float32"]
        self.cols = ("s", "v") if problem == "attention" else ("x",)

    # the row: a dict of (n,) float64 arrays holding float32 values
    def load(self, row: dict[str, np.ndarray]) -> None:
        self.row = {k: np.asarray(v, dtype=np.float64).copy() for k, v in row.items()}
        self.n = next(iter(self.row.values())).size
        self.cuts = [(i, min(i + self.block, self.n)) for i in range(0, self.n, self.block)]
        main = self.row[self.cols[0]]
        self.m = float(main.max())
        self.c = float(np.median(main)) if self.problem == "variance" else 0.0
        self.states = [self._block_state(s, t, None) for s, t in self.cuts]
        self.refs = [self._ref_part(s, t, None) for s, t in self.cuts]

    def block_of(self, i: int) -> int:
        return i // self.block

    def _elems(self, s: int, t: int, over: dict | None) -> dict:
        """The block's elements as (b, K) float32 columns (K = 1 without ``over``); ``over``
        replaces the element ``i`` of field ``f`` by K candidates."""
        out = {}
        for f in self.cols:
            col = self.row[f][s:t]
            if over is None or over["field"] != f:
                k = 1 if over is None else len(over["values"])
                out[f] = np.repeat(col[:, None], k, axis=1).astype(F32)
            else:
                a = np.repeat(col[:, None], len(over["values"]), axis=1)
                a[over["i"] - s, :] = over["values"]
                out[f] = a.astype(F32)
        if over is not None:
            k = len(over["values"])
            out = {f: (a if a.shape[1] == k else np.repeat(a, k, axis=1)) for f, a in out.items()}
        return out

    def _block_state(self, s: int, t: int, over: dict | None) -> dict:
        with np.errstate(all="ignore"):
            st = fsem._block(self.p, self._elems(s, t, over), {}, self.F, "pairwise")
        return {k: np.asarray(v).reshape(-1) for k, v in st.items()}

    def _ref_part(self, s: int, t: int, over: dict | None) -> dict:
        """Float64 sums over the block for the reference (columns as in ``_elems``)."""
        el = {f: a.astype(np.float64) for f, a in self._elems(s, t, over).items()}
        if self.problem in ("softmax", "attention"):
            z = el[self.cols[0]] - self.m
            e = np.exp(z)
            out = {"Z": e.sum(0), "W": (e * -z).sum(0)}  # W: Σ e (m − x), for G
            if self.problem == "attention":
                v = el["v"]
                out.update(
                    {"O": (e * v).sum(0), "A": (e * np.abs(v)).sum(0), "V": np.abs(v).max(0)}
                )
            return out
        x = el["x"]
        c = self.c
        return {"S1": (x - c).sum(0), "S2": ((x - c) ** 2).sum(0), "Q": (x * x).sum(0)}

    def evaluate(self, over: dict | None = None) -> Result:
        b = None if over is None else self.block_of(over["i"])
        states = list(self.states)
        refs = list(self.refs)
        if over is not None:
            s, t = self.cuts[b]
            states[b] = self._block_state(s, t, over)
            refs[b] = self._ref_part(s, t, over)
        k = 1 if over is None else len(over["values"])
        self._over = over
        F = self.F
        with np.errstate(all="ignore"):
            rng = np.random.default_rng(0)
            final, depth = fsem.combine(
                states, lambda L, R: fsem._merge(self.p, L, R, {}, F), self.order, rng
            )
        ref = {}
        for key in refs[0]:
            parts = [np.broadcast_to(r[key], (k,)) for r in refs]
            ref[key] = np.max(parts, axis=0) if key == "V" else np.sum(parts, axis=0)
        return self._result(final, ref, depth, k)

    def _result(self, final: dict, ref: dict, depth: int, k: int) -> Result:
        fin = {
            f"a.{key}": np.broadcast_to(np.asarray(v, dtype=np.float64), (k,))
            for key, v in final.items()
        }
        base = {
            **fpbound.ENV32,
            "D": float(math.ceil(math.log2(min(self.block, self.n)))) if self.n > 1 else 0.0,
            "d": float(depth),
            "n": float(self.n),
        }
        main = self.row[self.cols[0]]
        lo, hi = float(main.min()), float(main.max())
        base.update({"R": hi - lo, "M": max(abs(lo), abs(hi))})
        envs, extra = [], []
        gvals = self._grammar_atoms(k)
        if gvals:
            base_cols = [{a: float(gvals[a][j]) for a in gvals} for j in range(k)]
        else:
            base_cols = [{} for _ in range(k)]
        base = dict(base)
        if self.problem == "softmax":
            with np.errstate(all="ignore"):
                zhat = self._normalizer(fin, k)
            signed = np.log(zhat) - np.log(ref["Z"])
            G = ref["W"] / ref["Z"]
            for j in range(k):
                envs.append({**base, **base_cols[j], "G": float(G[j]), "lnn": math.log(self.n)})
                extra.append({})
            return Result(np.where(np.isfinite(signed), signed, np.nan), envs, extra)
        if self.problem == "attention":
            o = np.asarray(fin["a.o"]) / np.asarray(fin["a.d"])
            o_ref = ref["O"] / ref["Z"]
            S = ref["A"] / ref["Z"]
            G = ref["W"] / ref["Z"]
            signed = o - o_ref
            for j in range(k):
                envs.append(
                    {**base, **base_cols[j], "G": float(G[j]), "V": float(ref["V"][j]),
                     "S": float(S[j]), "lnn": math.log(self.n)}
                )  # fmt: skip
                extra.append({})
            return Result(signed, envs, extra)
        # variance
        n = self.n
        var = np.asarray(fin["a.q"] if "a.q" in fin else fin["a.M2"]) / np.asarray(fin["a.n"])
        mean_c = ref["S1"] / n
        var_ref = ref["S2"] / n - mean_c**2
        signed = var - var_ref
        for j in range(k):
            envs.append(
                {**base, **base_cols[j], "S2": float(var_ref[j]), "Q": float(ref["Q"][j] / n)}
            )
            extra.append({})
        return Result(signed, envs, extra)

    def _grammar_atoms(self, k: int) -> dict:
        """The grammar's atoms the bound needs, on each of the k rows of the batch."""
        if not self.gatoms:
            return {}
        from discovery import grammar

        cols = {}
        over = getattr(self, "_over", None)
        for f in self.cols:
            a = np.repeat(self.row[f][:, None], k, axis=1)
            if over is not None and over["field"] == f:
                a[over["i"], :] = over["values"]
            cols[f] = a
        kind = {"softmax": "softmax", "attention": "attention", "variance": "variance"}[
            self.problem
        ]
        z = cols[self.cols[0]]
        v = cols.get("v")
        return grammar.evaluate(kind, z, v, names=self.gatoms)

    def _normalizer(self, fin: dict, k: int) -> np.ndarray:
        F64 = fsem.Format("float64", 53, -1022, np.float64)
        elems = {self.prog.inputs[0]: np.full((1, k), self.m)}
        y = fsem.evaluate(self.prog.output.exprs[0][1], fin, elems, F64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        return np.where((y != 0) & np.isfinite(y), 1.0 / y, np.inf)

    def accept(self, over: dict, j: int) -> None:
        f, i = over["field"], over["i"]
        self.row[f][i] = float(over["values"][j])
        s, t = self.cuts[self.block_of(i)]
        self.states[self.block_of(i)] = self._block_state(s, t, None)
        self.refs[self.block_of(i)] = self._ref_part(s, t, None)

    def exp_reference(self, i: int) -> float | None:
        """The value the element's exp argument is taken against (its block's maximum)."""
        if self.problem == "variance":
            return None
        s, t = self.cuts[self.block_of(i)]
        return float(self.row[self.cols[0]][s:t].max())


def numpy_pairwise(a: np.ndarray) -> np.ndarray:
    """numpy's float32 sum of each row of ``a`` (K, b): its pairwise summation exactly (below 8
    a chain from 0, up to 128 eight chains then three levels and the rest, above two halves);
    checked against ``np.sum`` in the tests. ``np.sum(axis=1)`` on a contiguous array is the
    same; this one is kept for the kernel models, which change where a value enters."""
    return a.sum(axis=1, dtype=F32)


class FoldTarget:
    """The loop of :mod:`discovery.fa4` (N3's model of FlashAttention-4: a left fold, numpy's
    pairwise sum in each block, the reference rescaled when a block's maximum exceeds it by
    more than τ), on K rows at once; a candidate in block b reruns the loop from block b."""

    problem = "fold"

    def __init__(self, block: int, tau: float):
        self.block, self.tau = block, tau
        self.cols = ("x",)

    def load(self, row: dict[str, np.ndarray]) -> None:
        self.row = {"x": np.asarray(row["x"], dtype=np.float64).copy()}
        self.n = self.row["x"].size
        self.m = float(self.row["x"].max())
        self.nb = math.ceil(self.n / self.block)
        self._prefix()

    def block_of(self, i: int) -> int:
        return i // self.block

    def _prefix(self) -> None:
        """The loop's state before every block, for the current row."""
        x = self.row["x"].astype(F32)[None, :]
        self.before = []
        st = (None, F32(0.0), 0.0, 0, -np.inf)
        for b in range(self.nb):
            self.before.append(st)
            st = self._step(x, b, *st)
        self.final = st
        e = np.exp(self.row["x"] - self.m)
        self.Z, self.W = e.sum(), (e * (self.m - self.row["x"])).sum()
        self.Zb = [e[s : s + self.block].sum() for s in range(0, self.n, self.block)]
        self.Wb = [
            (e * (self.m - self.row["x"]))[s : s + self.block].sum()
            for s in range(0, self.n, self.block)
        ]

    def _step(self, x: np.ndarray, b: int, r, d, lag, resc, top):
        s = b * self.block
        blk = x[:, s : s + self.block]
        bm = blk.max(axis=1)
        top = np.maximum(np.broadcast_to(np.asarray(top, dtype=np.float64), bm.shape), bm)
        if r is None:
            r = bm.copy()
            d = np.zeros(blk.shape[0], dtype=F32)
            lag = np.zeros(blk.shape[0])
            resc = np.zeros(blk.shape[0], dtype=np.int64)
        else:
            r = np.broadcast_to(r, bm.shape).astype(F32).copy()
            d = np.broadcast_to(d, bm.shape).astype(F32).copy()
            lag = np.broadcast_to(lag, bm.shape).astype(np.float64).copy()
            resc = np.broadcast_to(resc, bm.shape).astype(np.int64).copy()
            up = (bm.astype(np.float64) - r.astype(np.float64)) > self.tau
            if up.any():
                with np.errstate(all="ignore"):
                    d[up] = (d[up] * np.exp((r[up] - bm[up]).astype(F32))).astype(F32)
                r[up] = bm[up]
                resc = resc + up
        with np.errstate(all="ignore"):
            p = np.exp((blk - r[:, None]).astype(F32)).astype(F32)
            d = (d + numpy_pairwise(p)).astype(F32)
        lag = np.maximum(lag, top - r.astype(np.float64))
        return r, d, lag, resc, top

    def evaluate(self, over: dict | None = None) -> Result:
        if over is None:
            r, d, lag, resc, _ = self.final
            Z, W = np.array([self.Z]), np.array([self.W])
            k = 1
        else:
            i, vals = over["i"], np.asarray(over["values"], dtype=np.float64)
            k, b0 = len(vals), self.block_of(i)
            x = np.repeat(self.row["x"][None, :], k, axis=0)
            x[:, i] = vals
            x32 = x.astype(F32)
            st = self.before[b0]
            for b in range(b0, self.nb):
                st = self._step(x32, b, *st)
            r, d, lag, resc, _ = st
            e_old = math.exp(self.row["x"][i] - self.m)
            e_new = np.exp(vals - self.m)
            Z = self.Z - e_old + e_new
            W = self.W - e_old * (self.m - self.row["x"][i]) + e_new * (self.m - vals)
        r = np.broadcast_to(np.asarray(r, dtype=np.float64), (k,))
        d = np.broadcast_to(np.asarray(d, dtype=np.float64), (k,))
        with np.errstate(all="ignore"):
            signed = r + np.log(d) - (self.m + np.log(Z))
        lag = np.broadcast_to(np.asarray(lag, dtype=np.float64), (k,))
        resc = np.broadcast_to(np.asarray(resc), (k,))
        from discovery import fa4

        base = {
            **fpbound.ENV32,
            "n": float(self.n),
            "D": float(fa4.numpy_sum_depth(self.block)),
            "d": float(self.nb - 1),
            "lnn": math.log(self.n),
            "R": float(self.row["x"].max() - self.row["x"].min()),
            "M": float(np.abs(self.row["x"]).max()),
        }
        envs, extra = [], []
        for j in range(k):
            tau = self.tau if math.isfinite(self.tau) else float(lag[j])
            envs.append({**base, "G": float(W[j] / Z[j]), "tau": tau})
            extra.append({"lag": float(lag[j]), "rescales": int(resc[j])})
        return Result(np.where(np.isfinite(signed), signed, np.nan), envs, extra)

    def accept(self, over: dict, j: int) -> None:
        self.row["x"][over["i"]] = float(over["values"][j])
        self._prefix()

    def exp_reference(self, i: int) -> float | None:
        r = self.before[self.block_of(i)][0]
        if r is None:  # the first block: its own maximum
            s = self.block_of(i) * self.block
            return float(self.row["x"][s : s + self.block].max())
        return float(np.asarray(r).reshape(-1)[0])


# --------------------------------------------------------------------------- templates


def _pin(x: np.ndarray, R: float, top: float, keep: tuple[int, int] = (0, 1)) -> np.ndarray:
    """Clip into [top − R, top], put the maximum at ``keep[0]`` and top − R at ``keep[1]``,
    round to float32 (the range is then exactly R when top and top − R are floats)."""
    x = np.clip(x, top - R, top)
    x[keep[0]], x[keep[1]] = top, top - R
    return np.asarray(F32(x), dtype=np.float64)


def _top(rng, R: float) -> float:
    """A maximum with random low bits whose top − R is a float too."""
    t = float(F32(rng.uniform(0.05, 0.95)))
    while float(F32(t - R)) != t - R:
        t = float(F32(rng.uniform(0.05, 0.95)))
    return t


def _tiny(R: float) -> float:
    """How far below the maximum an element weighs about 2^-24 (or the range, if smaller)."""
    return min(R, 16.6)


def t_uniform(n, R, block, rng, **kw):
    top = _top(rng, R)
    return {"x": _pin(top - R * rng.random(n), R, top, (0, n - 1))}


def t_peak(n, R, block, rng, **kw):
    """One element carries the mass, at the first position (the deepest of every tree); the
    others as light as the range allows, to steer the roundings of the sums it goes through."""
    top = _top(rng, R)
    L = _tiny(R)
    x = top - L + min(L, 1.0) * 0.5 * rng.random(n)
    return {"x": _pin(x, R, top, (0, n - 1))}


def t_rising(n, R, block, rng, eps: float | None = None, **kw):
    """Block maxima rising in sequence order, so that every merge of a left fold rescales the
    running sum; the mass in the first block, its terms just above 1/2 (exp(x − m) ∈ [0.5, 0.51])
    so that every partial sum of the block sits just above a power of two, where one rounding
    is a relative error of u, not u/2; one element per later block at its maximum, the rest
    light."""
    nb = math.ceil(n / block)
    eps = eps if eps is not None else min(R / (4 * nb), 1.0 / 256)
    top = _top(rng, R)
    L = _tiny(R)
    x = np.empty(n)
    for b in range(nb):
        s, t = b * block, min((b + 1) * block, n)
        mb = top - (nb - 1 - b) * eps
        if b == 0:
            x[s:t] = mb - min(math.log(2.0), R) + 0.02 * rng.random(t - s)
            x[s : s + 2] = mb
        else:
            x[s:t] = mb - L + min(L, 1.0) * 0.5 * rng.random(t - s)
            x[s] = mb
    return {"x": _pin(x, R, top, (n - block if n > block else 0, n - 1))}


def t_dense(n, R, block, rng, eps: float | None = None, **kw):
    """Every block dense, its terms just above 1/2, and the block maxima rising: on a balanced
    merge tree every path is as long as the tree, and every merge rescales one side."""
    nb = math.ceil(n / block)
    eps = eps if eps is not None else min(R / (4 * nb), 1.0 / 256)
    top = _top(rng, R)
    x = np.empty(n)
    for b in range(nb):
        s, t = b * block, min((b + 1) * block, n)
        mb = top - (nb - 1 - b) * eps
        x[s:t] = mb - min(math.log(2.0), R) + 0.02 * rng.random(t - s)
        x[s : s + 2] = mb
    return {"x": _pin(x, R, top, (n - block if n > block else 0, n - 1))}


def t_gap(n, R, block, rng, t: float | None = None, **kw):
    """G large: one maximum, the rest at distance t ((n − 1)e^(−t) ≈ 7 by default); a distance
    just above a power of two makes the subtraction x − m round by up to u·|x − m|."""
    top = _top(rng, R)
    t = t if t is not None else math.log(max(n - 1, 2) / 7.0)
    t = min(t, 0.9 * R)
    x = top - t - 1e-4 * rng.random(n)
    return {"x": _pin(x, R, top, (0, n - 1))}


def t_gap2(n, R, block, rng, **kw):
    """t_gap at the power of two just below its default distance, plus a little."""
    t0 = math.log(max(n - 1, 2) / 7.0)
    t = 2.0 ** math.floor(math.log2(max(min(t0, 0.9 * R), 1.0))) * (1 + 1e-3)
    return t_gap(n, R, block, rng, t=t)


def t_lag(n, R, block, rng, tau: float = 0.0, **kw):
    """For the fold: the first block sets the reference; every later block's maximum sits just
    under reference + τ, so nothing rescales and every element is read against a reference
    lagging by about τ; the mass in the later blocks."""
    top = _top(rng, R)
    ref = top - (tau if math.isfinite(tau) else 8.0) * 0.999
    x = np.empty(n)
    x[:block] = ref - 0.05 * rng.random(min(block, n))
    x[0] = ref
    x[block:] = top - 0.05 * rng.random(max(n - block, 0))
    if n > block:
        x[block] = top
    return {"x": _pin(x, R, top, (block if n > block else 0, n - 1))}


def t_lagtie(n, R, block, rng, tau: float = 0.0, **kw):
    """t_lag with every rounding that scales with the lag on one side. The reference ref = −0.75·P
    (P the power of two below τ, or τ/2 when τ is one) has the last bit P·2^-24, so x − ref for
    x ∈ [0.25P, P) is a multiple of that bit: placed at P + m·2^-23·P + P·2^-24 with m odd, it
    is a tie that rounds up by P·2^-24 = u·P (the mass's exp too big by u·P). The last block's
    maximum sits at ref + Q + m'·2^-23·Q + Q·2^-24 (m' even, Q a power of two, the distance above
    τ), so the one rescale's exponent is a tie whose magnitude rounds down: the rescaled sum too
    big by u·Q more. Q is the largest power of two that leaves the mass ≥ 64 times the last
    block's maximum."""
    if not math.isfinite(tau) or tau < 0.25 or n < 3 * block:
        return t_lag(n, R, block, rng, tau=tau)
    P = 2.0 ** math.floor(math.log2(tau))
    if P == tau:
        P = tau / 2
    ulp, half = P * 2.0**-23, P * 2.0**-24
    ref = -0.75 * P
    hi = min(tau, 1.75 * P) * (1 - 1e-6)
    m_hi = int((hi - P - half) // ulp)
    m_lo = max(0, m_hi - 2**19)
    nb = math.ceil(n / block)
    mass = np.arange(block, (nb - 1) * block)
    m = rng.integers(m_lo // 2, m_hi // 2 + 1, size=mass.size) * 2 + 1
    m = np.minimum(m, m_hi if m_hi % 2 else m_hi - 1)
    xm = ref + P + m * ulp + half
    top_mass = float(xm.max() - ref)
    best = None
    for Q in (P, 2 * P, 4 * P, 8 * P):
        lo = max(Q, tau)
        mp = math.ceil((lo - Q) / (Q * 2.0**-23)) + 1
        mp += mp % 2
        dist = Q + mp * Q * 2.0**-23 + Q * 2.0**-24
        if dist >= 2 * Q or dist <= tau:
            continue
        if mass.size * math.exp(top_mass - dist) < 64:
            continue
        bm = ref + dist
        if float(F32(bm)) != bm or float(F32(bm - ref)) == bm - ref:
            continue
        best = bm
    if best is None:
        return t_lag(n, R, block, rng, tau=tau)
    x = best - R + 0.5 * rng.random(n)
    x[0] = ref
    x[mass] = xm
    x[(nb - 1) * block] = best
    x = np.asarray(F32(x), dtype=np.float64)
    assert np.all(F32(x[mass]) == x[mass]) and float(x[0]) == ref
    return {"x": _pin(x, R, best, ((nb - 1) * block, (nb - 1) * block + 1))}


def t_values(scores: Callable) -> Callable:
    """Attention: the scores of a softmax template, the values near one (aligned: every term of
    the weighted sum adds on the same side)."""

    def make(n, R, block, rng, **kw):
        s = scores(n, R, block, rng, **kw)["x"]
        v = np.asarray(F32(1.0 + 0.25 * rng.random(n)), dtype=np.float64)
        return {"s": s, "v": v}

    make.__name__ = f"values-{scores.__name__}"
    return make


def t_offset(n, R, block, rng, **kw):
    """Variance: a mean far from zero (the level), the spread R."""
    c = float(F32(1000.0 + rng.random()))
    x = c + R * (rng.random(n) - 0.5)
    x[0], x[1] = c + R / 2, c - R / 2
    return {"x": np.asarray(F32(x), dtype=np.float64)}


def t_twocluster(n, R, block, rng, **kw):
    c = float(F32(100.0 + rng.random()))
    x = np.where(rng.random(n) < 0.5, c, c + R) + 1e-3 * R * rng.random(n)
    x[0], x[1] = c, c + R
    return {"x": np.asarray(F32(x), dtype=np.float64)}


TEMPLATES = {
    "softmax": (t_peak, t_rising, t_dense, t_gap, t_gap2, t_uniform),
    "fold": (t_lag, t_lagtie, t_peak, t_rising, t_dense, t_gap, t_gap2),
    "attention": (
        t_values(t_peak),
        t_values(t_rising),
        t_values(t_dense),
        t_values(t_gap),
        t_values(t_uniform),
    ),
    "variance": (t_offset, t_twocluster, t_uniform),
}

# --------------------------------------------------------------------------- the construction


DENSE = 64  # ulps scanned on each side of a block's maximum


def _is_block_max(target, i: int) -> bool:
    main = target.row[target.cols[0]]
    s = target.block_of(i) * target.block
    return bool(main[i] == main[s : s + target.block].max())


def _candidates(target, i: int, field: str, sign: int, k_ulp: int, pinned: set) -> np.ndarray:
    v = target.row[field][i]
    c = [F32(v), *ulp_ladder(v, k_ulp)]
    if field == target.cols[0] and target.problem != "variance" and _is_block_max(target, i):
        # a block's maximum sets the arguments of the merges' exps (and of every exp of its
        # block): those arguments are differences of floats, on a grid much coarser than the
        # floats near them, so the ladder rarely lands where exp errs most; scan them densely
        c += list(ulp_neighbours(v, DENSE))
    if field in ("x", "s") and target.problem != "variance":
        ref = target.exp_reference(i)
        if ref is not None:
            t = float(F32(F32(v) - F32(ref)))
            for a in near_extremes(t, sign):
                c.append(F32(F32(ref) + F32(a)))
    c = np.unique(np.array(c, dtype=F32)).astype(np.float64)
    main = target.row[target.cols[0]]
    if field == target.cols[0] and target.problem != "variance":
        hi, lo = float(main.max()), float(main.min())
        c = c[(c < hi) & (c > lo)] if i not in pinned else c[:1]
        if c.size == 0 or not np.any(c == v):
            c = np.concatenate([[v], c])
    elif target.problem == "variance":
        hi, lo = float(main.max()), float(main.min())
        c = c[(c <= hi) & (c >= lo)]
        if not np.any(c == v):
            c = np.concatenate([[v], c])
    return c


def ratio_of(res: Result, b: bound.Bound, sign: int) -> np.ndarray:
    q = np.full(res.signed.shape, -np.inf)
    for j, env in enumerate(res.env):
        B = b.value(env)
        s = res.signed[j]
        if math.isfinite(s) and B > 0:
            q[j] = sign * s / B
    return q


def construct(
    target,
    b: bound.Bound,
    row: dict[str, np.ndarray],
    sign: int,
    sweeps: int = 3,
    k_ulp: int = 4,
    pinned: tuple[int, ...] = (),
    seconds: float = 1e9,
) -> dict:
    """Element by element, keep the candidate that pushes sign·error/B furthest."""
    target.load(row)
    pin = set(pinned)
    main = target.row[target.cols[0]]
    pin |= {int(np.argmax(main)), int(np.argmin(main))}
    cur = float(ratio_of(target.evaluate(), b, sign)[0])
    t0, sweeps_done = time.time(), 0
    for _sweep in range(sweeps):
        gained = 0.0
        for i in range(target.n):
            if i in pin:
                continue
            for field in target.cols:
                vals = _candidates(target, i, field, sign, k_ulp, pin)
                if vals.size < 2:
                    continue
                over = {"i": i, "field": field, "values": vals}
                q = ratio_of(target.evaluate(over), b, sign)
                j = int(np.argmax(q))
                if q[j] > cur:
                    gained += q[j] - cur
                    cur = float(q[j])
                    target.accept(over, j)
            if time.time() - t0 > seconds:
                break
        sweeps_done += 1
        if gained <= 1e-12 or time.time() - t0 > seconds:
            break
    res = target.evaluate()
    return {
        "ratio": cur,
        "signed_error": float(res.signed[0]),
        "env": res.env[0],
        "extra": res.extra[0],
        "row": {k: v.copy() for k, v in target.row.items()},
        "sweeps": sweeps_done,
        "seconds": round(time.time() - t0, 1),
    }


# --------------------------------------------------------------------------- the reference again


def exact_error(problem: str, prog, target, row: dict) -> float | None:
    """The run's error against mpmath (160 bits): the signed error of the certified quantity
    with the reference computed exactly (softmax and the fold; attention and variance through
    fsem.reference)."""
    import mpmath

    mpmath.mp.prec = 160
    if problem in ("softmax", "fold"):
        x = row["x"]
        m = mpmath.mpf(float(x.max()))
        Z = mpmath.fsum(mpmath.exp(mpmath.mpf(float(t)) - m) for t in x.tolist())
        target.load(row)
        res = target.evaluate()
        approx = float(res.signed[0])
        # the float64 reference the construction used
        x64 = x - float(x.max())
        Z64 = np.exp(x64).sum()
        return approx + float(math.log(Z64) - mpmath.log(Z))
    if problem == "attention":
        el = {"s": row["s"][:, None], "v": row["v"][:, None]}
        ref = fsem.reference("attention", el, exact=True)
        target.load(row)
        res = target.evaluate()
        o_hat = float(res.signed[0]) + float(fsem.reference("attention", el, exact=False)["o"][0])
        return o_hat - float(ref["o"][0])
    el = {"x": row["x"][:, None]}
    ref = fsem.reference("variance", el, exact=True)
    target.load(row)
    res = target.evaluate()
    v_hat = float(res.signed[0]) + float(res.env[0]["S2"])
    return v_hat - float(ref["var_q"])


# --------------------------------------------------------------------------- tables


def _library(module: str) -> ir.Program:
    return {m: prog for m, _, prog in fptable.library()}[module]


@dataclasses.dataclass(frozen=True)
class Spec:
    """One table: the program, the bound, the targets per cell."""

    name: str
    problem: str  # the target's kind: softmax, fold, attention, variance
    bound_text: str
    bound_problem: str
    module: str = ""
    taus: tuple = ()


def _specs() -> dict[str, Spec]:
    from discovery import fa4, gaprun

    # Welford: the bound proved again in the closed sandbox of M6 (results/m6/m3-sonnet)
    welford = "3*(d+D+6)*u*S2 + 30*(d+1)*(d+D+6)*u*M^2 + 20*(d+1)^2*eta*(1+R)^2"
    fa4_taus = (0.0, 8 * math.log(2.0))
    return {
        "softmax": Spec("softmax", "softmax", gaprun.B_GAP, "softmax", "SoftmaxOnline"),
        "fold": Spec("fold", "fold", fa4.B_FA4, "policy", taus=fa4_taus),
        "attention": Spec("attention", "attention", gaprun.B_ATT, "attention", "AttentionOnline"),
        "welford": Spec("welford", "variance", welford, "variance", "VarianceWelford"),
    }


SPECS = _specs()


def make_target(spec: Spec, block: int, order: str, tau: float | None = None):
    if spec.problem == "fold":
        return FoldTarget(block, tau if tau is not None else 0.0)
    return IRTarget(spec.problem, _library(spec.module), block, order)


def cell(args: tuple) -> dict:
    """One cell of a table: every template, both signs, the worst kept; measured again. A ninth
    element of ``args``, if given, prefixes the worst row's file name (runs apart from the main
    tables keep their own rows)."""
    spec_name, n, R, block, order, tau, sweeps, seed = args[:8]
    prefix = args[8] if len(args) > 8 else ""
    spec = SPECS[spec_name]
    b = bound.parse(spec.bound_text, spec.bound_problem)
    target = make_target(spec, block, order, tau)
    best: dict = {"ratio": -math.inf}
    tried = []
    for tmpl in TEMPLATES[spec.problem]:
        for sign in (+1, -1):
            rng = np.random.default_rng(seed + 1000 * n + int(R) + (7 if sign < 0 else 0))
            row = tmpl(n, R, block, rng, tau=tau if tau is not None else 0.0)
            got = construct(target, b, row, sign, sweeps=sweeps)
            tried.append(
                {
                    "template": tmpl.__name__,
                    "sign": sign,
                    "ratio": got["ratio"],
                    "seconds": got["seconds"],
                }
            )
            if got["ratio"] > best["ratio"]:
                best = {**got, "template": tmpl.__name__, "sign": sign}
    env = best["env"]
    B = b.value(env)
    exact = exact_error(spec.problem, None, target, best["row"])
    out = {
        "table": spec_name,
        "n": n,
        "R": R,
        "block": block,
        "order": order,
        "tau": tau,
        "template": best["template"],
        "sign": best["sign"],
        "ratio": best["ratio"],
        "ratio_exact": (best["sign"] * exact / B) if exact is not None else None,
        "tightness": 1.0 / best["ratio"] if best["ratio"] > 0 else math.inf,
        "error_u": abs(best["signed_error"]) / U,
        "B_u": B / U,
        "G": env.get("G"),
        "d": env.get("d"),
        "D": env.get("D"),
        "extra": best["extra"],
        "tried": tried,
        "seconds": round(sum(t["seconds"] for t in tried), 1),
    }
    rows = OUT / "rows"
    rows.mkdir(parents=True, exist_ok=True)
    tag = f"{prefix}{spec_name}-n{n}-R{int(R)}-b{block}-{order}" + (
        f"-tau{tau:.3f}" if tau is not None else ""
    )
    np.savez_compressed(
        rows / f"{tag}.npz", **{k: v.astype(np.float32) for k, v in best["row"].items()}
    )
    out["row_file"] = f"rows/{tag}.npz"
    return out


def table(spec_name: str, cells: list[tuple], workers: int = 16, out: Path | None = None) -> dict:
    out = out or OUT / f"{spec_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(cell, cells):
            rows.append(r)
            print(
                json.dumps(
                    {
                        k: r[k]
                        for k in (
                            "n",
                            "R",
                            "block",
                            "order",
                            "tau",
                            "template",
                            "tightness",
                            "error_u",
                            "B_u",
                            "G",
                        )
                    }
                ),
                flush=True,
            )
            out.write_text(
                json.dumps({"spec": dataclasses.asdict(SPECS[spec_name]), "cells": rows}, indent=1),
                "utf-8",
            )
    return {"cells": rows}


def plan(spec_name: str, sweeps: int = 3) -> list[tuple]:
    """By R at n = 4096, and by n at R = 30; blocks of 256 (and 128 for the fold), left and
    balanced orders (the fold is a left fold)."""
    spec = SPECS[spec_name]
    cells = []
    orders = ("left",) if spec.problem == "fold" else ("left", "balanced")
    blocks = (128, 256) if spec.problem == "fold" else (256,)
    taus = spec.taus or (None,)
    for tau in taus:
        for block in blocks:
            for order in orders:
                for R in RANGES:
                    cells.append((spec_name, 4096, R, block, order, tau, sweeps, 0))
                for n in NS:
                    if n != 4096:
                        cells.append((spec_name, n, 30.0, block, order, tau, sweeps, 0))
    return cells


def rescore() -> dict:
    """Every saved worst row (``rows/<table>-n<n>-R<R>-b<block>-<order>[-tau<τ>].npz``) measured
    again against its table's bound: the error, B and the tightness the cell found, for the cells
    a table run has finished but not yet written (``table`` writes its results in order). Writes
    ``rescored.json``."""
    out = []
    pat = re.compile(r"^(?P<prefix>extra-)?(?P<spec>[a-z]+)-n(?P<n>\d+)-R(?P<R>\d+)-b(?P<b>\d+)-"
                     r"(?P<order>left|balanced)(?:-tau(?P<tau>[0-9.]+))?\.npz$")  # fmt: skip
    for f in sorted((OUT / "rows").glob("*.npz")):
        m = pat.match(f.name)
        if not m:
            continue
        spec = SPECS[m["spec"]]
        tau = None if m["tau"] is None else float(m["tau"])
        if tau is not None and abs(tau - 8 * math.log(2.0)) < 1e-3:
            tau = 8 * math.log(2.0)
        b = bound.parse(spec.bound_text, spec.bound_problem)
        target = make_target(spec, int(m["b"]), m["order"], tau)
        with np.load(f) as z:
            row = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
        target.load(row)
        res = target.evaluate()
        signed, env = float(res.signed[0]), res.env[0]
        B = b.value(env)
        out.append(
            {
                "row_file": f"rows/{f.name}",
                "table": m["spec"],
                "n": int(m["n"]),
                "R": float(m["R"]),
                "block": int(m["b"]),
                "order": m["order"],
                "tau": tau,
                "error_u": abs(signed) / U,
                "B_u": B / U,
                "tightness": B / abs(signed) if signed else math.inf,
                "G": env.get("G"),
                "extra": (res.extra[0] if res.extra else {}),
            }
        )
    rec = {"method": "each saved worst row evaluated again by its table's target", "rows": out}
    (OUT / "rescored.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--table", choices=sorted(SPECS))
    ap.add_argument("--sweeps", type=int, default=10)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--extremes", action="store_true", help="build the exp table only")
    ap.add_argument("--tau", action="store_true", help="the fold's error against τ")
    ap.add_argument("--summary", action="store_true", help="the tables by R and n in one file")
    ap.add_argument(
        "--rescore",
        action="store_true",
        help="measure every saved worst row again (rows/*.npz): the cells a table run finished "
        "but has not written yet (its results are written in order)",
    )
    ap.add_argument(
        "--extra",
        choices=("fold-fa4tau", "attention-balanced"),
        help="cells by R at n = 4,096 in their own file: the fold at τ = 8 ln 2, or the "
        "balanced attention (--sweeps applies)",
    )
    args = ap.parse_args(argv)
    if args.extra:
        if args.extra == "fold-fa4tau":
            tau, spec, block, order = 8 * math.log(2.0), "fold", 128, "left"
        else:
            tau, spec, block, order = None, "attention", 256, "balanced"
        cells = [(spec, 4096, R, block, order, tau, args.sweeps, 0, "extra-") for R in RANGES]
        table(spec, cells, args.workers, out=OUT / f"{args.extra}.json")
        return 0
    if args.rescore:
        rec = rescore()
        for r in rec["rows"]:
            print(r["row_file"], round(r["tightness"], 2), round(r["error_u"], 2), r["G"])
        return 0
    if args.summary:
        for name, t in summary().items():
            for key, g in t["groups"].items():
                print(
                    name,
                    key,
                    "by R:",
                    {r: v["tightness"] for r, v in g["by_R"].items()},
                    "by n:",
                    {n: v["tightness"] for n, v in g["by_n"].items()},
                )
        return 0
    if args.tau:
        rec = tau_sweep(args.workers)
        for r in rec["rows"]:
            print(
                round(r["tau"], 3),
                round(r["error_u"], 2),
                round(r["lag"] or 0, 3),
                r["template"],
                "lag rows",
                round(r["lag_rows"]["error_u"], 2),
                r["lag_rows"]["template"],
            )
        return 0
    if args.extremes:
        ext = exp_extremes()
        print({k: v.size for k, v in ext.items()})
        return 0
    table(args.table, plan(args.table, args.sweeps), args.workers)
    return 0


# --------------------------------------------------------------------------- the fold against τ


def tau_cell(args: tuple) -> dict:
    """N3's fold at one τ: rows built with the reference lagging near τ (t_lag) and the other
    templates, both signs; the worst error, its lag, and its ratio to B_FA4."""
    tau, n, block, sweeps, seed = args
    from discovery import fa4

    b = bound.parse(fa4.B_FA4, "policy")
    target = FoldTarget(block, tau)
    best, lag_rows = None, None
    raw = {}
    # the lag held near τ (with and without the ties), the rescales, one heavy key
    for tmpl in (t_lag, t_lagtie, t_rising, t_peak):
        for sign in (1, -1):
            rng = np.random.default_rng(seed + int(10 * tau) + (3 if sign < 0 else 0))
            row = tmpl(n, 30.0, block, rng, tau=tau)
            if tmpl is t_lagtie:
                target.load(row)
                raw[sign] = float(target.evaluate().signed[0]) / U
            got = construct(target, b, row, sign, sweeps=sweeps)
            err = abs(got["signed_error"])
            if best is None or err > best["error"]:
                best = {"error": err, "template": tmpl.__name__, "sign": sign, **got}
            if tmpl in (t_lag, t_lagtie) and (lag_rows is None or err > lag_rows["error"]):
                lag_rows = {"error": err, "lag": got["extra"].get("lag"), "template": tmpl.__name__}
    env = best["env"]
    return {
        "tau": tau,
        "n": n,
        "block": block,
        "template": best["template"],
        "error_u": best["error"] / U,
        "lag": best["extra"].get("lag"),
        "rescales": best["extra"].get("rescales"),
        "B_FA4_u": b.value(env) / U,
        "G": env.get("G"),
        "lag_rows": {
            "error_u": lag_rows["error"] / U,
            "lag": lag_rows["lag"],
            "template": lag_rows["template"],
            "ties_before_search_u": raw,
        },
    }


def tau_sweep(workers: int = 8, sweeps: int = 3) -> dict:
    """The review of 29 Nov: "error flat in τ up to 16" was an artifact (the worst rows had lag
    0); with the lag held near τ the error grows about linearly. Measured again here."""
    taus = (0.0, 1.0, 2.0, 4.0, 8 * math.log(2.0), 8.0, 12.0, 16.0)
    cells = [(tau, 4096, 128, sweeps, 0) for tau in taus]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(tau_cell, cells))
    rec = {"B": "B_FA4", "rows": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fold-tau.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def summary() -> dict:
    """T1's tables in one place: tightness by R (n = 4,096) and by n (R = 30) for each table,
    order, block and τ, with G (and the lag, for the fold) beside, from the cells done so far."""
    out: dict = {}
    for name in ("softmax", "fold", "attention", "welford"):
        path = OUT / f"{name}.json"
        if not path.exists():
            continue
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        groups: dict = {}
        for c in cells:
            tau = c.get("tau")
            key = f"{c['order']}, block {c['block']}" + ("" if tau is None else f", tau {tau:.3f}")
            g = groups.setdefault(key, {"by_R": {}, "by_n": {}})
            row = {
                "tightness": round(c["tightness"], 3),
                "G": None if c.get("G") is None else round(c["G"], 3),
                "lag": (c.get("extra") or {}).get("lag"),
                "error_u": round(c["error_u"], 2),
                "B_u": round(c["B_u"], 2),
                "template": c["template"],
            }
            if c["n"] == 4096:
                g["by_R"][str(c["R"])] = row
            if c["R"] == 30.0:
                g["by_n"][str(c["n"])] = row
        out[name] = {
            "B": json.loads(path.read_text(encoding="utf-8"))["spec"]["bound_text"],
            "groups": groups,
        }
    (OUT / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    raise SystemExit(main())
