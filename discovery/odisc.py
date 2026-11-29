# ruff: noqa: E501
"""T3 of the oracle plan (29 Nov, evening): the discovery as a well-posed problem, its data and its
mechanical baseline.

The data are the exact first-order oracle (``oracle.py``), per rounding unit: S_u and S_ue, the
dimensionless functionals the error's first order is made of, on a grid of row lengths, block
sizes, merge-tree shapes, logit ranges and positions of the mass. No float32 adversary.

The atoms (grammar version 2, fixed here before any loop ran; diary, 29 Nov 17:35 UTC), all
generated, none written for one program:

* element atoms ``E[g·φ]`` = Σ_i w_i·g_i·φ_i, with w the softmax weights (the softmax, the
  attention) or 1/n (the variance); g a data factor (1 and the first and second moments of the
  main variable about its top, mean and weighted mean; for the attention the values about zero,
  their mean and the output, and the products of one of each); φ a path functional of the trees:
  1, a_i (the additions on i's path in its block), d_i (its block's depth in the merge tree),
  a_i·d_i, d_i²;
* node atoms ``N[h]`` = Σ_v P_v·h_v over the merge nodes v, P_v the node's weight (Σ of w over its
  elements), h_v ∈ {1, |c_v − c|, |c_v|, |c_v − c|·|c_v|}, c_v the node's weighted mean of the main
  variable (the values for the attention), c the row's;
* counts: 1, D, d, n.

The mechanical baseline, no model: per unit, a sequentially thresholded least-squares fit of S on
the atoms; if the residual vanishes (relative 10⁻⁸ on every row) the closed form is in the atoms'
span and the fit has found it. Otherwise a nonnegative least-squares fit, scaled up to cover every
row, is a valid first-order bound on the grid; its tightness is its largest ratio to the oracle.

    python -m discovery.odisc --target softmax      # results/o3/softmax-oracle.json, baseline
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from discovery import oracle as O

OUT = Path(__file__).resolve().parent / "results" / "o3"
VERSION = 2

# --------------------------------------------------------------------------- the grid


def grid(target: str) -> list[dict]:
    cells = []
    for n, b in ((64, 8), (64, 16), (128, 16), (128, 32), (256, 32)):
        nb = n // b
        for tree in ("balanced", "left", "right", "random0", "random1"):
            for R in ((4.0, 30.0, 1000.0) if target != "welford" else (5.0, 100.0, 1000.0)):
                for mass in ("random", "sink-first", "sink-last", "sink-middle"):
                    cells.append({"n": n, "block": b, "blocks": nb, "tree": tree, "R": R, "mass": mass})
    return cells


def _tree(name: str, nb: int, seed: int):
    if name == "balanced":
        return O.balanced_tree(nb)
    if name == "left":
        return O.left_tree(nb)
    if name == "right":
        return O.right_tree(nb)
    return O.random_tree(nb, np.random.default_rng(seed + (0 if name == "random0" else 1)))


def _data(target: str, cell: dict, rng: np.random.Generator) -> tuple:
    n, b, nb = cell["n"], cell["block"], cell["blocks"]
    pos = {"sink-first": 0, "sink-last": (nb - 1) * b, "sink-middle": (nb // 2) * b + b // 3}
    if target in ("softmax", "attention"):
        x = -cell["R"] * rng.random(n)
        if cell["mass"] in pos:
            x = np.minimum(x, -cell["R"] / 3)  # the rest well below: the sink carries the mass
            x[pos[cell["mass"]]] = 0.0
        else:
            x[int(rng.integers(n))] = 0.0
        x = np.asarray(np.float32(x), dtype=np.float64)
        if target == "softmax":
            return (x,)
        v = np.asarray(np.float32(rng.standard_normal(n)), dtype=np.float64)
        return (x, v)
    level = cell["R"]
    means = rng.random(nb) * 10
    if cell["mass"] in pos:
        means[pos[cell["mass"]] // b] += 40  # one block's mean apart
    x = level + np.repeat(means, b) + 2 * rng.standard_normal(n)
    return (np.asarray(np.float32(x), dtype=np.float64),)


# --------------------------------------------------------------------------- the atoms (version 2)


def _paths(cuts, t, n: int) -> tuple[np.ndarray, np.ndarray]:
    dep = O.leaf_depths(t)
    a = np.zeros(n)
    d = np.zeros(n)
    for k, (s, e) in enumerate(cuts):
        a[s:e] = O.additions_on_path(e - s)
        d[s:e] = dep[k]
    return a, d


def atoms(target: str, data: tuple, cuts, t) -> dict[str, float]:
    if target == "attention":
        z, vals = data
    else:
        (z,) = data
        vals = None
    n = z.size
    if target == "welford":
        w = np.full(n, 1.0 / n)
        main = z
    else:
        e = np.exp(z - z.max())
        w = e / e.sum()
        main = z if vals is None else vals
    top, avg = float(z.max()), float(z.mean())
    wav = float(np.sum(w * z))
    g: dict[str, np.ndarray] = {"1": np.ones(n)}
    for cname, c in (("top", top), ("avg", avg), ("wav", wav)):
        if target == "welford" and cname == "wav":
            continue
        g[f"|z-{cname}|"] = np.abs(z - c)
        g[f"|z-{cname}|^2"] = (z - c) ** 2
    if target == "welford":
        g["|z|"] = np.abs(z)
        g["|z|*|z-avg|"] = np.abs(z) * np.abs(z - avg)
    if vals is not None:
        out = float(np.sum(w * vals))
        vfac = {"|v|": np.abs(vals), "|v-avg|": np.abs(vals - vals.mean()), "|v-out|": np.abs(vals - out)}
        g.update(vfac)
        for zk in ("|z-top|",):
            for vk, vv in vfac.items():
                g[f"{zk}*{vk}"] = g[zk] * vv
    a, d = _paths(cuts, t, n)
    phis = {"1": np.ones(n), "a": a, "d": d, "a*d": a * d, "d^2": d * d}
    A: dict[str, float] = {}
    for gk, gv in g.items():
        for pk, pv in phis.items():
            A[f"E[{gk}*{pk}]"] = float(np.sum(w * gv * pv))
    # node atoms over the merge nodes
    cbar = float(np.sum(w * main))
    nodes = {"1": 0.0, "|c_v-c|": 0.0, "|c_v|": 0.0, "|c_v-c|*|c_v|": 0.0}
    for (la, _lb), (_ra, rb) in O._internal(t, cuts):
        Pv = float(np.sum(w[la:rb]))
        cv = float(np.sum(w[la:rb] * main[la:rb])) / Pv if Pv > 0 else 0.0
        nodes["1"] += Pv
        nodes["|c_v-c|"] += Pv * abs(cv - cbar)
        nodes["|c_v|"] += Pv * abs(cv)
        nodes["|c_v-c|*|c_v|"] += Pv * abs(cv - cbar) * abs(cv)
    for k, v in nodes.items():
        A[f"N[{k}]"] = v
    A["D"] = float(max(a))
    A["d"] = float(O.tree_depth(t))
    A["n"] = float(n)
    # a term may carry two functionals and counts: the data atoms times D and d, and, for the
    # attention, |o| times the path atoms
    for k in [k for k in A if k.startswith("E[") and k.endswith("*1]")]:
        A[f"D*{k}"] = A["D"] * A[k]
        A[f"d*{k}"] = A["d"] * A[k]
    if vals is not None:
        lout = abs(float(np.sum(w * vals)))
        A["Lout"] = lout
        for pk in ("a", "d"):
            A[f"Lout*E[1*{pk}]"] = lout * A[f"E[1*{pk}]"]
        A["Lout*D"] = lout * A["D"]
        A["Lout*d"] = lout * A["d"]
    return A


# --------------------------------------------------------------------------- the dataset


def model_for(target: str):
    if target == "softmax":
        prob, prog = O.library("SoftmaxOnline")
        return O.ir_model(prob, prog), "ir"
    if target == "welford":
        prob, prog = O.library("VarianceWelford")
        return O.ir_model(prob, prog), "ir"
    return O.attention_shared, "hand"


def dataset(target: str, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    model, kind = model_for(target)
    rows = []
    for k, cell in enumerate(grid(target)):
        data = _data(target, cell, rng)
        cuts = [(i, i + cell["block"]) for i in range(0, cell["n"], cell["block"])]
        t = _tree(cell["tree"], cell["blocks"], seed + k)
        orc = O.oracle(model, *data, cuts=cuts, t=t) if kind == "ir" else O.oracle(model, *data, cuts, t)
        rows.append({**cell, "S": orc.S, "atoms": atoms(target, data, cuts, t)})
    return {"target": target, "grammar_version": VERSION, "rows": rows}


# --------------------------------------------------------------------------- the mechanical baseline


def nnls(A: np.ndarray, b: np.ndarray, tol: float = 1e-12, maxiter: int = 500) -> np.ndarray:
    """Lawson and Hanson's active-set nonnegative least squares."""
    m, n = A.shape
    x = np.zeros(n)
    P: list[int] = []
    w = A.T @ (b - A @ x)
    it = 0
    while it < maxiter:
        it += 1
        Rset = [j for j in range(n) if j not in P]
        if not Rset or max(w[Rset]) <= tol:
            break
        j = max(Rset, key=lambda q: w[q])
        P.append(j)
        while True:
            s = np.zeros(n)
            s[P] = np.linalg.lstsq(A[:, P], b, rcond=None)[0]
            if np.all(s[P] > 0):
                x = s
                break
            neg = [q for q in P if s[q] <= 0]
            alpha = min(x[q] / (x[q] - s[q]) for q in neg if x[q] - s[q] != 0) if neg else 0.0
            x = x + alpha * (s - x)
            P = [q for q in P if x[q] > tol]
            x[[q for q in range(n) if q not in P]] = 0.0
        w = A.T @ (b - A @ x)
    return x


def stlsq(A: np.ndarray, b: np.ndarray, names: list[str], thresh: float = 1e-6) -> tuple[dict[str, float], float]:
    """Sequentially thresholded least squares on normalized columns; the support, its exact
    coefficients and the largest relative residual over the rows."""
    norms = np.linalg.norm(A, axis=0)
    keep = [j for j in range(A.shape[1]) if norms[j] > 0]
    for _ in range(20):
        An = A[:, keep] / norms[keep]
        c = np.linalg.lstsq(An, b, rcond=None)[0]
        small = [keep[i] for i in range(len(keep)) if abs(c[i]) < thresh * np.max(np.abs(c))]
        if not small:
            break
        keep = [j for j in keep if j not in small]
    coef = np.linalg.lstsq(A[:, keep], b, rcond=None)[0]
    res = np.max(np.abs(A[:, keep] @ coef - b) / np.abs(b))
    return {names[j]: float(coef[i]) for i, j in enumerate(keep)}, float(res)


def _dedup(names: list[str], A: np.ndarray) -> tuple[list[str], np.ndarray]:
    seen: dict[bytes, int] = {}
    keep = []
    for j in range(A.shape[1]):
        key = np.round(A[:, j] / (np.linalg.norm(A[:, j]) or 1.0), 12).tobytes()
        if key in seen or np.linalg.norm(A[:, j]) == 0:
            continue
        seen[key] = j
        keep.append(j)
    return [names[j] for j in keep], A[:, keep]


def baseline(rec: dict) -> dict:
    rows = rec["rows"]
    names = list(rows[0]["atoms"])
    A = np.array([[r["atoms"][k] for k in names] for r in rows])
    names, A = _dedup(names, A)
    out = {}
    for unit in sorted({u for r in rows for u in r["S"]}):
        b_all = np.array([r["S"].get(unit, 0.0) for r in rows])
        if np.all(b_all == 0):
            continue
        # rows where the unit's first order is negligible (a sink with all the mass: its value is
        # the output, so |v − o| vanishes) say nothing about a closed form and make any ratio
        # infinite: they are left out of the fits and the tightness, and counted
        live = b_all > 1e-9 * np.max(b_all)
        b = b_all[live]
        A_u = A[live]
        exact, res = stlsq(A_u, b, names)
        # a valid bound: nonnegative least squares, scaled to cover every row
        x = nnls(A_u, b)
        f = A_u @ x
        ok = f > 0
        scale = float(np.max(b[ok] / f[ok])) if np.all(ok) else math.inf
        tight = float(np.max(scale * f / b)) if math.isfinite(scale) else math.inf
        out[unit] = {
            "rows": int(live.sum()),
            "rows_left_out_negligible": int((~live).sum()),
            "atoms": len(names),
            "exact_fit": {k: round(v, 9) for k, v in exact.items() if abs(v) > 1e-9},
            "exact_fit_largest_relative_residual": res,
            "closed_form_in_span": res < 1e-8,
            "nnls_bound": {names[j]: round(float(scale * x[j]), 6) for j in range(len(names)) if x[j] > 0},
            "nnls_bound_tightness": tight,
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target", choices=("softmax", "attention", "welford"), required=True)
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    rec = dataset(args.target)
    (OUT / f"{args.target}-oracle.json").write_text(json.dumps(rec), encoding="utf-8")
    base = baseline(rec)
    (OUT / f"{args.target}-baseline.json").write_text(json.dumps(base, indent=1), encoding="utf-8")
    for unit, r in base.items():
        print(args.target, unit, "in span:", r["closed_form_in_span"], f"residual {r['exact_fit_largest_relative_residual']:.1e}", r["exact_fit"] if r["closed_form_in_span"] else "", "| NNLS bound tightness", round(r["nnls_bound_tightness"], 3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
