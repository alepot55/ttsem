# ruff: noqa: E501
"""Step 6 of the night of 29-30 Nov: T3 without a model.

Part 1, T3's two new targets, the FA4 kernel (``oracle.kernel_fa4``, the carried sum in lane 0)
and the split-KV combine (``combine_fa4`` below, ``kfold.fcombine`` in Lean): the data (the exact
first-order oracle by reverse mode on a grid), then ``odisc``'s mechanical baseline (the exact fit,
the NNLS cover, the LP cover with its dual certificate), on the atoms of grammar version 2 written
for these targets (the softmax's: z the natural logits, w their softmax weights; the path
functionals a, the additions on an element's path in its block, and k, the blocks visited after
its block, the fold's depth), then with the atoms the targets' closed forms add (``kclosed`` and
``combine_closed``): the level of the logits, which version 2 has no atom for, and the masses by
position.

Part 2, the attention and Welford (``results/o3``): which atoms beyond version 2 bring the LP cover
near 1.0 of the oracle (1.676 and 1.950 for the attention's u and ue, 1.598 for Welford's u). The
candidates are the terms of the closed forms (``oracle.attention_shared_closed``,
``oracle.welford_closed``) that version 2 does not have, each a functional of the row and the
tree; they are added greedily, each time the one that lowers the LP's certified optimum most,
until the cover is within 1.01 or nothing lowers it by 10⁻³. The list is what the proponent must be
able to invent.

    python -m discovery.odisc_kc      # results/o3/kernel-*.json, combine-*.json, extra-atoms.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from discovery import fa4kernel, fa4sheet, kclosed, odisc
from discovery import oracle as O

OUT = Path(__file__).resolve().parent / "results" / "o3"
LN2 = math.log(2.0)

# --------------------------------------------------------------------------- the combine's model


def combine_fa4(A, Ls, c: float, inner: str = "pairwise"):
    """``kfold.fcombine``: M = max L; each weight exp2(fl(fl(L·c) − fl(M·c))) with relative error
    ue (each term rounds its own M·c, as the Lean model lets it); the weights added along fsem's
    pairwise tree; fl(fl(log s) + M), the log with ul."""
    n = A.size(Ls)
    M = A.rmax(Ls)
    a = A.rnd(Ls * c, "u", "L*c")
    b = A.rnd(A.full(M * c, n), "u", "M*c")
    t = A.rnd(a - b, "u", "sub")
    y = A.rnd(A.exp(t * LN2), "ue", "exp2")
    s = O.tree_sum(A, y, inner)
    g = A.rnd(A.log(s), "ul", "log")
    return A.rnd(g + M, "u", "+M")


def combine_closed(L: np.ndarray, c: float, inner: str = "pairwise") -> dict[str, float]:
    """The combine's first order: u·(|out| + Σ_nodes mass + κ·Σ p(|L| + |M| + |L − M|)), ue·1,
    ul·|log s|, κ = c·ln 2 (the float of log2 e times ln 2, 1 within u), p the weights e^{κ(L − M)}
    normalized."""
    L = np.asarray(L, dtype=np.float64)
    k = c * LN2
    M = float(L.max())
    e = np.exp(k * (L - M))
    s = float(e.sum())
    p = e / s
    out = math.log(s) + M
    nodes = sum(O._pair_nodes(p, inner))
    return {
        "u": abs(out) + nodes + k * float(np.sum(p * (np.abs(L) + abs(M) + np.abs(L - M)))),
        "ue": 1.0,
        "ul": abs(math.log(s)),
    }


# --------------------------------------------------------------------------- grids and data


def kernel_grid() -> list[dict]:
    cells = []
    for nb in (1, 2, 4, 8):
        for R in (4.0, 30.0, 1000.0):
            for mass in ("random", "sink-first-visited", "sink-last-visited", "rise"):
                for level in (0.0, 400.0):
                    for tau2 in (0.0, 8.0):
                        for freq in (0, 16):
                            cells.append(
                                {
                                    "blocks": nb,
                                    "R": R,
                                    "mass": mass,
                                    "level": level,
                                    "tau2": tau2,
                                    "freq": freq,
                                }
                            )
    return cells


def kernel_row(cell: dict, rng: np.random.Generator) -> np.ndarray:
    """Natural logits in [level − R, level], the maximum where ``mass`` says, as scores S."""
    N, nb = fa4sheet.N, cell["blocks"]
    n = N * nb
    c = fa4sheet._c()
    R, lvl = cell["R"], cell["level"]
    x = lvl - R * rng.random(n)
    first = (nb - 1) * N  # the block visited first (the kernel visits from the last block down)
    if cell["mass"] == "sink-first-visited":
        x = np.minimum(x, lvl - R / 3)
        x[first + int(rng.integers(N))] = lvl
    elif cell["mass"] == "sink-last-visited":
        x = np.minimum(x, lvl - R / 3)
        x[int(rng.integers(N))] = lvl
    elif (
        cell["mass"] == "rise"
    ):  # each block visited raises the maximum by a little (rescales at τ₂ = 0)
        x = np.minimum(x, lvl - R / 3)
        for j in range(nb):
            x[j * N + int(rng.integers(N))] = lvl - 0.25 * j
    else:
        x[int(rng.integers(n))] = lvl
    return np.asarray(np.float32(x / (c * LN2)), dtype=np.float64)


def combine_grid() -> list[dict]:
    cells = []
    for n in (2, 3, 5, 8, 16, 33, 64):
        for R in (0.5, 5.0, 50.0):
            for level in (0.0, 20.0, -300.0, 1000.0):
                for mass in ("random", "sink-first", "sink-last"):
                    cells.append({"n": n, "R": R, "level": level, "mass": mass})
    return cells


def combine_row(cell: dict, rng: np.random.Generator) -> np.ndarray:
    n, R, lvl = cell["n"], cell["R"], cell["level"]
    x = lvl - R * rng.random(n)
    if cell["mass"] != "random":
        x = np.minimum(x, lvl - R / 3)
        x[0 if cell["mass"] == "sink-first" else n - 1] = lvl
    else:
        x[int(rng.integers(n))] = lvl
    return np.asarray(np.float32(x), dtype=np.float64)


# --------------------------------------------------------------------------- atoms


def v2_atoms(z: np.ndarray, a: np.ndarray, k: np.ndarray, d: int) -> dict[str, float]:
    """Grammar version 2 for a softmax-like target: E[g·φ] with the softmax weights of z, g the
    data factors (1, |z − c|, |z − c|², c the top, the mean, the weighted mean), φ the path
    functionals (1, a, k, a·k, k²); the counts 1, D, d, n; D·E[g·1] and d·E[g·1]."""
    n = z.size
    e = np.exp(z - z.max())
    w = e / e.sum()
    top, avg, wav = float(z.max()), float(z.mean()), float(np.sum(w * z))
    g = {"1": np.ones(n)}
    for cname, cc in (("top", top), ("avg", avg), ("wav", wav)):
        g[f"|z-{cname}|"] = np.abs(z - cc)
        g[f"|z-{cname}|^2"] = (z - cc) ** 2
    phis = {"1": np.ones(n), "a": a, "k": k, "a*k": a * k, "k^2": k * k}
    A: dict[str, float] = {}
    for gk, gv in g.items():
        for pk, pv in phis.items():
            A[f"E[{gk}*{pk}]"] = float(np.sum(w * gv * pv))
    A["1"] = 1.0
    A["D"] = float(a.max())
    A["d"] = float(d)
    A["n"] = float(n)
    for kk in [kk for kk in A if kk.startswith("E[") and kk.endswith("*1]")]:
        A[f"D*{kk}"] = A["D"] * A[kk]
        A[f"d*{kk}"] = A["d"] * A[kk]
    return A


def kernel_paths(nb: int) -> tuple[np.ndarray, np.ndarray]:
    N = fa4sheet.N
    a = np.tile(np.asarray(kclosed.lane_additions(N, False), dtype=float), nb)
    k = np.repeat(
        np.arange(nb, dtype=float), N
    )  # block j (in memory) is visited nb − 1 − j-th; j blocks after it
    return a, k


def kernel_extra(S: np.ndarray, tau2: float, emu: np.ndarray | None) -> dict[str, float]:
    """The kernel's closed-form functionals version 2 has no atom for (``kclosed``)."""
    N, c = fa4sheet.N, fa4sheet._c()
    n = S.size
    nat = S * c * LN2
    e = np.exp(nat - nat.max())
    p = e / e.sum()
    order = list(range(0, n, N))[::-1]
    poly = np.zeros(N, dtype=bool) if emu is None else np.asarray(emu, dtype=bool)
    X = {"X:level-p": 0.0, "X:dist-running-max": 0.0, "X:rescale": 0.0, "X:rescale-mass": 0.0,
         "X:hw-mass": 0.0, "X:poly-mass": 0.0, "X:lane0-carried": 0.0}  # fmt: skip
    C, m = 0.0, None
    for j, s in enumerate(order):
        blk = slice(s, s + N)
        Pj = float(p[blk].sum())
        if j == 0:
            m = float(S[blk].max())
        else:
            mn = max(m, float(S[blk].max()))
            aa = (m - mn) * c
            if aa < -tau2:
                X["X:rescale"] += (2 * LN2 * abs(aa) + 1) * C
                X["X:rescale-mass"] += C
                m = mn
            X["X:lane0-carried"] += float(p[s])
        pj = m * c
        X["X:level-p"] += LN2 * abs(pj) * ((1 - Pj) if j == len(order) - 1 else Pj)
        X["X:dist-running-max"] += float(np.sum(p[blk] * np.abs(nat[blk] - LN2 * pj)))
        X["X:hw-mass"] += float(np.sum(p[blk][~poly]))
        X["X:poly-mass"] += float(np.sum(p[blk][poly]))
        C += Pj
    return X


def combine_extra(L: np.ndarray, c: float) -> dict[str, float]:
    k = c * LN2
    M = float(L.max())
    e = np.exp(k * (L - M))
    s = float(e.sum())
    p = e / s
    return {
        "X:|top|": abs(M),
        "X:E|z|": float(np.sum(p * np.abs(L))),
        "X:|lse|": abs(math.log(s) + M),
        "X:lse-top": math.log(s),
    }


# --------------------------------------------------------------------------- datasets


def kernel_dataset(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    c = fa4sheet._c()
    rows = []
    for cell in kernel_grid():
        S = kernel_row(cell, rng)
        emu = fa4kernel.emulated_positions(fa4sheet.N, cell["freq"]) if cell["freq"] else None
        orc = O.oracle(O.kernel_fa4, S, fa4sheet.N, c, cell["tau2"], emu=emu, carried="lane")
        cf = kclosed.kernel_closed(S, fa4sheet.N, c, cell["tau2"], emu, "lane")
        a, k = kernel_paths(cell["blocks"])
        z = S * c * LN2
        rows.append({**cell, "S": orc.S, "closed": {kk: cf[kk] for kk in ("u", "ueE", "ueP", "ueR")},
                     "atoms": v2_atoms(z, a, k, cell["blocks"] - 1), "extra": kernel_extra(S, cell["tau2"], emu)})  # fmt: skip
    return {"target": "kernel", "rows": rows}


def combine_dataset(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    c = float(np.float32(1 / LN2))
    rows = []
    for cell in combine_grid():
        L = combine_row(cell, rng)
        orc = O.oracle(combine_fa4, L, c)
        cf = combine_closed(L, c)
        n = L.size
        a = np.asarray(O.additions_on_path(n, "pairwise"), dtype=float)
        rows.append(
            {
                **cell,
                "S": orc.S,
                "closed": cf,
                "atoms": v2_atoms(L, a, np.zeros(n), 0),
                "extra": combine_extra(L, c),
            }
        )
    return {"target": "combine", "rows": rows}


def closed_check(rec: dict) -> float:
    worst = 0.0
    for r in rec["rows"]:
        for unit, v in r["closed"].items():
            o = r["S"].get(unit, 0.0)
            if o or v:
                worst = max(worst, abs(v - o) / max(abs(o), 1e-300))
    return worst


def with_extra(rec: dict) -> dict:
    return {**rec, "rows": [{**r, "atoms": {**r["atoms"], **r["extra"]}} for r in rec["rows"]]}


# --------------------------------------------------------------------------- part 2: extra atoms for the attention and Welford


def _regen(target: str, seed: int = 0):
    """``odisc.dataset``'s rows rebuilt with the same draws (data, cuts, tree), checked against the
    stored atoms."""
    stored = json.loads((OUT / f"{target}-oracle.json").read_text(encoding="utf-8"))["rows"]
    rng = np.random.default_rng(seed)
    out = []
    for k, cell in enumerate(odisc.grid(target)):
        data = odisc._data(target, cell, rng)
        cuts = [(i, i + cell["block"]) for i in range(0, cell["n"], cell["block"])]
        t = odisc._tree(cell["tree"], cell["blocks"], seed + k)
        at = odisc.atoms(target, data, cuts, t, cell["inner"])
        ref = stored[k]["atoms"]
        assert all(abs(at[q] - ref[q]) <= 1e-9 * max(1.0, abs(ref[q])) for q in ref), (target, k)
        out.append((cell, data, cuts, t, stored[k]))
    return out


def attention_candidates(s, v, cuts, t, inner) -> dict[str, dict[str, float]]:
    """The exact form's terms (``oracle.attention_shared_closed``) that version 2 has no atom for,
    per unit: signed partial sums of c = p(v − o) and of p·v over subtrees and in-block nodes, and
    the distances to each block's and side's own maximum."""
    M = float(s.max())
    w = np.exp(s - M)
    p = w / w.sum()
    o = float(np.sum(p * v))
    c = p * (v - o)
    U = {"C:leaf-sub |c|(m_b - s)": 0.0, "C:in-block |Σpv|": 0.0, "C:side-sub |Σc|(m_v - m_side)": 0.0,
         "C:side |Σpv|": 0.0, "C:node |Σpv|": 0.0}  # fmt: skip
    E = {"C:side |Σc|": 0.0}
    for lo, hi in cuts:
        mb = float(s[lo:hi].max())
        U["C:leaf-sub |c|(m_b - s)"] += float(np.sum(np.abs(c[lo:hi]) * (mb - s[lo:hi])))
        U["C:in-block |Σpv|"] += sum(abs(z) for z in O._pair_nodes(p[lo:hi] * v[lo:hi], inner))
    for (la, lb), (ra, rb) in O._internal(t, cuts):
        m = float(s[la:rb].max())
        for x0, x1 in ((la, lb), (ra, rb)):
            ms = float(s[x0:x1].max())
            cs = float(np.sum(c[x0:x1]))
            U["C:side-sub |Σc|(m_v - m_side)"] += abs(cs) * (m - ms)
            U["C:side |Σpv|"] += abs(float(np.sum(p[x0:x1] * v[x0:x1])))
            E["C:side |Σc|"] += abs(cs)
        U["C:node |Σpv|"] += abs(float(np.sum(p[la:rb] * v[la:rb])))
    return {"u": U, "ue": E}


def welford_candidates(x, cuts, t, inner) -> dict[str, dict[str, float]]:
    """``oracle.welford_closed``'s terms that version 2 has no atom for: the block-level ones (the
    block's mean and centred sum of squares, not the row's) and the merges' between-children terms."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    mean = float(np.mean(x))
    U = {"C:block sum of x 2dev_b Σ|v|": 0.0, "C:block division (n_b/n)dev_b|m_b|": 0.0,
         "C:block var Σ q_b/n": 0.0, "C:block sq-sum nodes": 0.0, "C:merge |Δ|n_R dev_v/n": 0.0,
         "C:merge X_v/n": 0.0, "C:merge (q_L+q_R)/n": 0.0, "C:merge q_v/n": 0.0}  # fmt: skip
    for a, b in cuts:
        seg = x[a:b]
        mb = float(np.mean(seg))
        dev = abs(mb - mean)
        U["C:block sum of x 2dev_b Σ|v|"] += sum(
            2 * abs(z) * dev / n for z in O._pair_nodes(seg, inner)
        )
        U["C:block division (n_b/n)dev_b|m_b|"] += (seg.size / n) * dev * abs(mb)
        sq = (seg - mb) ** 2
        U["C:block var Σ q_b/n"] += float(np.sum(sq)) / n
        U["C:block sq-sum nodes"] += sum(z / n for z in O._pair_nodes(sq, inner))

    def st(a: int, b: int):
        seg = x[a:b]
        mu = float(np.mean(seg))
        return seg.size, mu, float(np.sum((seg - mu) ** 2))

    for (la, lb), (ra, rb) in O._internal(t, cuts):
        nL, mL, qL = st(la, lb)
        nR, mR, qR = st(ra, rb)
        nv, mv, qv = st(la, rb)
        dev = abs(mv - mean)
        delta = mR - mL
        U["C:merge |Δ|n_R dev_v/n"] += abs(delta) * nR * dev / n
        U["C:merge X_v/n"] += delta * delta * nL * nR / nv / n
        U["C:merge (q_L+q_R)/n"] += (qL + qR) / n
        U["C:merge q_v/n"] += qv / n
    return {"u": U}


def _lp(A: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    r = odisc.minimax_cover(A, b)
    return r["tightness"], r["dual_bound"]


def greedy(
    target: str, unit: str, rows: list, cands: list[dict[str, float]], stop: float = 1.01
) -> dict:
    names = list(rows[0]["atoms"])
    A0 = np.array([[r["atoms"][q] for q in names] for r in rows])
    names, A0 = odisc._dedup(names, A0)
    b_all = np.array([r["S"].get(unit, 0.0) for r in rows])
    live = b_all > 1e-9 * np.max(b_all)
    b = b_all[live]
    A0 = A0[live]
    C = {q: np.array([cd[q] for cd in cands])[live] for q in cands[0]}
    t0, dual0 = _lp(A0, b)
    steps = [{"added": None, "tightness": t0, "dual_bound": dual0}]
    chosen: list[str] = []
    cur = A0
    while steps[-1]["tightness"] > stop:
        best = None
        for q, col in C.items():
            if q in chosen:
                continue
            tq, dq = _lp(np.column_stack([cur, col]), b)
            if best is None or tq < best[1]:
                best = (q, tq, dq)
        if best is None or best[1] > steps[-1]["tightness"] - 1e-3:
            break
        chosen.append(best[0])
        cur = np.column_stack([cur, C[best[0]]])
        steps.append({"added": best[0], "tightness": best[1], "dual_bound": best[2],
                      "gain": steps[-1]["tightness"] - best[1]})  # fmt: skip
    # every candidate alone, for the record
    alone = {}
    for q, col in C.items():
        tq, dq = _lp(np.column_stack([A0, col]), b)
        alone[q] = {"tightness": tq, "dual_bound": dq}
    return {"target": target, "unit": unit, "rows": int(live.sum()), "v2_atoms": len(names),
            "steps": steps, "each_alone": alone, "candidates": list(C)}  # fmt: skip


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, build in (("kernel", kernel_dataset), ("combine", combine_dataset)):
        rec = build()
        worst = closed_check(rec)
        (OUT / f"{name}-oracle.json").write_text(json.dumps(rec), encoding="utf-8")
        base = odisc.baseline(
            {**rec, "rows": [{k: v for k, v in r.items() if k != "extra"} for r in rec["rows"]]}
        )
        ext = odisc.baseline(with_extra(rec))
        (OUT / f"{name}-baseline.json").write_text(
            json.dumps(
                {
                    "v2": base,
                    "v2_plus_closed_form_atoms": ext,
                    "closed_form_vs_oracle_max_rel": worst,
                },
                indent=1,
            ),
            encoding="utf-8",
        )
        summary[name] = {"rows": len(rec["rows"]), "closed_form_vs_oracle_max_rel": worst,
                         "v2": {u: {"in_span": r["closed_form_in_span"], "lp": r["lp_cover_tightness"], "dual": r["lp_cover_dual_bound"], "nnls": r["nnls_bound_tightness"]} for u, r in base.items()},
                         "with_closed_form_atoms": {u: {"in_span": r["closed_form_in_span"], "exact_fit": r["exact_fit"] if r["closed_form_in_span"] else None, "lp": r["lp_cover_tightness"], "dual": r["lp_cover_dual_bound"]} for u, r in ext.items()}}  # fmt: skip
        print(name, json.dumps(summary[name], indent=1)[:3000])
    extra = {}
    for target, cand_fn in (("attention", attention_candidates), ("welford", welford_candidates)):
        reg = _regen(target)
        cands = [cand_fn(*data, cuts, t, cell["inner"]) for cell, data, cuts, t, _ in reg]
        rows = [stored for *_, stored in reg]
        for unit in cands[0]:
            g = greedy(target, unit, rows, [cd[unit] for cd in cands])
            extra[f"{target}/{unit}"] = g
            print(target, unit, [(s["added"], round(s["tightness"], 4)) for s in g["steps"]])
    (OUT / "extra-atoms.json").write_text(json.dumps(extra, indent=1), encoding="utf-8")
    (OUT / "kernel-combine-summary.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
