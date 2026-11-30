"""T3: FlashAttention-4's forward row as the public kernel computes it, in float32 (sm100).

Read from the source at commit 6de69f35 of Dao-AILab/flash-attention (`flash_attn/cute/softmax.py`,
`utils.py`, `flash_fwd_sm100.py`, `flash_fwd_combine.py`), with one outside reading per topic and
one skeptic per reading (`results/t3/fa4-source.json`). One softmax thread holds one query row and
the N scores of the current KV block (N = 128 by default); blocks are visited from the last one
down. For 16-bit V (`rescale_threshold` 8, `max_offset` 0):

    m_new = max(m_st, max S)                            exact (fmax)
    if not first:  a = fl(fl(m_st − m_new)·c);  α = EX2(a)
                   if a ≥ −8: m_new = m_st, α = 1        the test is on the rounded a
    m_st = m_new;  p = fl(m_st·c);  bias = fl(max_offset − p)     (= −p exactly when 0)
    x_j = fma(S_j, c, bias)                              one rounding
    P_j = EX2(x_j), or EMU(x_j) on the scheduled positions (the degree-3 polynomial)
    l = fadd_reduce(P, init = fl(l·α))                   eight packed lanes; the init in lane 0
                                                         meets N/8 + 3 additions (19 at N = 128)
    end: LSE = fl(fl(fl(m_st·c) + fl(lg2 l − max_offset))·ln2)

with c = fl(softmax_scale·fl(log2 e)) (`scale_log2`). FP8 V instead has threshold 0 and
`max_offset` 8. EX2 is the hardware's `ex2.approx` (at most 2 ulp; modelled here as correctly
rounded, or pushed by up to 2 ulp to one side); EMU is exact float32 arithmetic (three FMAs,
floor by a round-down addition, an integer add into the exponent field).

The quantity: the log-normalizer the final state encodes, ln 2·(fl(m_st·c) + log2 l), computed
exactly from (m_st, l), against ln Σ_j 2^(S_j·c): the logits are S_j·c·ln 2 for the scale the
kernel uses (c's own rounding is a perturbation of the inputs, ≤ u·|logit|). The kernel's LSE store
adds lg2.approx and two roundings; :func:`lse_store` reports it apart.

    python -m discovery.fa4kernel --reproduce      # results/t3/kernel-review.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path

import numpy as np

from discovery import basis, fpbound

F32 = np.float32
U = 2.0**-24
OUT = Path(__file__).parent / "results" / "t3"
L2E = float(np.float32(1.4426950408889634))  # 0x3FB8AA3B
LN2_32 = float(np.float32(math.log(2.0)))  # 0x3F317218
POLY3 = (1.0, 0.695146143436431884765625, 0.227564394474029541015625, 0.077119089663028717041015625)
ROUND_INT = 12582912.0  # 1.5 * 2^23

# --------------------------------------------------------------------------- exact float32 pieces


def fma32(a, b, c) -> np.ndarray:
    """fl(a·b + c) for float32 a, b, c: one rounding of the exact value (a·b is exact in
    float64; the float64 sum's error is recovered exactly and decides a float64 result that sits
    on a float32 midpoint)."""
    a, b, c = (np.asarray(v, dtype=np.float64) for v in (a, b, c))
    p = a * b
    s = p + c
    bb = s - p
    t = (p - (s - bb)) + (c - bb)
    r = s.astype(F32)
    r64 = r.astype(np.float64)
    above = s > r64
    nb_up = np.nextafter(r, F32(np.inf)).astype(np.float64)
    nb_dn = np.nextafter(r, F32(-np.inf)).astype(np.float64)
    sp = np.where(above, nb_up - r64, r64 - nb_dn)
    mid = np.abs(s - r64) * 2 == sp
    fix_up = mid & above & (t > 0)  # the exact value is past the midpoint, upwards
    fix_dn = mid & ~above & (t < 0) & (s != r64)
    r = np.where(fix_up, nb_up.astype(F32), r)
    r = np.where(fix_dn, nb_dn.astype(F32), r)
    # s == r64 exactly and t ≠ 0: the exact value is next to a float32, which is its rounding
    return r.astype(F32)


def ex2_hw(x: np.ndarray, push: int = 0) -> np.ndarray:
    """The hardware ex2.approx, modelled as 2^x correctly rounded to float32, then moved by
    ``push`` ulps (|push| ≤ 2 stays within the instruction's documented error); 2^0 = 1 exactly
    and 2^-inf = 0 as the instruction gives."""
    x = np.asarray(x, dtype=F32)
    with np.errstate(all="ignore"):
        y = np.exp2(x.astype(np.float64)).astype(F32)
    for _ in range(abs(push)):
        y = np.where((x != 0) & (y > 0), np.nextafter(y, F32(np.inf) if push > 0 else F32(0)), y)
    return y.astype(F32)


def ex2_emu(x: np.ndarray) -> np.ndarray:
    """utils.ex2_emulation_2 (degree 3), exactly: clamp at −127, floor by an addition rounded
    down, the fraction by a round-to-nearest subtraction, Horner with three FMAs, then the
    floor added into the exponent field."""
    x = np.asarray(x, dtype=F32)
    xc = np.maximum(x, F32(-127.0)).astype(np.float64)
    fb = np.floor(xc)  # fl_rd(xc + 1.5·2^23) − 1.5·2^23, exactly
    f = (xc - fb).astype(F32)  # one rounding (exact except xc in (−0.5, 0))
    c0, c1, c2, c3 = (F32(v) for v in POLY3)
    q = fma32(fma32(fma32(c3, f, c2), f, c1), f, c0)
    out = np.ldexp(q.astype(np.float64), fb.astype(np.int64)).astype(F32)
    return np.where(xc <= -127.0, F32(0.0), out).astype(F32)


def emulated_positions(N: int, freq: int, res: int = 4, start_frg: int = 1) -> np.ndarray:
    """Which of a block's N positions apply_exp2_convert sends to the polynomial: fragments of
    32, pairs (k, k+1) decided by k; hardware when k % freq < freq − res, or in the last
    fragment, or before ``start_frg``."""
    out = np.zeros(N, dtype=bool)
    if freq <= 0:
        return out
    frg_cnt = N // 32
    for i in range(N):
        j, k = divmod(i, 32)
        k -= k % 2
        hw = (k % freq < freq - res) or (j >= frg_cnt - 1) or (j < start_frg)
        out[i] = not hw
    return out


def fadd_reduce(P: np.ndarray, init: np.ndarray | None) -> np.ndarray:
    """utils.fadd_reduce on rows of P (K, N), N % 8 == 0: lane L (= 2q + l of the packed pairs)
    starts at P[L] (lane 0 at fl(init + P[0])) and adds P[8m + L] for m = 1, …; then
    ((l0 + l2) + (l4 + l6)) + ((l1 + l3) + (l5 + l7)); every addition rounded."""
    P = np.asarray(P, dtype=F32)
    lanes = [P[:, L].copy() for L in range(8)]
    if init is not None:
        lanes[0] = (np.asarray(init, dtype=F32) + lanes[0]).astype(F32)
    for m in range(1, P.shape[1] // 8):
        for L in range(8):
            lanes[L] = (lanes[L] + P[:, 8 * m + L]).astype(F32)
    a = ((lanes[0] + lanes[2]).astype(F32) + (lanes[4] + lanes[6]).astype(F32)).astype(F32)
    b = ((lanes[1] + lanes[3]).astype(F32) + (lanes[5] + lanes[7]).astype(F32)).astype(F32)
    return (a + b).astype(F32)


# --------------------------------------------------------------------------- the row


@dataclasses.dataclass(frozen=True)
class Config:
    N: int = 128  # tile_n
    tau2: float = 8.0  # rescale_threshold, log2 units (16-bit V); 0 for FP8 V
    max_offset: float = 0.0  # 0 for 16-bit V, 8 for FP8 V
    freq: int = 16  # ex2_emu_freq; 0: every exp on the hardware
    res: int = 4
    start_frg: int = 1
    push_elem: int = 0  # ulps the hardware ex2 is pushed by on the elements
    push_rescale: int = 0  # and on the rescale factor
    reverse: bool = True  # blocks visited from the last one down, as the kernel does


def run(S: np.ndarray, c: float, cfg: Config = Config()) -> dict:
    """K rows at once: S (K, n) raw scores (float32 values), n a multiple of N. Returns the final
    (m_st, l), the error of the encoded log-normalizer in natural log, the rescales, the largest
    lag (log2 units) and the kernel's own LSE."""
    S = np.atleast_2d(np.asarray(S, dtype=F32))
    K, n = S.shape
    N = cfg.N
    if n % N:
        raise ValueError("n must be a multiple of N")
    c32 = F32(c)
    emu = emulated_positions(N, cfg.freq, cfg.res, cfg.start_frg)
    order = range(n // N - 1, -1, -1) if cfg.reverse else range(n // N)
    m_st = np.full(K, -np.inf, dtype=F32)
    lsum = np.zeros(K, dtype=F32)
    resc = np.zeros(K, dtype=np.int64)
    lag = np.zeros(K)
    top = np.full(K, -np.inf)
    first = True
    with np.errstate(all="ignore"):
        for b in order:
            blk = S[:, b * N : (b + 1) * N]
            bmax = blk.max(axis=1)
            top = np.maximum(top, bmax.astype(np.float64))
            m_new = bmax if first else np.maximum(m_st, bmax)
            alpha = np.ones(K, dtype=F32)
            if not first:
                d = (m_st - m_new).astype(F32)
                a = (d * c32).astype(F32)
                alpha = ex2_hw(a, cfg.push_rescale)
                if cfg.tau2 > 0:
                    keep = a >= F32(-cfg.tau2)
                    m_new = np.where(keep, m_st, m_new).astype(F32)
                    alpha = np.where(keep, F32(1.0), alpha).astype(F32)
                resc += (alpha != F32(1.0)) & (m_new != m_st)
            m_st = m_new.astype(F32)
            lag = np.maximum(lag, (top - m_st.astype(np.float64)) * float(c32))
            p = (m_st * c32).astype(F32)
            bias = (F32(cfg.max_offset) - p).astype(F32)
            x = fma32(blk, c32, bias[:, None])
            P = ex2_hw(x, cfg.push_elem)
            if emu.any():
                P[:, emu] = ex2_emu(x[:, emu])
            init = None if first else (lsum * alpha).astype(F32)
            lsum = fadd_reduce(P, init)
            first = False
    p_final = (m_st * c32).astype(F32).astype(np.float64)
    with np.errstate(all="ignore"):
        log2_hat = p_final + np.log2(lsum.astype(np.float64))
        y = S.astype(np.float64) * float(c32)  # exact in float64
        M2 = y.max(axis=1)
        log2_ref = M2 + np.log2(np.exp2(y - M2[:, None]).sum(axis=1))
    err = (log2_hat - log2_ref) * math.log(2.0)
    lse = lse_store(m_st, lsum, c32, cfg.max_offset)
    return {
        "error": err,
        "m": m_st,
        "l": lsum,
        "rescales": resc,
        "lag2": lag,
        "lse_store_error": lse - log2_ref * math.log(2.0),
        "logits": y * math.log(2.0),
    }


def lse_store(m_st, lsum, c32, max_offset: float) -> np.ndarray:
    """The kernel's own LSE: fl(fl(fl(m·c) + fl(lg2 l − max_offset))·ln2), lg2 correctly
    rounded here (the hardware's lg2.approx errs by up to 2^-22 absolute near 1)."""
    with np.errstate(all="ignore"):
        mL2 = (m_st * c32).astype(F32)
        lg = np.log2(lsum.astype(np.float64)).astype(F32)
        t = (lg - F32(max_offset)).astype(F32)
        s = (mL2 + t).astype(F32)
        return (s * F32(LN2_32)).astype(F32).astype(np.float64)


def scale_log2(softmax_scale: float) -> float:
    return float(F32(F32(softmax_scale) * F32(L2E)))


def poly_error_scan() -> dict:
    """The polynomial's largest relative error against 2^f over every float32 f in [0, 1) and
    over x in (−0.5, 0), where the fraction rounds."""
    worst, at = 0.0, 0.0
    for s in range(0, 0x3F800000, 1 << 23):  # every float32 in [0, 1), in chunks
        f = np.arange(s, min(s + (1 << 23), 0x3F800000), dtype=np.uint32).view(F32)
        got = ex2_emu(f).astype(np.float64)
        ref = np.exp2(f.astype(np.float64))
        rel = np.abs(got - ref) / ref
        i = int(np.argmax(rel))
        if rel[i] > worst:
            worst, at = float(rel[i]), float(f[i])
    x = -np.arange(1, 0x3F000000, 997, dtype=np.uint32).view(F32)  # a sample of (−0.5, 0)
    rel2 = np.abs(ex2_emu(x).astype(np.float64) - np.exp2(x.astype(np.float64))) / np.exp2(
        x.astype(np.float64)
    )
    return {
        "max_rel_error": worst,
        "max_rel_error_u": worst / U,
        "at_fraction": at,
        "p(1)/2 - 1": float(sum(POLY3) / 2 - 1),
        "max_rel_error_x_in_(-0.5,0)_sample_u": float(rel2.max() / U),
    }


def env_of(res: dict, k: int, n: int, N: int, tau_nat: float) -> dict:
    """The atoms of N3's bound B_FA4 for row k (natural logits, numpy's depth of a sum of N)."""
    from discovery import fa4

    x = res["logits"][k]
    return {
        **fpbound.ENV32,
        **basis.logit_atoms(x),
        "n": float(n),
        "D": float(fa4.numpy_sum_depth(N)),
        "d": float(n // N - 1),
        "tau": tau_nat,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--poly", action="store_true")
    ap.add_argument("--reproduce", action="store_true")
    ap.add_argument("--tightness", action="store_true", help="the kernel's bound on the built rows")
    args = ap.parse_args(argv)
    if args.poly:
        print(json.dumps(poly_error_scan(), indent=1))
    if args.tightness:
        for r in kernel_tightness()["rows"]:
            print(
                r["row"],
                r["freq"],
                r["threshold_log2"],
                round(r["error_u"], 1),
                round(r["B_kernel_u"], 1),
                round(r["tightness"], 2),
            )
    if args.reproduce:
        rec = reproduce()
        print(json.dumps({k: v for k, v in rec.items() if k != "peaked"}, indent=1)[:3000])
    return 0


# --------------------------------------------------------------------------- built rows (T3)


def _pick(target: float, S0: float, c32, p, emu: bool, want_up_from: float | None = None):
    """A float32 score near S0 whose P = EX2(fma(S, c, −p)) is the float nearest to ``target``
    from above (or, with ``want_up_from`` = L, the one that makes fl(L + P) round up most)."""
    best, best_key = None, None
    cands = [F32(S0)]
    lo, hi = F32(S0), F32(S0)
    for _ in range(64):
        lo, hi = np.nextafter(lo, F32(-np.inf)), np.nextafter(hi, F32(np.inf))
        cands += [lo, hi]
    S = np.array(cands, dtype=F32)
    x = fma32(S, c32, -p)
    P = ex2_emu(x) if emu else ex2_hw(x)
    for s, v in zip(S, P, strict=True):
        if want_up_from is None:
            key = abs(float(v) - target)
        else:
            L = F32(want_up_from)
            exact = float(L) + float(v)
            err = float(F32(L + v)) - exact
            key = -err / exact  # the largest relative round-up
        if best_key is None or key < best_key:
            best, best_key = s, key
    return best


def sum_order_row(n: int = 4096, N: int = 128, softmax_scale: float = 1 / math.sqrt(128),
                  cfg: Config = Config(), top: float = 3.0) -> np.ndarray:  # fmt: skip
    """A row built against the kernel's order of summation: the first visited block holds the
    one heavy key (P = 1, at position 0, the lane that later carries the sum); in every block the
    keys of lane 0 are chosen, one after the other, so that the carried sum's addition rounds up
    as far as it can (P just above half an ulp of the running lane), and lanes 1–7 hold one light
    key each, chosen so that the three additions of the lanes' tree round up too; every other key
    is far below (P = 0). The stored maximum never moves: α = 1 and no rescale."""
    c32 = F32(scale_log2(softmax_scale))
    nb = n // N
    emu = emulated_positions(N, cfg.freq, cfg.res, cfg.start_frg)
    S = np.full(n, F32(top - 300.0 / float(c32)), dtype=F32)  # x ≈ −300: P = 0
    visit = list(range(nb - 1, -1, -1)) if cfg.reverse else list(range(nb))
    m = F32(top)
    p = F32(m * c32)
    first = visit[0]
    S[first * N] = m
    lsum = None
    for b in visit:
        base = b * N
        lanes = np.zeros(8, dtype=F32)
        blk = S[base : base + N].copy()
        if b == first:
            lanes[0] = F32(1.0)  # 2^(fma residual) is 1 up to the residual; recomputed below
        else:
            lanes[0] = F32(lsum)  # init = fl(l·1) = l
        # lane 0: P[0], P[8], …: each chosen to round the running lane-0 value up
        for mm in range(0 if b != first else 1, N // 8):
            j = 8 * mm
            L = lanes[0]
            half = float(np.spacing(L)) / 2
            S0 = float(m) + (math.log2(half * 1.0000001)) / float(c32)
            s = _pick(half, S0, c32, p, bool(emu[j]), want_up_from=float(L))
            blk[j] = s
            Pj = (ex2_emu if emu[j] else ex2_hw)(fma32(np.array([s]), c32, -p))[0]
            lanes[0] = F32(L + Pj)
        # lanes 1..7: one key each (position L), so that each addition of the tree rounds up
        a0 = lanes[0]

        # the tree: ((l0 + l2) + (l4 + l6)) + ((l1 + l3) + (l5 + l7)); steer l2 against l0, then
        # l4 + l6 is light, its sum against (l0 + l2); the right half against the left
        def choose(Lane: int, against: float):
            half = float(np.spacing(F32(against))) / 2
            S0 = float(m) + math.log2(half * 1.0000001) / float(c32)
            return _pick(half, S0, c32, p, bool(emu[Lane]), want_up_from=against)

        s2 = choose(2, float(a0))
        blk[2] = s2
        P2 = (ex2_emu if emu[2] else ex2_hw)(fma32(np.array([s2]), c32, -p))[0]
        left = F32(a0 + P2)
        s4 = choose(4, float(left))
        blk[4] = s4
        P4 = (ex2_emu if emu[4] else ex2_hw)(fma32(np.array([s4]), c32, -p))[0]
        left = F32(left + P4)
        s1 = choose(1, float(left))
        blk[1] = s1
        S[base : base + N] = blk
        # the block's own sum, as the kernel computes it
        x = fma32(S[base : base + N][None, :], c32, -p)
        P = ex2_hw(x)
        if emu.any():
            P[:, emu] = ex2_emu(x[:, emu])
        lsum = fadd_reduce(P, None if b == first else np.array([lsum], dtype=F32))[0]
    return S


def peaked_lag_row(
    n: int = 4096,
    N: int = 128,
    softmax_scale: float = 1 / math.sqrt(128),
    lag2: float = 7.1007,
    pos: int = 44,
    top: float = 3.0,
) -> np.ndarray:
    """One key carries the mass and sits ``lag2`` (log2 units) above the first visited block's
    maximum, at position ``pos`` of a later block (44 is on the polynomial's schedule at the
    default frequency): with the threshold 8 the reference does not move, the key's exponent is
    about ``lag2`` and its weight is the polynomial's (or the hardware's) 2^x; with threshold 0
    it is rescaled and its exponent is the residual of fl(m·c)."""
    c32 = F32(scale_log2(softmax_scale))
    nb = n // N
    S = np.full(n, F32(top - 40.0 / float(c32)), dtype=F32)  # x ≈ −40: weight 2^-40
    m0 = F32(top)
    S[(nb - 1) * N] = m0  # first visited block's maximum
    p0 = F32(m0 * c32)
    target = float(p0) + lag2
    s = F32(target / float(c32))
    S[(nb // 2) * N + pos] = s  # a later block
    return S


def _residual(m, c32) -> float:
    """fl(m·c) − m·c, log2 units (exact in float64)."""
    return float(F32(F32(m) * c32)) - float(F32(m)) * float(c32)


def level_row(level: float, n: int = 4096, N: int = 128, softmax_scale: float = 1 / math.sqrt(128),
              jump2: float = 8.1, sign: int = 1, spread: float = 0.05,
              rng: np.random.Generator | None = None) -> np.ndarray:  # fmt: skip
    """The mass read against an old reference and moved by one rescale at the end: every block
    but block 0 (visited last) holds dense keys near an old maximum at natural logit ``level``;
    block 0 holds the new maximum, ``jump2`` (log2 units) higher, which triggers the rescale.
    The old and the new maximum are chosen among nearby floats so that the residuals of fl(m·c)
    have opposite signs and the largest sizes: the old mass then carries their difference,
    about u·(|M_old| + |M_new|) in natural units."""
    rng = rng or np.random.default_rng(0)
    c32 = F32(scale_log2(softmax_scale))
    to_raw = 1.0 / (float(c32) * math.log(2.0))
    m_old0 = F32(level * to_raw)

    def best(m0, s):
        cands = [m0]
        lo, hi = m0, m0
        for _ in range(512):
            lo, hi = np.nextafter(lo, F32(-np.inf)), np.nextafter(hi, F32(np.inf))
            cands += [lo, hi]
        return max(
            cands, key=lambda m: s * _residual(m, c32) / max(abs(float(m) * float(c32)), 1e-30)
        )

    m_old = best(m_old0, -sign)
    m_new = best(F32(float(m_old) + jump2 / float(c32)), sign)
    S = np.empty(n, dtype=F32)
    S[:] = F32(float(m_old) - 60.0 / float(c32))  # light keys: weight 2^-60
    for b in range(1, n // N):
        blk = float(m_old) - spread * to_raw * rng.random(N)
        blk[0] = float(m_old)
        S[b * N : (b + 1) * N] = blk.astype(F32)
    S[0] = m_new
    return S


def reproduce() -> dict:
    """The outside review's numbers on the kernel, measured again here (T3 of the plan of 29 Nov):
    the polynomial's error, the bound of N3 against the kernel's order of summation, a peaked key
    under the threshold, the logits' level, random rows; every row built above."""
    from discovery import bound, fa4

    c = scale_log2(1 / math.sqrt(128))
    b = bound.parse(fa4.B_FA4, "policy")
    tau_nat = 8 * math.log(2.0)
    rec: dict = {
        "commit": "6de69f35f73de320fb4340a408755a6a14fb1f06",
        "softmax_scale": "1/sqrt(128)",
    }
    rec["polynomial"] = poly_error_scan()
    rec["emulated_share_N128"] = {
        f: int(emulated_positions(128, f).sum()) / 128 for f in (16, 10, 8)
    }
    ue_poly = rec["polynomial"]["max_rel_error"]
    env0 = {**fpbound.ENV32, "ue": ue_poly, "G": 0.0, "n": 4096, "D": 18, "d": 31, "tau": tau_nat}
    rec["B_FA4_with_ue_of_the_polynomial_u"] = b.value(env0) / U
    S = sum_order_row()
    r = run(S[None, :], c, Config())
    env = env_of(r, 0, 4096, 128, tau_nat)
    rec["sum_order"] = {
        "error_u": float(r["error"][0] / U),
        "B_FA4_u": b.value(env) / U,
        "additions_on_the_heavy_path": 18 + 31 * 19,
        "rescales": int(r["rescales"][0]),
        "G": env["G"],
    }
    peaked = []
    for lag2 in (7.1007, 3.6, 0.5007):
        for pos in (44, 0):
            S = peaked_lag_row(lag2=lag2, pos=pos)
            m = float(S.max())
            for tau2 in (8.0, 0.0):
                r = run(S[None, :], c, Config(tau2=tau2))
                peaked.append(
                    {
                        "lag2": lag2,
                        "position": pos,
                        "on_the_polynomial": bool(emulated_positions(128, 16)[pos]),
                        "threshold_log2": tau2,
                        "error_u": float(r["error"][0] / U),
                        "rescales": int(r["rescales"][0]),
                        "residual_of_fl_m_c": m * float(F32(c)) - float(F32(F32(m) * F32(c))),
                    }
                )
    rec["peaked"] = peaked
    levels = []
    for L in (0.0, 50.0, 250.0, 400.0, -400.0):
        best = None
        for sign in (1, -1):
            S = level_row(L, sign=sign)
            r = run(S[None, :], c, Config(freq=0))
            env = env_of(r, 0, 4096, 128, tau_nat)
            e = float(r["error"][0] / U)
            if best is None or abs(e) > abs(best["error_u"]):
                best = {"level": L, "error_u": e, "B_FA4_u": b.value(env) / U,
                        "rescales": int(r["rescales"][0]), "G": env["G"]}  # fmt: skip
        levels.append(best)
    rec["level"] = levels
    rng = np.random.default_rng(29)
    ratios = []
    for sigma in (1.0, 3.0, 10.0):
        S = (sigma * rng.standard_normal((20, 4096))).astype(F32)
        r = run(S, c, Config())
        for k in range(20):
            env = env_of(r, k, 4096, 128, tau_nat)
            ratios.append(abs(float(r["error"][k])) / b.value(env))
    rec["random_rows"] = {"rows": len(ratios), "largest_error_over_B_FA4": max(ratios),
                          "median": float(np.median(ratios))}  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "kernel-review.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def kernel_bound(res: dict, k: int, N: int, cfg: Config, ueE: float, ueR: float, D: int) -> float:
    """The bound proved for the kernel's model (`kfold.py`, kind `kernel`), on row k of a run:
    (9/8)(2u·G + 3u·τ + 2u·lvl + (D·blocks + K + 2·blocks + 1)·u + K·ueR + ueE) + 4n·u², with G,
    τ = τ₂·ln 2 and lvl = max |logit| in natural units, K the run's rescales."""
    x = res["logits"][k]
    n = x.size
    nb = n // N
    G = basis.gap(x)
    lvl = float(np.abs(x).max())
    K = int(res["rescales"][k])
    tau = cfg.tau2 * math.log(2.0)
    first = 2 * U * G + 3 * U * tau + 2 * U * lvl + (D * nb + K + 2 * nb + 1) * U + K * ueR + ueE
    return 9 / 8 * first + 4 * n * U * U


def kernel_tightness() -> dict:
    """The kernel's proved bound against the rows built for the review (T3): its tightness where
    the kernel's own terms are at their largest. ueR = 4u (the hardware's 2 ulp); ueE the
    polynomial's 1,471 u when the schedule sends positions to it, 4u otherwise; D = 19 (the
    carried sum's additions per block of 128)."""
    c = scale_log2(1 / math.sqrt(128))
    hw = 4 * U
    poly = 8.768786266874276e-05  # results/t3/kernel-review.json, the polynomial's largest
    rows = []

    def one(label: str, S: np.ndarray, cfg: Config) -> None:
        r = run(S[None, :], c, cfg)
        ueE = poly if cfg.freq > 0 else hw
        B = kernel_bound(r, 0, cfg.N, cfg, ueE, hw, 19)
        e = abs(float(r["error"][0]))
        rows.append(
            {
                "row": label,
                "freq": cfg.freq,
                "threshold_log2": cfg.tau2,
                "error_u": e / U,
                "B_kernel_u": B / U,
                "tightness": B / e if e > 0 else math.inf,
                "rescales": int(r["rescales"][0]),
            }
        )

    S = sum_order_row()
    one("sum order", S, Config())
    one("sum order", S, Config(freq=0))
    for L in (0.0, 250.0, 400.0):
        for sign in (1, -1):
            one(f"level {L:g} ({sign:+d})", level_row(L, sign=sign), Config(freq=0))
    for lag2, pos in ((7.1007, 44), (3.6, 44)):
        for tau2 in (8.0, 0.0):
            one(
                f"peaked lag {lag2} pos {pos}",
                peaked_lag_row(lag2=lag2, pos=pos),
                Config(tau2=tau2),
            )
    rec = {"B": "kfold.py KERNEL", "ueR": "4u", "D": 19, "rows": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "kernel-bound.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


if __name__ == "__main__":
    raise SystemExit(main())
