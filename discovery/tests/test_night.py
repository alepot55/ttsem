"""Tests for the parts written on the night of 29-30 Nov (``discovery/NOTTE.md``). None of them
calls the CLI: the ablation's preflight is fed recorded event shapes."""

from __future__ import annotations

import gzip
import json
import math

import numpy as np
import pytest

from discovery import ablate

# the CLI's answer on 29 Nov when the model needed usage credits (shapes from the transcripts)
REFUSED = [
    {"type": "system", "subtype": "init"},
    {
        "type": "rate_limit_event",
        "rate_limit_info": {
            "status": "rejected",
            "resetsAt": 1796324400,
            "rateLimitType": "seven_day_overage_included",
            "utilization": 1.01,
            "overageStatus": "rejected",
            "isUsingOverage": False,
        },
    },
    {
        "type": "assistant",
        "error": "rate_limit",
        "api_error_status": 429,
        "api_error": "model_requires_usage_credits",
        "api_error_params": {
            "rate_limit_info": {
                "status": "rejected",
                "resetsAt": 1796324400,
                "rateLimitType": "seven_day_overage_included",
                "overageStatus": "rejected",
                "overageDisabledReason": "out_of_credits",
            }
        },
        "message": {
            "model": "<synthetic>",
            "content": [{"type": "text", "text": "out of credits"}],
        },
    },
    {"type": "result", "subtype": "success", "total_cost_usd": 0},
]
ANSWERED = [
    {"type": "system", "subtype": "init"},
    {"type": "assistant", "message": {"content": [{"type": "text", "text": "ok"}]}},
    {"type": "result", "subtype": "success", "total_cost_usd": 0.01},
]


def test_preflight_stops_on_missing_credits():
    with pytest.raises(ablate.Blocked) as exc:
        ablate.preflight("m", runner=lambda m: REFUSED)
    msg = str(exc.value)
    assert "model_requires_usage_credits" in msg
    assert "seven_day_overage_included" in msg
    assert "out_of_credits" in msg
    assert "2026-12-03 19:00 UTC" in msg
    assert "Nothing was run" in msg


def test_preflight_passes_when_the_cli_answers():
    ablate.preflight("m", runner=lambda m: ANSWERED)


def test_preflight_stops_without_a_result():
    with pytest.raises(ablate.Blocked, match="no result"):
        ablate.preflight("m", runner=lambda m: [])


def test_rejected_window_alone_is_a_refusal():
    assert "rejected" in ablate.blocked_reason(REFUSED[:2])
    assert ablate.blocked_reason(ANSWERED) is None


# the window exhausted while the request is paid from usage credits: the CLI answers
PAID_FROM_CREDITS = [
    {"type": "system", "subtype": "init"},
    {
        "type": "rate_limit_event",
        "rate_limit_info": {
            "status": "rejected",
            "rateLimitType": "seven_day_overage_included",
            "overageStatus": "allowed",
            "isUsingOverage": True,
        },
    },
    *ANSWERED[1:],
]


def test_window_paid_from_credits_is_not_a_refusal():
    assert ablate.blocked_reason(PAID_FROM_CREDITS) is None
    ablate.preflight("m", runner=lambda m: PAID_FROM_CREDITS)


def test_main_runs_nothing_when_refused(monkeypatch, capsys):
    ran = []
    monkeypatch.setattr(ablate, "_probe", lambda m: REFUSED)
    monkeypatch.setattr(ablate, "run", lambda *a, **k: ran.append(a))
    assert ablate.main(["--all", "--runs", "2"]) == 3
    assert ran == []
    assert "ABLATION STOPPED" in capsys.readouterr().err


def test_main_runs_all_jobs_when_answered(monkeypatch):
    ran = []
    monkeypatch.setattr(ablate, "_probe", lambda m: ANSWERED)
    monkeypatch.setattr(
        ablate, "run", lambda tg, c, k, dry, model=None: ran.append((tg, c, k, model)) or {}
    )
    assert ablate.main(["--all", "--runs", "2"]) == 0
    assert len(ran) == len(ablate.KNOWN) * len(ablate.CONDITIONS) * 2
    # the default model is the one of gaprun (DISCOVERY_MODEL, else claude-opus-5-5 from 30 Nov)
    from discovery import discover

    assert {r[3] for r in ran} == {discover.MODEL}


def test_main_runs_every_job_in_parallel_with_the_given_model(monkeypatch):
    import threading

    ran, lock = [], threading.Lock()

    def fake(tg, c, k, dry, model=None):
        with lock:
            ran.append((tg, c, k, model))
        return {}

    monkeypatch.setattr(ablate, "_probe", lambda m: ANSWERED)
    monkeypatch.setattr(ablate, "run", fake)
    assert ablate.main(["--all", "--runs", "3", "--workers", "8", "--model", "m-test"]) == 0
    want = {(tg, c, k) for tg in ablate.KNOWN for c in ablate.CONDITIONS for k in range(3)}
    assert {r[:3] for r in ran} == want and len(ran) == len(want)
    assert {r[3] for r in ran} == {"m-test"}


def test_a_run_refused_midway_stops_the_ablation(monkeypatch, tmp_path):
    from discovery import agentprove

    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setattr(ablate, "OUT", tmp_path / "o0")
    monkeypatch.setattr(agentprove, "new_root", lambda: root)

    def fake_agent(prompt, root_, model, turns, timeout, transcript=None, **kw):
        transcript.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(transcript, "wt", encoding="utf-8") as fh:
            fh.write("\n".join(json.dumps(e) for e in REFUSED))
        return {"result": "", "error": "", "cost_usd": 0.0}

    monkeypatch.setattr(agentprove, "run_agent", fake_agent)
    with pytest.raises(ablate.Blocked, match="stops here"):
        ablate.run("softmax", "notable", 0)
    # recorded (its cost reaches the ledger), and marked
    rec = json.loads((tmp_path / "o0" / "softmax-notable-0.json").read_text(encoding="utf-8"))
    assert "model_requires_usage_credits" in rec["blocked"]


def test_a_transcript_cut_short_is_not_fatal(monkeypatch, tmp_path):
    from discovery import agentprove

    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setattr(ablate, "OUT", tmp_path / "o0")
    monkeypatch.setattr(agentprove, "new_root", lambda: root)

    def fake_agent(prompt, root_, model, turns, timeout, transcript=None, **kw):
        transcript.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(transcript, "wt", encoding="utf-8") as fh:
            fh.write("\n".join(json.dumps(e) for e in ANSWERED) + '\n{"type": "assist')
        return {"result": "", "error": "timeout after 5400 s", "cost_usd": 0.0}

    monkeypatch.setattr(agentprove, "run_agent", fake_agent)
    rec = ablate.run("softmax", "notable", 0)
    assert rec["blocked"] is None


# --------------------------------------------------------------------------- the closed forms


def test_welford_split_adds_up_to_the_closed_form():
    from discovery import oracle as O
    from discovery import welfordfo

    rng = np.random.default_rng(5)
    x = 100 + rng.standard_normal(40)
    cuts = [(0, 8), (8, 16), (16, 29), (29, 40)]
    t = O.random_tree(4, rng)
    s = welfordfo.split(x, cuts, t)
    assert math.isclose(s["var_part"] + s["level_part"], O.welford_closed(x, cuts, t)["u"])
    cand = welfordfo.candidate(x, 4, O.tree_depth(t), s)["total"]
    assert cand >= s["var_part"] + s["level_part"]


def test_welford_depth_zero_ratio_is_exact():
    """One block of 2^D: B1/oracle = 6(D + 2)/(D + 4)."""
    from discovery import oracle as O
    from discovery import welfordfo

    D = 4
    x = np.random.default_rng(1).choice([-1.0, 1.0], size=2**D)
    s = welfordfo.split(x, [(0, 2**D)], O.balanced_tree(1))
    var = float(np.mean((x - x.mean()) ** 2))
    assert s["level_part"] == 0.0
    assert math.isclose(6 * (D + 2) * var / s["var_part"], 6 * (D + 2) / (D + 4))


def test_kernel_closed_form_matches_the_oracle():
    from discovery import fa4kernel, fa4sheet, kclosed
    from discovery import oracle as O

    rng = np.random.default_rng(2)
    c = fa4sheet._c()
    for carried in ("lane", "outside"):
        nat = -10 * rng.random(3 * 128)
        nat[5] = 0.0
        S = np.asarray(np.float32(nat / (c * math.log(2))), dtype=np.float64)
        emu = fa4kernel.emulated_positions(128, 16)
        orc = O.oracle(O.kernel_fa4, S, 128, c, 0.0, emu=emu, carried=carried)
        cf = kclosed.kernel_closed(S, 128, c, 0.0, emu, carried)
        for unit, v in orc.S.items():
            assert math.isclose(cf[unit], v, rel_tol=1e-9)


def test_combine_closed_form_matches_the_oracle():
    from discovery import odisc_kc
    from discovery import oracle as O

    c = float(np.float32(1 / math.log(2)))
    L = np.asarray(np.float32([3.0, -1.5, 2.25, 0.5, -40.0]), dtype=np.float64)
    orc = O.oracle(odisc_kc.combine_fa4, L, c)
    cf = odisc_kc.combine_closed(L, c)
    for unit, v in orc.S.items():
        assert math.isclose(cf[unit], v, rel_tol=1e-9)


def test_lp_cover_certificate_brackets_the_optimum():
    from discovery import odisc

    rng = np.random.default_rng(0)
    A = rng.random((30, 4)) + 0.1
    b = A @ np.array([1.0, 0.5, 0.0, 2.0]) * (1 + 0.2 * rng.random(30))
    r = odisc.minimax_cover(A, b)
    assert r["dual_bound"] <= r["tightness"] <= r["dual_bound"] * (1 + 1e-6)
    assert np.all(A @ r["x"] >= b * (1 - 1e-9))


# --------------------------------------------------------------------------- the kernel's theorems

NIGHT_KINDS = {
    "kernel-noE": "T23-kernel-noE",
    "kernel-variant": "T23-kernel-variant",
    "kernel-tight": "T7-kernel-tight",
    "kernel-variant-tight": "T7-kernel-variant-tight",
    "kernel-tightm": "T7-kernel-tightm",
    "kernel-variant-tightm": "T7-kernel-variant-tightm",
}


@pytest.mark.parametrize("kind", sorted(NIGHT_KINDS))
def test_night_statements_are_the_proved_ones(kind):
    """The generator still writes, byte for byte, the statement each hand proof was judged on."""
    from pathlib import Path

    from discovery import kfold

    fp, b = kfold.statement(kind)
    saved = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "o2"
        / f"{NIGHT_KINDS[kind]}-statements.lean"
    )
    assert fp.statements(b) == saved.read_text(encoding="utf-8")


def test_carried_sum_path_in_fadd_reduce():
    from discovery import kclosed

    a = kclosed.lane_additions(128, carried_in=True)
    assert (
        a[0] == 128 // 8 + 3
    )  # the carried sum's leaf: lane 0's first addition, its lane, the tree
    assert kclosed.lane_additions(128, carried_in=False)[0] == 128 // 8 + 2
    assert a[127] == 4


def test_tight_bounds_cover_the_sheet_oracle():
    from pathlib import Path

    rec = json.loads(
        (
            Path(__file__).resolve().parents[1] / "results" / "o2" / "T23-kernel-check.json"
        ).read_text(encoding="utf-8")
    )
    ok = [r for r in rec["rows"] if r["hypotheses_hold"]]
    assert ok and all(r["tightm_bound_u"] >= r["oracle_u"] for r in ok)
    assert all(r["tightm_bound_u"] <= r["tight_bound_u"] + 1e-9 for r in ok)


def test_t23c_statement_is_the_checked_one():
    from pathlib import Path

    from discovery import kfold

    fp, b = kfold.statement("kernel-poly")
    saved = (
        Path(__file__).resolve().parents[1] / "results" / "o2" / "T23-kernel-poly-statements.lean"
    )
    assert fp.statements(b) == saved.read_text(encoding="utf-8")


def test_t23c_bound_covers_the_oracle_and_exceeds_tightm_only_by_the_square_term():
    from pathlib import Path

    from discovery import fa4sheet

    rec = json.loads(
        (
            Path(__file__).resolve().parents[1] / "results" / "o2" / "T23-kernel-check.json"
        ).read_text(encoding="utf-8")
    )
    lane = [r for r in rec["rows"] if r["hypotheses_hold"] and r["poly_bound_u"] is not None]
    assert lane and all(r["poly_bound_u"] >= r["oracle_u"] for r in lane)
    # the weighted error never exceeds the polynomial's: T2.3c is kernel-tightm plus at most the
    # (ueP - ueE)^2 term, 0.128 u; on the sink rows (pmass = 1 - 1e-8) it is exactly that much more
    sq = (fa4sheet.POLY - fa4sheet.HW) ** 2 / fa4sheet.U
    assert all(r["poly_bound_u"] <= r["tightm_bound_u"] + sq + 1e-9 for r in lane)
    sink = [r for r in lane if r["family"] == "sink" and r["freq"]]
    assert sink and all(abs(r["poly_bound_u"] - r["tightm_bound_u"] - sq) < 1e-4 for r in sink)
    # one row recomputed from the code, not read from the file
    from discovery import kcheck

    r = sink[0]
    S = kcheck._S(r["family"], r["n"], r["level"], r["freq"])
    assert (
        abs(kcheck.poly_bound(S, r["tau2"], r["rescales"], r["freq"]) - r["poly_bound_u"])
        < 1e-9 * r["poly_bound_u"]
    )


def test_kernel_terms_sum_to_the_bound_and_the_carried_term_is_not_the_whole_story():
    from pathlib import Path

    o2 = Path(__file__).resolve().parents[1] / "results" / "o2"
    rec = json.loads((o2 / "T7-kernel-terms.json").read_text(encoding="utf-8"))
    check = json.loads((o2 / "T23-kernel-check.json").read_text(encoding="utf-8"))
    key = ("family", "carried", "n", "level", "tau", "freq")
    ref = {tuple(r[k] for k in key): r["tightm_bound_u"] for r in check["rows"]}
    assert rec["rows"]
    for r in rec["rows"]:
        # the split, summed, is kcheck's tightm bound as kcheck.main stored it (an independent file)
        total = sum(r["terms_u"].values())
        assert abs(total - ref[tuple(r[k] for k in key)]) < 1e-9 * total
    # without the carried sum's charge the rising rows stay 17 times the oracle or more
    assert rec["summary"]["rising/lane"]["over_oracle_without_carried"][0] > 17
    assert rec["summary"]["rising/outside"]["over_oracle_without_carried"][0] > 17
