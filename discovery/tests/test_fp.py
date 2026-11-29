"""Certified floating-point bounds: the grammar of B, the generated statements, the judge."""

from __future__ import annotations

import math
import shutil

import numpy as np
import pytest

from discovery import adversary, bound, fp_export, fpbound, fptable, fsem, problems, prove


def _lib(module: str):
    return {m: prog for m, _, prog in fptable.library()}[module]


# --------------------------------------------------------------------------- the grammar


def test_a_bound_parses_evaluates_and_prints_in_lean():
    b = bound.parse("3*u*(d + D) + 2*u*R*(d+1) + ue^2 + 1/2*etae")
    env = {"u": 1.0, "ue": 2.0, "etae": 4.0, "d": 3.0, "D": 5.0, "R": 10.0}
    assert b.value(env) == pytest.approx(3 * 8 + 2 * 10 * 4 + 4 + 2)
    assert b.atoms() == {"u", "d", "D", "R", "ue", "etae"}
    lean = b.lean()
    assert "F.u" in lean and "(t.depth : ℝ)" in lean and "(hi - lo)" in lean
    assert "((1 : ℝ) / 2)" in lean and "(F.ue ^ 2)" in lean


@pytest.mark.parametrize(
    "text",
    ["u - ue", "u / d", "foo * u", "u ^ 9", "", "u +", "(u", "2 ** 1.5", "u * 1e5"],
)
def test_a_bound_outside_the_grammar_is_refused(text):
    with pytest.raises(bound.BoundError):
        bound.parse(text)


def test_the_bound_is_read_from_the_last_line_of_the_reply():
    reply = "Reasoning...\nB = u\nthen better:\nB = 2*u*d"
    assert fpbound.parse_bound_reply(reply).text == "2*u*d"
    with pytest.raises(bound.BoundError):
        fpbound.parse_bound_reply("no bound here")


# --------------------------------------------------------------------------- the statements


def test_the_generated_relations_follow_the_program():
    fp = fp_export.export(_lib("SoftmaxOnline"), problems.SOFTMAX, "SoftmaxOnline")
    d = fp.definitions
    assert "r1 = lmax A" in d
    assert "Discovery.fsum F D (fun x y => ∃ q1 q2, F.add (x - v_m) q1 ∧ F.exp q1 q2" in d
    assert "F.mul (L.d * r2) r3" in d and "F.add (r3 + r6) r7" in d
    assert "znorm (st : State_a) : ℝ := 1 / ((Real.exp ((0 : ℝ) - st.m)) / st.d)" in d
    lse = fp_export.export(_lib("SoftmaxLse"), problems.SOFTMAX, "SoftmaxLse").definitions
    assert (
        "F.log r2 r3" in lse and "F.add (v_m + r3) r4" in lse
    )  # a reduction inside (+ m (log ...))


def test_only_programs_with_an_exact_constant_have_a_statement():
    prog = problems.SOFTMAX.parse(
        "(program p (input x) (pass a (state d) (block (d (sum (* 0.1 (exp x))))) "
        "(merge (d (+ L.d R.d)))) (output elementwise (/ (exp x) a.d)))"
    )
    with pytest.raises(fp_export.FPExportError):
        fp_export.export(prog, problems.SOFTMAX, "X")


def test_the_prover_sees_the_tools_but_not_the_classical_bound():
    text = fpbound.framework_text()
    for tool in ("depth_law", "fsum_bounds", "exp_bounds", "mul_err", "lmax_append"):
        assert tool in text
    for hidden in ("sum_tree_bound", "sum_tree_error", "posBlock"):
        assert hidden not in text


def test_the_bound_prompt_states_no_bound():
    fp = fp_export.export(_lib("SoftmaxOnline"), problems.SOFTMAX, "SoftmaxOnline")
    prompt = fpbound.bound_prompt(fp, problems.SOFTMAX, [])
    assert "depth_law" not in prompt and "fsum_bounds" not in prompt
    assert "(1 + F.u) ^" not in prompt and "γ" not in prompt
    assert prompt.rstrip().endswith("B = <expression>")


# --------------------------------------------------------------------------- measuring


def test_the_log_normalizer_error_matches_the_relative_one():
    prog = _lib("SoftmaxOnline")
    x = 100 + np.random.default_rng(3).standard_normal(1024)
    err, env = fpbound.log_normalizer_error(prog, x, 128, "left")
    rel = fsem.measure("softmax", prog, {"x": x[:, None]}, "float32", exact=False, block=128)
    assert err / fsem.FORMATS["float32"].u == pytest.approx(rel["normalizer"], rel=1e-3, abs=1e-3)
    assert env["d"] == 7 and env["D"] == 7 and env["n"] == 1024
    assert env["R"] == pytest.approx(float(np.ptp(np.float32(x))))


def test_a_bound_too_small_is_broken_by_the_adversary():
    prog = _lib("SoftmaxOnline")
    found = fpbound.attack(prog, bound.parse("u"), steps=5, seeds=(0,))
    assert found["ratio"] > 1 and math.isfinite(found["error"])


def test_the_attention_is_measured_one_component_at_a_time():
    prog = _lib("AttentionOnline")
    el = adversary.generate("attention", "normal0", np.random.default_rng(0), 512, 64)
    runs = fpbound.measure("attention", prog, el, 64, "left")
    assert len(runs) == problems.ATT_DIM
    for err, env in runs:
        assert (
            err >= 0 and env["S"] > 0 and env["V"] == pytest.approx(np.max(np.abs(el["v"])), 1e-6)
        )
    b = bound.parse("2*u*(d+D)*S + n*etae*V", "attention")
    q, info = fpbound.ratio("attention", prog, b, el)
    assert 0 <= q < 1 and info["S"] > 0


def test_the_variance_bound_reads_the_exact_variance():
    prog = _lib("VarianceSumsq")
    el = adversary.generate("variance", "offset", np.random.default_rng(0), 1024, 128)
    err, env = fpbound.measure("variance", prog, el, 128, "left")
    assert env["S2"] == pytest.approx(0.01, rel=0.2) and env["Q"] == pytest.approx(1e8, rel=1e-3)
    assert err > 1e-4  # the sum of squares cancels at a mean of 1e4


def test_statement_version_3_assumes_small_depth_and_small_absolute_errors():
    for mod, prob in (("SoftmaxOnline", "softmax"), ("AttentionOnline", "attention")):
        fp = fp_export.export(_lib(mod), problems.PROBLEMS[prob], mod)
        assert fp_export.DEEP in fp.statement_template and fp_export.TINY in fp.statement_template
    att = fp_export.export(_lib("AttentionOnline"), problems.ATTENTION, "AttentionOnline")
    assert "(∀ e ∈ X, |e.2| ≤ Vmax)" in att.statement_template
    lean_b = bound.parse("S*u + V*n*etae", "attention").lean()
    assert lean_b == "(((attnScale X) * F.u) + (Vmax * (X.length : ℝ) * F.ηe))"
    with pytest.raises(bound.BoundError):
        bound.parse("S*u")  # S belongs to the attention only


# --------------------------------------------------------------------------- the judge

lean = pytest.mark.skipif(
    shutil.which("lake") is None and not prove.ELAN_DEFAULT.exists(), reason="no Lean toolchain"
)


def test_the_judge_refuses_a_definition_before_lean_runs(tmp_path):
    fp = fp_export.export(_lib("SoftmaxOnline"), problems.SOFTMAX, "SoftmaxOnline")
    v = fpbound.judge(fp, bound.parse("u"), "def C := 1", "sorry", tmp_path)
    assert not v.ok and v.stage == "deny" and v.seconds == 0.0


@lean
def test_the_judge_compiles_the_statements_and_rejects_a_wrong_proof(tmp_path):
    fp = fp_export.export(_lib("SoftmaxLse"), problems.SOFTMAX, "SoftmaxLse")
    v = fpbound.judge(fp, bound.parse("u"), "-- none", "intro F\n  exact le_refl _", tmp_path)
    assert not v.ok and v.stage == "compile" and v.errors


def test_the_deny_list_reads_unicode_identifiers_as_lean_does():
    """An ASCII-only word pattern split `hφdef` into `h` and `def` and refused a correct proof."""
    assert prove.banned("set φ := a - b with hφdef", helpers=True) == []
    assert prove.banned("have h₀def := 1") == []
    assert prove.banned("def C := 1", helpers=True) == ["def"]
    assert prove.banned("exact x def y") == ["def"]


def test_a_word_glued_to_a_greek_letter_is_one_identifier_only_where_lean_says_so():
    """The review (diary, 12:35 UTC): treating every non-ASCII letter as part of an identifier let
    `λdef` hide a `def`. Lean's identifiers take most Greek letters but not λ, Π or Σ."""
    assert prove.banned("hφdef") == [] and prove.banned("αsorry") == []
    assert prove.banned("λdef", helpers=True) == ["def"]
    assert prove.banned("Πdef", helpers=True) == ["def"]
    assert prove.banned("x·def", helpers=True) == ["def"]
    assert "sorry" in prove.banned("éaxiom sorry")


def test_a_run_that_overflows_is_skipped_when_a_bound_is_attacked(monkeypatch):
    env = {**fpbound.ENV32, "D": 8.0, "d": 4.0, "n": 4096.0, "R": 1.0, "M": 1.0}
    runs = iter([(math.inf, env)] + [(1e-7, env)] * 100)
    monkeypatch.setattr(fpbound, "measure", lambda *a, **k: next(runs))
    q, info = fpbound.ratio("softmax", None, bound.parse("u"), {})
    assert math.isfinite(q) and info["error"] == 1e-7


def test_an_attention_run_that_overflows_still_reports_its_atoms():
    prog = _lib("AttentionOnline")
    el = adversary.generate("attention", "normal0", np.random.default_rng(0), 256, 64)
    el["v"] = np.full_like(el["v"], 3e38)  # the weighted sum overflows float32
    got = fpbound.measure("attention", prog, el, 64, "left")
    err, env = got if isinstance(got, tuple) else got[0]
    assert not math.isfinite(err) and env["S"] > 0 and env["V"] > 0


def test_the_random_merge_tree_is_drawn_from_the_climb():
    prog = _lib("SoftmaxOnline")
    el = adversary.generate("softmax", "normal0", np.random.default_rng(0), 4096, 64)
    rng = np.random.default_rng(5)
    depths = {fpbound.measure("softmax", prog, el, 64, "random", rng)[1]["d"] for _ in range(6)}
    assert len(depths) > 1


# --------------------------------------------------------------------------- the report


def test_f4_counts_m5_certificates_of_the_same_program_under_another_name():
    from discovery import fpreport

    online = fpreport.same_program_in_m5(_lib("SoftmaxOnline"))
    assert [e["record"] for e in online] == ["m5/proofs/Candfbc0a9179c-agent.json"]
    assert online[0]["F1_violated"] is False
    # the renamed copy of the one-field state counts, the other one-field elite does not
    lse = fpreport.same_program_in_m5(_lib("SoftmaxLse"))
    assert [e["record"] for e in lse] == ["m5/proofs/Cand4f04f56628-agent.json"]
    assert fpreport.same_program_in_m5(_lib("VarianceSumsq")) == []


def test_the_record_of_a_review_names_no_path_under_the_home_directory():
    from discovery import audit

    draft = r"C:\Users\someone\AppData\Temp\scratchpad\pr_fp_body.md"
    assert audit._doc_label(draft) == "PR 13 body"
    assert audit._doc_label("PR text: live body of PR #13") == "PR 13 body"
    assert audit._doc_label("discovery/DIARY.md") == "discovery/DIARY.md"


def test_the_review_records_hold_no_path_of_the_home_directory():
    import json
    from pathlib import Path

    home = Path.home()
    for name in ("audit.json", "final-review.json"):
        text = json.dumps(
            json.loads(
                (Path(__file__).parents[1] / "results" / "m6" / name).read_text(encoding="utf-8")
            )
        )
        assert home.name not in text and "AppData" not in text, name


def test_a_row_of_range_r_spans_exactly_r_with_its_largest_logit_at_0():
    from discovery import tightr

    x = tightr.pin(np.random.default_rng(0).uniform(-50, 10, 4096), 30.0)
    assert x.max() == 0.0 and x.min() == -30.0


def test_the_overflow_rule_in_closed_form():
    from discovery import splitkv

    # n = 4,096 in float32: tau = 8 overflows from rho = 11, FlashAttention-4's tau from 15
    assert splitkv.first_overflowing_rho("float32", 4096, 8.0) == 11
    assert splitkv.first_overflowing_rho("float32", 4096, 8 * math.log(2.0)) == 15
    assert 4096 * math.exp(8.0 * 10) < splitkv.FMAX["float32"] < 4096 * math.exp(8.0 * 11)


# --------------------------------------------------------------------------- the gap plan


def test_g_is_the_softmax_weighted_distance_to_the_maximum():
    from discovery import basis

    t = 3.0
    expected = t * math.exp(-t) / (1 + math.exp(-t))
    assert basis.gap([0.0, -t]) == pytest.approx(expected, rel=1e-12)
    assert basis.gap([1.0, 1.0, 1.0]) == 0.0
    x = np.random.default_rng(0).normal(0, 3, 500)
    assert 0 <= basis.gap(x) <= math.log(x.size)


def test_a_statement_defines_g_only_when_its_bound_uses_it():
    old = bound.parse("2*(d+1)*R*u + 2*(d+1)*ue + 2*(2*d + D)*u + 4*n*(eta + etae)", "softmax")
    gap = bound.parse("u*G + (D + 2*d + 1)*u", "softmax")
    fp = fp_export.export(_lib("SoftmaxOnline"), problems.SOFTMAX, "SoftmaxOnline")
    assert "gapG" not in fp.statements(old)
    assert "noncomputable def gapG" in fp.statements(gap)
    assert "(F.u * (gapG X))" in gap.lean()


def test_the_fa4_loop_rescales_past_the_threshold_and_its_sum_stays_below_n_e_tau():
    from discovery import fa4

    rng = np.random.default_rng(1)
    x = np.asarray(np.asarray(rng.normal(0, 1, 1024), dtype=np.float32), dtype=np.float64)
    x[512:] += 30.0  # the maximum jumps by more than tau halfway
    got = fa4.run(x, 128, 5.0)
    assert got["rescales"] >= 1 and got["lag"] <= 5.0
    assert got["largest_sum"] <= x.size * math.exp(5.0)
    assert got["error"] < 50 * fpbound.U32
    never = fa4.run(x, 128, math.inf)
    assert never["rescales"] == 0 and never["lag"] > 25


def test_numpy_float32_sum_has_the_depth_fa4_assumes():
    from discovery import fa4

    def chained(a):  # numpy's pairwise sum, written out; its result must match numpy's bit for bit
        n = a.size
        if n <= 128:
            r = [a[j] for j in range(8)]
            for i in range(8, n - n % 8, 8):
                r = [np.float32(r[j] + a[i + j]) for j in range(8)]
            s = np.float32(np.float32(r[0] + r[1]) + np.float32(r[2] + r[3]))
            s = np.float32(s + np.float32(np.float32(r[4] + r[5]) + np.float32(r[6] + r[7])))
            for i in range(n - n % 8, n):
                s = np.float32(s + a[i])
            return s
        h = n // 2 - (n // 2) % 8
        return np.float32(chained(a[:h]) + chained(a[h:]))

    rng = np.random.default_rng(3)
    for n in (128, 256):
        for _ in range(20):
            a = (rng.random(n) * np.exp(rng.normal(0, 3, n))).astype(np.float32)
            assert chained(a) == a.sum(dtype=np.float32)
    assert (fa4.numpy_sum_depth(128), fa4.numpy_sum_depth(256)) == (18, 19)


# --------------------------------------------------------------------------- T0 and T1 (29 Nov)


def test_the_lean_tool_refuses_paths_outside_and_io(tmp_path):
    from discovery import leanmcp

    root = tmp_path.resolve()
    (root / "Evil.lean").write_text('#eval IO.FS.readFile "x"\n', encoding="utf-8")
    (root / "Inc.lean").write_text('def s := include_str "x"\n', encoding="utf-8")
    for name in ("../x.lean", "C:/dev/x.lean", "x.txt", "Missing.lean"):
        out, bad = leanmcp.check(root, "lean", "1000", name)
        assert bad and out.startswith("refused")
    for name in ("Evil.lean", "Inc.lean"):
        out, bad = leanmcp.check(root, "lean", "1000", name)
        assert bad and "refused before Lean ran" in out


def test_the_audit_flags_a_successful_read_outside_the_sandbox(tmp_path):
    from discovery import agentprove

    root = tmp_path / "abc"
    root.mkdir()
    use = lambda i, p: {"type": "tool_use", "id": i, "name": "Read", "input": {"file_path": p}}  # noqa: E731
    events = [
        {"message": {"content": [
            use("1", "own.txt"),
            use("2", str(tmp_path / "other" / "x")),
            use("3", "C:/dev/progetti/x"),
        ]}},
        {"message": {"content": [
            {"type": "tool_result", "tool_use_id": "1", "is_error": False},
            {"type": "tool_result", "tool_use_id": "2", "is_error": False},
            {"type": "tool_result", "tool_use_id": "3", "is_error": True},
        ]}},
        {"message": "a string message"},
    ]  # fmt: skip
    a = agentprove.audit(events, root)
    assert [r["path"] for r in a["leaks"]] == [str(tmp_path / "other" / "x")]
    assert len(a["outside"]) == 2


def test_the_sibling_rules_name_every_other_sandbox_and_never_the_own(tmp_path, monkeypatch):
    from discovery import agentprove

    monkeypatch.setattr(agentprove, "SANDBOXES", tmp_path)
    for name in ("aaaa1111", "aaaa2222", "_cfg"):
        (tmp_path / name).mkdir()
    rules = agentprove.sibling_denies("aaaa1111")
    assert not any("aaaa1111" in r for r in rules)
    assert any(r.endswith("/aaaa2222/**") for r in rules) and any("_cfg" in r for r in rules)


def test_the_fa4_version_1_statement_is_the_one_saved():
    from discovery import fa4

    fp, b = fa4.statement("error", 1)
    saved = fpbound.Path(__file__).parents[1] / "results" / "n3" / "FA4Loop-error-statements.lean"
    assert fp.statements(b) == saved.read_text(encoding="utf-8")
    assert "F.u * tau" not in fa4.error_template(1) and "F.u * tau" in fa4.error_template(2)


def test_numpy_float32_sum_along_rows_is_its_one_dimensional_sum():
    rng = np.random.default_rng(0)
    a = (rng.standard_normal((20, 256)) * np.exp(rng.uniform(-8, 8, (20, 256)))).astype(np.float32)
    rows = a.sum(axis=1, dtype=np.float32)
    assert all(rows[k] == a[k].sum(dtype=np.float32) for k in range(20))


def test_the_constructive_adversary_evaluates_as_fsem_and_the_fold_as_fa4():
    import math

    from discovery import construct, fa4

    lib = {m: prog for m, _, prog in fptable.library()}
    rng = np.random.default_rng(3)
    x = np.asarray(np.float32(3 * rng.standard_normal(1024)), dtype=np.float64)
    for order in ("left", "balanced"):
        t = construct.IRTarget("softmax", lib["SoftmaxOnline"], 256, order)
        t.load({"x": x})
        err, env = fpbound.measure("softmax", lib["SoftmaxOnline"], {"x": x[:, None]}, 256, order)
        assert abs(abs(t.evaluate().signed[0]) - err) < 1e-15
        assert t.evaluate().env[0]["G"] == pytest.approx(env["G"])
    f = construct.FoldTarget(128, 8 * math.log(2))
    f.load({"x": x})
    got = fa4.run(x, 128, 8 * math.log(2))
    assert abs(abs(f.evaluate().signed[0]) - got["error"]) < 1e-14
    over = {
        "i": 300,
        "field": "x",
        "values": np.asarray(construct.ulp_neighbours(x[300], 2), float),
    }
    batch = f.evaluate(over).signed
    y = x.copy()
    y[300] = over["values"][3]
    f2 = construct.FoldTarget(128, 8 * math.log(2))
    f2.load({"x": y})
    assert batch[3] == f2.evaluate().signed[0]


def test_the_kernel_fma_rounds_once():
    from fractions import Fraction

    from discovery import fa4kernel

    rng = np.random.default_rng(1)
    a = (10 * rng.standard_normal(300)).astype(np.float32)
    b = rng.standard_normal(300).astype(np.float32)
    c = (-(a.astype(np.float64) * b)).astype(np.float32)  # near cancellation: midpoints matter
    got = fa4kernel.fma32(a, b, c)
    for i in range(300):
        q = Fraction(float(a[i])) * Fraction(float(b[i])) + Fraction(float(c[i]))
        r = np.float32(float(q))
        cands = [r, np.nextafter(r, np.float32(np.inf)), np.nextafter(r, np.float32(-np.inf))]
        best = min(abs(Fraction(float(x)) - q) for x in cands)
        assert abs(Fraction(float(got[i])) - q) == best


def test_the_kernel_row_sum_follows_fadd_reduce_lanes():
    from discovery import fa4kernel

    rng = np.random.default_rng(2)
    P = rng.random((3, 128)).astype(np.float32)
    init = rng.random(3).astype(np.float32)
    got = fa4kernel.fadd_reduce(P, init)
    for k in range(3):
        lanes = [np.float32(P[k, L]) for L in range(8)]
        lanes[0] = np.float32(init[k] + lanes[0])
        for m in range(1, 16):
            for L in range(8):
                lanes[L] = np.float32(lanes[L] + P[k, 8 * m + L])
        a = np.float32(np.float32(lanes[0] + lanes[2]) + np.float32(lanes[4] + lanes[6]))
        b = np.float32(np.float32(lanes[1] + lanes[3]) + np.float32(lanes[5] + lanes[7]))
        assert got[k] == np.float32(a + b)
    assert int(fa4kernel.emulated_positions(128, 16).sum()) == 16


def test_the_kernel_polynomial_errs_by_about_1471u():
    from discovery import fa4kernel

    f = np.linspace(0.0, 0.999, 20001).astype(np.float32)
    rel = np.abs(fa4kernel.ex2_emu(f).astype(np.float64) - np.exp2(f.astype(np.float64)))
    rel /= np.exp2(f.astype(np.float64))
    assert 1400 < rel.max() / fa4kernel.U < 1472
