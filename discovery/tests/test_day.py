"""Tests for the parts written on 30 Nov (``discovery/GIORNO.md``). None of them calls the CLI or
Lean: the sandbox, the agent and the judge are replaced."""

from __future__ import annotations

import types

import pytest

from discovery import agentprove, fpbound, proverjobs


def _fake_flow(monkeypatch, tmp_path, seen):
    roots = iter(tmp_path / f"root{i}" for i in range(10))

    def fake_sandbox(fp, b, name):
        root = next(roots)
        root.mkdir()
        tpl = fp.proofs(b, "-- helper lemmas here", "sorry", fpbound.STATEMENTS)
        (root / f"{fpbound.PROOFS}.lean").write_text(tpl, encoding="utf-8")
        return root

    def fake_agent(prompt, root, model, turns, timeout, stop=None, transcript=None, **kw):
        seen.append(
            {
                "prompt": prompt,
                "proofs": (root / f"{fpbound.PROOFS}.lean").read_text(encoding="utf-8"),
                "files": sorted(p.name for p in root.iterdir()),
            }
        )
        return {"cost_usd": 0.0, "audit": {"leaks": []}, "error": "", "result": ""}

    verdict = types.SimpleNamespace(stage="compile", ok=False, errors=["x"], axioms=[])
    monkeypatch.setattr(agentprove, "sandbox", fake_sandbox)
    monkeypatch.setattr(agentprove, "run_agent", fake_agent)
    monkeypatch.setattr(fpbound, "judge", lambda *a, **k: verdict)


def test_seed_and_extra_files_reach_every_sandbox_and_the_record(monkeypatch, tmp_path):
    seen: list[dict] = []
    _fake_flow(monkeypatch, tmp_path, seen)
    j = proverjobs.t22()
    rec = agentprove.prove_parallel(
        j["fp"], j["b"], j["module"], tmp_path / "out", "m-test", attempts=2,
        seed=j["seed"], extra_files={"ref.lean": "-- a reference"},
        extra_prompt=j["extra_prompt"], material=j["material"],
    )  # fmt: skip
    assert len(seen) == 2
    for s in seen:
        assert s["proofs"] == j["seed"]
        assert "ref.lean" in s["files"]
        assert s["prompt"].endswith(j["extra_prompt"].strip())
    assert rec["starting_material"]["seed_from"].endswith("FO-attention-partial.lean")
    assert rec["model"] == "m-test" and len(rec["attempts"]) == 2
    saved = (tmp_path / "out" / "prompts" / "T22-attention-agent.txt").read_text(encoding="utf-8")
    assert "Starting material" in saved


def test_a_seed_outside_the_frame_is_refused(monkeypatch, tmp_path):
    seen: list[dict] = []
    _fake_flow(monkeypatch, tmp_path, seen)
    j = proverjobs.t22()
    bad = j["seed"].replace("theorem fp_bound :", "theorem fp_bound : True →", 1)
    with pytest.raises(ValueError, match="frame"):
        agentprove.prove_parallel(j["fp"], j["b"], "x", tmp_path / "out", "m", seed=bad)
    with pytest.raises(ValueError, match="plain name"):
        agentprove.prove_parallel(
            j["fp"], j["b"], "x", tmp_path / "out", "m", extra_files={"../x.lean": ""}
        )
    with pytest.raises(ValueError, match="plain name"):
        agentprove.prove_parallel(
            j["fp"], j["b"], "x", tmp_path / "out", "m", extra_files={"FPProofs.lean": ""}
        )
    assert seen == []


def test_t22_seed_is_the_partial_proof_with_one_sorry():
    j = proverjobs.t22()
    helpers, proof = agentprove.extract(j["seed"])
    assert helpers.count("sorry") == 1 and "theorem final2B" in helpers
    assert proof.strip() == "exact fp_bound_core2"
    assert j["material"]["seed_is_the_file"] is True
    assert j["material"]["sorry_left"] == ["final2B"]
    note = proverjobs.t22(search_note="A search found 0.5.")["extra_prompt"]
    assert note.endswith("A search found 0.5.")


def test_slope_test_tells_a_second_order_gap_from_a_wrong_first_order():
    from discovery import t1slope as T

    second = [3.0 * u for u in T.UNITS]  # the gap of an exact first order: c·u
    assert abs(T.slope(second) - 1) < 1e-12 and T.verdict(second)
    wrong = [2e-3 + 3.0 * u for u in T.UNITS]  # a first order off by 0.2 %: the gap stays
    assert T.slope(wrong) < 0.01 and not T.verdict(wrong)
    assert T.verdict([0.0] * len(T.UNITS))
    assert not T.verdict([0.0, 1e-9, 1e-10, 1e-11, 1e-12])
    # the old threshold would fail a pure second order with a large coefficient
    big = [40.0 * u for u in T.UNITS]
    assert abs(big[0]) > T.OLD_THRESHOLD and T.verdict(big)


def test_variant_depth_differs_from_the_kernels_here_and_not_at_fa4():
    from discovery import kfold
    from discovery import oracle as O
    from discovery import vdepth as V

    assert V.D_KERNEL == max(O.additions_on_path(V.N + 1, "pairwise")) == 7
    assert V.D_VARIANT == max(O.additions_on_path(V.N, "pairwise")) == 7
    r = V.reach()
    for u in ("2^-24", "2^-16"):
        assert r[u]["here_variant_D+3"] < r[u]["here_kernel_D+2"]
        assert r[u]["FA4_variant_D+3"] == r[u]["FA4_kernel_D+2"]
    assert (r["2^-16"]["here_variant_D+3"], r["2^-16"]["here_kernel_D+2"]) == (81, 90)
    # the hypotheses and the bounds evaluated are the Lean statements'
    assert "((Bs.length : ℝ) * (D + 3) + 2) * (F.u + ueR) ≤ 1 / 16" in kfold.KERNEL_V_TIGHTM
    assert "((Bs.length : ℝ) * (D + 2) + 2) * (F.u + ueR) ≤ 1 / 16" in kfold.KERNEL_TIGHTM
    assert "((D : ℝ) + (Bs.length : ℝ) + 3 * (st.k : ℝ) + 1) * F.u" in kfold.KERNEL_V_TIGHTM
    assert "((D : ℝ) * (Bs.length : ℝ) + 3 * (st.k : ℝ) + 2) * F.u" in kfold.KERNEL_TIGHTM
    S = V.row("sink", 81)
    assert V.hypotheses(S, 0.0, V.U16, True)["depth (blocks(D+3)+2)(u+ueR)<=1/16"]
    S = V.row("sink", 82)
    assert not V.hypotheses(S, 0.0, V.U16, True)["depth (blocks(D+3)+2)(u+ueR)<=1/16"]
    assert V.hypotheses(S, 0.0, V.U16, False)["depth (blocks(D+2)+2)(u+ueR)<=1/16"]


def test_t23c_carries_the_reference_and_declares_it():
    j = proverjobs.t23c()
    assert j["seed"] is None
    (name, text), = j["extra_files"].items()
    assert name == "reference-kernel-tightm-proof.lean"
    assert "namespace Discovery.FP.FA4Kernel" in text and "sorry" not in text
    decl = j["material"]["extra_files"][name]
    assert decl["from"] == "discovery/results/o2/T7-kernel-tightm-proof.lean"
    assert decl["sha256"] == proverjobs._sha(text)
    # the note describes the bound that the statement really has
    stmt = j["fp"].statements(j["b"])
    assert "(ueE + (ueP - ueE) * pmass c X)" in stmt and "(ueP - ueE) ^ 2" in stmt
