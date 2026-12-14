"""Tests for budget_simulator.py. Run with: python -m pytest"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import budget_simulator as bs  # noqa: E402

Z90 = 1.2815515655446004          # standard normal score of the 90th percentile


def model(inputs, lines, correlations=None, constants=None, result=None):
    raw = {"inputs": inputs, "lines": lines, "constants": constants or {}, "correlations": correlations or []}
    if result:
        raw["model"] = {"result": result}
    return bs.build_model(raw, ROOT)


TWO_NORMALS = {"a": {"dist": "normal", "base": 100, "sd": 10}, "b": {"dist": "normal", "base": 50, "spread_pct": 10}}


def test_sum_of_independent_normals_matches_the_formula():
    m = model(TWO_NORMALS, {"total": "a + b"})
    x = bs.simulate(m, 200_000, seed=1)["total"]
    sd = math.sqrt(10**2 + 5**2)                      # variances add: 11.18
    assert x.mean() == pytest.approx(150, abs=0.1)
    assert x.std() == pytest.approx(sd, rel=0.01)
    assert np.percentile(x, 90) == pytest.approx(150 + Z90 * sd, abs=0.15)


def test_correlation_changes_the_spread_as_expected():
    m = model(TWO_NORMALS, {"total": "a + b", "gap": "a - b"}, correlations=[["a", "b", 0.5]])
    sims = bs.simulate(m, 200_000, seed=2)
    assert sims["total"].std() == pytest.approx(math.sqrt(100 + 25 + 2 * 0.5 * 10 * 5), rel=0.01)   # 13.23
    assert sims["gap"].std() == pytest.approx(math.sqrt(100 + 25 - 2 * 0.5 * 10 * 5), rel=0.01)     # 8.66
    assert np.corrcoef(sims["a"], sims["b"])[0, 1] == pytest.approx(0.5, abs=0.01)
    independent = bs.simulate(m, 200_000, seed=2, correlated=False)
    assert independent["total"].std() == pytest.approx(math.sqrt(125), rel=0.01)


def test_triangular_and_event_inputs_match_their_known_shapes():
    m = model({"t": {"dist": "triangular", "low": 10, "mode": 20, "high": 60},
               "e": {"dist": "event", "probability": 0.2, "impact": 5},
               "u": {"dist": "uniform", "low": 0, "high": 4}}, {"y": "t - e + u"})
    sims = bs.simulate(m, 200_000, seed=3)
    assert sims["t"].mean() == pytest.approx(30, abs=0.1)              # (low + mode + high) / 3
    assert np.median(sims["t"]) == pytest.approx(60 - math.sqrt(0.5 * 50 * 40), abs=0.15)
    assert (sims["e"] == 5).mean() == pytest.approx(0.2, abs=0.005)
    assert set(np.unique(sims["e"])) == {0.0, 5.0}
    assert sims["u"].mean() == pytest.approx(2, abs=0.02)
    assert bs.point_result(m, bs.base_values(m)) == pytest.approx(20 - 0 + 2)   # budget: mode, no event, midpoint


def test_same_seed_gives_identical_results_and_another_seed_does_not():
    m = bs.load_model(ROOT / "data" / "budget_model.yaml")
    first = bs.simulate(m, 5_000, seed=11)
    second = bs.simulate(m, 5_000, seed=11)
    other = bs.simulate(m, 5_000, seed=12)
    for name in first:
        assert np.array_equal(first[name], second[name])
    assert not np.array_equal(first[m.result], other[m.result])


def test_formulas_are_evaluated_safely():
    m = model({"a": {"dist": "fixed", "value": 3}, "b": {"dist": "fixed", "value": 5}},
              {"c": "max(a - b, 0) * 2 + min(a, b, 4) ** 2 + abs(-a)"})
    out = bs.evaluate(m, {"a": np.array([3.0, 9.0]), "b": np.array([5.0, 5.0])})["c"]
    assert out.tolist() == [0 + 9 + 3, 8 + 16 + 9]
    for bad, message in [("__import__('os').system('dir')", "not allowed"), ("a.real", "not allowed"),
                         ("a if b else 0", "not allowed"), ("a > b", "not allowed"), ("[a][0]", "not allowed"),
                         ("open('x')", "not allowed"), ("d + 1", "unknown name 'd'"), ("max(a)", "wrong number")]:
        with pytest.raises(bs.ModelError, match=message):
            model({"a": {"dist": "fixed", "value": 1}, "b": {"dist": "fixed", "value": 1}}, {"c": bad})
    with pytest.raises(bs.ModelError, match="not a finite number"):
        bs.evaluate(model({"a": {"dist": "fixed", "value": 0}}, {"c": "1 / a"}), {"a": 0.0})


def test_bad_model_input_is_reported_not_ignored():
    with pytest.raises(bs.ModelError, match="low <= mode <= high"):
        model({"a": {"dist": "triangular", "low": 5, "mode": 1, "high": 9}}, {"c": "a"})
    with pytest.raises(bs.ModelError, match="probability"):
        model({"a": {"dist": "event", "probability": 1.5, "impact": 9}}, {"c": "a"})
    with pytest.raises(bs.ModelError, match="'zz' is not an input"):
        model(TWO_NORMALS, {"c": "a + b"}, correlations=[["a", "zz", 0.3]])
    three = {**TWO_NORMALS, "c": {"dist": "normal", "base": 1, "sd": 1}}
    with pytest.raises(bs.ModelError, match="contradict"):          # a and b both strongly tied to c, but opposite to each other
        model(three, {"y": "a + b + c"}, correlations=[["a", "b", -0.9], ["a", "c", 0.9], ["b", "c", 0.9]])
    with pytest.raises(bs.ModelError, match="not an input, an input parameter or a constant"):
        bs.apply_changes(model(TWO_NORMALS, {"c": "a + b"}), set_values={"typo": 1})


def test_tornado_swing_and_what_if_match_hand_calculation():
    m = model(TWO_NORMALS, {"profit": "2 * a - b - hedge * 10"}, constants={"hedge": 0})
    sims = bs.simulate(m, 50_000, seed=4)
    sens = bs.sensitivity(m, sims, budget=150).set_index("Input")
    assert sens.loc["a", "Swing"] == pytest.approx(2 * 2 * Z90 * 10)   # 2 x (P90 - P10) of a
    assert sens.loc["b", "Swing"] == pytest.approx(2 * Z90 * 5)
    assert sens.loc["a", "Share of variance"] > sens.loc["b", "Share of variance"]
    fixed = bs.apply_changes(m, set_values={"hedge": 1}, fix=["b"])
    x = bs.simulate(fixed, 200_000, seed=4)["profit"]
    assert x.mean() == pytest.approx(200 - 50 - 10, abs=0.15)           # constant changed, b fixed at base
    assert x.std() == pytest.approx(20, rel=0.01)                       # only a varies now: sd 2 x 10
    shifted = bs.apply_changes(m, shift_pct={"a": -10})
    assert shifted.inputs["a"]["base"] == pytest.approx(90) and m.inputs["a"]["base"] == 100   # original untouched


def test_convergence_and_history_checks():
    m = bs.load_model(ROOT / "data" / "budget_model.yaml")
    conv = bs.convergence(m, seed=42, checkpoints=[1000, 10000, 50000], budget=12.4)
    assert abs(conv["P50 change"].iloc[-1]) < 0.15 and abs(conv["P90 change"].iloc[-1]) < 0.15
    frame, issues = bs.load_history(m)
    problems = {(i["Month"], i["Column"]): i["Problem"] for i in issues}
    assert "missing" in problems[("2023-03", "steel_usd_per_t")]
    assert "entry error" in problems[("2024-07", "inr_usd")]
    assert any("more than once" in p for p in problems.values())
    assert frame["month"].is_unique


def test_end_to_end_on_the_sample_budget(tmp_path):
    m = bs.load_model(ROOT / "data" / "budget_model.yaml")
    result = bs.run(m, tmp_path / "out", tmp_path / "img", runs=10_000, quiet=True,
                    custom={"name": "Hedge all", "set": {"hedge_ratio": 1.0}})
    assert result["budget"] == pytest.approx(12.388, abs=0.001)
    s = result["summary"]
    assert s["P10"] < s["P50"] < s["P90"]
    assert s["P50"] < result["budget"]                      # uneven ranges and events pull the median down
    assert 0 < s["Chance of meeting budget"] < 0.5 and 0 < s["Chance of a loss"] < 0.5
    gap = result["gap"]
    assert gap["Budget"] + gap["Uneven ranges"] + gap["Discrete risks"] == pytest.approx(gap["Median"])
    assert "Hedge all" in result["scenarios"]["Scenario"].tolist()
    assert result["elapsed"] < 5
    import openpyxl
    sheets = openpyxl.load_workbook(tmp_path / "out" / "budget_risk.xlsx", read_only=True).sheetnames
    for sheet in ("Summary", "Percentiles by line", "Sensitivity", "Scenarios", "Simulated runs"):
        assert sheet in sheets
    assert {p.name for p in (tmp_path / "img").glob("*.png")} == {
        "profit_distribution.png", "sensitivity.png", "mitigation.png"}
