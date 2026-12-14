"""Monte Carlo Budget Risk Simulator: turn a single-point profit budget into a range.

The annual budget says "profit Rs 12.4 crore", built from one guess per driver. This tool
replaces every uncertain driver with a distribution, simulates thousands of possible years
and reports how likely the budget is to be met, how bad the realistic downside is and which
assumptions matter most.

    Model      a driver-based budget in YAML: inputs with a base value and an uncertainty
               (triangular, normal, uniform or a yes/no event), constants, correlations and
               the formulas that build revenue, costs and profit line by line
    Simulate   correlated draws (Gaussian copula: Cholesky factor applied to normal scores),
               vectorised with NumPy and seeded; convergence is checked and reported
    Report     P10/P50/P90 of every line, the chance of meeting the budget and of a loss,
               expected shortfall, and why the simulated median differs from the budget
    Explain    tornado chart (each input from its P10 to its P90, the others at base) and
               simulation-based importance (rank correlation), with and without correlations
    What-if    change an assumption or add a mitigation and compare the risk before and after

Formulas are never passed to eval(). Each one is parsed with Python's ast module into a
syntax tree, the tree is checked against a short allow-list (numbers, names defined in the
model, + - * / ** and the functions min, max, abs, sqrt, exp, log) and then worked out by a
small interpreter on NumPy arrays. Anything else (attribute access, imports, indexing,
comparisons, unknown names) is rejected with a message before the simulation starts.

Usage:
    python budget_simulator.py                                   # sample budget, 20,000 runs
    python budget_simulator.py --model my_budget.yaml --runs 50000 --seed 7
    python budget_simulator.py --set hedge_ratio=0.5             # what-if: hedge half the USD flows
    python budget_simulator.py --set steel_usd=670 --fix inr_usd # fix steel at 670 and the rupee at base
    python budget_simulator.py --shift vol_export=-10            # export volume range 10% lower
    python budget_simulator.py --set customer_loss_t.probability=0.05

Author : Swaminathan Narayanan
Repo   : https://github.com/Swami529796/monte-carlo-budget-simulator
"""
from __future__ import annotations

import argparse
import ast
import copy
import functools
import keyword
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.special import ndtr, ndtri  # noqa: E402  (normal CDF and its inverse)

HERE = Path(__file__).parent
DEFAULT_MODEL = HERE / "data" / "budget_model.yaml"
NAVY, LIGHT, AMBER, GREY = "#1F4E78", "#9DB7D5", "#E08A00", "#595959"
PERCENTILES = [5, 10, 25, 50, 75, 90, 95]
DEFAULT_SIM = {"runs": 20000, "seed": 42, "convergence_checkpoints": [1000, 2000, 5000, 10000, 20000, 50000],
               "convergence_tolerance": 0.10, "seed_repeats": 20, "sample_runs": 1000}
log = logging.getLogger("budget")


class ModelError(ValueError):
    """The budget model, its data or a what-if change is invalid; the message says why."""


# --------------------------------------------------------------------------- safe formulas

_BINARY = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide, ast.Pow: np.power}
_UNARY = {ast.USub: np.negative, ast.UAdd: np.positive}
# name -> (NumPy function, fewest arguments, most arguments or None)
_FUNCS = {"min": (np.minimum, 2, None), "max": (np.maximum, 2, None), "abs": (np.abs, 1, 1),
          "sqrt": (np.sqrt, 1, 1), "exp": (np.exp, 1, 1), "log": (np.log, 1, 1)}
ALLOWED = "numbers, names defined above, + - * / ** ( ) and min, max, abs, sqrt, exp, log"


def parse_formula(text, known: set, where: str) -> ast.Expression:
    """Parse one formula and check every node against the allow-list. Never executes anything."""
    try:
        tree = ast.parse(str(text).strip(), mode="eval")
    except SyntaxError as exc:
        raise ModelError(f"{where}: cannot read the formula '{text}' ({exc.msg})") from None
    _check(tree.body, known, where)
    return tree


def _check(node: ast.AST, known: set, where: str) -> None:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return
    if isinstance(node, ast.Name):
        if node.id not in known:
            raise ModelError(f"{where}: unknown name '{node.id}' (use an input, a constant or a line defined above)")
        return
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        _check(node.left, known, where)
        _check(node.right, known, where)
        return
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        _check(node.operand, known, where)
        return
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS
            and not node.keywords):
        _, fewest, most = _FUNCS[node.func.id]
        if len(node.args) < fewest or (most is not None and len(node.args) > most):
            raise ModelError(f"{where}: {node.func.id}() has the wrong number of arguments")
        for arg in node.args:
            _check(arg, known, where)
        return
    raise ModelError(f"{where}: '{ast.unparse(node)}' is not allowed; formulas may use only {ALLOWED}")


def _eval(node: ast.AST, env: dict):
    """Work out a checked syntax tree. Values may be NumPy arrays (one element per run) or numbers."""
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.BinOp):
        return _BINARY[type(node.op)](_eval(node.left, env), _eval(node.right, env))
    if isinstance(node, ast.UnaryOp):
        return _UNARY[type(node.op)](_eval(node.operand, env))
    func = _FUNCS[node.func.id][0]
    args = [_eval(arg, env) for arg in node.args]
    return functools.reduce(func, args) if len(args) > 1 else func(args[0])


# --------------------------------------------------------------------------- distributions

DIST_PARAMS = {"triangular": ["low", "mode", "high"], "normal": ["base"], "uniform": ["low", "high"],
               "event": ["probability", "impact"], "fixed": ["value"]}


def check_input(name: str, spec) -> dict:
    """Validate one input and return it in a standard form with its base (budget) value."""
    where = f"input '{name}'"
    if not isinstance(spec, dict):
        raise ModelError(f"{where}: expected settings such as dist, low, mode, high")
    dist = str(spec.get("dist", "")).strip().lower()
    if dist not in DIST_PARAMS:
        raise ModelError(f"{where}: dist must be one of {', '.join(DIST_PARAMS)}, not '{spec.get('dist')}'")
    needed = list(DIST_PARAMS[dist])
    if dist == "normal":
        needed.append("spread_pct" if "spread_pct" in spec else "sd")
    if dist == "uniform" and "base" in spec:
        needed.append("base")
    out = {"dist": dist, "label": str(spec.get("label", name)), "unit": str(spec.get("unit", ""))}
    for key in needed:
        if key not in spec:
            raise ModelError(f"{where}: a {dist} input needs '{key}'")
        try:
            out[key] = float(spec[key])
        except (TypeError, ValueError):
            raise ModelError(f"{where}: '{key}' must be a number, not {spec[key]!r}") from None
    if dist == "triangular":
        if not (out["low"] <= out["mode"] <= out["high"]) or out["low"] == out["high"]:
            raise ModelError(f"{where}: needs low <= mode <= high with low < high")
        out["base"] = out["mode"]
    elif dist == "normal":
        if "spread_pct" in out:
            out["sd"] = abs(out["base"]) * out["spread_pct"] / 100
        if out["sd"] < 0:
            raise ModelError(f"{where}: the spread cannot be negative")
    elif dist == "uniform":
        if out["low"] >= out["high"]:
            raise ModelError(f"{where}: needs low < high")
        out.setdefault("base", (out["low"] + out["high"]) / 2)
        if not out["low"] <= out["base"] <= out["high"]:
            raise ModelError(f"{where}: base must lie between low and high")
    elif dist == "event":
        if not 0 <= out["probability"] <= 1:
            raise ModelError(f"{where}: probability must be between 0 and 1")
        out["base"] = 0.0                       # the budget assumes the event does not happen
    else:
        out["base"] = out["value"]
    return out


def inverse_cdf(spec: dict, u: np.ndarray) -> np.ndarray:
    """Turn uniform scores (0 to 1) into values of the input's distribution."""
    dist = spec["dist"]
    if dist == "triangular":
        a, c, b = spec["low"], spec["mode"], spec["high"]
        split = (c - a) / (b - a)
        return np.where(u < split, a + np.sqrt(u * (b - a) * (c - a)), b - np.sqrt((1 - u) * (b - a) * (b - c)))
    if dist == "normal":
        return spec["base"] + spec["sd"] * ndtri(u)
    if dist == "uniform":
        return spec["low"] + u * (spec["high"] - spec["low"])
    if dist == "event":                        # a high score = the event happens
        return np.where(u > 1 - spec["probability"], spec["impact"], 0.0)
    return np.full(np.shape(u), spec["value"])


def quantile(spec: dict, q: float) -> float:
    return float(inverse_cdf(spec, np.array([q]))[0])


def dist_mean(spec: dict) -> float:
    dist = spec["dist"]
    if dist == "triangular":
        return (spec["low"] + spec["mode"] + spec["high"]) / 3
    if dist == "uniform":
        return (spec["low"] + spec["high"]) / 2
    if dist == "event":
        return spec["probability"] * spec["impact"]
    return spec["base"]


def describe(spec: dict) -> str:
    dist = spec["dist"]
    if dist == "triangular":
        return f"triangular {spec['low']:,.6g} / {spec['mode']:,.6g} / {spec['high']:,.6g}"
    if dist == "normal":
        return f"normal {spec['base']:,.6g}, sd {spec['sd']:,.6g}"
    if dist == "uniform":
        return f"uniform {spec['low']:,.6g} to {spec['high']:,.6g}"
    if dist == "event":
        return f"event: {spec['probability']:.0%} chance of {spec['impact']:,.6g}"
    return f"fixed at {spec['value']:,.6g}"


# --------------------------------------------------------------------------- the model

@dataclass
class Model:
    raw: dict
    name: str
    units: str
    result: str
    inputs: dict          # name -> checked spec
    constants: dict
    line_text: dict
    lines: dict           # name -> parsed formula
    report_lines: list
    corr: np.ndarray
    sim: dict
    scenarios: list
    history: dict | None
    base_dir: Path


def _name_ok(name: str, what: str) -> None:
    if not str(name).isidentifier() or keyword.iskeyword(name) or name in _FUNCS:
        raise ModelError(f"{what} name '{name}' is not allowed (letters, digits and _ only, not a function name)")


def build_model(raw: dict, base_dir: Path) -> Model:
    if not isinstance(raw, dict) or not raw.get("inputs") or not raw.get("lines"):
        raise ModelError("the model needs an 'inputs' section and a 'lines' section")
    info = raw.get("model") or {}
    inputs = {}
    for name, spec in raw["inputs"].items():
        _name_ok(name, "input")
        inputs[name] = check_input(name, spec)
    constants = {}
    for name, value in (raw.get("constants") or {}).items():
        _name_ok(name, "constant")
        if name in inputs:
            raise ModelError(f"'{name}' is both an input and a constant")
        try:
            constants[name] = float(value)
        except (TypeError, ValueError):
            raise ModelError(f"constant '{name}' must be a number, not {value!r}") from None
    known = set(inputs) | set(constants)
    lines, line_text = {}, {}
    for name, text in raw["lines"].items():
        _name_ok(name, "line")
        if name in known:
            raise ModelError(f"line '{name}' uses a name that is already an input, constant or line")
        lines[name] = parse_formula(text, known, f"line '{name}'")
        line_text[name] = str(text)
        known.add(name)
    result = info.get("result", list(lines)[-1])
    if result not in lines:
        raise ModelError(f"model.result '{result}' is not one of the lines")
    report = list(raw.get("report_lines") or lines)
    for name in report:
        if name not in lines:
            raise ModelError(f"report_lines: '{name}' is not a line")
    if result not in report:
        report.append(result)

    order = list(inputs)
    corr = np.eye(len(order))
    seen = {}
    for item in raw.get("correlations") or []:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise ModelError(f"correlation {item!r}: write it as [input, input, value]")
        a, b, rho = item
        for x in (a, b):
            if x not in inputs:
                raise ModelError(f"correlation {item!r}: '{x}' is not an input")
        if a == b:
            raise ModelError(f"correlation {item!r}: an input cannot be correlated with itself")
        try:
            rho = float(rho)
        except (TypeError, ValueError):
            raise ModelError(f"correlation {item!r}: the value must be a number") from None
        if not -1 < rho < 1:
            raise ModelError(f"correlation {item!r}: the value must be between -1 and 1")
        key = frozenset((a, b))
        if key in seen and seen[key] != rho:
            raise ModelError(f"correlation between '{a}' and '{b}' is given twice with different values")
        seen[key] = rho
        i, j = order.index(a), order.index(b)
        corr[i, j] = corr[j, i] = rho
    smallest = np.linalg.eigvalsh(corr).min()
    if smallest <= 1e-10:
        raise ModelError(f"the correlations contradict each other (the matrix is not positive definite, smallest "
                         f"eigenvalue {smallest:.3f}); weaken some of them")

    sim = {**DEFAULT_SIM, **(raw.get("simulation") or {})}
    scenarios = raw.get("scenarios") or []
    for item in scenarios:
        if not isinstance(item, dict) or "name" not in item:
            raise ModelError(f"scenario {item!r}: needs at least a name")
    return Model(raw=raw, name=str(info.get("name", "Budget model")), units=str(info.get("units", "")),
                 result=result, inputs=inputs, constants=constants, line_text=line_text, lines=lines,
                 report_lines=report, corr=corr, sim=sim, scenarios=scenarios,
                 history=raw.get("history"), base_dir=base_dir)


def load_model(path: Path) -> Model:
    path = Path(path)
    if not path.exists():
        raise ModelError(f"model file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ModelError(f"{path.name} is not valid YAML: {exc}") from None
    return build_model(raw, path.resolve().parent)


def apply_changes(model: Model, set_values: dict | None = None, fix: list | None = None,
                  shift_pct: dict | None = None) -> Model:
    """Return a changed copy of the model (a what-if). The original is left untouched.

    set_values  {constant: value}, {input: value} (fixes the input), {input.parameter: value}
    fix         [input, ...]  fixed at its base value
    shift_pct   {input: percent}  every location parameter moved by this percentage
    """
    raw = copy.deepcopy(model.raw)
    constants = raw.setdefault("constants", {}) or {}
    raw["constants"] = constants
    for key, value in (set_values or {}).items():
        if "." in key:
            name, param = key.split(".", 1)
            if name not in raw["inputs"]:
                raise ModelError(f"what-if '{key}': '{name}' is not an input")
            raw["inputs"][name] = {**raw["inputs"][name], param: value}
        elif key in constants:
            constants[key] = value
        elif key in raw["inputs"]:
            old = model.inputs[key]
            raw["inputs"][key] = {"dist": "fixed", "value": value, "label": old["label"], "unit": old["unit"]}
        else:
            raise ModelError(f"what-if '{key}': not an input, an input parameter or a constant")
    for key in fix or []:
        if key not in raw["inputs"]:
            raise ModelError(f"what-if fix '{key}': not an input")
        old = model.inputs[key]
        raw["inputs"][key] = {"dist": "fixed", "value": old["base"], "label": old["label"], "unit": old["unit"]}
    for key, pct in (shift_pct or {}).items():
        if key not in raw["inputs"]:
            raise ModelError(f"what-if shift '{key}': not an input")
        factor = 1 + float(pct) / 100
        spec = dict(raw["inputs"][key])
        for param in ("low", "mode", "high", "base", "value", "impact", "sd"):
            if param in spec:
                spec[param] = float(spec[param]) * factor
        raw["inputs"][key] = spec
    return build_model(raw, model.base_dir)


def evaluate(model: Model, values: dict) -> dict:
    """Work out every line from input values (arrays for a simulation, numbers for one case)."""
    env = {**model.constants, **values}
    out = {}
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for name, tree in model.lines.items():
            value = np.asarray(_eval(tree.body, env), dtype=float)
            bad = ~np.isfinite(value)
            if bad.any():
                raise ModelError(f"line '{name}' = {model.line_text[name]} is not a finite number in {bad.sum():,} "
                                 f"of {value.size:,} cases (division by zero or log of a negative number?)")
            env[name] = value
            out[name] = value
    return out


def base_values(model: Model) -> dict:
    return {name: spec["base"] for name, spec in model.inputs.items()}


def point_result(model: Model, values: dict) -> float:
    return float(evaluate(model, values)[model.result])


# --------------------------------------------------------------------------- simulation

def draw_scores(model: Model, runs: int, seed: int, correlated: bool = True) -> np.ndarray:
    """Uniform scores, one column per input, joined by a Gaussian copula.

    Independent standard normal draws are multiplied by the Cholesky factor of the
    correlation matrix, which gives normal scores with exactly those correlations; the normal
    CDF then turns each score into a uniform number, and each input's own inverse CDF turns
    that into a value. The inputs keep their own shapes but move together.
    """
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((runs, len(model.inputs)))
    if correlated:
        z = z @ np.linalg.cholesky(model.corr).T
    return np.clip(ndtr(z), 1e-12, 1 - 1e-12)


def simulate(model: Model, runs: int, seed: int, correlated: bool = True) -> dict:
    u = draw_scores(model, runs, seed, correlated)
    values = {name: inverse_cdf(spec, u[:, i]) for i, (name, spec) in enumerate(model.inputs.items())}
    lines = evaluate(model, values)
    return {**values, **{name: np.broadcast_to(v, (runs,)).astype(float) for name, v in lines.items()}}


def risk_summary(x: np.ndarray, budget: float) -> dict:
    p10, p50, p90 = np.percentile(x, [10, 50, 90])
    return {"Mean": x.mean(), "Std dev": x.std(ddof=1), "P10": p10, "P50": p50, "P90": p90,
            "Chance of meeting budget": float((x >= budget).mean()), "Chance of a loss": float((x < 0).mean()),
            "Expected shortfall (avg of worst 10%)": float(x[x <= p10].mean())}


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = pd.Series(a).rank(method="average").to_numpy()
    rb = pd.Series(b).rank(method="average").to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def line_percentiles(model: Model, sims: dict, budget_lines: dict) -> pd.DataFrame:
    rows = []
    for name in model.report_lines:
        x = sims[name]
        row = {"Line": name, "Budget": float(budget_lines[name]), "Mean": x.mean(), "Std dev": x.std(ddof=1)}
        row.update({f"P{p}": v for p, v in zip(PERCENTILES, np.percentile(x, PERCENTILES))})
        row["Chance below budget"] = float((x < budget_lines[name]).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def sensitivity(model: Model, sims: dict, budget: float) -> pd.DataFrame:
    """Tornado swings (one at a time) and simulation-based importance for every uncertain input."""
    base = base_values(model)
    rows = []
    for name, spec in model.inputs.items():
        if spec["dist"] == "fixed":
            continue
        if spec["dist"] == "event":
            low, high, kind = 0.0, spec["impact"], f"event ({spec['probability']:.0%} chance)"
        else:
            low, high, kind = quantile(spec, 0.10), quantile(spec, 0.90), "P10 to P90"
        at_low = point_result(model, {**base, name: low})
        at_high = point_result(model, {**base, name: high})
        at_mean = point_result(model, {**base, name: dist_mean(spec)})
        rows.append({"Input": name, "Label": spec["label"], "Unit": spec["unit"], "Range used": kind,
                     "Low value": low, "High value": high, "Profit at low": at_low, "Profit at high": at_high,
                     "Swing": abs(at_high - at_low), "Base value": spec["base"], "Mean value": dist_mean(spec),
                     "Effect of mean vs base": at_mean - budget,
                     "Rank correlation": spearman(sims[name], sims[model.result])})
    table = pd.DataFrame(rows)
    squared = table["Rank correlation"].fillna(0) ** 2
    table["Share of variance"] = squared / squared.sum() if squared.sum() > 0 else 0.0
    return table.sort_values("Swing", ascending=False).reset_index(drop=True)


def gap_analysis(model: Model, runs: int, seed: int, budget: float, median: float) -> dict:
    """Split the gap between the budget and the simulated median into its two causes."""
    events = {f"{n}.probability": 0 for n, s in model.inputs.items() if s["dist"] == "event"}
    no_events = apply_changes(model, set_values=events) if events else model
    median_no_events = float(np.median(simulate(no_events, runs, seed)[model.result]))
    return {"Budget": budget, "Median without discrete risks": median_no_events, "Median": median,
            "Uneven ranges": median_no_events - budget, "Discrete risks": median - median_no_events}


def convergence(model: Model, seed: int, checkpoints: list, budget: float) -> pd.DataFrame:
    """P10/P50/P90 on the first n runs of one long simulation, for growing n."""
    x = simulate(model, max(checkpoints), seed)[model.result]
    rows, prev = [], None
    for n in sorted(checkpoints):
        p10, p50, p90 = np.percentile(x[:n], [10, 50, 90])
        row = {"Runs": n, "P10": p10, "P50": p50, "P90": p90, "Chance of meeting budget": float((x[:n] >= budget).mean())}
        row["P50 change"] = np.nan if prev is None else p50 - prev[0]
        row["P90 change"] = np.nan if prev is None else p90 - prev[1]
        rows.append(row)
        prev = (p50, p90)
    return pd.DataFrame(rows)


def seed_spread(model: Model, runs: int, seed: int, repeats: int) -> dict:
    stats = np.array([np.percentile(simulate(model, runs, seed + 1 + k)[model.result], [10, 50, 90])
                      for k in range(repeats)])
    return {"repeats": repeats, "P10 sd": stats[:, 0].std(ddof=1), "P50 sd": stats[:, 1].std(ddof=1),
            "P90 sd": stats[:, 2].std(ddof=1)}


# --------------------------------------------------------------------------- history check

def load_history(model: Model, path: Path | None = None) -> tuple[pd.DataFrame | None, list]:
    """Read the history CSV, report every problem with a reason, blank out bad values."""
    cfg = model.history or {}
    issues = []
    if path is None:
        if not cfg.get("file"):
            return None, issues
        path = model.base_dir / cfg["file"]
    path = Path(path)
    if not path.exists():
        issues.append({"Row": "", "Month": "", "Column": "", "Value": "", "Problem": f"file not found: {path.name}",
                       "Action": "history checks skipped"})
        return None, issues
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    date_col = cfg.get("date_column", "month")
    columns = {c["column"] for c in cfg.get("range_checks", [])}
    for c in cfg.get("correlation_checks", []):
        columns.update(c["columns"])
    missing = [c for c in [date_col, *sorted(columns)] if c not in raw.columns]
    if missing:
        raise ModelError(f"{path.name}: missing column(s) {', '.join(missing)}")

    def note(i, month, col, value, problem, action):
        issues.append({"Row": i + 2, "Month": month, "Column": col, "Value": value, "Problem": problem, "Action": action})

    frame = pd.DataFrame({"month": pd.to_datetime(raw[date_col], errors="coerce").dt.to_period("M"),
                          "row": raw.index + 2})                       # row number in the file (header = 1)
    for i in frame.index[frame["month"].isna()]:
        note(i, raw.at[i, date_col], date_col, raw.at[i, date_col], "not a date", "row ignored")
    for col in sorted(columns):
        values = pd.to_numeric(raw[col].str.replace(",", ""), errors="coerce")
        for i in values.index[values.isna()]:
            note(i, raw.at[i, date_col], col, raw.at[i, col], "missing or not a number", "value left blank")
        for i in values.index[values <= 0]:
            note(i, raw.at[i, date_col], col, raw.at[i, col], "zero or negative", "value left blank")
        frame[col] = values.where(values > 0)
    dup = frame["month"].duplicated(keep="first") & frame["month"].notna()
    for i in frame.index[dup]:
        note(i, raw.at[i, date_col], "", "", "month appears more than once", "later copy ignored")
    frame = frame[~dup & frame["month"].notna()].sort_values("month").reset_index(drop=True)

    limit = float(cfg.get("max_jump_pct", 25)) / 100
    for col in sorted(columns):
        neighbours = frame[col].rolling(7, center=True, min_periods=3).median()
        jump = (frame[col] / neighbours - 1).abs() > limit
        for i in frame.index[jump]:
            issues.append({"Row": int(frame.at[i, "row"]), "Month": str(frame.at[i, "month"]), "Column": col,
                           "Value": frame.at[i, col],
                           "Problem": f"{frame.at[i, col] / neighbours[i] - 1:+.0%} from the months around it "
                                      f"(likely entry error)", "Action": "value left blank"})
            frame.at[i, col] = np.nan
    return frame, issues


def history_checks(model: Model, frame: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if frame is None:
        return pd.DataFrame(), pd.DataFrame()
    cfg = model.history or {}
    ranges = []
    for chk in cfg.get("range_checks", []):
        name, col = chk["input"], chk["column"]
        if name not in model.inputs:
            raise ModelError(f"history range check: '{name}' is not an input")
        s = frame[col].to_numpy()
        moves = []
        for t in range(len(s) - 12):                       # next 12-month average vs the level at month t
            ahead = s[t + 1:t + 13]
            if np.isfinite(s[t]) and np.isfinite(ahead).sum() >= 10:
                moves.append(np.nanmean(ahead) / s[t] - 1)
        moves = np.array(moves)
        spec = model.inputs[name]
        ranges.append({"Input": name, "History column": col, "Windows": len(moves),
                       "History P10 move": np.percentile(moves, 10), "History P90 move": np.percentile(moves, 90),
                       "Largest rise": moves.max(), "Largest fall": moves.min(),
                       "Model P10 vs base": quantile(spec, 0.1) / spec["base"] - 1,
                       "Model P90 vs base": quantile(spec, 0.9) / spec["base"] - 1})
    corrs = []
    order = list(model.inputs)
    for chk in cfg.get("correlation_checks", []):
        (a, b), (ca, cb) = chk["inputs"], chk["columns"]
        for x in (a, b):
            if x not in model.inputs:
                raise ModelError(f"history correlation check: '{x}' is not an input")
        ch = frame[[ca, cb]].pct_change(fill_method=None).dropna()
        corrs.append({"Inputs": f"{a} / {b}", "History columns": f"{ca} / {cb}", "Months": len(ch),
                      "History rank correlation": spearman(ch[ca].to_numpy(), ch[cb].to_numpy()),
                      "Model correlation": model.corr[order.index(a), order.index(b)]})
    return pd.DataFrame(ranges), pd.DataFrame(corrs)


# --------------------------------------------------------------------------- scenarios

def run_scenarios(model: Model, scenarios: list, runs: int, seed: int, budget: float) -> tuple[pd.DataFrame, dict]:
    """Simulate the plan and every scenario with the same seed (common random numbers), so the
    differences come from the change and not from different random draws."""
    rows, results = [], {}
    plan = simulate(model, runs, seed)[model.result]
    results["Plan (no mitigation)"] = plan
    rows.append({"Scenario": "Plan (no mitigation)", "Changes": "none", **risk_summary(plan, budget)})
    for item in scenarios:
        changed = apply_changes(model, item.get("set"), item.get("fix"), item.get("shift_pct"))
        x = simulate(changed, runs, seed)[model.result]
        results[item["name"]] = x
        rows.append({"Scenario": item["name"], "Changes": item.get("note") or describe_changes(item),
                     **risk_summary(x, budget)})
    return pd.DataFrame(rows), results


def describe_changes(item: dict) -> str:
    parts = [f"{k} = {v}" for k, v in (item.get("set") or {}).items()]
    parts += [f"{k} fixed at base" for k in item.get("fix") or []]
    parts += [f"{k} {float(v):+g}%" for k, v in (item.get("shift_pct") or {}).items()]
    return "; ".join(parts) or "none"


# --------------------------------------------------------------------------- charts

def tidy(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=GREY)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GREY)


def chart_histogram(x: np.ndarray, budget: float, summary: dict, units: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.hist(x, bins=90, color=LIGHT, edgecolor="white", linewidth=0.3)
    marks = [(summary["P10"], f"P10  {summary['P10']:,.1f}", GREY, "--"),
             (summary["P50"], f"P50 (median)  {summary['P50']:,.1f}", NAVY, "-"),
             (summary["P90"], f"P90  {summary['P90']:,.1f}", GREY, ":"),
             (budget, f"Budget  {budget:,.1f}", AMBER, "-")]
    for value, label, colour, style in marks:
        ax.axvline(value, color=colour, linestyle=style, linewidth=2, label=label)
    if x.min() < 0:
        ax.axvspan(x.min(), 0, color=GREY, alpha=0.08, label=f"Loss  ({summary['Chance of a loss']:.0%} of years)")
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    ax.set_xlabel(f"Profit before tax ({units})", color=GREY)
    ax.set_ylabel("Simulated years", color=GREY)
    ax.set_title(f"Only a {summary['Chance of meeting budget']:.0%} chance of meeting the Rs {budget:,.1f} crore budget: "
                 f"the median year makes Rs {summary['P50']:,.1f} crore", fontsize=12.5, color="black", loc="left")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def chart_tornado(sens: pd.DataFrame, budget: float, units: str, path: Path) -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.5, 6.2), gridspec_kw={"width_ratios": [1.45, 1]})
    data = sens.iloc[::-1]
    y = np.arange(len(data))
    for yi, (_, row) in zip(y, data.iterrows()):
        event = row["Range used"].startswith("event")
        low_c, high_c = (AMBER, AMBER) if event else (LIGHT, NAVY)
        if not event:
            ax.barh(yi, row["Profit at low"] - budget, left=budget, color=low_c, height=0.62)
        ax.barh(yi, row["Profit at high"] - budget, left=budget, color=high_c, height=0.62,
                hatch="//" if event else None, edgecolor="white" if event else None)
    labels = [f"{r['Label']}" + (f"  ({r['Range used'].split('(')[1]}" if r["Range used"].startswith("event") else "")
              for _, r in data.iterrows()]
    ax.set_yticks(y, labels, fontsize=9.5)
    ax.axvline(budget, color=GREY, linewidth=1)
    ax.set_xlabel(f"Profit before tax ({units}); budget {budget:,.1f}", color=GREY)
    ax.set_title("Tornado: one input at a time, others at budget", fontsize=11, loc="left")
    ax.legend(handles=[Patch(color=LIGHT, label="input at its P10"), Patch(color=NAVY, label="input at its P90"),
                       Patch(facecolor=AMBER, hatch="//", edgecolor="white", label="event happens")],
              frameon=False, fontsize=9, loc="lower left")
    tidy(ax)

    imp = sens.sort_values("Share of variance")
    yb = np.arange(len(imp))
    colours = [AMBER if r.startswith("event") else NAVY for r in imp["Range used"]]
    bx.barh(yb, imp["Share of variance"] * 100, color=colours, height=0.62)
    for yi, (_, row) in zip(yb, imp.iterrows()):
        bx.text(row["Share of variance"] * 100 + 0.6, yi, f"{row['Share of variance']:.0%}  (rho {row['Rank correlation']:+.2f})",
                va="center", fontsize=8.5, color=GREY)
    bx.set_yticks(yb, imp["Label"], fontsize=9.5)
    bx.set_xlim(0, imp["Share of variance"].max() * 100 * 1.45)
    bx.set_xlabel("Share of simulated profit variance (%)", color=GREY)
    bx.set_title("Simulation: all inputs moving together", fontsize=11, loc="left")
    tidy(bx)
    ranked = sens.sort_values("Share of variance", ascending=False)["Label"].tolist()
    top_t = sens.iloc[0]["Label"]
    if top_t == ranked[0]:
        title = (f"{top_t} is the biggest risk on both measures; "
                 f"{ranked[1].lower()} comes next once everything varies")
    else:
        title = f"{top_t} swings profit most on its own; {ranked[0].lower()} drives the most risk once everything varies"
    fig.suptitle(title, fontsize=12.5, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def chart_scenarios(results: dict, budget: float, units: str, path: Path) -> None:
    names = list(results)
    fig, ax = plt.subplots(figsize=(11, 0.9 * len(names) + 1.8))
    for i, name in enumerate(names):
        x = results[name]
        p5, p10, p50, p90, p95 = np.percentile(x, [5, 10, 50, 90, 95])
        yi = len(names) - 1 - i
        colour = GREY if i == 0 else NAVY
        ax.plot([p5, p95], [yi, yi], color=colour, linewidth=1.2)
        ax.plot([p10, p90], [yi, yi], color=LIGHT if i == 0 else colour, linewidth=9, solid_capstyle="butt",
                alpha=0.9 if i else 1)
        ax.plot(p50, yi, "o", color="white", markeredgecolor=AMBER if i else NAVY, markersize=8, markeredgewidth=2)
        ax.text(p95 + 0.4, yi,
                f"meet budget {np.mean(x >= budget):.0%} | loss {np.mean(x < 0):.0%} | P10 {p10:,.1f}",
                va="center", fontsize=9, color=GREY)
    ax.axvline(budget, color=AMBER, linewidth=1.5, label=f"Budget {budget:,.1f}")
    ax.axvline(0, color=GREY, linewidth=0.8, linestyle=":")
    ax.set_yticks(range(len(names)), names[::-1], fontsize=10)
    ax.set_ylim(-0.7, len(names) - 0.3)
    right = max(np.percentile(results[n], 95) for n in names)
    left = min(np.percentile(results[n], 5) for n in names)
    ax.set_xlim(left - 1, right + (right - left) * 0.55)
    ax.set_xlabel(f"Profit before tax ({units}). Thick bar P10 to P90, thin line P5 to P95, dot median", color=GREY)
    plan_p10 = np.percentile(results[names[0]], 10)
    best = max(names[1:], key=lambda n: np.percentile(results[n], 10)) if len(names) > 1 else names[0]
    ax.set_title(f"{best} lifts the bad-year profit (P10) from {plan_p10:,.1f} to "
                 f"{np.percentile(results[best], 10):,.1f} crore", fontsize=12.5, loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    tidy(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- workbook

def write_sheet(writer, frame: pd.DataFrame, sheet: str, pct: tuple = (), start_row: int = 0,
                title: str | None = None) -> int:
    from openpyxl.styles import Font
    row0 = start_row + (1 if title else 0)
    frame.to_excel(writer, sheet_name=sheet, index=False, startrow=row0)
    ws = writer.sheets[sheet]
    if title:
        ws.cell(row=start_row + 1, column=1, value=title).font = Font(bold=True, color="1F4E78")
    for j, col in enumerate(frame.columns, start=1):
        width = max([len(str(col))] + [len(f"{v:,.2f}" if isinstance(v, float) else str(v)) for v in frame[col].head(200)])
        ws.column_dimensions[ws.cell(row=1, column=j).column_letter].width = max(ws.column_dimensions[
            ws.cell(row=1, column=j).column_letter].width or 0, min(width + 2, 60))
        if pd.api.types.is_float_dtype(frame[col]):
            fmt = "0.0%" if col in pct else "#,##0.00"
            for r in range(row0 + 2, row0 + 2 + len(frame)):
                ws.cell(row=r, column=j).number_format = fmt
    ws.freeze_panes = None
    return row0 + len(frame) + 2


def write_workbook(path: Path, parts: dict) -> None:
    probs = ("Chance of meeting budget", "Chance of a loss", "Chance below budget", "Share of variance",
             "History P10 move", "History P90 move", "Largest rise", "Largest fall", "Model P10 vs base",
             "Model P90 vs base")
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        summary = parts["summary"]
        ws_row = write_sheet(writer, summary[["Metric", "Value", "Meaning"]], "Summary", title=parts["title"])
        ws = writer.sheets["Summary"]
        for i, kind in enumerate(summary["Kind"], start=3):
            ws.cell(row=i, column=2).number_format = {"pct": "0.0%", "int": "#,##0"}.get(kind, "#,##0.00")
        write_sheet(writer, parts["gap"], "Summary", start_row=ws_row + 1, title="Why the median differs from the budget")
        write_sheet(writer, parts["inputs"], "Inputs")
        write_sheet(writer, parts["lines"], "Percentiles by line", pct=probs)
        write_sheet(writer, parts["sens"], "Sensitivity", pct=probs)
        write_sheet(writer, parts["corr_effect"], "Correlation effect", pct=probs)
        write_sheet(writer, parts["scenarios"], "Scenarios", pct=probs)
        row = write_sheet(writer, parts["convergence"], "Convergence", pct=probs)
        write_sheet(writer, parts["seed_spread"], "Convergence", start_row=row + 1, title="Spread of results across seeds")
        row = 0
        if len(parts["hist_ranges"]):
            row = write_sheet(writer, parts["hist_ranges"], "History check", pct=probs,
                              title="Range check: how far the next 12-month average moved from the level at the time")
            write_sheet(writer, parts["hist_corr"], "History check", start_row=row + 1,
                        title="Correlation check: month-on-month changes")
        write_sheet(writer, parts["issues"] if len(parts["issues"]) else
                    pd.DataFrame({"Problem": ["none found"]}), "Data issues")
        write_sheet(writer, parts["sample"], "Simulated runs")


# --------------------------------------------------------------------------- run

def fmt(value: float) -> str:
    return f"{value:,.2f}"


def run(model: Model, output: Path | None, images: Path | None, runs: int | None = None, seed: int | None = None,
        custom: dict | None = None, history_path: Path | None = None, quiet: bool = False) -> dict:
    say = (lambda *a: None) if quiet else print
    runs = int(runs or model.sim["runs"])
    seed = int(model.sim["seed"] if seed is None else seed)
    if runs < 100:
        raise ModelError("use at least 100 runs")
    base = base_values(model)
    budget_lines = evaluate(model, base)
    budget = float(budget_lines[model.result])

    start = time.perf_counter()
    sims = simulate(model, runs, seed)
    elapsed = time.perf_counter() - start
    profit = sims[model.result]
    summary = risk_summary(profit, budget)
    gap = gap_analysis(model, runs, seed, budget, summary["P50"])
    lines = line_percentiles(model, sims, budget_lines)
    sens = sensitivity(model, sims, budget)
    independent = risk_summary(simulate(model, runs, seed, correlated=False)[model.result], budget)
    checkpoints = [n for n in model.sim["convergence_checkpoints"] if n >= 100]
    conv = convergence(model, seed, checkpoints, budget)
    spread = seed_spread(model, runs, seed, int(model.sim["seed_repeats"]))
    tol = float(model.sim["convergence_tolerance"])
    hist_frame, issues = load_history(model, history_path)
    hist_ranges, hist_corr = history_checks(model, hist_frame)

    scenario_list = list(model.scenarios)
    if custom:
        scenario_list.append(custom)
    scen_table, scen_results = run_scenarios(model, scenario_list, runs, seed, budget)

    # ---- console report
    n_corr = int((np.abs(np.triu(model.corr, 1)) > 0).sum())
    say(f"Model: {model.name}  ({len(model.inputs)} inputs, {n_corr} correlations, {len(model.lines)} lines)")
    say(f"Simulated {runs:,} years in {elapsed:.2f} s (seed {seed})")
    say("")
    say(f"{model.result} ({model.units})")
    say(f"  Single-point budget (every input at its base)   {fmt(budget):>8}")
    say(f"  Simulated mean                                  {fmt(summary['Mean']):>8}")
    say(f"  P10 / P50 / P90                {fmt(summary['P10'])} / {fmt(summary['P50'])} / {fmt(summary['P90'])}")
    say(f"  Chance of meeting the budget                    {summary['Chance of meeting budget']:>8.1%}")
    say(f"  Chance of a loss                                {summary['Chance of a loss']:>8.1%}")
    say(f"  Expected shortfall (average of the worst 10%)   {fmt(summary['Expected shortfall (avg of worst 10%)']):>8}")
    say("")
    say("Why the median is not the budget")
    say(f"  Budget                                          {fmt(budget):>8}")
    say(f"  Uneven ranges (more room down than up)          {gap['Uneven ranges']:>+8.2f}  -> "
        f"{fmt(gap['Median without discrete risks'])} median without the yes/no events")
    say(f"  Discrete risks (yes/no events)                  {gap['Discrete risks']:>+8.2f}  -> {fmt(gap['Median'])} median")
    say("")
    say("Sensitivity (largest tornado swing first)")
    say(f"  {'Input':<31}{'Range used':<22}{'Profit low':>11}{'Profit high':>12}{'Swing':>8}{'Rank corr':>11}{'Var share':>11}")
    for _, r in sens.iterrows():
        say(f"  {r['Label']:<31}{r['Range used']:<22}{r['Profit at low']:>11.2f}{r['Profit at high']:>12.2f}"
            f"{r['Swing']:>8.2f}{r['Rank correlation']:>+11.2f}{r['Share of variance']:>11.0%}")
    say("")
    say("Correlations on vs off")
    say(f"  {'':<40}{'Correlated':>11}{'Independent':>12}")
    corr_rows = []
    for key in ("P10", "P50", "P90", "Std dev", "Chance of meeting budget", "Chance of a loss",
                "Expected shortfall (avg of worst 10%)"):
        corr_rows.append({"Metric": key, "With correlations": summary[key], "Inputs independent": independent[key],
                          "Difference": summary[key] - independent[key]})
        is_pct = key.startswith("Chance")
        f = (lambda v, w: f"{v:>{w}.1%}") if is_pct else (lambda v, w: f"{v:>{w}.2f}")
        say(f"  {key:<40}{f(summary[key], 11)}{f(independent[key], 12)}")
    say("")
    say("Convergence (P50 and P90 on the first n runs of one long simulation)")
    for _, r in conv.iterrows():
        change = "" if np.isnan(r["P50 change"]) else f"   change {r['P50 change']:+.2f} / {r['P90 change']:+.2f}"
        say(f"  {int(r['Runs']):>7,} runs   P50 {r['P50']:6.2f}   P90 {r['P90']:6.2f}{change}")
    first_stable = None
    for n in conv["Runs"]:
        later = conv[conv["Runs"] >= n].iloc[1:]
        if len(later) and (later["P50 change"].abs() < tol).all() and (later["P90 change"].abs() < tol).all():
            first_stable = int(n)
            break
    if first_stable:
        say(f"  Stable within {tol:.2f} from {first_stable:,} runs on.")
    else:
        say(f"  Not yet stable within {tol:.2f}: use more runs.")
    say(f"  Across {spread['repeats']} other seeds at {runs:,} runs, P50 varies by sd {spread['P50 sd']:.3f} "
        f"and P90 by sd {spread['P90 sd']:.3f}.")
    say("")
    if len(hist_ranges):
        say("History check")
        for _, r in hist_ranges.iterrows():
            say(f"  {r['Input']:<16} next-12-month average vs level: history P10 {r['History P10 move']:+.1%}, "
                f"P90 {r['History P90 move']:+.1%}, largest rise {r['Largest rise']:+.1%}; model P10 "
                f"{r['Model P10 vs base']:+.1%}, P90 {r['Model P90 vs base']:+.1%}")
        for _, r in hist_corr.iterrows():
            say(f"  {r['Inputs']:<32} monthly changes: history {r['History rank correlation']:+.2f} over "
                f"{r['Months']} months; model {r['Model correlation']:+.2f}")
    if issues:
        say(f"  {len(issues)} data issue(s) in the history file:")
        for item in issues:
            where = f"{item['Month']} {item['Column']}".strip()
            say(f"    row {item['Row']}, {where}: {item['Problem']} -> {item['Action']}")
    say("")
    say("Scenarios (same random draws as the plan)")
    say(f"  {'Scenario':<34}{'Mean':>7}{'P10':>7}{'P50':>7}{'P90':>7}{'Meet':>7}{'Loss':>7}{'ES10':>7}")
    for _, r in scen_table.iterrows():
        say(f"  {r['Scenario']:<34}{r['Mean']:>7.2f}{r['P10']:>7.2f}{r['P50']:>7.2f}{r['P90']:>7.2f}"
            f"{r['Chance of meeting budget']:>7.0%}{r['Chance of a loss']:>7.0%}"
            f"{r['Expected shortfall (avg of worst 10%)']:>7.2f}")

    # ---- files
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        meaning = {
            "Single-point budget": "every input at its base (most likely) value",
            "Mean": "average over all simulated years", "Std dev": "typical distance from the mean",
            "P10": "9 years in 10 are better than this", "P50": "the median: half the years are better",
            "P90": "only 1 year in 10 is better than this",
            "Chance of meeting budget": "share of simulated years at or above the budget",
            "Chance of a loss": "share of simulated years below zero",
            "Expected shortfall (avg of worst 10%)": "average result of the worst 10% of years"}
        srows = [("Single-point budget", budget, "num")] + [
            (k, v, "pct" if k.startswith("Chance") else "num") for k, v in summary.items()]
        srows += [("Runs", float(runs), "int"), ("Seed", float(seed), "int"), ("Seconds to simulate", elapsed, "num")]
        summary_df = pd.DataFrame([{"Metric": k, "Value": v, "Kind": kind, "Meaning": meaning.get(k, "")}
                                   for k, v, kind in srows])
        gap_df = pd.DataFrame([{"Step": "Budget (single point)", "Rs crore": budget, "Running total": budget},
                               {"Step": "Uneven ranges", "Rs crore": gap["Uneven ranges"],
                                "Running total": gap["Median without discrete risks"]},
                               {"Step": "Discrete risks (events)", "Rs crore": gap["Discrete risks"],
                                "Running total": gap["Median"]}])
        inputs_df = pd.DataFrame([{"Input": n, "Label": s["label"], "Unit": s["unit"], "Distribution": describe(s),
                                   "Base (budget)": s["base"], "Mean": dist_mean(s), "P10": quantile(s, 0.1),
                                   "P50": quantile(s, 0.5), "P90": quantile(s, 0.9),
                                   "Simulated mean": float(sims[n].mean())} for n, s in model.inputs.items()])
        keep = list(model.inputs) + model.report_lines
        n_sample = min(int(model.sim["sample_runs"]), runs)
        sample = pd.DataFrame({k: sims[k][:n_sample] for k in keep})
        sample.insert(0, "Run", np.arange(1, n_sample + 1))
        spread_df = pd.DataFrame([{"Runs": runs, "Seeds": spread["repeats"], "P10 sd": spread["P10 sd"],
                                   "P50 sd": spread["P50 sd"], "P90 sd": spread["P90 sd"]}])
        write_workbook(output / "budget_risk.xlsx", {
            "title": f"{model.name}: {model.result} ({model.units})", "summary": summary_df, "gap": gap_df,
            "inputs": inputs_df, "lines": lines, "sens": sens, "corr_effect": pd.DataFrame(corr_rows),
            "scenarios": scen_table, "convergence": conv, "seed_spread": spread_df, "hist_ranges": hist_ranges,
            "hist_corr": hist_corr, "issues": pd.DataFrame(issues), "sample": sample})
        say("")
        say(f"Workbook: {output / 'budget_risk.xlsx'}")
    if images is not None:
        images.mkdir(parents=True, exist_ok=True)
        chart_histogram(profit, budget, summary, model.units, images / "profit_distribution.png")
        chart_tornado(sens, budget, model.units, images / "sensitivity.png")
        chart_scenarios(scen_results, budget, model.units, images / "mitigation.png")
        say(f"Charts:   {images}")
    return {"budget": budget, "summary": summary, "independent": independent, "gap": gap, "lines": lines,
            "sensitivity": sens, "convergence": conv, "seed_spread": spread, "scenarios": scen_table,
            "history_ranges": hist_ranges, "history_corr": hist_corr, "issues": issues, "elapsed": elapsed,
            "first_stable": first_stable}


def _pairs(items: list | None, what: str) -> dict:
    out = {}
    for item in items or []:
        if "=" not in item:
            raise ModelError(f"{what} '{item}': write it as name=value")
        key, value = item.split("=", 1)
        try:
            out[key.strip()] = float(value)
        except ValueError:
            raise ModelError(f"{what} '{item}': the value must be a number") from None
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Monte Carlo risk analysis of a driver-based profit budget, "
                                                 "with sensitivity and what-if scenarios.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="budget model YAML")
    parser.add_argument("--runs", type=int, help="number of simulated years (default from the model)")
    parser.add_argument("--seed", type=int, help="random seed (default from the model)")
    parser.add_argument("--set", action="append", metavar="NAME=VALUE",
                        help="what-if: set a constant, fix an input at a value, or set input.parameter (repeatable)")
    parser.add_argument("--fix", action="append", metavar="INPUT", help="what-if: fix an input at its base value")
    parser.add_argument("--shift", action="append", metavar="INPUT=PCT",
                        help="what-if: move an input's whole range by this percentage")
    parser.add_argument("--name", default="Command-line what-if", help="label for the what-if scenario")
    parser.add_argument("--history", type=Path, help="history CSV (default from the model)")
    parser.add_argument("--output", type=Path, default=HERE / "output", help="folder for the Excel workbook")
    parser.add_argument("--images", type=Path, default=HERE / "images", help="folder for the PNG charts")
    parser.add_argument("--no-charts", action="store_true", help="skip the PNG charts")
    args = parser.parse_args(argv)
    try:
        model = load_model(args.model)
        custom = None
        if args.set or args.fix or args.shift:
            custom = {"name": args.name, "set": _pairs(args.set, "--set"), "fix": args.fix or [],
                      "shift_pct": _pairs(args.shift, "--shift")}
            apply_changes(model, custom["set"], custom["fix"], custom["shift_pct"])   # fail early on a typo
        run(model, args.output, None if args.no_charts else args.images, args.runs, args.seed, custom, args.history)
    except ModelError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
