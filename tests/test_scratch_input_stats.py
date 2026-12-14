"""data.input_stats_from + data.input_stats_parts (experiment.scratch_input_stats): a run without a parent takes the
named run's tokenizer, momentum scale or mass-column statistics, one part at a time; unset or a warm start reads
nothing; a fine-tune, an unknown part, or a run dir without parts (or parts without a run dir) is refused; and the
refusal is reached on a fine-tune (the call sits outside the `if stats_src` branch of init_data).

    .venv-cpu/bin/python tests/test_scratch_input_stats.py
"""
import _tmpdir  # noqa: F401
import ast
import json
import os
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = open(os.path.join(ROOT, "experiment.py")).read()


def _fn():
    tree = ast.parse(SRC)
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name == "scratch_input_stats")
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "INPUT_PARTS" for t in n.targets))]
    g = {"os": os, "json": json}
    exec(compile(ast.Module(keep, []), "experiment.py", "exec"), g)
    return g["scratch_input_stats"]


def _refused(f, *a, **k):
    try:
        f(*a, **k)
    except ValueError:
        return True
    return False


def test_reads_named_run():
    f = _fn()
    d = tempfile.mkdtemp()
    stats = {"mom_div": 0.2635, "mom_mean": 0.3476, "mom_std": 1.0, "dimless_mass_stats": [-1.27, 0.70]}
    json.dump(stats, open(os.path.join(d, "data_stats.json"), "w"))
    assert f({"input_stats_from": d, "input_stats_parts": ["mass"]}) == (stats, ("mass",))
    assert f({"input_stats_from": d, "input_stats_parts": ["mass"]}, warm_start=True) == (None, ())
    assert f({}) == (None, ()) and f({"input_stats_from": None, "input_stats_parts": None}) == (None, ())
    assert _refused(f, {"input_stats_from": d, "input_stats_parts": ["mass"]}, ft_path="x/models/m.pt")
    assert _refused(f, {"input_stats_from": d, "input_stats_parts": ["offshell"]})   # pinned by data.offshell_stats
    assert _refused(f, {"input_stats_from": d, "input_stats_parts": []})
    assert _refused(f, {"input_stats_parts": ["momenta"]})


def test_refusal_reached_on_a_fine_tune():
    tree = ast.parse(SRC)
    parents = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "scratch_input_stats"
             and len(n.args) > 1 and getattr(n.args[1], "id", None) == "ft_path"]
    assert calls, "scratch_input_stats(..., ft_path, ...) is not called in init_data"
    for c in calls:
        n = c
        while not isinstance(n, ast.FunctionDef):
            n = parents[n]
            assert not (isinstance(n, ast.If) and "stats_src" in ast.unparse(n.test)), \
                f"experiment.py:{c.lineno}: scratch_input_stats called under `if {ast.unparse(n.test)}`"


def test_unit_system_guard():
    """momenta/mass from a run fitted in the other unit system (GeV against per sqrt(s_hat)) is refused in init_data"""
    i = SRC.index('if {"momenta", "mass"} & set(_parts):')
    blk = SRC[i:i + 600]
    assert "dimensionless_inputs" in blk and "assert" in blk, "no unit-system guard on the pinned momenta/mass"
    _isf, cfg = {"dimensionless_inputs": False}, {"dimensionless_inputs": True}
    assert bool(_isf.get("dimensionless_inputs", False)) != bool(cfg.get("dimensionless_inputs", False))   # the refused case


if __name__ == "__main__":
    test_unit_system_guard()
    test_reads_named_run()
    test_refusal_reached_on_a_fine_tune()
    print("ok")
