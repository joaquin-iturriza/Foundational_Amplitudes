"""dan_on_v4.pp4_change: the PP4 re-read's per-probe change against data/dan_on_v4.json (the script runs on import,
so only the function is taken from its source)."""
import ast
import os

import numpy as np

P = os.path.join(os.path.dirname(__file__), "..", "analysis", "catalog_case", "dan_on_v4.py")


def pp4_change():
    tree = ast.parse(open(P).read())
    f = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "pp4_change")
    ns = {"np": np}
    exec(compile(ast.Module([f], []), P, "exec"), ns)
    return ns["pp4_change"]


def test_change_per_model():
    d = {"axes": {"PP4": {"probes": {"a": {"dan": {"med_abs_log": 2.0}, "v4": {"med_abs_log": 0.1}},
                                      "b": {"dan": {"med_abs_log": 1.0}, "v4": {"med_abs_log": 0.2}}}}}}
    h = {"probe_med_abs": {"a": [2.2, 0.1], "b": [1.0, 0.2]}}
    c = pp4_change()(h, d)
    assert c["dan"]["n"] == 2 and np.isclose(c["dan"]["max"], 0.1) and np.isclose(c["dan"]["median"], 0.05)
    assert c["v4"]["max"] == 0
