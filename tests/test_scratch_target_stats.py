"""data.target_stats_from (experiment.scratch_target_stats): a run without a parent reads the named run's
data_stats.json as its target standardization (then applied by _resolve_amp_preprocessing exactly as a parent_shared
fine-tune's, tests/test_parent_target_stats.py); unset, a fine-tune or a warm start reads nothing.

    .venv-cpu/bin/python tests/test_scratch_target_stats.py
"""
import _tmpdir  # noqa: F401
import ast
import json
import os
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _fn():
    src = open(os.path.join(ROOT, "experiment.py")).read()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "scratch_target_stats")
    g = {"os": os, "json": json}
    exec(compile(ast.Module([fn], []), "experiment.py", "exec"), g)
    return g["scratch_target_stats"]


def test_reads_named_run():
    f = _fn()
    d = tempfile.mkdtemp()
    stats = {"prepd_mean": [0.22], "prepd_std": [5.474]}
    json.dump(stats, open(os.path.join(d, "data_stats.json"), "w"))
    assert f({"target_stats_from": d}) == stats
    try:   # a fine-tune: its parent decides, the knob is refused
        f({"target_stats_from": d}, ft_path="x/models/m.pt"); raise AssertionError("not refused")
    except ValueError:
        pass
    assert f({"target_stats_from": d}, warm_start=True) is None              # the sigma stage keeps its own stats
    assert f({"target_stats_from": None}) is None and f({}) is None


def test_refusal_reached_on_a_fine_tune():
    """The refusal fires only if init_data calls scratch_target_stats on every path: a call left inside the
    `if stats_src is not None: ... else:` branch never runs on a fine-tune (stats_src is the parent's there)."""
    src = open(os.path.join(ROOT, "experiment.py")).read()
    tree = ast.parse(src)
    parents = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "scratch_target_stats"]
    assert calls, "scratch_target_stats is not called"
    for c in calls:
        n = c
        while not isinstance(n, ast.FunctionDef):
            n = parents[n]
            assert not (isinstance(n, ast.If) and "stats_src" in ast.unparse(n.test)), \
                f"experiment.py:{c.lineno}: scratch_target_stats called under `if {ast.unparse(n.test)}`: a fine-tune never reaches it"


if __name__ == "__main__":
    test_reads_named_run()
    test_refusal_reached_on_a_fine_tune()
    print("ok")
