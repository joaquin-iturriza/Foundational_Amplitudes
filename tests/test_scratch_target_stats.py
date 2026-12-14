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


if __name__ == "__main__":
    test_reads_named_run()
    print("ok")
