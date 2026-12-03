"""tools/plot.py draws each kind from a spec; plot_script_guard (through plot_guard.sh, registered on Write) refuses
the four single-use figure scripts of 2026-12-03 written as new files and passes a reader that only writes JSON."""
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
GUARD = os.path.join(ROOT, ".claude", "hooks", "plot_guard.sh")
# the figure scripts as written on 2026-12-03 (trunk 4c6ac4e92), before the port to tools/plot.py
TODAY = ["zng4_lr_read.py", "zng4_wave1_dist.py", "zng_collab_metrics.py", "zng4_arch_fig.py"]


def _write(path, content):
    inp = {"tool_name": "Write", "tool_input": {"file_path": path, "content": content}}
    r = subprocess.run(["bash", GUARD], input=json.dumps(inp), capture_output=True, text=True,
                       env=dict(os.environ, CLAUDE_PROJECT_DIR=ROOT))
    return r.returncode, r.stderr


def _show(rev, path):
    return subprocess.run(["git", "-C", ROOT, "show", f"{rev}:{path}"], capture_output=True, text=True, check=True).stdout


def test_guard_replay():
    for name in TODAY:
        src = _show("4c6ac4e92", "analysis/preproc_settle/" + name)
        for p in ("analysis/preproc_settle/zz_new_" + name, os.path.join(ROOT, "worktrees/x/tools/zz_new_" + name)):
            rc, err = _write(p, src)
            assert rc == 2 and "plot_script_guard" in err, (p, rc, err)
        rc, _ = _write("analysis/preproc_settle/zz_new_" + name, src + "\n# plot.py cannot: a 3D surface with a colour bar\n")
        assert rc == 0, name
    reader = _show("270d0d74e", "analysis/preproc_settle/zng4_lr_read.py")   # the port: writes a spec JSON only
    assert _write("analysis/preproc_settle/zz_new_reader.py", reader)[0] == 0
    old = _show("4c6ac4e92", "analysis/preproc_settle/zng4_lr_read.py")
    assert _write(os.path.join(ROOT, "analysis/preproc_settle/zng4_lr_read.py"), old)[0] == 0   # an existing file
    assert _write("models/zz_new.py", old)[0] == 0                                              # not analysis/ or tools/
    assert _write("analysis/preproc_settle/zz_new.py", old + "\n# plot.py cannot: x\n")[0] == 2  # a reason, not a word


def test_kinds(tmp_path):
    from tools.plot import draw
    edges = np.linspace(-1, 1, 21).tolist()
    eps = np.logspace(-4, 0, 50)
    specs = {
        "metric": {"kind": "metric", "arms": {"a": {"label": "LLoCa"}, "b": {"label": "L-GATr slim", "color": "vermillion",
                                                                          "marker": "s", "line": "", "open": True}},
                   "records": [{"arm": "a", "x": 2, "y": 0.1}, {"arm": "a", "x": 1, "y": 0.3, "yerr": 0.05},
                               {"arm": "b", "x": 1.5, "y": 0.2}],
                   "xlabel": r"$\eta$", "ylabel": r"$\mathrm{med}\,|\Delta|$", "yscale": "log"},
        "delta": {"kind": "delta", "arms": {"a": {"label": "LLoCa"}},
                  "records": [{"arm": "a", "edges": edges, "counts": list(range(20)), "eps": eps.tolist(),
                               "exceed": np.clip(1 - eps, 0, 1).tolist(), "med_abs": 0.3}]},
        "truepred": {"kind": "truepred", "arms": {"a": {"label": "LLoCa"}}, "xlabel": r"$\ln|\mathcal{M}|^2$",
                     "records": [{"arm": "a", "edges": edges, "pred": [5] * 20, "truth": [6] * 20}]},
    }
    for k, s in specs.items():
        base = draw(s, str(tmp_path / k))
        assert os.path.getsize(base + ".png") > 0 and os.path.exists(base + ".pdf"), k
    bad = dict(specs["metric"], records=specs["metric"]["records"] + [{"arm": "c", "x": 1, "y": 1}])
    try:
        draw(bad, str(tmp_path / "bad"))
        raise AssertionError("records of an unstyled arm were drawn")
    except AssertionError as e:
        assert "does not style" in str(e)


if __name__ == "__main__":
    import tempfile
    import pathlib
    test_guard_replay()
    test_kinds(pathlib.Path(tempfile.mkdtemp()))
    print("ok")
