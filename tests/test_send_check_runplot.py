import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".claude", "hooks"))
import send_check as sc
from test_send_check_axes import run

RUN = os.path.expanduser("~/.local/share/ccorch/artifacts/FA/FA-x-b92c2413/sps/runs/r/trial_1/plots_0/loss.png")


def _in_repo(state):
    """the hook lints only the checkout's figure dirs, so a fake HOME whose artifacts dir is the checkout and whose
    first dir is named analysis: a run plot there is both in-repo and a run plot"""
    d = state / ".local/share/ccorch/artifacts/analysis/r/trial_1/plots_0"
    d.mkdir(parents=True, exist_ok=True)
    return str(d / "loss.png")


def test_run_plot_passes():
    r = run(RUN, "loss against step")
    assert r.returncode == 0, r.stderr


def test_adhoc_png_refused(tmp_path):
    (tmp_path / "analysis").mkdir()
    (tmp_path / "analysis" / "a.png").write_bytes(b"x")
    (tmp_path / "analysis" / "a.pdf").write_bytes(b"x")
    r = run(str(tmp_path / "analysis" / "a.png"), "loss against step")
    assert r.returncode == 2 and "legend.txt" in r.stderr
    assert not sc.is_run_plot(str(tmp_path / "plots_0" / "a.png"))


def test_slash_rule_reads_legend_entries(tmp_path):
    import shutil
    fig = os.path.join(os.path.dirname(__file__), "..", "analysis", "preproc_settle", "figs", "target_ee_uug")
    for ext in ("pdf", "png"):
        shutil.copy(fig + "." + ext, tmp_path / ("f." + ext))
    lg = tmp_path / "f.legend.txt"
    lg.write_text("$\\ln|\\mathcal{M}|^2$ / emission\\nscales\n")
    assert not [l for l in sc.check(str(tmp_path / "f.png"), []) if "'/'" in l]
    lg.write_text("/ x\n")
    assert any("legend" in l and "'/'" in l for l in sc.check(str(tmp_path / "f.png"), []))


def _send(path, caption, state, sid="s1"):
    import json, subprocess
    ev = {"tool_name": "SendUserFile", "cwd": "/", "session_id": sid, "tool_input": {"file_path": path, "caption": caption}}
    return subprocess.run([sys.executable, sc.__file__], input=json.dumps(ev), capture_output=True, text=True,
                          env={**os.environ, "SEND_CHECK_STATE": str(state), "HOME": str(state),
                               "CLAUDE_PROJECT_DIR": str(state / ".local/share/ccorch/artifacts")})


def test_refusal_blocks_next_figure_until_resent(tmp_path):
    a = _in_repo(tmp_path); b = a.replace("loss.png", "fresh_loss_curve.png")
    assert _send(a, "no axes here", tmp_path).returncode == 2           # refused: marker written
    r = _send(b, "loss against step", tmp_path)
    assert r.returncode == 2 and "must go first" in r.stderr             # later figure held back
    assert _send(b, "loss against step", tmp_path, sid="s2").returncode == 0   # other session unaffected
    assert _send(a, "loss against step", tmp_path).returncode == 0       # fixed one goes, clears marker
    assert _send(b, "loss against step", tmp_path).returncode == 0


def test_marker_expires(tmp_path):
    import json, time
    a = _in_repo(tmp_path); b = a.replace("loss.png", "fresh_loss_curve.png")
    assert _send(a, "no axes here", tmp_path).returncode == 2
    m = tmp_path / "send_check_refused_s1.json"
    d = json.loads(m.read_text()); d["time"] = time.time() - sc.REFUSED_TTL - 1; m.write_text(json.dumps(d))
    assert _send(b, "loss against step", tmp_path).returncode == 0
