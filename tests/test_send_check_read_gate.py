"""guardrails D2: the main session opening a figure of the checkout (Read) shows it to Joaquin, so it must pass
send_check first (2026-12-01 08:43, "You literally just sent a figure"); agents and files outside the checkout pass."""
import os, sys
import matplotlib
matplotlib.use("Agg")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
sys.path.insert(0, ROOT)
import send_check as sc  # noqa: E402
import plot_style as ps  # noqa: E402


def read(p, agent=None):
    ev = {"tool_name": "Read", "tool_input": {"file_path": str(p)}}
    if agent:
        ev["agent_id"] = agent
    return sc.read_gate(ev, [])


def fig(base, label):
    f, ax = ps.figure()
    ax.plot([0, 1], [0, 1], label=label)
    ax.set_xlabel("$t$"); ax.set_ylabel(r"$\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$")
    ps.legend(ax)
    ps.save(f, str(base))
    return str(base) + ".png"


def test_main_session_open_of_failing_figure_noted(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sc, "ROOT", str(tmp_path))
    monkeypatch.setattr(sc, "producer_state", lambda script, blob: "committed")
    p = fig(tmp_path / "curves", "one\ntwo\nthree")       # a measured breach: a legend entry over two lines
    assert read(p) == 0                                  # findings are a note (additionalContext), never a block
    assert "legend" in capsys.readouterr().out
    q = fig(tmp_path / "named", "best catalog model")      # a 12-01 08:15 legend name: the bookkeeping warning reads
    assert read(q) == 0                                    # wording, a note since 2026-12-04, never a refusal
    assert read(p, agent="a0123456789abcdef") == 0       # the owner looks at its own figure freely


def test_hand_saved_image_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "ROOT", str(tmp_path))
    p = tmp_path / "montage.png"
    p.write_bytes(b"\\x89PNG")
    assert read(p) == 0


def test_clean_figure_and_outside_files_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "ROOT", str(tmp_path / "repo"))
    os.makedirs(tmp_path / "repo")
    monkeypatch.setattr(sc, "producer_state", lambda script, blob: "committed")
    assert read(fig(tmp_path / "repo" / "curves", "fine-tuned")) == 0
    assert read(tmp_path / "joaquins_screenshot.png") == 0
    assert read(tmp_path / "repo" / "notes.txt") == 0
