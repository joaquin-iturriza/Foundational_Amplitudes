import os, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import check_caption as cc
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".claude", "hooks"))

import pytest

GOOD = (r"(a) Loss against step. Legend: $u\bar u\to t\bar t$; $u\bar d\to e^+\nu_e g$.")


@pytest.fixture
def fig(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plot_style as ps
    f, ax = plt.subplots()
    ax.plot([0, 1], [1, 0], label=r"$u\bar u\to t\bar t$")
    ax.plot([0, 1], [1, 0.1], label=r"$u\bar d\to e^+\nu_e g$")
    ax.set_xlabel("step")
    ax.set_ylabel(r"$\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$")
    ps.legend(ax)
    ps.save(f, str(tmp_path / "f"))
    script = os.path.join(ROOT, "tools", "check_caption.py")     # a committed producer, as a real tool would be
    blob = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD:tools/check_caption.py"], capture_output=True,
                          text=True).stdout.strip()
    lg = tmp_path / "f.legend.txt"
    lg.write_text("".join("# producer: %s %s\n" % (script, blob) if l.startswith("# producer: ") else l + "\n"
                          for l in lg.read_text().splitlines()))
    return str(tmp_path / "f.png")


def test_undefined_entries_are_a_note_not_a_refusal(fig):     # send_check 2026-12-04: caption wording never refuses
    assert cc.refusals(fig, r"(a) Loss against step. Legend: $u\bar u\to t\bar t$.") == []


def test_accepts_defined_entries(fig):
    assert cc.refusals(fig, GOOD) == [], cc.refusals(fig, GOOD)


def test_data_hash_line_not_a_legend_entry(tmp_path):
    import send_check as sc
    (tmp_path / "f.legend.txt").write_text("# producer: /x/a.py abc123\n# data: 46a8b41683d69b8e\nylabel: events\nlabel one\n")
    labels = sc.read_legend(str(tmp_path / "f.png"))[3]
    assert labels == ["label one"]


def test_refuses_tf32_in_caption(fig):                     # D885: "Don't even mention TF32"
    bad = cc.refusals(fig, GOOD + " Retrained on a V100 with TF32 off.")
    assert any("D885" in l for l in bad)
    assert cc.refusals(fig, GOOD + " Retrained on a V100.") == []


def test_refuses_tf32_in_legend_file(fig):
    lg = fig[:-4] + ".legend.txt"
    open(lg, "a").write("tf32 off\n")
    assert any("D885" in l for l in cc.refusals(fig, GOOD))
