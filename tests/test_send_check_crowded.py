import json, os, shutil, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".claude", "hooks"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import send_check
import plot_style


def _send(tmp_path, data):
    json.dump(data, open(tmp_path / "f.data.json", "w"))
    return send_check.crowded_findings({"files": [str(tmp_path / "f.png")]}, str(tmp_path))


def test_seed_curve_notes(tmp_path):
    xy = [[1, 1], [2, 2]]
    assert any("crowded" in n for n in _send(tmp_path, [[{"label": "arm%d" % k, "xy": xy} for k in range(5)]]))


def test_two_arms_no_note(tmp_path):
    xy = [[1, 1], [2, 2]]
    assert not _send(tmp_path, [[{"label": "a", "xy": xy}, {"label": "b", "xy": xy}]])


def test_overlap_in_display_space():
    fig, ax = plt.subplots()
    for k in range(2):
        ax.plot(range(10), range(10), "o", label=f"arm{k}")
    assert any("marker size" in c for c in plot_style.crowding(fig))
    fig, ax = plt.subplots()
    ax.plot(range(10), range(10), "o")
    ax.plot(range(10), [v + 5 for v in range(10)], "o")
    assert not plot_style.crowding(fig)
