"""plot_style.save refuses text off the canvas, rotated tick labels and a legend outside its axes; a clean figure
saves and writes <base>.layout.json."""
import _tmpdir  # noqa: F401
import json
import os
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import plot_style as ps  # noqa: E402


def _fig():
    fig, ax = ps.figure()
    ax.plot([0, 1], [0, 1], label="curve")
    return fig, ax


def _save(fig):
    with tempfile.TemporaryDirectory() as d:
        base = os.path.join(d, "f")
        try:
            ps.save(fig, base)
        except ps.FigureLayoutError:
            assert not os.path.exists(base + ".png")
            raise
        return json.load(open(base + ".layout.json"))


def test_outside_legend_refused():
    fig, ax = _fig()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3))
    with pytest.raises(ps.FigureLayoutError, match="legend"):
        _save(fig)


def test_rotated_ticks_refused():
    fig, ax = _fig()
    ax.set_xticks([0, 1], ["first long name", "second long name"], rotation=45)
    with pytest.raises(ps.FigureLayoutError, match="rotated"):
        _save(fig)


def test_clipped_label_refused():
    fig, ax = _fig()
    fig.text(-0.1, 0.5, "far away text")
    with pytest.raises(ps.FigureLayoutError, match="outside the canvas"):
        _save(fig)


def test_invisible_margin_mark_passes():
    # tools/plot.py's alpha-0 marks past a y label's ends (06e088cfe) reach past the canvas on a full-height label
    fig, ax = _fig()
    ax.legend(loc="upper left")
    ax.annotate(".", xy=(0, 1), xycoords="axes fraction", textcoords="offset pixels", xytext=(0, 400), alpha=0,
                annotation_clip=False)
    assert _save(fig)["outside_text"] == []


def test_clean_figure_passes():
    fig, ax = _fig()
    ax.legend(loc="upper left")
    assert _save(fig) == {"outside_text": [], "rotated_ticks": 0, "legend_inside": True, "number_cells": 0}


def test_shared_and_cell_legends_refused():
    fig, ax = _fig()
    ps.shared_legend(fig, ax)
    with pytest.raises(ps.FigureLayoutError, match="legend"):
        _save(fig)
    fig, (ax, cell) = ps.figure(ncols=2)
    ax.plot([0, 1], [0, 1], label="a")
    ps.legend_cell(cell, ax)
    with pytest.raises(ps.FigureLayoutError, match="legend"):
        _save(fig)


def test_band_counts_as_data():
    """A fill_between band's edges are y data: headroom must not cut a seed band (ltr_vb_sofar, 2026-12-04)."""
    import matplotlib.pyplot as plt
    import plot_style as ps
    fig, ax = plt.subplots()
    ax.plot([1, 2], [1.0, 1.0])
    ax.fill_between([1, 2], [0.5, 0.5], [3.0, 3.0])
    assert ps._y_data_extent(ax) == (0.5, 3.0)
    plt.close(fig)


def test_tex_number_heatmap_counts_cells():
    """repo-reviewer 2026-12-04: cells written in mathtext ($1.2\\times10^{-3}$) are numbers; region names are not"""
    import numpy as np
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.imshow(np.arange(4).reshape(2, 2))
    for i, t in enumerate([r"$1.2\times10^{-3}$", r"$10^{-2}$", r"$3.4\pm0.1$", "0.25"]):
        ax.text(i % 2, i // 2, t)
    assert ps.layout_record(fig, "h")["number_cells"] == 4
    fig2, ax2 = plt.subplots()
    ax2.imshow(np.arange(4).reshape(2, 2))
    for i, t in enumerate(["soft", "collinear", "2 jets", "bulk"]):
        ax2.text(i % 2, i // 2, t)
    assert ps.layout_record(fig2, "h2")["number_cells"] == 0


def test_crowding_ignores_points_nonfinite_in_display_space():
    """Zero/negative values on a log axis are finite data but nan in display space: crowding must skip them, not crash."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plot_style as ps
    fig, ax = plt.subplots()
    ax.set_yscale("log")
    ax.plot([0, 1, 2], [0.0, 1.0, -1.0], label="a")
    ax.scatter([0, 1], [0.0, 2.0], label="b")
    assert isinstance(ps.crowding(fig), list)
    fig2, ax2 = plt.subplots(); ax2.set_yscale("log"); ax2.plot([0, 1], [0.0, -1.0])
    assert ps.crowding(fig2) == []
