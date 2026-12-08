"""The two-loop figures' captions (analysis/kit_twoloop/scratch_read.py) carry counts read from the plotted data, never
typed: a caption once said 20000 u u~ g g test events where the runs scored 10000 (2026-12-07)."""
import inspect
import os
import re
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis", "kit_twoloop"))
import scratch_read as S  # noqa: E402

CAPTIONS = [S.caption_delta, S.caption_kin, S.caption_transfer, S.caption_hard, S.caption_pair, S.legend_text, S.rule_text]


def test_no_typed_counts():
    """No caption builder types a number of three or more digits (an event count, D_train, steps): each comes from data."""
    for f in CAPTIONS:
        src = inspect.getsource(f).replace("arXiv:2603.22407", "")
        typed = re.findall(r"(?<![\w.])\d{3,}(?![\w.])", src)
        assert not typed, f"{f.__name__} types {typed}: read it from the data"


def test_caption_states_the_given_count():
    f = {"process": "uugg", "D": 90000, "n_events_per_run": 10000, "seeds": [42, 43, 44], "n_bins": 44,
         "zero": {"scr": 0, "ftT": 1}}
    c = S.caption_delta(f)
    assert "over the 10000 KIT bulk test events" in c and "30000 entries per arm" in c and "20000" not in c


def test_span_tells_the_ends_apart():
    """Replays transfer_medln_D (2026-12-07): 1.16 and 1.24 were printed '1.2 to 1.2'."""
    assert S.span(1.16, 1.24) == "1.16 to 1.24"
    assert S.span(1.3, 1.8) == "1.3 to 1.8"
    assert S.span(1.2, 1.2) == "1.2"


def _stated(path, pat):
    return [int(v) for v in re.findall(pat, open(path).read())]


@pytest.mark.skipif(not os.path.exists(S.NPZ), reason="KIT per-event reads are local only (D809)")
def test_written_captions_match_the_data():
    """Replays the mistake: every written caption's test-event count equals what the plotted runs scored."""
    z = np.load(S.NPZ)
    L, Dmax = S.largest()
    seen = 0
    for proc in S.STEM:
        n = S.events_per_run(z, L, proc)
        for kind in ("delta", "kin0", "kin1"):
            p = os.path.join(S.OUT, f"{kind}_{proc}_D{Dmax[proc]}.caption.txt")
            if os.path.exists(p):
                assert _stated(p, r"over the (\d+) KIT bulk test events") == [n], p
                seen += 1
    p = os.path.join(S.OUT, "transfer_medln_D.caption.txt")
    if os.path.exists(p):
        N, _ = S.cells("n")
        for proc in S.STEM:
            n = {v for (q, _, _), d in N.items() if q == proc for v in d.values()}
            assert _stated(p, re.escape(S.PLAIN[proc]) + r" at D_train = [\d, ]+ \((\d+) test events") == sorted(n), proc
        seen += 1
    assert seen, "no caption written yet"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_same_truth_accepts_only_an_equal_truth():
    """A keyless read (before fc1ee5bb8) counts as exact only when its truth equals an exact arm's on every event."""
    t = np.array([1e-3, -2.0, 5.0])
    z = {"a/pool_row": np.array([2, 0, 1]), "a/raw_truth": t[[2, 0, 1]],
         "b/pool_row": np.array([0, 1, 2]), "b/raw_truth": t.copy(),
         "c/pool_row": np.array([0, 1, 2]), "c/raw_truth": np.array([1.2e-3, -2.0, 5.0])}   # one event floored
    assert S.same_truth(z, "a", "b") and not S.same_truth(z, "c", "b")


def test_moved_reads_new_over_old_on_common_cells():
    new = {("uugg", "scr", 100): {42: 2.0, 43: 2.0, 44: 2.0}, ("ggtt", "scr", 100): {42: 1.0}}
    old = {("uugg", "scr", 100): {42: 1.0, 43: 1.0, 44: 1.0}, ("ggtt", "scr", 100): {42: 1.0, 43: 1.0}}
    assert S.moved(new, old) == {"uugg": (2.0, 2.0)}


def test_no_caption_mentions_tf32(tmp_path):
    """D885 ("Don't even mention TF32"): the uugg_bs captions said the scratch searches ran with TF32 on (2026-12-08);
    write_caption (behind _draw and the transfer caption) refuses such a caption, so a redraw cannot write one."""
    with pytest.raises(AssertionError):
        S._draw({}, str(tmp_path / "x"), "The scratch searches ran with TF32 on.")
    assert not (tmp_path / "x.caption.txt").exists()
