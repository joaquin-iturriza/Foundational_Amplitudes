"""sweep/submit_fixed_batch.py --skip: an earlier output's three-token lines and the first version's two-token
(arm F) lines both name the runs already submitted (repo-reviewer 2026-12-09: the old two-token parse matched none)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sweep"))
import submit_fixed_batch as sfb  # noqa: E402


def test_skip_parses_both_formats():
    text = ("ho2_scr_ggtt_n316 K s43: FA-ccin2p3-0a1b2c3d\n"
            "ho2_ftT_ggtt_n100 p43s44: FA-jeanzay-1234abcd\n"
            "ho2_scr_qqtt_n100 M s42: NO RUN ID: refused\n")
    assert sfb.skipped(text) == {"ho2_scr_ggtt_n316 K s43", "ho2_ftT_ggtt_n100 F p43s44"}


if __name__ == "__main__":
    test_skip_parses_both_formats()
    print("OK")
