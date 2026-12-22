"""ft_edge step 22 Part A's outcome rule (s22_probe_read.outcome, revision 4): A-i, A-ii, A-iii in that order."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis", "ft_edge"))
from s22_probe_read import outcome, R


def test_outcomes():
    b = [1.3] * 4
    assert outcome([R] * 4, b) == "A-i"                    # the output moves R x more per step at every read
    assert outcome([R / 1.3] * 4, b) == "A-i"              # at the band's edge
    assert outcome([1.0, 1.2, 0.8, 1.3], b) == "A-ii"      # within the band of 1 at every read
    assert outcome([R, R, 1.0, R], b) == "A-iii"           # one read off
    assert outcome([5.0] * 4, b) == "A-iii"
