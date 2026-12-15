"""loop_transfer_uudd step 34 (2026-12-14): D844 asked why nothing transfers; the step took 'the gain at D_train 10^2.5'
(one point of a 5-point scan, the other 4 level) as its premise and fed 'why the transfer happens'."""
import os, sys, sqlite3
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_plan_design_withdraw import world  # noqa: E402

Q = "We need to understand why nothing is transfering here in this example"
FEEDS = ("D844: why the transfer happens / what in e+e- -> d d~ g transfers (the gain at D_train 10^2.5)")


def plan_with_d844():
    d, plan = world()
    c = sqlite3.connect(os.path.join(d, "runs.db"))
    c.execute("insert into decisions values ('D844','FA','prefer',1,'e1','2026-12-01T00:00:00+00:00',?,'')", (Q,))
    c.commit()
    return plan


def test_step34_feeds_notes():
    note = plan_with_d844().feeds_mismatch_note(FEEDS)
    assert Q in note and FEEDS in note


def test_feeds_matching_no_note():
    assert not plan_with_d844().feeds_mismatch_note("D844: " + Q + ", so understand why nothing is transfering")
