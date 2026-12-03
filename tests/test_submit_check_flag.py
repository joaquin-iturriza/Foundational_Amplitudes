"""`site submit --check` submits nothing: it spends no `site pick` unit and needs no design (refusal-cost report of
2026-12-03: 8 placement refusals and 21 spent units on --check runs, agent aafa207bb2b2e29b6 2026-11-27 13:41)."""
import _tmpdir  # noqa: F401
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".claude", "hooks"))
import cmdparse  # noqa: E402
import submit_guard as g  # noqa: E402

CHECK = "site submit ccin2p3 FA scripts/job_catalog_v3_short.sh --item catalog_case --check -- v4_het_default25"
REAL = "site submit ccin2p3 FA scripts/job_catalog_v3_short.sh --item catalog_case -- v4_het_default25"


def test_check_is_no_submission():
    assert g.named_submissions(cmdparse.scan_text(CHECK)) == []
    assert g.submissions(CHECK, cmdparse.commands(CHECK)) == []


def test_real_submission_still_counted():
    assert g.named_submissions(cmdparse.scan_text(REAL)) == [("ccin2p3", "FA")]
    assert g.submissions(REAL, cmdparse.commands(REAL)) == [["catalog_case"]]
