import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import plan as P

OLD = "Scope: start an R-like loop target entry?"
LONG = ("Scope: the target of the catalog extension and the one-loop transfer study, (V/B)/K as you approved it, would "
        "become V/B - U. " + "The loop transfer needs a different normalisation of each process pool, measured against "
        "the tree baseline, so the extension changes every reported number downstream of the catalog. " * 2)


def test_short_answered_ask_does_not_block_long_different_ask():
    assert not P.repeat_ask(OLD, LONG)


def test_reworded_repeat_still_refused():
    assert P.repeat_ask(OLD, "Scope: should we start an R-like loop target entry?")
