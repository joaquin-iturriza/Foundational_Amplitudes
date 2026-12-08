"""submit_guard.reread_ok: an eval-only REREAD of the entry's runs passes when any recorded design passed (not only the
latest), comma lists and short ids are split/matched; foreign runs and never-passed entries stay refused."""
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".claude", "hooks"))
import submit_guard as G


def _plan(runs):
    return types.SimpleNamespace(runs_of=lambda e, st: [(r, 0, 0) for r in runs])


def test_reread():
    mine = ["FA-jeanzay-f89b9e63", "FA-jeanzay-8d50fa41"]
    p = _plan(mine)
    e = {"designs": [{"passed_at": "t1"}, {"fix_at": "t2"}]}
    assert G.reread_ok(p, e, None, ["FA-jeanzay-f89b9e63"])
    assert G.reread_ok(p, e, None, ["FA-jeanzay-f89b9e63,8d50fa41"])
    assert not G.reread_ok(p, e, None, ["FA-jeanzay-f89b9e63,deadbeef"])
    assert not G.reread_ok(p, e, None, ["FA-jeanzay-other"])
    assert not G.reread_ok(p, {"designs": [{"fix_at": "t2"}]}, None, ["FA-jeanzay-f89b9e63"])
    m = G.REREAD.findall("REREAD=FA-jeanzay-f89b9e63,8d50fa41 site submit")
    assert m == ["FA-jeanzay-f89b9e63,8d50fa41"]
    # the kit_twoloop_data re-read of 2026-12-08: REREAD only inside a quoted --note
    q = G.REREAD.findall('site submit jeanzay FA j.sh --note "REREAD=FA-jeanzay-f89b9e63,8d50fa41 bulk_test reads" -- runs/x')
    assert q == ["FA-jeanzay-f89b9e63,8d50fa41"]


if __name__ == "__main__":
    test_reread(); print("ok")
