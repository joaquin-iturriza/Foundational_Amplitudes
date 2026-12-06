import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".claude", "hooks"))
import send_check  # noqa: E402


def test_listed_name_refused_unlisted_passes(tmp_path):
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude" / "forbidden_figs.txt").write_text("interp_delta_* D846 never asked\n")
    out = send_check.forbidden_figs(["/x/interp_delta_pooled.png", "/x/other.png"], str(tmp_path))
    assert len(out) == 1 and "D846" in out[0] and "interp_delta_pooled" in out[0]
