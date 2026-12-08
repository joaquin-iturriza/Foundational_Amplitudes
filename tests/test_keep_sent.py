"""ps.keep_sent: a sent png is copied aside before a redraw overwrites it; an unsent one is not (replays 2026-12-08,
when uuddg_read redrew six sent uuddg_msesrch figures in place)."""
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import plot_style as ps  # noqa: E402


def test_keep_sent(tmp_path):
    base = str(tmp_path / "uuddg_msesrch_curve")
    for ext, body in ((".png", b"sent png"), (".pdf", b"sent pdf"), (".data.json", b"[1]")):
        open(base + ext, "wb").write(body)
    rec = tmp_path / "sent_figs"
    sha = hashlib.sha1(b"sent png").hexdigest()
    rec.write_text(f"{sha} uuddg_msesrch_curve.png 1 - - - {base}.png\n")
    dst = ps.keep_sent(base, str(rec))
    assert dst == f"{base}_sent{sha[:7]}"
    assert open(dst + ".png", "rb").read() == b"sent png" and open(dst + ".data.json", "rb").read() == b"[1]"
    open(base + ".png", "wb").write(b"redrawn, never sent")
    assert ps.keep_sent(base, str(rec)) is None
    assert open(dst + ".png", "rb").read() == b"sent png"


if __name__ == "__main__":
    import pathlib, tempfile
    test_keep_sent(pathlib.Path(tempfile.mkdtemp()))
    print("ok")
