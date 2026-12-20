import json, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import failure_history as fh


def test_weeks_counts_rows_and_messages(tmp_path):
    rows = tmp_path / "rows.tsv"
    rows.write_text("timestamp\tuuid\tclass\tpattern\this_words\tcause_change\n"
                    "2026-11-01T10:00Z\tu1\ta\tp\tq\t\n2026-11-03T10:00Z\tu2\tc\tp\tq\t\n"
                    "2026-11-03T10:00Z\tu2\tc\tp\tq\t\n2026-11-20T10:00Z\tu3\tb\tp\tq\t\n")
    msgs = tmp_path / "msgs.txt"
    msgs.write_text("=== 2026-11-01T10:00Z u1\nx\n=== 2026-11-03T10:00Z u2\ny\n=== 2026-11-04T10:00Z u4\nz\n")
    spec = tmp_path / "spec.json"
    W, n, m = fh.weeks(str(rows), str(msgs), str(spec), "2026-11-30")
    assert W == [(2026, 44), (2026, 45), (2026, 47)]
    assert n[((2026, 45), "c")] == 2 and m[(2026, 45)] == 2 and m[(2026, 47)] == 0
    recs = json.load(open(spec))["records"]
    assert {r["x"] for r in recs} == {-6, 1, 15}   # days from Nov 1 to each week's Monday
    assert fh.week_label(2026, 44) == "Nov 1" and fh.week_label(2026, 49) == "Nov 30–Dec 6"
