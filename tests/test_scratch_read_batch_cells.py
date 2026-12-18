"""scratch_read.batch_cells drops the seed-43-parent runs (D922) and keys cells without a parent flag."""
import json, os, sys, tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis", "kit_twoloop"))
import scratch_read  # noqa: E402


def test_batch_cells_drops_p43():
    with tempfile.TemporaryDirectory() as d:
        rows = [("ho2_ftT_ggtt_n100__trial_3_rerunkbs43", 1.0), ("ho2_ftT_ggtt_n100__trial_3_rerunkbp43s43", 9.0),
                ("ho2_scr_ggtt_n100_perm__trial_1_rerunfbs44", 2.0), ("ho2_scrU2_qqtt_n316__trial_5_rerunkms42", 3.0),
                ("ho2_scr_gghh_n100_perm__trial_7_r1_rerunkbs42", 4.0), ("ho2_scr_gghh_n100_perm__trial_7_r1_rerunkbs43_r1", 5.0),
                ("ho2_scr_gghh_n100__trial_2_rerunkbs42", 8.0),   # file-order search (pre ef7d72cf7): dropped
                ("ho2_ftTU2srch_ggtt_n100__trial_0125", 6.0), ("ho2_ftTU2srch_ggtt_n100__trial_0125_reruns44", 7.0),
                ("ho2_ftTU2srch_ggtt_n100__trial_0125_rerunfbs43", 0.5), ("ho2_ftTb_uugg_n3162__trial_0065_rerunkms44", 0.25)]
        with open(os.path.join(d, "a.jsonl"), "w") as f:
            for name, v in rows:
                f.write("X " + json.dumps({"dir": name, "med_abs_ln": v, "truth_kind": "exact"}) + "\n")
        old, scratch_read.OUT = scratch_read.OUT, d
        try:
            B = scratch_read.batch_cells()
        finally:
            scratch_read.OUT = old
    assert B == {("K", "ggtt", "ftT", 100): {43: 1.0}, ("F", "ggtt", "scr", 100): {44: 2.0},
                 ("M", "qqtt", "scrU2", 316): {42: 3.0}, ("K", "gghh", "scr", 100): {42: 4.0, 43: 5.0},
                 ("K", "ggtt", "ftTU2srch", 100): {42: 6.0, 44: 7.0}, ("F", "ggtt", "ftTU2srch", 100): {43: 0.5},
                 ("M", "uugg", "ftTb", 3162): {44: 0.25}}



def test_batch_cells_d920_one_trial():
    """The same D920 run read in two collect files is one value; a second trial of the search is refused."""
    import pytest
    for rows, ok in (((("ho2_ftTU2srch_ggtt_n100__trial_0125_reruns44", 7.0),) * 2, True),
                     ((("ho2_ftTU2srch_ggtt_n100__trial_0125", 6.0), ("ho2_ftTU2srch_ggtt_n100__trial_0126", 5.0)), False)):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "a.jsonl"), "w") as f:
                for name, v in rows:
                    f.write("X " + json.dumps({"dir": name, "med_abs_ln": v, "truth_kind": "exact"}) + "\n")
            old, scratch_read.OUT = scratch_read.OUT, d
            try:
                if ok:
                    assert scratch_read.batch_cells() == {("K", "ggtt", "ftTU2srch", 100): {44: 7.0}}
                else:
                    with pytest.raises(AssertionError):
                        scratch_read.batch_cells()
            finally:
                scratch_read.OUT = old


if __name__ == "__main__":
    test_batch_cells_drops_p43(); print("ok")
