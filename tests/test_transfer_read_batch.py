"""analysis/loop_transfer_uudd/transfer_read.py, plan kit_twoloop_data step 32: every one-loop family's sweep name gives its
target pool (ltumk_* and lr_kfac[_*], any arm tag), and the fixed-batch rerun tags parse to arm, parent and seed."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis", "loop_transfer_uudd"))
sys.argv = ["x"]
import transfer_read as t  # noqa: E402


def test_probe_of_families():
    for sweep, probe in (("ltumk_shstd_ftTLvb16k_gg_ttbar_nlo_d8", "gg_ttbar_nlo"),
                         ("ltumk_shstd_ftLvbsrch16k_uubar_ddbarg_qcdborn_nlo_d7", "uubar_ddbarg_qcdborn_nlo"),
                         ("ltumk_shstd_scrvbthr_uubar_ddbar_qcdborn_nlo_d8", "uubar_ddbar_qcdborn_nlo"),
                         ("lr_kfac_vbk_scrvb_v4_epem_ccxg_nlo_d4", "v4_epem_ccxg_nlo"),
                         ("lr_kfac_scrvb16k_uubar_Zg_nlo_d7", "uubar_Zg_nlo"), ("ho2_scr_uugg_n100", None)):
        assert t.probe_of(sweep) == probe, sweep


def test_batch_tag():
    m = t.BATCH_TAG.match("lr_kfac_scrvb_uubar_Zg_nlo_d4__trial_1645_rerunkbp43s44")
    assert m.groups() == ("lr_kfac_scrvb_uubar_Zg_nlo_d4", "trial_1645", "kb", "p43", "44")
    assert not t.BATCH_TAG.match("ltumk_slim_scr_gg_ttbar_nlo_d4__trial_0059_reruns43")


if __name__ == "__main__":
    test_probe_of_families(); test_batch_tag(); print("ok")
