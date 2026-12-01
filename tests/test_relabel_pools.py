"""relabel_pools.live_reader: a pool a live job may read (its file named, or its process in a recipe the job names) is
refused, and an unreadable queue refuses everything."""
import os, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools import relabel_pools as rp  # noqa: E402

POOL = "/x/v4_udx_bbxwp_101-6000GeV_train_smix_amplitudes.npy"


def test_live_reader():
    with tempfile.TemporaryDirectory() as d:
        rec = os.path.join(d, "recipes", "r.yaml")
        os.makedirs(os.path.dirname(rec))
        open(rec, "w").write("processes:\n- name: v4_udx_bbxwp\n- name: v4_bbx_gwpwm\n")
        assert rp.live_reader(POOL, "v4_udx_bbxwp", live="Command=run.py data.processes_file=%s" % rec)
        assert rp.live_reader(POOL, "v4_epem_wpwm", live="Command=run.py data.processes_file=%s" % rec) is None
        assert rp.live_reader(POOL, "v4_epem_wpwm", live="reading " + os.path.basename(POOL))
        assert rp.live_reader(POOL, "v4_epem_wpwm", live="") is None
    import tools.delete_debris as dd
    old, dd.live_text = dd.live_text, lambda: None
    try:
        assert "unreadable" in rp.live_reader(POOL, "v4_udx_bbxwp")
    finally:
        dd.live_text = old


if __name__ == "__main__":
    test_live_reader(); print("ok")
