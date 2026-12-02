"""extrap_explain: the momenta of the 2->4 probes' read events, for mimic_kin's distributions (the legs reads,
data/legs_reads.npz, carry no momenta). The reads took each probe's first 2000 validation rows (pool_row 0..1999).
    python analysis/extrap_explain/legs_moms.py fetch <chunk> <of>   -> data/legs_moms_<chunk>.npz (CC, a CPU job:
                                                                       call again once it has ended to read it)
    python analysis/extrap_explain/legs_moms.py site <probe> ...      (on the site) prints LEGS_MOMS <json b64 npz>
Per probe: mom (2000, n, 4) float32 and log|M|^2 (2000,) of those rows, to check the alignment with the reads' t.
"""
import base64, io, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "analysis"))
sys.path.insert(0, os.path.join(os.getcwd(), "analysis"))   # on the site the script runs from $SCRATCH, cwd the checkout
N_ROWS = 2000


def probes():
    lg = json.load(open(os.path.join(HERE, "data", "legs_test.json")))["probes"]
    return sorted(k.split("|")[1] for k in lg if k.startswith("DlessIn|"))


def site(ps):
    from common.readers import find_pool, split_pool
    import mg5_pipeline_final as mg
    out = {}
    for p in ps:
        f = find_pool(p)
        rows = np.load(f, mmap_mode="r")[:N_ROWS]
        m, _, amp = split_pool(np.asarray(rows), len(mg.PROCESSES[p]["pdg_ids"]))
        out[f"{p}|mom"] = m.astype(np.float32)
        out[f"{p}|logM2"] = np.log(amp)
        out[f"{p}|pool"] = np.array(os.path.basename(f))
    b = io.BytesIO(); np.savez_compressed(b, **out)
    print("LEGS_MOMS " + json.dumps(base64.b64encode(b.getvalue()).decode()))


def fetch(chunk, of):
    from common.readers import site_python
    ps = probes()[chunk::of]
    src = open(os.path.abspath(__file__)).read()
    b64 = site_python(src, ["site", *ps], "LEGS_MOMS", timeout=1800)
    open(os.path.join(HERE, "data", f"legs_moms_{chunk}.npz"), "wb").write(base64.b64decode(b64))
    print("fetched", len(ps), "probes into", f"data/legs_moms_{chunk}.npz")


if __name__ == "__main__":
    if sys.argv[1] == "site":
        site(sys.argv[2:])
    else:
        fetch(int(sys.argv[2]), int(sys.argv[3]))
