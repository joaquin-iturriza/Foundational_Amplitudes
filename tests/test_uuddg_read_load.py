"""uuddg_read.load: a masked re-read (transfer_read_masks.npz) replaces the earlier read of the same tag without the
propagator input (step 32: the D837 seed-42 control cells were read from the 0/1 read, scratch 10^2 0.347 not 0.389)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis", "loop_transfer_uudd"))


def test_masked_reread_wins(tmp_path):
    import uuddg_read as U
    npz = tmp_path / "transfer_read_uuddg.npz"
    np.savez(npz, **{"a/vp": np.array([1.0]), "b/vp": np.array([5.0])})
    np.savez(tmp_path / "transfer_read_masks.npz", **{"a/vp": np.array([2.0])})
    old, U.T.NPZ = U.T.NPZ, str(npz)
    try:
        z = U.load()
    finally:
        U.T.NPZ = old
    assert z["a/vp"][0] == 2.0 and z["b/vp"][0] == 5.0 and "a/vp" in z


if __name__ == "__main__":
    import tempfile, pathlib
    test_masked_reread_wins(pathlib.Path(tempfile.mkdtemp()))
    print("ok")
