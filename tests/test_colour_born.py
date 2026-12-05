"""tools/colour_born.py (plan loop_r step 8): MadGraph's colour-correlated Borns equal loop_factor's closed forms where
they exist (u u~ -> d d~, u u~ -> Z g), and conserve colour with the Casimirs on the diagonal where they do not
(u u~ -> u u~ g, g g -> g g g). Needs the MadGraph install of mg5_pipeline_final (skipped without it)."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "tools")):
    sys.path.insert(0, p)
import mg5_pipeline_final as mg  # noqa: E402

pytestmark = pytest.mark.skipif(not os.path.exists(mg.MG5_BIN), reason="no MadGraph install")


def _pool(tmp_path, entry, n=4):
    import nlo_virtual_pipeline as V
    cfg = V.VIRT_PROCESSES[mg.PROCESSES[entry]["virt_base"]]
    ev, _ = mg.sample_nbody_phase_space(n, 300, 2000, list(cfg["m_finals"]), cfg["pdg_ids"],
                                        rng=np.random.default_rng(3))
    f = str(tmp_path / f"{entry}_300-2000GeV_val_amplitudes.npy")
    np.save(f, np.array([np.concatenate([e[0].ravel(), [1.0]]) for e in ev]))
    return f


@pytest.mark.parametrize("entry,closed", [("uubar_ddbar_qcdborn_nlo", True), ("uubar_Zg_nlo", True),
                                          ("uubar_uubarg_nlo", False), ("v4_gg_ggg_nlo", False)])
def test_colour_born(tmp_path, entry, closed):
    import colour_born as CB
    s, out = CB.cc_of_pool(entry, _pool(tmp_path, entry), write=False)
    assert s["ok"], s
    assert s["conservation_max"] < 1e-10 and s["casimir_max"] < 1e-10 and s["C0_vs_madgraph"] < 1e-12
    assert (s["closed_form_max"] is not None and s["closed_form_max"] < 1e-12) == closed, s
    assert np.allclose(out, np.transpose(out, (0, 2, 1)))


def test_written_sidecar_and_report(tmp_path, monkeypatch, capsys):
    """a pool with momenta, PDG ids and target columns gets its sidecar and record; --report re-reads them"""
    import json
    import colour_born as CB
    import nlo_virtual_pipeline as V
    entry = "uubar_ddbar_qcdborn_nlo"
    pdg = V.VIRT_PROCESSES[mg.PROCESSES[entry]["virt_base"]]["pdg_ids"]
    mom = np.load(_pool(tmp_path, entry))[:, :-1]
    f = str(tmp_path / f"{entry}_300-2000GeV_train_amplitudes.npy")
    np.save(f, np.concatenate([mom, np.tile(pdg, (len(mom), 1)), np.ones((len(mom), 1))], 1))
    s, out = CB.cc_of_pool(entry, f)
    assert s["ok"] and s["sidecar"] == f[:-4] + ".cc_born.npy"
    assert np.array_equal(np.load(s["sidecar"]), out) and json.load(open(s["sidecar"] + ".json"))["legs"] == [0, 1, 2, 3]
    monkeypatch.setenv("AMP_FROZEN_DIR", str(tmp_path))
    monkeypatch.setenv("AMP_TRAIN_CACHE_DIR", str(tmp_path))
    CB.report()
    rep = json.loads(capsys.readouterr().out.split("CC_REPORT ", 1)[1])
    assert rep["total"]["pools"] == 1 and rep["total"]["conservation_max"] < 1e-12
    assert rep["total"]["closed_form_max"] < 1e-12


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
