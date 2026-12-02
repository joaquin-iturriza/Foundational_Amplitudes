"""The one-loop pipeline keeps MadLoop's Born per event (tools/nlo_virtual_pipeline.py: born_path, born_of_pool), with
MadLoop replaced by a deterministic fake of its Laurent array: generation writes <pool>.born.npy row-aligned and leaves
the pool's target as before ((c0 + shift) x Born), and the re-evaluation of an existing pool recomputes the stored
target exactly and returns the same Born, c0 and shift."""
import _tmpdir  # noqa: F401  (temp files under one dir removed at exit)
import os
import sys

import numpy as np
import pytest

ROOT = os.environ.get("FA_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

import nlo_virtual_pipeline as NV  # noqa: E402
import nlo_madloop as ML  # noqa: E402
import nlo_pole_check as PC  # noqa: E402


def fake_module(process):
    cfg = NV.VIRT_PROCESSES[process]
    c2 = PC.double_pole(cfg["pdg_ids"], [0.0, 0.0] + list(cfg["m_finals"]))

    def get_me_full(P, alphas, s, _):
        mom = np.asarray(P).T
        born = 1.0 + float(np.abs(mom[2]).sum()) / 100.0          # positive, event-dependent
        c0 = np.cos(float(mom[3, 1]))                              # event-dependent finite coefficient
        a = alphas / (2 * np.pi)
        return np.array([born, c0 * born * a, 0.0, c2 * born * a]), 0
    return get_me_full


@pytest.fixture
def patched(monkeypatch, tmp_path):
    def setup(process):
        monkeypatch.setattr(NV, "virt_standalone_dir", lambda p: str(tmp_path))
        monkeypatch.setattr(NV, "restore_stale_card", lambda *a, **k: None)
        monkeypatch.setattr(NV, "massive_beam_params", lambda *a, **k: None)
        monkeypatch.setattr(NV, "find_p0", lambda sa: str(tmp_path))
        monkeypatch.setattr(ML, "load", lambda p0: fake_module(process))
    return setup


@pytest.mark.parametrize("process", ["ee_uu", "ee_ttbar"])
def test_generation_keeps_born_and_reeval_reproduces(patched, tmp_path, process):
    patched(process)
    out = str(tmp_path / f"{process}_pool.npy")
    lo = 400.0 if process == "ee_ttbar" else 50.0
    NV.generate_virt_dataset(process, lo, 1000.0, 30, out, seed=3)
    pool = np.load(out)
    born = np.load(NV.born_path(out))
    assert born.shape == (30,) and np.all(born > 0)
    s = NV.born_of_pool(process, out, out=str(tmp_path / "re.npz"))
    assert s["n_unusable"] == 0 and s["n_rel_above_1e-6"] == 0 and s["max_rel"] < 1e-12
    assert s["sec_per_event"] > 0   # the MadLoop cost per point the BORN_OF_POOL line carries (loop_transfer_uudd)
    z = np.load(tmp_path / "re.npz")
    np.testing.assert_array_equal(z["born"], born)
    np.testing.assert_array_equal(z["stored"], pool[:, -1])
    # the stored target is MadLoop's own c0 x Born, no mass-scheme shift on any entry, the top pair too (D111)
    np.testing.assert_allclose(z["c0"] * z["born"], pool[:, -1], rtol=1e-12)
    assert np.all(z["shift"] == 0)
    # a subset of rows: the same values on those rows
    sub = NV.born_of_pool(process, out, n_events=10, seed=1, out=str(tmp_path / "sub.npz"))
    zs = np.load(tmp_path / "sub.npz")
    assert sub["n_evaluated"] == 10 and len(set(zs["idx"])) == 10
    np.testing.assert_array_equal(zs["born"], born[zs["idx"]])


def test_no_entry_shifts_and_stored_rule_kept():
    """No entry gets the shift at generation (D111); the rule older pools were stored with still names them: the 7
    hand-written and 159 catalog_v4 QCD entries of par:loop_target_def, none of catalog_v3."""
    assert all(NV.scheme_shift_mass(c) == 0.0 for c in NV.VIRT_PROCESSES.values())
    fam = lambda c: "v3" if c.get("_v3") else "v4" if c.get("_v4") else "v2" if c.get("_v2") else "hand"
    n = {}
    for c in NV.VIRT_PROCESSES.values():
        if fam(c) != "v2" and NV.stored_shift_mass(c):
            n[fam(c)] = n.get(fam(c), 0) + 1
    assert n == {"hand": 7, "v4": 159}, n


@pytest.mark.parametrize("pre", [False, True])
def test_unshift_restores_madloop_finite_part(patched, tmp_path, pre):
    """tools/unshift_pools.unshift on a pool stored the old way, (c0 + delta) x Born [x alpha_s/2pi], gives back the
    pool the fixed generator writes, c0 x Born [x alpha_s/2pi]."""
    import unshift_pools as U
    import nlo_conventions as C
    import mg5_pipeline_final as mg
    patched("ee_ttbar")
    out = str(tmp_path / "tt.npy")
    NV.generate_virt_dataset("ee_ttbar", 400.0, 1000.0, 30, out, seed=3, alphas_prefactor=pre)
    good, born = np.load(out), np.load(NV.born_path(out))
    m = NV.stored_shift_mass(NV.VIRT_PROCESSES["ee_ttbar"])
    assert m == 172.5
    p = good[:, :8].reshape(-1, 2, 4).sum(1)
    s = p[:, 0] ** 2 - (p[:, 1:] ** 2).sum(1)
    f = mg.compute_alphas(np.sqrt(s), alphas_mz=0.118) / (2 * np.pi) if pre else 1.0
    old = good.copy()
    old[:, -1] += C.CF * (3 * np.log(s / m ** 2) + 5) * born * f
    new, share = U.unshift(old, born, m, pre, 0.118)
    np.testing.assert_allclose(new[:, -1], good[:, -1], rtol=1e-6)
    np.testing.assert_array_equal(new[:, :-1], good[:, :-1])
    assert 0 < share < 1


@pytest.mark.parametrize("passes", [True, False, None, "neither"])
def test_correct_holds_new_id_until_check(patched, tmp_path, monkeypatch, passes):
    """tools/unshift_pools.correct writes the new recipe_id only when its re-evaluation check passes; a failed check
    leaves the stored pool, its recipe.json and its Born identity as they were, the corrected file beside it; a pool
    whose rows reproduce unshifted only (passes None: labelled after the fix) keeps its rows and gets the new id and
    Born identity (already_unshifted); one that reproduces neither way is left untouched."""
    import json
    import unshift_pools as U
    import mg5_pipeline_final as mg
    patched("ee_ttbar")
    pool = str(tmp_path / "tt.npy")
    NV.generate_virt_dataset("ee_ttbar", 400.0, 1000.0, 30, pool, seed=3)
    r = {"process": "ee_ttbar_nlo", "n_events": 30}
    r["recipe_id"] = mg.recipe_id(r)
    json.dump(r, open(pool + ".recipe.json", "w"))
    json.dump({"pool_identity": "old", "n_rows": 30}, open(NV.born_path(pool) + ".json", "w"))
    before = U._sha(pool)
    monkeypatch.setattr(U, "_sidecar_ok", lambda p: True)
    monkeypatch.setattr(U, "_born_of", lambda *a, **k: {"n_evaluated": 200, "n_unusable": 0, "max_rel": 0.0,
                                                         "n_rel_above_1e-6": int(not (passes is True or
                                                                                   (passes is False and k.get("stored_shift")) or
                                                                                   (passes is None and not k.get("stored_shift"))))})
    e = {"pool": pool, "virt_base": "ee_ttbar", "process": "ee_ttbar_nlo", "m": 172.5, "prefactor": False,
         "alphas_mz": 0.118}
    rec = U.correct(e, str(tmp_path))
    side = json.load(open(pool + ".recipe.json"))
    ident = json.load(open(NV.born_path(pool) + ".json"))["pool_identity"]
    assert not os.path.exists(pool + ".shifted")
    if passes is True:
        assert rec["status"] == "corrected" and side["mass_shift"] == "none" and side["recipe_id"] == rec["recipe_id"]
        assert U._sha(pool) != before and ident != "old"
    elif passes is False:
        assert rec["status"] == "check_failed" and side == r and ident == "old"
        assert U._sha(pool) == before and os.path.exists(pool + ".unshifted")
    elif passes is None:
        assert rec["status"] == "already_unshifted" and side["mass_shift"] == "none" and side["recipe_id"] == rec["recipe_id"]
        assert side["recipe_id"] != r["recipe_id"] and ident != "old" and U._sha(pool) == before
    else:
        assert rec["status"] == "no_sidecar" and side == r and ident == "old" and U._sha(pool) == before



def test_born_record_from_npz():
    """born_record.py --from-npz writes the sidecar from born_of_pool's npz when rows align, refuses another pool's."""
    import subprocess, tempfile
    tool = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "born_record.py")
    with tempfile.TemporaryDirectory() as d:
        pool, npz = os.path.join(d, "p_val_amplitudes.npy"), os.path.join(d, "p.npz")
        rows = np.random.default_rng(0).random((100, 9)) + 1
        np.save(pool, rows)
        value = rows[:, -1].copy(); value[3] *= 1.01          # one unstable row
        np.savez(npz, idx=np.arange(100), rc_ok=np.ones(100, bool), born=np.full(100, 2.0), value=value,
                 stored=rows[:, -1], c0=value, shift=np.zeros(100))
        r = subprocess.run([sys.executable, tool, "--from-npz", npz, pool, "--write"], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        assert np.allclose(np.load(pool[:-4] + ".born.npy"), 2.0) and os.path.exists(pool[:-4] + ".born.npy.json")
        other = os.path.join(d, "q_val_amplitudes.npy")
        np.save(other, rows[::-1])
        r = subprocess.run([sys.executable, tool, "--from-npz", npz, other, "--write"], capture_output=True, text=True)
        assert r.returncode == 1 and "not the pool's target column" in r.stdout


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_recipe_measure_reaches_threshold(patched, tmp_path):
    """a recipe entry's sqrts_measure (log_beta, kit_benchmark 11c) reaches the virt sampler: the one-loop table entry's
    own measure drew the threshold pools log-uniform in sqrt(s) (beta >= 2e-2 in 200 events instead of down to 1e-5)"""
    patched("ee_ttbar")
    thr = float(sum(NV.VIRT_PROCESSES["ee_ttbar"]["m_finals"]))
    lo, hi = thr / (1 - 1e-10) ** 0.5, thr / (1 - 0.36) ** 0.5
    out = str(tmp_path / "thr.npy")
    NV.generate_virt_dataset("ee_ttbar", lo, hi, 200, out, seed=3, sqrts_measure="log_beta")
    p = np.load(out)[:, 8:16].reshape(-1, 2, 4).sum(1)
    beta = np.sqrt(np.clip(1 - thr ** 2 / (p[:, 0] ** 2 - (p[:, 1:] ** 2).sum(1)), 0, None))
    assert beta.min() < 1e-3 and (beta < 1e-2).mean() > 0.5


def test_lhe_label_virt_pools_carry_the_shift_rule():
    """A MadEvent entry labelled by a shifted one-loop entry (HD5's hd_uux_wpwm_nlo, W mass) is in the unshift set with
    its labeller's (base, m), and its recipe carries mass_shift none; one with an unshifted labeller (hd_dd_add_nlo) is in
    neither."""
    import unshift_pools as U
    import mg5_pipeline_final as mg
    ent = U._shifted_entries()
    assert ent["hd_uux_wpwm_nlo"] == ent["v4_uux_wpwm_nlo"] and "hd_dd_add_nlo" not in ent
    rec = lambda p: mg.variable_energy_recipe(p, 13000.0, 13000.0, 2000, role="test", seed=42)
    assert rec("hd_uux_wpwm_nlo")["mass_shift"] == "none" and "mass_shift" not in rec("hd_dd_add_nlo")
