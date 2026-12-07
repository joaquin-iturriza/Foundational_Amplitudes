"""eval_delta --kit-hard on a plain-log run whose hard strata change sign (E21886/E21887: q q~ -> t t~ trained on an
all-positive pool, its threshold strata negative, init_data refused the log of the test pool). The pool holds |target|,
kit_hard_sign.npy the sign, and scratch_read.collect_hard reads the signed truth back. Synthetic rows, no KIT data."""
import json, os, sys, types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis", "kit_twoloop"))


def _hard(tmp_path, monkeypatch, log_only):
    import h5py
    import yaml
    from tools import eval_delta as ed, kit_hardps as kh
    h5 = tmp_path / "f.h5"
    with h5py.File(h5, "w") as f:
        for st in ("a", "b"):
            f.create_dataset(f"hard_test/{st}/T", data=np.zeros(1))
            f.create_dataset(f"hard_test/{st}/B", data=np.zeros(1))
    rows = {"a": np.array([[1.0, 2.0], [1.0, -3.0]]), "b": np.array([[1.0, 4.0]])}
    monkeypatch.setattr(kh, "parse", lambda name: ("stem", "t", None))
    monkeypatch.setattr(kh, "file_keys", lambda stem, target: ("T", "B"))
    monkeypatch.setattr(kh, "h5_path", lambda stem: str(h5))
    monkeypatch.setattr(kh, "stratum_rows", lambda stem, t, split, st: rows[st].copy())
    monkeypatch.setattr(kh, "metadata", lambda stem: {})
    monkeypatch.setattr(kh, "group_rows", lambda g, born, meta: np.ones((len(rows[g.name.split("/")[-1]]), 1)))
    monkeypatch.setattr(kh, "strip_factor", lambda meta, born: 1.0)
    monkeypatch.setattr(kh, "write_born", lambda b, pool: None)
    rec = tmp_path / "r.yaml"
    yaml.safe_dump({"processes": [{"name": "kit_x"}]}, open(rec, "w"))
    cfg = types.SimpleNamespace(data=types.SimpleNamespace(processes_file=str(rec), get=lambda k, d=None: True))
    ed.kit_hard_pool(cfg, str(tmp_path), log_only=log_only)
    return np.load(tmp_path / "kit_hard_pool.npy")


def test_log_only_pool_is_positive_and_sign_kept(tmp_path, monkeypatch):
    pool = _hard(tmp_path, monkeypatch, True)
    assert (pool[:, -1] > 0).all()
    assert np.array_equal(np.load(tmp_path / "kit_hard_sign.npy"), [1, -1, 1])


def test_signed_run_pool_unchanged(tmp_path, monkeypatch):
    pool = _hard(tmp_path, monkeypatch, False)
    assert np.array_equal(pool[:, -1], [2, -3, 4]) and not (tmp_path / "kit_hard_sign.npy").exists()


def test_collect_hard_puts_sign_back(tmp_path, capsys):
    import scratch_read as sr
    d = tmp_path / "ho2_scr_qqtt_n100__trial_0000"
    d.mkdir()
    # pool order a: rows 0, 1; b: row 2; predictions stored shuffled, all positive (a plain-log model)
    np.savez(d / "preds_test.npz", pool_row=np.array([2, 0, 1]), raw_pred=np.array([4.0, 2.0, 3.0]),
             raw_truth=np.array([4.0, 2.0, 3.0]))
    json.dump([["a", 2], ["b", 1]], open(d / "kit_hard_blocks.json", "w"))
    np.save(d / "kit_hard_sign.npy", np.array([1.0, -1.0, 1.0]))
    sr.collect_hard([str(d)])
    st = json.loads(capsys.readouterr().out.split(" ", 1)[1])["strata"]
    assert st["a"]["wrong_sign"] == 0.5 and st["a"]["med_abs_ln"] == 0.0 and st["b"]["wrong_sign"] == 0.0


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
