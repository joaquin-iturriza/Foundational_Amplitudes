"""transfer_read.batch_collect's site script (REMOTE with LEAN): zz_delta globs expand to runs, and each run's measures
equal transfer_read.measures on the pool's V, for a V run and a V/B run."""
import json, os, subprocess, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis", "loop_transfer_uudd"))
import transfer_read as tr   # noqa: E402


def test_lean_remote_measures(tmp_path):
    rng = np.random.default_rng(0)
    n, N, probe = 4, 50, "gg_ttbar_nlo"
    v = rng.uniform(1, 2, N) * rng.choice([-1, 1], N)
    b = rng.uniform(1, 3, N)
    pool = np.concatenate([rng.normal(size=(N, 4 * n)), np.tile([21, 21, 6, -6], (N, 1)), v[:, None]], 1)
    (tmp_path / "data" / "x").mkdir(parents=True)
    np.save(tmp_path / "data" / "x" / f"{probe}_test_amplitudes.npy", pool)
    np.save(tmp_path / "data" / "x" / f"{probe}_test_amplitudes.born.npy", b)
    row = np.arange(N)
    pv = v * rng.uniform(0.9, 1.1, N)
    tags = {"ltumk_shstd_scr_gg_ttbar_nlo_d4__trial_0001_rerunkbs42": (v, pv),
            "ltumk_shstd_scrvb_gg_ttbar_nlo_d4__trial_0002_rerunfbs43": (v / b, pv / b),
            "ltumk_shstd_scr_gg_ttbar_nlo_d4__trial_0001_reruns43": (v, pv),   # not a batch run: the glob skips it
            "ltumk_shstd_scr_gg_ttbar_nlo_d4__trial_0004_r1_rerunkbs44": (v, pv),   # kept trial a drive.py retry
            "ltumk_shstd_scr_gg_ttbar_nlo_d4__trial_0005_rerunfbs42_r1": (v, pv)}   # the rerun retried: eval in <tag>_r1
    for t, (truth, pred) in tags.items():
        (tmp_path / "zz_delta" / t).mkdir(parents=True)
        np.savez(tmp_path / "zz_delta" / t / "preds_test.npz", raw_truth=truth, raw_pred=pred, pool_row=row)
    script = tmp_path / "s.py"
    script.write_text(tr.REMOTE.replace("LEAN = False", "LEAN = True"))
    env = dict(os.environ, SCRATCH=str(tmp_path), DATA_DIR=str(tmp_path / "data"))
    pats = [f"*_{probe}_d*__trial_*_rerun[kf][bm]*s4[234]{r}@{probe}" for r in ("", "_r1")]   # batch_collect's
    out = subprocess.run([sys.executable, str(script), *pats],
                         env=env, capture_output=True, text=True, check=True).stdout
    got = json.loads(next(l for l in out.splitlines() if l.startswith("LTREAD ")).split(" ", 1)[1])
    batch = [t for t in tags if "_reruns43" not in t]
    assert sorted(got) == sorted(t.removesuffix("_r1") for t in batch)
    assert all(tr.BATCH_TAG.match(t) for t in got)
    assert tr.BATCH_TAG.match("x_d4__trial_0004_r1_rerunkbs44")[2] == "trial_0004_r1"
    want = tr.measures(v, pv, b)
    for t, rec in got.items():
        assert rec["raw"] == ("V/B" if "scrvb" in t else "V") and "arrays" not in rec
        for k, x in want.items():
            assert np.isclose(rec["m"][k], x, rtol=1e-12), (t, k)
        assert rec["m"]["n"] == N
