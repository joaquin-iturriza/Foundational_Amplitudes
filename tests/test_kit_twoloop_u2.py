"""loop_factor.u2_tt (analysis/kit_twoloop/u2.py): the t t~ U2's 1/beta^2 terms are the Coulomb ones (Sommerfeld X^2/48 minus the Coulomb
phase squared), in KIT's alpha_s^2 normalisation; no KIT number is used."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from loop_factor import CA, CF, u2_tt, u2_uugg  # noqa: E402
import loop_factor as lf  # noqa: E402


def test_coulomb_limit():
    for ini, fd2 in (("qq", (CF - CA / 2) ** 2), ("gg", (2 * CF ** 2 + 5 * (CF - CA / 2) ** 2) / 7)):
        b = np.array([1e-9, 2e-9])
        lead = b ** 2 * u2_tt(b, 0.3, ini) + fd2 / 4 * np.log(2 * b) ** 2   # remove the phase^2 (ln 2beta)^2 tower
        assert np.allclose(lead, fd2 * np.pi ** 2 / 48, rtol=2e-4), (ini, lead)


def _uugg(t, Eg5=None):
    """e+ e- u u~ g g at sqrt s = 1000: u, u~, P in a Mercedes star, P split into gluons z = 0.3 / 0.7 at opening
    angle t (or gluon 5 of energy Eg5 along a fixed generic direction)."""
    def v(E, th, ph=0.0):
        return E * np.array([1, np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    p = [np.array([500, 0, 0, 500.0]), np.array([500, 0, 0, -500.0]), v(1000 / 3, 0.0), v(1000 / 3, 2 * np.pi / 3)]
    E, th = 1000 / 3, 4 * np.pi / 3
    if Eg5 is None:
        p += [v(0.3 * E, th + 0.7 * t, 0.2), v(0.7 * E, th - 0.3 * t, 0.2)]
    else:
        p += [v(E, th), v(Eg5, 1.1, 0.7)]
    return np.array(p)[None]


def test_uugg_limits():
    """U2 - H1^2/2 takes the collinear g -> g g form as the gluons close up and the soft form as gluon 5 softens,
    and does not depend on which gluon is called 4."""
    s = 1e6
    for t in (1e-4, 1e-6):
        p = _uugg(t)
        E = p[0, :, 0]
        L = np.log(2 * lf._dot(p[0, 4], p[0, 5]) / s)
        ref = lf.KAP ** 2 * lf._u2_coll(L, E[4] / (E[4] + E[5]), E[5] / (E[4] + E[5]), False)
        assert abs(u2_uugg(0.0, p)[0] / ref - 1) < 1e-3, (t, u2_uugg(0.0, p), ref)
        assert np.isclose(u2_uugg(2.0, p[:, [0, 1, 2, 3, 5, 4]])[0], u2_uugg(2.0, p)[0], rtol=1e-12)
    for Eg in (1e-3, 1e-5):
        p = _uugg(None, Eg)
        S = lambda i, j: 2 * lf._dot(p[np.arange(1), i], p[np.arange(1), j]) / s
        ref = lf.KAP ** 2 * lf._u2_soft(S, np.array([5]), np.array([4]))
        assert abs(u2_uugg(0.0, p)[0] / ref[0] - 1) < 1e-3, (Eg, u2_uugg(0.0, p), ref)


def test_stale_u2_sidecar_refused():
    """A u u~ g g sidecar written under another U2 formula (the earlier H1^2/2) is refused at training, one written
    by write_u2 under the current formula is read (reviewer 2026-12-07: sidecars were keyed by pool only)."""
    import json
    import tempfile
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
    from experiment import AmplitudeExperiment as E
    from loop_factor import u2_same, u2_version
    import kit_hardps as kh
    d = tempfile.mkdtemp()
    pool = os.path.join(d, "p.npy")
    np.save(pool, np.zeros((3, 4)))
    name = kh.PREFIX + "ho_ee_uugg__vb2"
    kh.write_u2(np.ones(3), pool, u2_version("ho_ee_uugg"))
    assert E._u2_of_pool(pool, 3, name).sum() == 3
    up = pool[:-4] + ".u2.npy.json"
    r = json.load(open(up))
    for scale, ok in ((1 + 2.3e-16, True), (1 + 1e-6, False)):   # 1 ulp of float noise passes, another formula not
        json.dump(dict(r, u2_probe=[x * scale for x in r["u2_probe"]]), open(up, "w"))
        try:
            E._u2_of_pool(pool, 3, name)
            assert ok, "stale U2 sidecar was read"
        except AssertionError as e:
            assert not ok and "another U2 formula" in str(e), e
    assert u2_version("ho_ee_uugg") != u2_version("ho_gg_tt")
    import twoloop_constants as lf2   # u2_tt/u2_uugg read their constants here since the move out of loop_factor
    for c in ("KCUSP", "B0", "KAP", "CA"):   # a changed constant is another formula
        v0, old = {st: u2_version(st) for st in ("ho_ee_uugg", "ho_gg_tt")}, getattr(lf2, c)
        setattr(lf2, c, old * 1.01)
        try:
            assert not all(u2_same(st, v0[st]) for st in v0), c
        finally:
            setattr(lf2, c, old)


def test_srch_cells_arms_and_seeds():
    """u2_read.srch_cells (step 33, D920): a searched arm's kept trial is seed 42 and its _reruns43/44 seeds 43/44, under the
    step-22 arm name; scrU2 counts only its step-29 K reruns (_rerunkbs<seed>), never its search trials. Synthetic."""
    import json, tempfile
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis", "kit_twoloop"))
    import u2_read
    f = os.path.join(tempfile.mkdtemp(), "bulk.jsonl")
    dirs = ["ho2_ftTU2srch_ggtt_n316__trial_0079", "ho2_ftTU2srch_ggtt_n316__trial_0079_reruns43",
            "ho2_ftTLLU2srch_ggtt_n316__trial_0001_reruns44", "ho2_scrU2_ggtt_n316__trial_0012_rerunkbs42",
            "ho2_scrU2_ggtt_n316__trial_0012", "ho2_scrU2_ggtt_n316__trial_0012_rerunfbs43", "ho2_ftTU2_ggtt_n316__trial_0042"]
    open(f, "w").write("".join("U2READ " + json.dumps({"dir": d, "truth_kind": "exact"}) + "\n" for d in dirs))
    assert set(u2_read.srch_cells([f], "U2READ")) == {("ggtt", "ftTU2", 316, 42), ("ggtt", "ftTU2", 316, 43),
                                                     ("ggtt", "ftTLLU2", 316, 44), ("ggtt", "scrU2", 316, 42)}


if __name__ == "__main__":
    test_coulomb_limit()
    test_uugg_limits()
    test_stale_u2_sidecar_refused()
    test_srch_cells_arms_and_seeds()
    print("ok")


def test_u2_read_names_every_rerun():
    """u2_read.NAME takes u u~ g g's scratch reruns (_reruns43b) as seeds 43/44, else the paired x drops them."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis", "kit_twoloop"))
    from u2_read import NAME
    for d, seed in (("ho2_scr_uugg_n100__trial_0106_reruns43b", "43"), ("ho2_scrU2_uugg_n100__trial_0001_rerun44", "44"),
                    ("ho2_scr_ggtt_n100_perm__trial_0109_rerun43", "43"), ("ho2_scr_ggtt_n100_perm__trial_0109", None)):
        assert NAME.match(d).group(5) == seed, d
    m = NAME.match("ho2_ftTU2p43_ggtt_n316__trial_0043")   # a step-21 fine-tune: its trial number is its seed
    assert m.group(1) == "ftTU2p43" and m.group(4) == "0043", m.groups()


def test_u2_read_ft_cells_keyless_truth():
    """u2_read.ft_cells takes a scrU2 read without a truth kind (written before the key) as exact only when its truth
    equals an exact fine-tune read of the same D_train and seed event by event within 1e-9, and refuses one off by
    1e-6 (the float32 rebuild's scale). Synthetic data."""
    import json, tempfile
    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis", "kit_twoloop"))
    import scratch_read
    import u2_read
    tmp = tempfile.mkdtemp()
    t = np.random.default_rng(1).standard_normal(500)
    row = np.arange(500)

    def line(d, truth, kind):
        f = os.path.join(tmp, "p.npz")
        np.savez(f, pool_row=row, raw_truth=truth)
        b = scratch_read.truth_blob(np.load(f))
        b["truth_kind"] = kind
        if kind is None:
            b.pop("truth_kind")
        return "U2READ " + json.dumps({"dir": d, "n": 500, "med_abs_ln": 0.1, **b}) + "\n"
    ft = os.path.join(tmp, "bulk.jsonl")
    open(ft, "w").write(line("ho2_ftTU2_ggtt_n316__trial_0042", t, "exact"))
    good, bad = os.path.join(tmp, "ctrl.jsonl"), os.path.join(tmp, "ctrl_bad.jsonl")
    open(good, "w").write(line("ho2_scrU2_ggtt_n316__trial_0042", t * (1 + 1e-12), None))
    open(bad, "w").write(line("ho2_scrU2_ggtt_n316__trial_0042", t * (1 + 1e-6), None))
    C = u2_read.ft_cells([ft, good], "U2READ")
    assert C[("ggtt", "scrU2", 316, 42)]["truth_kind"] == "exact" and C[("ggtt", "ftTU2", 316, 42)]
    try:
        u2_read.ft_cells([ft, bad], "U2READ")
    except AssertionError as e:
        assert "re-read" in str(e)
    else:
        raise AssertionError("a rebuilt truth 1e-6 off was taken as exact")


def test_u2_read_truth_match_per_event(tmp_path=None):
    """Replays the 2026-12-08 case: the scratch arm scored 1003 u u~ g g truths off (up to x1.7, from its
    float32 rebuild) with the median |truth| unchanged, which the old median check let through. truth_match refuses it
    on the bulk lines (collect) and the hard lines (collect_hard), and passes truths equal to 1e-13. Synthetic data."""
    import contextlib, io, json, tempfile
    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis", "kit_twoloop"))
    import scratch_read
    import u2_read
    tmp = str(tmp_path or tempfile.mkdtemp())
    rng = np.random.default_rng(0)
    n = 16000   # synthetic; the site case's count is KIT's (D903)
    t = rng.standard_normal(n) * np.exp(rng.standard_normal(n))
    row = rng.permutation(n)
    off = t.copy()
    near = np.argsort(np.abs(t))[:1003]          # the events nearest a zero, as in the site case
    off[near] *= 1 + 0.7 * rng.random(1003)
    dirs = {}
    for k, truth in (("a", t * (1 + 1e-13)), ("b", t), ("c", off)):
        d = os.path.join(tmp, k)
        os.makedirs(d)
        np.savez(os.path.join(d, "preds_test.npz"), raw_truth=truth[row], raw_pred=truth[row], pool_row=row)
        json.dump([["soft_x_1e-2", 9600], ["coll_y_1e-2", 6400]], open(os.path.join(d, "kit_hard_blocks.json"), "w"))
        dirs[k] = d
    assert abs(np.median(np.abs(off)) / np.median(np.abs(t)) - 1) < 1e-4    # the old check passed it

    def lines(fn, tag):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            fn([dirs[k] for k in "abc"])
        return [json.loads(ln.split(" ", 1)[1]) for ln in buf.getvalue().splitlines() if ln.startswith(tag + " ")]

    for fn, tag in ((u2_read.collect, "U2READ"), (scratch_read.collect_hard, "HARDREAD")):
        a, b, c = lines(fn, tag)
        u2_read.truth_match(a, b, tag)                                     # equal truths pass
        try:
            u2_read.truth_match(c, b, tag)
        except AssertionError as e:
            assert "1003 of %d" % n in str(e), e
        else:
            raise AssertionError(f"{tag}: 1003 events off went through")
        try:
            u2_read.truth_match({k: v for k, v in c.items() if k != "truth_z"}, b, tag)
        except AssertionError as e:
            assert "re-collect" in str(e), e
        else:
            raise AssertionError(f"{tag}: a line without per-event truth went through")
        try:   # an exact-truth line (preds_test.npz with truth_kind) against a rebuilt one (no key): refused
            u2_read.truth_match(dict(a, truth_kind="exact"), b, tag)
        except AssertionError as e:
            assert "different truths ['exact', 'rebuilt']" in str(e), e
        else:
            raise AssertionError(f"{tag}: an exact and a rebuilt truth were compared")
        u2_read.truth_match(dict(a, truth_kind="exact"), dict(b, truth_kind="exact"), tag)   # one kind passes
    # the kind comes from the file: truth_kind written by experiment.py, none = rebuilt
    np.savez(os.path.join(dirs["a"], "preds_test.npz"), raw_truth=t[row], raw_pred=t[row], pool_row=row,
             truth_kind=np.array("exact"))
    assert [r["truth_kind"] for r in lines(u2_read.collect, "U2READ")] == ["exact", "rebuilt", "rebuilt"]
