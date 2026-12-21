"""loop_r step 27 rev 14 / 14b / 14c (design_step27.txt): the held-out test of fwd_top on b b~ -> W+W-'s top-exchange
(u) side. One CC CPU job (forward_synth's path, readers.site_python as `site run --job`):
  - builds ONE new MadLoop standalone, v4_bbx_wpwm_mt300 = v4_bbx_wpwm with param_card_patches MT = ymt = 300,
    WT = top_width_lo(300) (as recipes/gen_catalog_v4.py:152 patches MT / ymt / WT). It is registered in memory only
    (nlo_virtual_pipeline.VIRT_PROCESSES, through this file's `_v` shim), so no catalog entry changes;
  - refuses to build, re-certify or rmtree the existing v4_bbx_wpwm standalone: datagen.virt_backend_ready must
    pass, else the job stops and reports. Both builds are labelled through the shim's --label-events, never through
    datagen.ensure_virt_backend;
  - places the u-side points of forward_synth.events at sqrt s = 100, 300, 1000 TeV, |u|/s = 1e-1 .. 1e-11 (5 per
    decade), labels them on both builds (c0 = value/born, n_bad) with U as forward_synth.label_points (US_STEP26),
    and records the new build's wall time (generate + compile + pole check) and the disk of both standalones.
    python3 analysis/loop_r/top_heldout.py collect    # SITE_PYTHON_ITEM=loop_r: submits, then (again) reads -> data/top_heldout.json
    python3 analysis/loop_r/top_heldout.py collect --mt 100,500 --sqrts 1e5,3e5,1e6,3e6 --out analysis/loop_r/data/top_scan.json --timeout 900
                                                      # rev 16b's held-out scan (read by dks/top_scan.py compare)
    python3 analysis/loop_r/top_heldout.py collect --mt 100,500 --sqrts 1e5,3e5,1e6,3e6 --arms 16e --out analysis/loop_r/data/top_scan_16e.json --timeout 1800
                                                      # rev 16e: the same scan with raw MadLoop fields, plus the arms
    python3 analysis/loop_r/top_heldout.py read       # rev 14c's rule via dks/top_chk.py on data/top_heldout.json
    python3 analysis/loop_r/top_heldout.py selftest   # placement, the rule on synthetic input
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "data", "top_heldout.json")
OLD, OLD_NLO, NEW = "v4_bbx_wpwm", "v4_bbx_wpwm_nlo", "v4_bbx_wpwm_mt300"
MT_OLD, MT_NEW, MW = 172.5, 300.0, 80.419
SQRTS = (1e5, 3e5, 1e6)
V = 10.0 ** -np.arange(1, 11.0001, 0.2)
FLOOR = 0.05
# c's floor (rev 14e): 3 x the largest |c| the light windows read on synthetic c = 0 truths whose m_t power terms differ
# (selftest: exact fwd_top and the massless double log; c_floor_measured() recomputes it, selftest asserts it holds)
C_FLOOR = 0.6
# a window whose 3 d reaches 7/12 gets no verdict (par:loopr_forward_amp's rule, analysis/loop_r/forward_cat.py; rev 15b)
NOV = 7 / 12


def _paths():
    for d in (ROOT, os.path.join(ROOT, "tools")):
        if d not in sys.path:
            sys.path.insert(0, d)


def name(mt, tag=""):
    """the in-memory build of v4_bbx_wpwm at top mass mt (300 -> v4_bbx_wpwm_mt300, rev 14's); a MadLoopParams arm
    (rev 16e, ARM_PARAMS) gets its own build, v4_bbx_wpwm_mt172p5_qp ('.' written 'p')"""
    return f"{OLD}_mt{mt:g}".replace(".", "p") + (f"_{tag}" if tag else "")


def parse(nm):
    """name()'s inverse: (m_t, tag)"""
    m, _, tag = nm[len(OLD) + 3:].partition("_")
    return float(m.replace("p", ".")), tag


# rev 16e's arms: MadLoopParams.dat values written into a held-out build's own card (mixed_order_virt_check.STAB's
# entries; "thr" lowers the zero / on-shell thresholds, which MW^2 / s = 7e-10 at 3000 TeV crosses)
ARM_PARAMS = {"qp": "quad", "redct": "red_cuttools", "redcol": "red_collier",
              "thr": {"#ZeroThres": "1.000000d-15", "#OSThres": "1.000000d-15"}}
# rev 16e's job: (m_t, arm, energies)
ARMS_16E = ((100.0, "qp", (1e6, 3e6)), (172.5, "qp", (1e6, 3e6)), (500.0, "qp", (3e6,)),
            (172.5, "redct", (3e6,)), (172.5, "redcol", (3e6,)), (172.5, "thr", (3e6,)))


def arm_params(tag):
    _paths()
    import mixed_order_virt_check as M
    p = ARM_PARAMS[tag]
    return dict(M.STAB[p]) if isinstance(p, str) else dict(p)


def new_entry(mt=MT_NEW):
    _paths()
    import mg5_pipeline_final as mg
    import nlo_virtual_pipeline as Vp
    e = dict(Vp.VIRT_PROCESSES[OLD])
    # at the catalog's mass the width is the shared build's V4_WT (1.4915), not top_width_lo's 1.480327 (rev 16e)
    wt = mg.V4_WT if float(mt) == mg.V4_MT else round(mg.top_width_lo(mt), 6)
    e["param_card_patches"] = {**e.get("param_card_patches", {}), "MT": mt, "ymt": mt, "WT": wt}
    e["why"] = f"loop_r step 27 rev 14 / 15b: held-out m_t = {mt:g} build, in memory only"
    return e


def shim(argv):
    """`top_heldout.py _v <process> ...`: nlo_virtual_pipeline's own main with the new entry registered first"""
    _paths()
    import nlo_virtual_pipeline as Vp
    if argv and argv[0].startswith(OLD + "_mt"):   # a held-out build: register it (never a catalog entry)
        assert argv[0] not in Vp.VIRT_PROCESSES, f"{argv[0]} is already a catalog entry"
        Vp.VIRT_PROCESSES[argv[0]] = new_entry(parse(argv[0])[0])
    sys.argv = [Vp.__file__] + argv
    Vp.main()


def _run_shim(args):
    env = dict(os.environ, SETUPTOOLS_USE_DISTUTILS="stdlib", PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, os.path.abspath(__file__), "_v"] + args, env=env, capture_output=True,
                          text=True)


def _du_kb(d):
    r = subprocess.run(["du", "-sk", d], capture_output=True, text=True)
    return int(r.stdout.split()[0]) if r.returncode == 0 and r.stdout else None


def label(base, p, workers=None):
    """(value, ok, born) of momenta p (n, 4, 4) on `base`'s standalone through the shim, chunks in parallel"""
    import tempfile
    from concurrent.futures import ThreadPoolExecutor
    n = len(p)
    W = max(1, min(n, workers or len(os.sched_getaffinity(0))))
    tmp = tempfile.mkdtemp(prefix=f"zz_probe_topheld_{base}_", dir=os.environ.get("TMPDIR") or os.environ.get("SCRATCH"))
    chunks = [c for c in np.array_split(np.arange(n), W) if len(c)]

    def run(k):
        f, o = os.path.join(tmp, f"mom_{k}.npy"), os.path.join(tmp, f"lab_{k}.npz")
        np.save(f, np.asarray(p[chunks[k]], np.float64).reshape(len(chunks[k]), -1))
        r = _run_shim([base, "--label-events", f, "--out", o, "--alphas-mz", "0.118"])
        if r.returncode != 0 or not os.path.exists(o):
            raise RuntimeError(f"label {base} chunk {k}: exit {r.returncode}\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
        return np.load(o)
    with ThreadPoolExecutor(W) as ex:
        res = list(ex.map(run, range(len(chunks))))
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    cat = {k: np.concatenate([r[k] for r in res]) for k in ("value", "ok", "born", "c0_ml", "c1", "c2", "rc")}
    return cat["value"], cat["ok"].astype(bool), cat["born"], {k: cat[k] for k in ("c0_ml", "c1", "c2", "rc")}, W


def _card_wt(sa):
    """the DECAY 6 width the built standalone's param card holds (the line MadGraph reads: DECAY from column 1)"""
    for l in open(os.path.join(sa, "Cards", "param_card.dat")):
        if l[:5].upper() == "DECAY" and l.split()[1] == "6":
            return float(l.split()[2])
    return None


def _ml_params(sa, keys):
    """{key: value} of the MadLoopParams.dat MadLoop reads (P0's MadLoop5_resources, symlinks resolved), with its path"""
    _paths()
    import nlo_virtual_pipeline as Vp
    f = os.path.realpath(os.path.join(Vp.find_p0(sa), "MadLoop5_resources", "MadLoopParams.dat"))
    L = [l.strip() for l in open(f).read().split("\n")]
    return f, {k: L[L.index(k) + 1] for k in keys if k in L[:-1]}


def _cards_inside(sa):
    """(both MadLoopParams.dat paths set_params writes resolve inside sa, those paths)"""
    root = os.path.realpath(sa) + os.sep
    cards = [os.path.realpath(os.path.join(sa, *q, "MadLoopParams.dat")) for q in (("Cards",), ("SubProcesses", "MadLoop5_resources"))]
    return all(c.startswith(root) for c in cards), cards


def job(mts=(MT_NEW,), sqrts=SQRTS, arms=()):
    """the CC CPU job: guard, build one new standalone per top mass in mts, label the existing build and each new one
    on the same momenta at every sqrt s in sqrts, print HELDOUT <json>. Default: rev 14's job (m_t = 300 only).
    arms (rev 16e): (m_t, tag, energies) -> a held-out build name(m_t, tag) with ARM_PARAMS[tag] written into its own
    MadLoopParams.dat after its pole check, read back from the file MadLoop reads (job stops if it differs), labelled
    at its energies. Every label set keeps MadLoop's raw c0_ml, c2, rc per point; every new build its card's WT."""
    _paths()
    import datagen
    import mg5_pipeline_final as mg
    import nlo_virtual_pipeline as Vp
    from loop_factor import loop_factor
    from analysis.loop_r.forward_synth import events, US_STEP26
    assert mg.PROCESSES[OLD_NLO]["virt_base"] == OLD and not mg.PROCESSES[OLD_NLO].get("alphas_prefactor")
    out = {"build": {}}
    ok_old, why = datagen.virt_backend_ready(OLD_NLO)
    out["build"]["existing_ready"] = [ok_old, why]
    if not ok_old:   # never build, re-certify or rmtree the shared standalone: stop and report
        out["stop"] = f"existing {OLD} standalone not ready on this site: {why}"
        return out
    out["build"]["existing_du_kb"] = _du_kb(Vp.virt_standalone_dir(OLD))
    builds = [(mt, "") for mt in mts] + [(mt, tag) for mt, tag, _ in arms]
    for mt, tag in builds:   # one build per mass / arm; keys stay rev 14's for m_t = 300 (new_*), mt<m>_* for the others
        nm = name(mt, tag)
        pre = "new_" if (mt, tag) == (MT_NEW, "") else nm[len(OLD) + 1:] + "_"
        sa = Vp.virt_standalone_dir(nm)
        assert sa != Vp.virt_standalone_dir(OLD)
        out["build"][pre + "preexisting"] = os.path.isdir(sa)
        t0 = time.time()
        r = _run_shim([nm, "--build", "--certify"])
        out["build"][pre + "wall_s"] = round(time.time() - t0, 1)
        out["build"][pre + "exit"] = r.returncode
        out["build"][pre + "log_tail"] = (r.stdout + r.stderr)[-1500:]
        out["build"][pre + "du_kb"] = _du_kb(sa)
        want = new_entry(mt)["param_card_patches"]
        out["build"][pre + "param_card_patches"] = want
        if r.returncode != 0:
            out["stop"] = f"build of {nm} or its pole check failed"
            return out
        wt = out["build"][pre + "card_WT"] = _card_wt(sa)
        if wt is None or abs(wt - want["WT"]) > 1e-6 * want["WT"]:
            out["stop"] = f"{nm}: card WT {wt} is not the entry's {want['WT']}"
            return out
        if tag:
            import mixed_order_virt_check as M
            want_p = arm_params(tag)
            # both MadLoopParams.dat set_params writes must resolve inside this held-out build: a symlink out of it
            # (to a shared standalone's card) stops the job before anything is written
            ok_in, cards = _cards_inside(sa)
            if not ok_in:
                out["stop"] = f"{nm}: MadLoopParams.dat resolves outside the build ({cards}); nothing patched"
                return out
            M.set_params(sa, want_p)
            f, got = _ml_params(sa, want_p)
            out["build"][pre + "ml_params"] = {"file": f, "read_back": got}
            if got != want_p:
                out["stop"] = f"{nm}: MadLoopParams.dat MadLoop reads ({f}) holds {got}, not {want_p}"
                return out
    pdg = [5, -5, 24, -24]
    sets = [(OLD, OLD_NLO + ":u", sqrts)] + [(name(mt), name(mt) + "_nlo:u", sqrts) for mt in mts] \
        + [(name(mt, tag), name(mt, tag) + "_nlo:u", sq) for mt, tag, sq in arms]
    n_main = 1 + len(mts)
    for i_set, (base, key, sq) in enumerate(sets):
        e = out[key] = {"pdg": pdg, "masses": [MW, MW], "build": base}
        for rs in sq:
            p, v = events(rs, "u", MW, MW, V)
            t0 = time.time()
            try:
                val, ok, born, raw, W = label(base, p)
            except RuntimeError as err:   # an arm that MadLoop refuses (e.g. a library without quad) loses only itself
                if i_set < n_main:
                    raise
                e[str(int(rs))] = {"error": str(err)[-3000:], "label_s": round(time.time() - t0, 1)}
                continue
            dt = time.time() - t0
            c0 = np.where(ok, val / born, np.nan)
            rec = {"v": v.tolist(), "c0": c0.tolist(), "n_bad": int((~ok).sum()), "label_s": round(dt, 1),
                   "cpu_s_per_point": round(dt * W / len(p), 3),
                   **{k: raw[k].tolist() for k in ("c0_ml", "c2")},
                   "rc": [int(x) for x in raw["rc"]]}
            bc = lambda x: np.broadcast_to(np.asarray(x, np.float64), (len(p),))
            for tag, kw in US_STEP26:   # U as forward_synth.label_points (no cc: two coloured legs, closed form)
                parts = {}
                loop_factor(p, np.broadcast_to(np.asarray(pdg), (len(p), 4)), parts=parts, **kw)
                rec[tag] = sum(bc(x) for x in parts.values()).tolist() if parts else [0.0] * len(p)
                for k, x in parts.items():
                    rec[f"{tag}.{k}"] = bc(x).tolist()
            e[str(int(rs))] = rec
    return out


SITE = r'''
import json, traceback
from analysis.loop_r.top_heldout import job
try:
    out = job(*ARGS)
except Exception:
    out = {"error": traceback.format_exc()[-3000:]}
print("HELDOUT " + json.dumps(out))
'''


def verdict(res):
    """rev 14c's rule. res: {build: (m_t, top_chk.main's output)}. Deep: fwd_top |a| <= max(3 d, FLOOR) on every deep
    window of both builds; transition: fwd_top |a| below U_amp's by more than 3 hypot(d_fwd, d_Uamp) on every one;
    b readout c = (b(300) - b(172.5)) / ln(300^2/172.5^2) per light window both builds hold"""
    deep, trans = [], []
    for name, (mt, o) in res.items():
        for rs, ws in o.items():
            for k, w in ws.items():
                a, d = w["fwd_top"][:2]
                au, du = w["U_amp"][:2]
                if w["regime"] == "deep":
                    deep.append((name, rs, k, a, d, None if 3 * d >= NOV else abs(a) <= max(3 * d, FLOOR)))
                elif w["regime"] == "transition":
                    e = np.hypot(d, du)
                    trans.append((name, rs, k, a, au, None if 3 * e >= NOV else abs(a) < abs(au) - 3 * e))
    lnr = np.log(MT_NEW ** 2 / MT_OLD ** 2)
    (n0, (_, o0)), (n1, (_, o1)) = sorted(res.items(), key=lambda x: x[1][0])
    cs = []
    for rs in o1:
        for k, w in o1[rs].items():
            w0 = o0.get(rs, {}).get(k)
            if w["regime"] == "light" and w0 and w0["regime"] == "light":
                b1, db1 = w["fwd_top"][2:]
                b0, db0 = w0["fwd_top"][2:]
                c, dc = (b1 - b0) / lnr, np.hypot(db1, db0) / lnr
                cs.append((rs, k, c, dc, abs(c) > max(3 * dc, C_FLOOR)))
    # windows counted are those coeffs fits (>= 6 finite points, top_chk.main's keys); none of a kind: no verdict
    # a window with 3 d >= NOV is listed with None and does not count
    dj, tj = [x for x in deep if x[-1] is not None], [x for x in trans if x[-1] is not None]
    if not dj:
        v = "no verdict: no deep window"
    elif not all(x[-1] for x in dj):
        v = "C"
    elif not tj:
        v = "no verdict: no transition window"
    else:
        v = "adopt (amp v+1, b open)" if all(x[-1] for x in tj) else "D"
    return {"deep": deep, "transition": trans, "c": cs, "verdict": v,
            "c_reading": ("c != 0 beyond max(3 errors, C_FLOOR) on a light window: (B1) vertex search" if any(x[-1] for x in cs)
                          else "c within max(3 errors, C_FLOOR) of 0: b to the constants' readings in order") if cs else "no light window"}


def read(path=OUT):
    _paths()
    from analysis.loop_r.dks.top_chk import main as chk
    d = json.load(open(path))
    if "stop" in d or "error" in d:
        sys.exit(f"top_heldout: the job did not label: {d.get('stop') or d.get('error')}")
    print("build:", json.dumps({k: v for k, v in d["build"].items() if k != "new_log_tail"}))
    res = {}
    for key, mt in ((OLD_NLO + ":u", MT_OLD), (NEW + "_nlo:u", MT_NEW)):
        print(f"== {key} (m_t {mt}), n_bad per energy:", {rs: d[key][rs]["n_bad"] for rs in d[key] if rs.isdigit()})
        res[key] = (mt, chk(path, key, mt))
    r = verdict(res)
    for x in r["deep"]:
        print("deep  %-26s %7s k%s fwd_top a %+.3f d %.3f %s" % (*x[:5], "no verdict (3 d >= 7/12)" if x[5] is None else "ok" if x[5] else "FAIL"))
    for x in r["transition"]:
        print("trans %-26s %7s k%s fwd_top a %+.3f U_amp a %+.3f %s" % (*x[:5], "no verdict (3 d >= 7/12)" if x[5] is None else "reduced" if x[5] else "NOT reduced"))
    for x in r["c"]:
        print("light %7s k%s c = Delta b / %.3f = %+.3f +- %.3f %s" % (x[0], x[1], np.log(MT_NEW ** 2 / MT_OLD ** 2),
                                                                      x[2], x[3], "(beyond max(3 err, C_FLOOR))" if x[4] else ""))
    print("VERDICT:", r["verdict"], "|", r["c_reading"])
    return r


def check_out(out, mts, sq):
    """a scan writes its own --out, never over rev 14's data (compared as real paths, so a relative --out counts)"""
    assert os.path.realpath(out) != os.path.realpath(OUT) or (mts, sq) == ((MT_NEW,), SQRTS), \
        "a scan writes its own --out, never over rev 14's data"


def c_floor_measured(fake):
    """3 x the largest |c| on the synthetic c = 0 truths (exact fwd_top, massless double log)"""
    global C_FLOOR
    keep, C_FLOOR = C_FLOOR, float("inf")
    try:
        return 3 * max(abs(x[2]) for f in (fake(0.0), fake(0.0, massless=True)) for x in read(f)["c"])
    finally:
        C_FLOOR = keep


def selftest():
    import tempfile
    _paths()
    from analysis.loop_r.forward_synth import events
    CF = 4 / 3
    # placement: |u|/s = v at every energy down to 1e-11, on shell, momentum conserved
    for rs in SQRTS:
        p, v = events(rs, "u", MW, MW, V)
        assert len(v) == len(V), (rs, len(v))
        q = p[:, 0] - p[:, 3]
        assert np.allclose(-(q[:, 0] ** 2 - (q[:, 1:] ** 2).sum(1)) / rs ** 2, v, rtol=1e-4), rs
        assert np.allclose(p[:, 0] + p[:, 1], p[:, 2] + p[:, 3])
        assert np.allclose(p[:, 3, 0] ** 2 - (p[:, 3, 1:] ** 2).sum(1), MW ** 2, rtol=1e-6)
    # the rule on synthetic truths: c0 - U_dl = fwd_top(m_t) + c ln(m_t^2) L + smooth, U_dl = 0
    def fake(cq, massless=False):
        d = {"build": {}}
        for key, mt in ((OLD_NLO + ":u", MT_OLD), (NEW + "_nlo:u", MT_NEW)):
            e = d[key] = {}
            for rs in SQRTS:
                s, L = rs ** 2, np.log(1 / V)
                Lm = np.log(s / (V * s + mt ** 2))
                c0 = CF * Lm ** 2 - 3 * CF * Lm + 5.0 * Lm + cq * np.log(mt ** 2) * Lm + 0.3
                if massless:   # the light-quark double log everywhere: the deep windows must fail -> (C)
                    c0 = CF * L ** 2 - 3 * CF * L
                e[str(int(rs))] = {"v": V.tolist(), "c0": c0.tolist(), "Urun.dl": [0.0] * len(V), "n_bad": 0}
        f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(d, f)
        f.close()
        return f.name
    r = read(fake(0.0))
    assert r["verdict"].startswith("adopt") and r["c"] and not any(x[4] for x in r["c"]), r["c"]
    r = read(fake(CF))   # a quasi-collinear c ln(m_t^2) L: c = C_F read back on the light windows
    assert r["c"] and all(abs(x[2] - CF) < 0.15 and x[4] for x in r["c"]), r["c"]
    r = read(fake(0.0, massless=True))
    assert r["verdict"] == "C" and r["c"] and not any(x[4] for x in r["c"]), r["c"]
    assert c_floor_measured(fake) <= C_FLOOR + 1e-9
    w = lambda reg: {"regime": reg, "fwd_top": [0.0, 0.01, 0.0, 0.1], "U_amp": [-1.3, 0.01, 0.0, 0.1]}
    assert verdict({"x": (MT_OLD, {"1": {"3": w("light")}}), "y": (MT_NEW, {"1": {"3": w("light")}})})["verdict"] \
        == "no verdict: no deep window"
    assert verdict({"x": (MT_OLD, {"1": {"9": w("deep")}}), "y": (MT_NEW, {"1": {"9": w("deep")}})})["verdict"] \
        == "no verdict: no transition window"
    wd = {"regime": "deep", "fwd_top": [1.0, 0.3, 0.0, 0.1], "U_amp": [-1.3, 0.3, 0.0, 0.1]}   # 3 d = 0.9 >= 7/12
    assert verdict({"x": (MT_OLD, {"1": {"9": wd}}), "y": (MT_NEW, {"1": {"9": wd}})})["verdict"] \
        == "no verdict: no deep window"
    # rev 15b scan: names, the in-memory entries' masses and widths, the job call the site runs
    assert name(MT_NEW) == NEW and name(100.0) == OLD + "_mt100" and float(name(500.0)[len(OLD) + 3:]) == 500.0
    for mt, wt in ((100.0, 0.0939), (500.0, None)):
        pc = new_entry(mt)["param_card_patches"]
        assert pc["MT"] == pc["ymt"] == mt and pc["WT"] > 0 and (wt is None or abs(pc["WT"] - wt) < 5e-4), pc
    check_out(OUT, (MT_NEW,), SQRTS)   # bare collect: rev 14's job onto its own file
    SCAN_SQ = (1e5, 3e5, 1e6, 3e6)   # rev 16b's energies
    check_out(os.path.join(HERE, "data", "top_scan.json"), (100.0, 500.0), SCAN_SQ)
    for bad in (os.path.relpath(OUT), os.path.join(HERE, "..", "loop_r", "data", "top_heldout.json")):
        try:
            check_out(bad, (100.0, 500.0), SCAN_SQ)
        except AssertionError:
            continue
        raise AssertionError(f"a scan's --out {bad} would overwrite {OUT}")
    compile(SITE.replace("*ARGS", f"{(100.0, 500.0)!r}, {SCAN_SQ!r}"), "site", "exec")
    # rev 16e: arm names round-trip, the 172.5 copy carries the shared build's width, the arms' params land in the file
    # MadLoop reads through the standalone's symlinks, and the card's WT is read from the DECAY line MadGraph reads
    import mg5_pipeline_final as mg
    compile(SITE.replace("*ARGS", f"{(100.0, 500.0)!r}, {SCAN_SQ!r}, {ARMS_16E!r}"), "site", "exec")
    check_out(os.path.join(HERE, "data", "top_scan_16e.json"), (100.0, 500.0), SCAN_SQ)
    for mt, tag, _ in ARMS_16E:
        assert parse(name(mt, tag)) == (mt, tag) and "." not in name(mt, tag), (mt, tag)
    assert name(172.5, "qp") == OLD + "_mt172p5_qp" and parse(name(100.0)) == (100.0, "")
    assert new_entry(172.5)["param_card_patches"]["WT"] == mg.V4_WT == 1.4915
    assert arm_params("qp") == {"#CTModeRun": "4"} and arm_params("redct") == {"#MLReductionLib": "1"}
    assert arm_params("redcol") == {"#MLReductionLib": "7"} and set(arm_params("thr")) == {"#ZeroThres", "#OSThres"}
    _paths()
    import mixed_order_virt_check as M
    with tempfile.TemporaryDirectory() as sa:
        os.makedirs(os.path.join(sa, "Cards")); os.makedirs(os.path.join(sa, "SubProcesses", "MadLoop5_resources"))
        os.makedirs(os.path.join(sa, "SubProcesses", "P0_bbx_wpwm"))
        open(os.path.join(sa, "Cards", "MadLoopParams.dat"), "w").write(
            "#MLReductionLib\n6|7|1\n#CTModeRun\n-1\n#ZeroThres\n1.000000d-09\n#OSThres\n1.000000d-08\n")
        os.symlink("../../Cards/MadLoopParams.dat", os.path.join(sa, "SubProcesses", "MadLoop5_resources", "MadLoopParams.dat"))
        os.symlink("../MadLoop5_resources", os.path.join(sa, "SubProcesses", "P0_bbx_wpwm", "MadLoop5_resources"))
        for tag in ARM_PARAMS:
            M.set_params(sa, arm_params(tag))
            f, got = _ml_params(sa, arm_params(tag))
            assert got == arm_params(tag) and f == os.path.realpath(os.path.join(sa, "Cards", "MadLoopParams.dat")), (tag, got)
            assert _ml_params(sa, ["#CTModeRun"])[1]["#CTModeRun"] == ("4" if tag == "qp" else "-1"), tag   # one arm at a time
        open(os.path.join(sa, "Cards", "param_card.dat"), "w").write(
            " DECAY 6 9.9 # WT indented: not read\nDECAY   6 1.491500e+00 # WT\n")
        assert _card_wt(sa) == 1.4915
        assert _cards_inside(sa)[0]   # the build's own symlinks stay inside it
        with tempfile.TemporaryDirectory() as shared:   # a card linked out to another standalone's file: refused
            open(os.path.join(shared, "MadLoopParams.dat"), "w").write("#CTModeRun\n-1\n")
            os.remove(os.path.join(sa, "Cards", "MadLoopParams.dat"))
            os.symlink(os.path.join(shared, "MadLoopParams.dat"), os.path.join(sa, "Cards", "MadLoopParams.dat"))
            assert not _cards_inside(sa)[0]
    for rs in SCAN_SQ:   # the scan's momenta at every energy match dks/top_scan.py's prediction grid
        assert len(events(rs, "u", MW, MW, V)[1]) == len(V), rs
    print("C_FLOOR", C_FLOOR, "measured 3 x max |c| on c = 0 truths:", round(c_floor_measured(fake), 3))
    print("SELFTEST DONE")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "_v":
        shim(sys.argv[2:])
    elif cmd == "collect":
        _paths()
        from analysis.common.readers import site_python
        # collect [--mt 100,500 --sqrts 1e5,3e5,1e6,3e6 --out <path> --timeout <s>]: rev 16b's held-out scan;
        # bare: rev 14's job as it ran (time limit 7200 s); --arms 16e adds rev 16e's MadLoopParams arms (ARMS_16E)
        a = dict(zip(sys.argv[2::2], sys.argv[3::2]))
        mts = tuple(float(x) for x in a.get("--mt", str(MT_NEW)).split(","))
        sq = tuple(float(x) for x in a.get("--sqrts", ",".join(map(str, SQRTS))).split(","))
        out = a.get("--out", OUT)
        check_out(out, mts, sq)
        arms = ARMS_16E if a.get("--arms") == "16e" else ()
        d = site_python(SITE.replace("*ARGS", f"{mts!r}, {sq!r}, {arms!r}"), [], "HELDOUT",
                        job=True, timeout=600, job_timeout=int(a.get("--timeout", 7200)))
        json.dump(d, open(out, "w"), indent=1)
        print(json.dumps({k: d[k] for k in ("build", "stop", "error") if k in d}))
    elif cmd == "read":
        read()
    elif cmd == "selftest":
        selftest()
    else:
        sys.exit(__doc__)
