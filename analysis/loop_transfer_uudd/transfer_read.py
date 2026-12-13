"""The read of MK's loop-transfer setup (plan entry loop_transfer_uudd, design passed 2026-12-01 18:16): per one-loop
QCD target and D_train = 10^(k/2), k = 4..8, the four networks (from scratch on R; from scratch on V/B times the exact
Born; fine-tuned from the tree pretraining T; fine-tuned from the target's tree + one-loop pretraining T+L), three seeds
each, read on the 5000 test events from tools/eval_delta.py's preds_test.npz.

    python analysis/loop_transfer_uudd/transfer_read.py collect [tag@probe ...]  # CC CPU job (call again to read): data/transfer_read.npz, untracked
    python analysis/loop_transfer_uudd/transfer_read.py read                     # data/transfer_read.json
    LTR_SITE=jeanzay python analysis/loop_transfer_uudd/transfer_read.py batchcollect  # step-29 fixed-batch runs (K, F; ltumk_ and lr_kfac_): measures on the site, data/transfer_read_batch.json
    python analysis/loop_transfer_uudd/transfer_read.py batchread                # data/transfer_read_batch.json
    python analysis/loop_transfer_uudd/transfer_read.py summarize                # data/transfer_figs.json (binned)
    python analysis/loop_transfer_uudd/transfer_read.py plot                     # figs/ltr_*

Runs of a cell (sweep ltumk_<arm>_<probe>_d<k>, its best trial = lowest val_loss in sweeps_local/<sweep>/results):
seed 42 = the search's best trial <sweep>__<trial>; seeds 43, 44 = its reruns (scripts/job_rerun_trial.sh <trial> -
s43 seed=43) <sweep>__<trial>_reruns43, _reruns44; arm ftT's parent-seed control = its best HPs from T seed 43 at
seeds 42-44, <sweep>__<trial>_rerunT43s42, _rerunT43s43, _rerunT43s44.
Per run: V_true, V_pred (a V/B run's raw prediction and truth are V/B: both are multiplied by the pool's exact Born,
told apart by which of V or V/B the raw truth equals on every row, rtol 1e-5, but the rows the abslog floor raised), B, sqrt(s_hat), cos(theta*).
Measures: median |ln(|V|_pred/|V|_true)| (headline, D613/D636), median |V_pred - V_true|/B, the wrong-sign fraction,
MSE(ln|V|) beside. Outcome (design): per comparison, target and D, the ratio of the two arms' 3-seed medians against
the band max(larger arm's 3-seed max/min, relmeasure's search-to-search spread at that D), times the parent-seed factor
for T+L against T; YES at 2 or more of the 5 D in its favour.
"""
import base64, glob, io, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "analysis"))
# LTR_FAM=ltumk_shstd_ reads the D746 rerun (shared standardization, parent_shared) into its own files (_shstd);
# the default ltumk_slim_ is the first run (L-GATr slim, D721; per-process standardization); ltumk_ the cancelled LLoCa
FAM = os.environ.get("LTR_FAM", "ltumk_slim_")
SFX = "" if FAM == "ltumk_slim_" else "_" + FAM[len("ltumk_"):].rstrip("_")
NPZ = os.path.join(HERE, "data", f"transfer_read{SFX}.npz")
OUT = os.path.join(HERE, "data", f"transfer_read{SFX}.json")
FIGD = os.path.join(HERE, "data", f"transfer_figs{SFX}.json")   # binned per-event data of the figures (summarize)
FIG = os.path.join(HERE, "figs" + SFX)
PROBES = ("uubar_ddbar_qcdborn_nlo", "uubar_ZZ_nlo", "gg_ttbar_nlo")
LAB = {"uubar_ddbar_qcdborn_nlo": r"$u\bar u\to d\bar d$, one loop", "uubar_ZZ_nlo": r"$u\bar u\to ZZ$, one loop",
       "gg_ttbar_nlo": r"$gg\to t\bar t$, one loop"}
KS = (4, 5, 6, 7, 8)
ARMS = ("scr", "scrvb", "ftT", "ftTL", "ftTvb", "ftTLvb")   # V/B fine-tunes: D748
NAME = {"scr": "from scratch on $V$", "scrvb": "from scratch on $V/B$,\ntimes exact $B$",
        "ftT": "fine-tuned from\ntree-level pretraining", "ftTL": "fine-tuned from tree-level\n+ one-loop pretraining",
        "ftTvb": "fine-tuned on $V/B$ from\ntree-level pretraining", "ftTLvb": "fine-tuned on $V/B$ from\ntree + one-loop pretraining"}
SEEDS = {42: "", 43: "_reruns43", 44: "_reruns44"}
PSEEDS = {s: f"_rerunT43s{s}" for s in (42, 43, 44)}
# D774: the poorly trained cells rerun at N = ceil(1.05 x their flagged seeds' median minimum step), lr from the law,
# seeds 42-44, into <trial>_rerunshort_s<seed> (short_rerun.py); once read they replace the cell's searched runs
SHORTS = {f"{c['sweep']}__{c['trial']}": c
          for c in json.load(open(os.path.join(HERE, "data", "short_rerun_cells.json")))}
SSEEDS = {s: f"_rerunshort_s{s}" for s in (42, 43, 44)}
SHORT = {"scr": "scratch on $V$", "scrvb": r"scratch on $V/B$, $\times B$", "ftT": "tree-level pretrained",
         "ftTL": "tree + one-loop pretrained",
         "ftTvb": r"tree-level pretrained, $V/B$", "ftTLvb": r"tree + one-loop pretrained, $V/B$"}   # one line each in the three-panel figure; the caption gives the data
TINY = {"scr": "scratch, $V$", "scrvb": "scratch, $V/B$", "ftT": "tree, $V$", "ftTL": "tree+loop, $V$",
        "ftTvb": "tree, $V/B$", "ftTLvb": "tree+loop, $V/B$"}   # sofar: two legend columns fit one plot box; the caption defines them
YLAB = r"$\mathrm{med}\,|\ln(|V_{\rm pred}|/|V_{\rm true}|)|$"
DVB = r"$\mathrm{med}\,|V_{\rm pred}-V_{\rm true}|/B$"

REMOTE = r'''
import base64, glob, io, json, os, re, sys
import numpy as np
out = {}
LEAN = False   # batch_collect: each run's measures only (no per-event arrays); args are zz_delta globs @probe


def same(tr, x):
    """The raw truth is x on every row, to float32 round trip (rtol 1e-5), except rows the sign head's abslog floor
    raised (|x| below the floor s times the event's factor: |raw truth| > |x|, same sign; about 1% of a signed pool)."""
    ok = np.isclose(tr, x, rtol=1e-5, atol=0)
    floored = (np.abs(tr) > np.abs(x)) & (np.sign(tr) == np.sign(x))
    return bool(np.all(ok | floored)) and ok.mean() > 0.95


_x = np.linspace(1.0, 2.0, 100); _x[0] = -0.01; _t = _x * (1 + 1e-6); _t[0] = -0.5   # one floored row
assert same(_t, _x) and not same(_t * 1.25, _x) and not same(-_t, _x)
# data.target_loop_subtract: raw = T + O with T floored, so a floored row is matched in T space (raw - O against x - O)
_o = np.full(100, 3.0); _o[0] = 0.5   # row 0: x - O = -0.01, T floored to -0.5, raw 0.0: matched only in T space
_xo = _x.copy(); _xo[0] = 0.49; _to = _xo * (1 + 1e-6); _to[0] = _o[0] - 0.5
assert same(_to - _o, _xo - _o) and not same(_to, _xo)
# a run retried after a node fault keeps its eval in <tag>_r1: the tag without it (the loop's fallback finds the dir)
ARGS = sorted({re.sub(r"_r1$", "", os.path.basename(x)) + "@" + a.split("@")[1] for a in sys.argv[1:]
               for x in glob.glob(os.path.join(os.environ["SCRATCH"], "zz_delta", a.split("@")[0]))}) if LEAN else sys.argv[1:]
for arg in ARGS:
    t, probe = arg.split("@")
    f = os.path.join(os.environ["SCRATCH"], "zz_delta", t, "preds_test.npz")
    if not os.path.exists(f):   # a run retried after a node fault lives in trial_N_r1 (job_rerun_trial.sh)
        f = os.path.join(os.environ["SCRATCH"], "zz_delta", t + "_r1", "preds_test.npz")
    if not os.path.exists(f):
        continue
    z = np.load(f)
    tr, pr, row = z["raw_truth"].ravel().astype(np.float64), z["raw_pred"].ravel().astype(np.float64), z["pool_row"]
    off = z["offset"].ravel().astype(np.float64) if "offset" in z.files else 0.0   # data.target_loop_subtract: raw = T + O
    rec = {"pool": None, "truth_kind": str(z["truth_kind"]) if "truth_kind" in z.files else "rebuilt"}   # common.readers.truth_kind
    for p in sorted(glob.glob(os.path.join(os.environ["DATA_DIR"], "**", probe + "_*test*amplitudes.npy"), recursive=True)):
        a = np.load(p, mmap_mode="r")
        bp = p[:-4] + ".born.npy"
        if a.shape[0] <= row.max() or not os.path.exists(bp):
            continue
        v, b = np.asarray(a[row, -1], np.float64), np.load(bp)[row].astype(np.float64)
        if same(tr - off, v - off):
            raw = "V"
        elif same(tr - off, v / b - off):
            raw = "V/B"
        else:
            continue
        n = (a.shape[1] - 1) // 5
        mom = np.asarray(a[row, :4 * n], np.float64).reshape(-1, n, 4)
        rec.update(pool=p, raw=raw)
        if LEAN:   # measures() below, on V (a V/B run's prediction times B)
            vp = pr * b if raw == "V/B" else pr
            lnr = np.log(np.abs(vp) / np.abs(v))
            rec["m"] = {"med_abs_ln": float(np.median(np.abs(lnr))), "med_dvb": float(np.median(np.abs(vp - v) / b)),
                        "wrong_sign": float(np.mean(np.sign(vp) != np.sign(v))), "mse_ln": float(np.mean(lnr ** 2)),
                        "n": int(v.size)}
            break
        bio = io.BytesIO()
        np.savez_compressed(bio, vt=v, vp=pr * b if raw == "V/B" else pr, born=b, mom=mom,
                            floored=~np.isclose(tr - off, (v / b if raw == "V/B" else v) - off, rtol=1e-5, atol=0),   # the abslog floor's rows
                            pdg=np.asarray(a[row[0], 4 * n:5 * n]).astype(int))   # legs and their order (loop_r matched.py finds the gluon)
        rec["arrays"] = base64.b64encode(bio.getvalue()).decode()
        break
    out[t] = rec
print("LTREAD " + json.dumps(out))
'''


def sweep_of(fam, a, p, k):
    """The search of a cell. In the shared-standardization rerun, at D_train 10^3.5 and 10^4 (k = 7, 8) only the
    16000-step search <fam><arm>16k_... counts (D760; Joaquin 2026-12-03 23:36 UTC 'there is no point on running those
    points at 8k steps for the new cases that came up'). The first run (ltumk_slim_) has no 16k search: its own 8000-step
    d7/d8 stay (a figure putting them beside 16k points says the compute differs)."""
    if k >= 7 and fam == "ltumk_shstd_":
        return f"{fam}{a}16k_{p}_d{k}"
    return f"{fam}{a}_{p}_d{k}"


def cell_sweeps(fam, a, p, k):
    """The searches a cell may be read from, in order: its sweep_of, then, at the rerun's D_train 10^3.5 and 10^4, the
    8000-step search, read until the 16000-step one has a test read (Joaquin 2026-12-04 'Until we have the 16k results
    use the 8k ones'); a figure marks the 8000-step cells there."""
    s = sweep_of(fam, a, p, k)
    return [s, f"{fam}{a}_{p}_d{k}"] if s.endswith(f"16k_{p}_d{k}") else [s]


def steps_of(sweep):
    """The training steps of a search (its config's single-fidelity t_steps), None when it has no config."""
    import yaml
    f = os.path.join(ROOT, "sweep", f"sweep_config_{sweep}.yaml")
    return int(yaml.safe_load(open(f))["fidelity_schedule"]["t_steps"][0]) if sweep and os.path.exists(f) else None


def finished(sweep):
    """(done, why): done when every trial among the search's first 8 has ended (observed, failed or lost: drive.py
    writes a result file only for an observed one, so a failed trial must not hide the cell); why names the ones that
    have not ended or did not return a result."""
    f = os.path.join(ROOT, "sweeps_local", sweep, "driver_state.json")
    if not os.path.exists(f):
        return False, "no search state"
    f8 = [t for t in json.load(open(f))["trials"].values() if int(t["idx"]) < 8]
    open_ = [t for t in f8 if t.get("status") not in ("observed", "failed", "lost")]
    bad = [f"hp {t['hp_idx']} {t['status']}" for t in f8 if t.get("status") in ("failed", "lost")]
    if len(f8) < 8 or open_:
        return False, f"{8 - len(f8) + len(open_)} of 8 first trials not ended"
    return True, ("; ".join(bad) or "")


def best(sweep):
    """(trial dir name, val_loss) of a driven search's lowest-val_loss trial among its first 8 (the 8-trial search;
    Joaquin 2026-12-02: every cell read at its first 8 trials, a widened window's trials 9-16 ignored), None before any
    result."""
    f = os.path.join(ROOT, "sweeps_local", sweep or "", "driver_state.json")
    if sweep is None or not os.path.exists(f):   # an arm this family never ran (the first run has no V/B fine-tunes)
        return None
    st = json.load(open(f))["trials"]
    first8 = {int(t["hp_idx"]) for t in st.values() if int(t["idx"]) < 8}
    rs = [json.load(open(f)) for f in glob.glob(os.path.join(ROOT, "sweeps_local", sweep, "results", "*.json"))]
    rs = [r for r in rs if int(r["hp_idx"]) in first8 and r.get("val_loss") is not None and np.isfinite(r["val_loss"])]
    if not rs:
        return None
    r = min(rs, key=lambda r: r["val_loss"])
    return os.path.basename(r["run_dir"].rstrip("/")), r["val_loss"]


SMIX = FAM == "ltumk_smix_"   # step 34 (D799, D818): one retrain per seed on the _smix pool, no search


def smix_runs(a, p, k, t43=False):
    """{seed: tag} of a _smix cell: sweep ltumk_smix_<arm>_<probe>_d<k> (the 16000-step d7/d8 in the same name), run
    dir trial_<seed> (trial_job.sh --trial-idx <seed>); the tree parent-seed control (D760) is its own sweep ftTT43."""
    s = f"{FAM}{'ftTT43' if t43 else a}_{p}_d{k}"
    return {sd: f"{s}__trial_{sd:04d}" for sd in SEEDS}


def tags():
    """{tag: probe} of every run the design reads that has a search best."""
    want = {}
    if SMIX:
        for p in PROBES:
            for a in ARMS:
                for k in KS:
                    for t43 in (False, True) if a == "ftT" else (False,):
                        want.update({t: p for t in smix_runs(a, p, k, t43).values()})
        return want
    for p in PROBES:
        for a in ARMS:
            for k in KS:
                for s in cell_sweeps(FAM, a, p, k):
                    b = best(s)
                    if b is None:
                        continue
                    for sfx in list(SEEDS.values()) + (list(PSEEDS.values()) if a == "ftT" else []) + \
                            (list(SSEEDS.values()) if f"{s}__{b[0]}" in SHORTS else []):
                        want[f"{s}__{b[0]}{sfx}"] = p
    return want


def collect(want=None):
    from common.readers import site_python
    want = want or (dict(a.split("@") for a in sys.argv[2:]) if len(sys.argv) > 2 else tags())
    # LTR_SITE=jeanzay reads test reads that live on Jean Zay's scratch in place (a CPU job there), no copy to CC
    # LTR_EVDIR: the $SCRATCH dir of the eval-only reads (default zz_delta; step 28: zz_totsel)
    got = site_python(REMOTE.replace('"zz_delta"', repr(os.environ.get("LTR_EVDIR", "zz_delta"))), [f"{t}@{p}" for t, p in sorted(want.items())], "LTREAD", timeout=1800,
                      site=os.environ.get("LTR_SITE", "ccin2p3"),
                      job=os.environ.get("LTR_JOB", "1") != "0")   # LTR_JOB=0: a few tags, a login read under a minute (D544)
    have = {}
    if os.path.exists(NPZ):
        old = np.load(NPZ)
        have = {f: old[f] for f in old.files}
    for t, rec in got.items():
        if rec.get("pool") is None:
            print(f"{t}: raw truth matches no test pool as V or V/B (rtol 1e-5 off the abslog floor)")
            continue
        z = np.load(io.BytesIO(base64.b64decode(rec["arrays"])))
        for k in z.files:
            have[f"{t}/{k}"] = z[k]
        have[f"{t}/raw"] = np.array(rec["raw"])
        have[f"{t}/truth_kind"] = np.array(rec.get("truth_kind", "rebuilt"))
    print(f"collected {sum(1 for r in got.values() if r.get('pool'))} of {len(want)} asked "
          f"({len(want) - len(got)} without preds_test.npz)")
    os.makedirs(os.path.dirname(NPZ), exist_ok=True)
    np.savez_compressed(NPZ, **have)


LOOP_PROBES = PROBES + ("uubar_ddbarg_qcdborn_nlo", "uubar_Zg_nlo", "v4_epem_ccxg_nlo")   # the batch's one-loop targets


def probe_of(sweep):
    """The one-loop target (test pool prefix) of a searched cell's sweep name, <family>_<arm>[16k]_<probe>_d<k> for any
    family (ltumk_*, lr_kfac[_*]) and arm tag; None for a target outside LOOP_PROBES"""
    return next((p for p in LOOP_PROBES if re.search(rf"_{p}_d\d+$", sweep)), None)


BATCH_NPZ = os.path.join(HERE, "data", "transfer_read_batch.npz")   # KIT-free one-loop values; gitignored like NPZ
BATCH_OUT = os.path.join(HERE, "data", "transfer_read_batch.json")
BATCH_TAG = re.compile(r"^(.+)__(trial_\d+(?:_r\d+)?)_rerun(kb|fb|km)(p43)?s(4[234])$")


def batch_tags():
    """{eval tag: probe} of plan kit_twoloop_data step 29's one-loop fixed-batch runs (arms K, F: sweep/submit_fixed_batch
    jobs, rerun dirs <trial>_rerun<kb|fb><p43>s<seed>, their eval_delta reads <sweep>__<run dir>), every ltumk_ and
    lr_kfac_ family."""
    sys.path.insert(0, os.path.join(ROOT, "sweep"))
    import submit_fixed_batch as sfb
    out = {}
    for arm in ("K", "F"):
        for c, p, s in sfb.jobs("one-loop", arm):
            out[f"{c['sweep']}__{os.path.basename(c['trial'])}_rerun{sfb.ARMS[arm]}{p}s{s}"] = probe_of(c["sweep"])
    return out


def batch_collect():
    """batchcollect: the measures of every step-29 one-loop fixed-batch run, computed on the site (REMOTE with LEAN:
    ~1400 runs' per-event arrays do not fit one read; one zz_delta glob per target) -> BATCH_OUT, batch_read's records;
    the runs batch_tags() expects and the read lacks are listed."""
    from common.readers import site_python
    want = batch_tags()
    pats = [f"'*_{p}_d*__trial_*_rerun[kf][bm]*s4[234]{r}@{p}'" for p in sorted(set(want.values())) for r in ("", "_r1")]
    got = site_python(REMOTE.replace("LEAN = False", "LEAN = True"), pats, "LTREAD", timeout=3600,
                      site=os.environ.get("LTR_SITE", "ccin2p3"), job=True, job_timeout=3600)
    recs = []
    for t, rec in sorted(got.items()):
        m = BATCH_TAG.match(t)
        if rec.get("pool") is None or not m:
            print(f"{t}: raw truth matches no test pool as V or V/B (rtol 1e-5 off the abslog floor)")
            continue
        recs.append({"tag": t, "sweep": m[1], "trial": m[2], "arm": {"kb": "K", "fb": "F", "km": "M"}[m[3]],
                     "p43": bool(m[4]), "seed": int(m[5]), "truth_kind": rec["truth_kind"], **rec["m"]})
    json.dump(recs, open(BATCH_OUT, "w"), indent=0)
    miss = sorted(set(want) - {r["tag"] for r in recs})
    print(f"batchcollect: {len(recs)} runs -> {BATCH_OUT}; {len(miss)} of {len(want)} expected missing", *miss[:20], sep="\n")
    return recs


def batch_read():
    """Per fixed-batch one-loop run collected by batchcollect: its arm (K, F), sweep, seed and measures (med|ln|,
    MSE(ln|V|), ...) on the target's whole test pool -> BATCH_OUT; the per-cell K/F comparison reads it."""
    z = np.load(BATCH_NPZ)
    recs = []
    for t in sorted({f.split("/")[0] for f in z.files}):
        m = BATCH_TAG.match(t)
        if not m:
            continue
        recs.append({"tag": t, "sweep": m[1], "trial": m[2], "arm": {"kb": "K", "fb": "F", "km": "M"}[m[3]],
                     "p43": bool(m[4]), "seed": int(m[5]), "truth_kind": kind_of(z, t), "n": int(z[f"{t}/vt"].size),
                     **measures(z[f"{t}/vt"], z[f"{t}/vp"], z[f"{t}/born"])})
    json.dump(recs, open(BATCH_OUT, "w"), indent=0)
    print(f"batch_read: {len(recs)} runs -> {BATCH_OUT}")
    return recs


def kin(mom):
    """sqrt(s_hat) of the two incoming (rows 0, 1) and cos(theta*) of the first outgoing (row 2) to incoming 0 in the
    centre-of-mass frame (the pools are generated in it: phase_space_on_pool, RAMBO at fixed sqrt(s))."""
    P = mom[:, 0] + mom[:, 1]
    sq = np.sqrt(np.maximum(P[:, 0] ** 2 - (P[:, 1:] ** 2).sum(1), 0))
    a, q = mom[:, 0, 1:], mom[:, 2, 1:]
    return sq, (a * q).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(q, axis=1)


def measures(vt, vp, b):
    lnr = np.log(np.abs(vp) / np.abs(vt))
    return {"med_abs_ln": float(np.median(np.abs(lnr))), "med_dvb": float(np.median(np.abs(vp - vt) / b)),
            "wrong_sign": float(np.mean(np.sign(vp) != np.sign(vt))), "mse_ln": float(np.mean(lnr ** 2))}


def kind_of(z, t):
    """The truth kind run t's raw_truth scored (common.readers.truth_kind); a tag collected without one: "rebuilt".
    vt is the pool's own V either way; the kind decides what raw_truth and the floored mask mean."""
    return str(z[f"{t}/truth_kind"]) if f"{t}/truth_kind" in z.files else "rebuilt"


def runs_of(z, p, a, k, sfx_map):
    if SMIX:
        if not sfx_map:   # no control of this arm: read() asks with {} (only ftT has the T43 parent control)
            return {}
        return {sd: t for sd, t in smix_runs(a, p, k, sfx_map is PSEEDS).items() if f"{t}/vt" in z.files}
    s = sweep_of(FAM, a, p, k)
    b = best(s)
    if b is None:
        return {}
    return {sd: f"{s}__{b[0]}{x}" for sd, x in sfx_map.items() if f"{s}__{b[0]}{x}/vt" in z.files}


def short_better():
    """The cells whose D774 short reruns replace the searched runs: chosen per cell on validation, never on test
    (coordinator 2026-12-04: choosing on test error biases the number the figure shows): the 3-seed median of each run's
    best val_loss_no_reg (min of its validation curve, the checkpoint-selection metric) of the reruns below that of the
    searched runs (first-8 best and its seed reruns). Curves from data/train_curves_cells.json (train_curves.py fetch);
    a cell missing a curve on either side keeps the searched runs. The choice and both medians in
    data/short_choice.json."""
    have = json.load(open(os.path.join(HERE, "data", "train_curves_cells.json")))
    out, rec = set(), {}
    for key, c in SHORTS.items():
        s, tr = c["sweep"], c["trial"]
        hp = tr.split("_")[1]
        res42 = [f for f in have if f.startswith(f"sweeps/{s}/results/hp{hp}_t")]
        searched = res42[:1] + [f"runs/{s}/{tr}{x}/result.json" for x in ("_reruns43", "_reruns44")]
        rerun = [f"runs/{s}/{tr}{x}/result.json" for x in SSEEDS.values()]
        v = {n: [min(have[f]["val_curve"]) for f in fs if f in have] for n, fs in (("searched", searched), ("rerun", rerun))}
        ok = len(v["searched"]) == 3 and len(v["rerun"]) == 3
        med = {n: float(np.median(x)) if x else None for n, x in v.items()}
        pick = "rerun" if ok and med["rerun"] < med["searched"] else "searched"
        rec[key] = {"val_median": med, "n": {n: len(x) for n, x in v.items()}, "chosen": pick}
        if pick == "rerun":
            out.add(key)
    json.dump({"src": "analysis/loop_transfer_uudd/transfer_read.py short_better", "cells": rec},
              open(os.path.join(HERE, "data", "short_choice.json"), "w"), indent=1)
    return out


def seed_tags(s, b, files):
    """The test-read tags of a cell's seeds 42-44: its D774 short reruns when they beat the searched runs
    (short_better), else the search's first-8 best and its two reruns."""
    base = f"{s}__{b[0]}"
    if not hasattr(seed_tags, "better"):
        seed_tags.better = short_better()
    for m in ((SSEEDS,) if base in seed_tags.better else ()) + (SEEDS,):
        ts = [base + x for x in m.values() if f"{base}{x}/vt" in files]
        if ts:
            return ts
    return []


def seed_stats(vals):
    v = np.array(vals)
    return {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max()), "n": int(v.size)}


def read():
    z = np.load(NPZ)
    spread = json.load(open(os.path.join(ROOT, "analysis", "transfer", "relmeasure_cells.json")))["search_spread"]
    res = {"cells": {}, "comparisons": {}, "src": "analysis/loop_transfer_uudd/transfer_read.py read"}
    for p in PROBES:
        for a in ARMS:
            for k in KS:
                for ctl, sfx in (("", SEEDS), ("_T43", PSEEDS if a == "ftT" else {})):
                    rr = runs_of(z, p, a, k, sfx)
                    if not rr:
                        continue
                    m = {sd: measures(z[f"{t}/vt"], z[f"{t}/vp"], z[f"{t}/born"]) for sd, t in rr.items()}
                    q = {key: seed_stats([m[s][key] for s in m]) for key in m[next(iter(m))]}
                    q["runs"] = rr; q["raw"] = {sd: str(z[f"{t}/raw"]) for sd, t in rr.items()}
                    q["truth_kind"] = {sd: kind_of(z, t) for sd, t in rr.items()}
                    res["cells"][f"{p}/{a}{ctl}/d{k}"] = q
    C = res["cells"]
    # vt is the pool's own V, so the cells do not depend on the truth kind: recorded, not enforced (only matched's
    # floored rows read raw_truth, and assert the kind there)
    res["truth_kinds"] = sorted({x for c in C.values() for x in c["truth_kind"].values()})
    for p in PROBES:
        for k in KS:   # parent-seed factor: arm 3 from T seed 43 over arm 3 from T seed 42, inverted when below 1
            x, y = C.get(f"{p}/ftT_T43/d{k}"), C.get(f"{p}/ftT/d{k}")
            if x and y:
                f = x["med_abs_ln"]["median"] / y["med_abs_ln"]["median"]
                C[f"{p}/parent_seed_factor/d{k}"] = max(f, 1 / f)
        for win, lose in (("ftTL", "ftT"), ("ftT", "scrvb"), ("ftTL", "scrvb"), ("ftT", "scr"), ("ftTL", "scr"),
                          ("scrvb", "scr")):
            per = {}
            for k in KS:
                w, l = C.get(f"{p}/{win}/d{k}"), C.get(f"{p}/{lose}/d{k}")
                if not (w and l):
                    continue
                r = l["med_abs_ln"]["median"] / w["med_abs_ln"]["median"]    # > 1: `win` is better
                own = max(c["med_abs_ln"]["max"] / c["med_abs_ln"]["min"] for c in (w, l))
                band = max(own, spread[f"d{k}"])
                if (win, lose) == ("ftTL", "ftT"):
                    band *= C.get(f"{p}/parent_seed_factor/d{k}", np.nan)
                per[f"d{k}"] = {"ratio": r, "band": band,
                                "verdict": "beyond, for" if r > band else "beyond, against" if 1 / r > band else
                                "within" if np.isfinite(band) else "no band"}
            n_for = sum(v["verdict"] == "beyond, for" for v in per.values())
            res["comparisons"][f"{p}: {win} over {lose}"] = {
                "per_D": per, "D_for": n_for,
                "answer": ("YES" if n_for >= 2 else "NO" if n_for == 0 and len(per) == len(KS) else "between")}
        # saving: D_scratch(L) / D_arm(L), scratch's L(D) interpolated in log-log at each arm's L
        sc = [(10 ** (k / 2), C[f"{p}/scr/d{k}"]["med_abs_ln"]["median"]) for k in KS if f"{p}/scr/d{k}" in C]
        if len(sc) >= 2:
            ld, ll = np.log([d for d, _ in sc]), np.log([l for _, l in sc])
            o = np.argsort(ll)
            for a in ARMS[1:]:
                for k in KS:
                    c = C.get(f"{p}/{a}/d{k}")
                    if c:
                        L = np.log(c["med_abs_ln"]["median"])
                        inside = ll.min() <= L <= ll.max()
                        c["saving_vs_scratch"] = (float(np.exp(np.interp(L, ll[o], ld[o])) / 10 ** (k / 2))
                                                  if inside else None)   # outside scratch's range: not extrapolated
    json.dump(res, open(OUT, "w"), indent=1)
    for key, v in res["comparisons"].items():
        print(f"{key}: {v['answer']} ({v['D_for']} of {len(v['per_D'])} D beyond the band in its favour)")


def answer(R, STY):
    """The study's answer: median |ln| on the test events against D_train, the four networks, one panel per target;
    the 3-seed median with bars from the smallest to the largest seed; an unread cell is a gap, never bridged."""
    import matplotlib.pyplot as plt
    import plot_style as ps
    fig, axs = ps.figure(1, 3, sharex=True)   # one column of three: three across overruns the page width
    for ax, p in zip(np.ravel(axs), PROBES):
        for a in ARMS:
            c = [R.get(f"{p}/{a}/d{k}", {}).get("med_abs_ln") for k in KS]
            d = np.array([10 ** (k / 2) for k in KS])
            m = np.array([x["median"] if x else np.nan for x in c])
            lo = m - np.array([x["min"] if x else np.nan for x in c])
            hi = np.array([x["max"] if x else np.nan for x in c]) - m
            ax.errorbar(d, m, yerr=[lo, hi], capsize=2, label=SHORT[a], **STY[a])
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"training events $D_{\rm train}$"); ax.set_ylabel(YLAB)
        ps.process_label(ax, LAB[p])
    ps.layout(fig); ps.apply_headroom(fig)
    ps.legend(np.ravel(axs)[0], "lower left")   # the u u~ -> d d~ panel's lower left is free of points
    ps.make_room(np.ravel(axs)[0])
    ps.save(fig, os.path.join(FIG, "ltr_answer")); plt.close(fig)


def plot():
    import matplotlib.pyplot as plt
    import plot_style as ps
    R = json.load(open(OUT))["cells"]
    FD = json.load(open(FIGD))
    STY = {"scr": dict(color=ps.C.blue, marker="o"), "scrvb": dict(color=ps.C.orange, marker="s"),
           "ftT": dict(color=ps.C.green, marker="^"), "ftTL": dict(color=ps.C.vermillion, marker="D"),
           "ftTvb": dict(color=ps.C.sky, marker="v"), "ftTLvb": dict(color=ps.C.purple, marker="P")}
    os.makedirs(FIG, exist_ok=True)
    answer(R, STY)
    for p in PROBES:
        # L(D): the 3-seed median, bars from the smallest to the largest seed
        fig, axs = ps.figure(2)
        for ax, key, yl in ((axs[0], "med_abs_ln", YLAB), (axs[1], "med_dvb", DVB)):
            for a in ARMS:
                if not any(f"{p}/{a}/d{k}" in R for k in KS):
                    continue
                nan = {"median": np.nan, "min": np.nan, "max": np.nan}   # a cell not read yet: a gap, never bridged
                c = [R[f"{p}/{a}/d{k}"][key] if f"{p}/{a}/d{k}" in R else nan for k in KS]
                m = np.array([x["median"] for x in c])
                ax.errorbar([10 ** (k / 2) for k in KS], m, yerr=[m - [x["min"] for x in c], [x["max"] for x in c] - m],
                            capsize=2, label=NAME[a], **STY[a])
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlabel(r"training events $D_{\rm train}$"); ax.set_ylabel(yl)
        ps.process_label(axs[0], LAB[p]); ps.legend(axs[1], "upper right")
        ps.save(fig, os.path.join(FIG, f"ltr_curve_{p}")); plt.close(fig)
        # Delta histograms, true against predicted sqrt(s) and cos(theta*), per-region errors (binned in FIGD)
        for k in (4, 8):
            F = FD.get(f"{p}/d{k}")
            if not F:
                continue
            fig, ax = ps.figure(1)
            for a, h in F["delta"].items():
                ax.stairs(h, F["delta_edges"], label=NAME[a], color=STY[a]["color"])
            ax.set_yscale("log"); ax.set_xlabel(r"$\ln(|V_{\rm pred}|/|V_{\rm true}|)$"); ax.set_ylabel("events")
            ps.process_label(ax, LAB[p]); ps.legend(ax, "upper left")
            ps.save(fig, os.path.join(FIG, f"ltr_delta_{p}_d{k}")); plt.close(fig)
            fig, axs = ps.figure(2)
            for ax, (j, xl) in zip(axs, (("sqrt_s", r"$\sqrt{\hat s}$ [GeV]"), ("cos", r"$\cos\theta^*$"))):
                ps.true_pred_hist(ax, [dict(label=NAME[a], edges=F[j]["edges"], style=dict(color=STY[a]["color"]),
                                            pred=h["pred"], truth=h["truth"]) for a, h in F[j]["arms"].items()],
                                  xlabel=xl)
                ax.set_ylabel(r"$\sum|V|$ per bin")
            ps.process_label(axs[0], LAB[p]); ps.legend(axs[1], "upper left")
            ps.save(fig, os.path.join(FIG, f"ltr_kin_{p}_d{k}")); plt.close(fig)
            fig, ax = ps.figure(1)
            for a, (x, y) in F["region"].items():
                ax.plot(x, y, label=NAME[a], **STY[a])
            ax.set_yscale("log"); ax.set_xlabel(r"$\sqrt{\hat s}$ [GeV], quartile centres"); ax.set_ylabel(YLAB)
            ps.process_label(ax, LAB[p]); ps.legend(ax, "upper left")
            ps.save(fig, os.path.join(FIG, f"ltr_region_{p}_d{k}")); plt.close(fig)
            if "beta" not in F:
                continue
            fig, ax = ps.figure(1)
            for a, (x, y) in F["beta"].items():
                ax.plot(x, y, label=NAME[a], **STY[a])
            ax.set_yscale("log"); ax.set_xlabel(r"$\log_{10}\beta$, $\beta=\sqrt{1-4m_t^2/\hat s}$")
            ax.set_ylabel(YLAB); ps.process_label(ax, LAB[p]); ps.legend(ax, "upper left")
            ps.save(fig, os.path.join(FIG, f"ltr_beta_{p}_d{k}")); plt.close(fig)


def summarize():
    """data/transfer_figs.json: the binned per-event quantities the Delta, kinematic and per-region figures draw, at
    the smallest and largest D, seed 42 (the per-event npz is a local, untracked collect output; this file is committed)."""
    z = np.load(NPZ)
    R = json.load(open(OUT))["cells"]
    out = {"src": "analysis/loop_transfer_uudd/transfer_read.py summarize"}
    for p in PROBES:
        for k in (4, 8):
            runs = {a: R[f"{p}/{a}/d{k}"]["runs"]["42"] for a in ARMS if "42" in R.get(f"{p}/{a}/d{k}", {}).get("runs", {})}
            if not runs:
                continue
            d = {a: np.log(np.abs(z[f"{t}/vp"]) / np.abs(z[f"{t}/vt"])) for a, t in runs.items()}
            lo, hi = min(v.min() for v in d.values()), max(v.max() for v in d.values())
            de = np.linspace(lo, hi, 61)
            F = {"runs": runs, "delta_edges": de.tolist(), "delta": {a: np.histogram(v, de)[0].tolist() for a, v in d.items()}}
            sq0 = kin(z[f"{next(iter(runs.values()))}/mom"])[0]
            for j, key, e in ((0, "sqrt_s", np.linspace(sq0.min(), sq0.max(), 31)), (1, "cos", np.linspace(-1, 1, 31))):
                F[key] = {"edges": e.tolist(), "arms": {}}
                for a, t in runs.items():
                    x = kin(z[f"{t}/mom"])[j]
                    F[key]["arms"][a] = {"pred": np.histogram(x, e, weights=np.abs(z[f"{t}/vp"]))[0].tolist(),
                                         "truth": np.histogram(x, e, weights=np.abs(z[f"{t}/vt"]))[0].tolist()}
            F["region"] = {}
            for a, t in runs.items():   # median |ln| in the four sqrt(s) quartiles
                sq = kin(z[f"{t}/mom"])[0]; ad = np.abs(d[a]); e = np.quantile(sq, np.linspace(0, 1, 5))
                i = np.clip(np.digitize(sq, e[1:-1]), 0, 3)
                F["region"][a] = [(0.5 * (e[1:] + e[:-1])).tolist(), [float(np.median(ad[i == n])) for n in range(4)]]
            if p == "gg_ttbar_nlo":   # near threshold: per decade of beta = sqrt(1 - 4 m_t^2 / s_hat), m_t 172.5
                F["beta"] = {}
                for a, t in runs.items():
                    lb = np.log10(np.sqrt(np.maximum(1 - 4 * 172.5 ** 2 / kin(z[f"{t}/mom"])[0] ** 2, 1e-30)))
                    e = np.arange(np.floor(lb.min()), 0.01, 1.0); e[-1] = max(e[-1], lb.max())
                    i = np.clip(np.digitize(lb, e[1:-1]), 0, len(e) - 2)
                    ok = [n for n in range(len(e) - 1) if np.any(i == n)]
                    F["beta"][a] = [[0.5 * (e[n] + e[n + 1]) for n in ok], [float(np.median(np.abs(d[a])[i == n])) for n in ok]]
            out[f"{p}/d{k}"] = F
    json.dump(out, open(FIGD, "w"))


# zero shot (Joaquin 2026-12-03 'could you plot the zero shoot performance as a horizontal line of each pretrained
# model?'): tools/zero_shot_parent.py --split test --eval-subsample 5000 (the whole 5000-event test pool of each
# one-loop target, the events the curves' preds_test.npz hold) --signed-magnitude on Jean Zay, one save dir
# per parent under $SCRATCH (scripts/job_zero_shot_parent.sh, ZS_SAVE); the parent's prediction under its pooled
# standardization (parent_shared), no fine-tuning step
ZS = {"ftT": "ltu_zs_shstd_T", "ftTL": {"uubar_ddbar_qcdborn_nlo": "ltu_zs_shstd_TL1", "uubar_ZZ_nlo": "ltu_zs_shstd_TL2",
                                        "gg_ttbar_nlo": "ltu_zs_shstd_TL3"}}
ZSJ = os.path.join(HERE, "data", "transfer_zeroshot.json")
ZSHORT = {"ftT": "tree-level, zero shot", "ftTL": "tree + one-loop, zero shot"}


def zeroshot():
    """data/transfer_zeroshot.json: med|ln(|V_pred|/|V_true|)| = median |q - t| of each parent on each target's 5000
    test events (the whole test pool, the events of the curves' preds_test.npz), q and t as zero_shot_parent.py saves
    them (ln of |target| times its factor F, which cancels in q - t). The saved t is clipped at the abslog floor on
    ~1% of events, where the raw truth is not in the file (F is not saved), so the median is bracketed exactly: those
    events' errors set to 0 and to infinity; the line is drawn at the upper end, the bracket's ratio is asserted < 1.05."""
    from common.readers import site_python
    script = ("import json, os, sys, numpy as np\n"
              "out = {}\n"
              "for a in sys.argv[1:]:\n"
              "    d, p = a.split(':')\n"
              "    f = os.path.join(os.environ['SCRATCH'], d, p + '.npz')\n"
              "    if not os.path.exists(f):\n"
              "        out[a] = None; continue\n"
              "    z = np.load(f)\n"
              "    e = np.abs(z['q'] - z['t']); fl = z['at_floor'].astype(bool)\n"
              "    out[a] = {'med_abs_ln_lo': float(np.median(np.where(fl, 0.0, e))),\n"
              "              'med_abs_ln': float(np.median(np.where(fl, np.inf, e))), 'n': int(len(e)),\n"
              "              'frac_at_floor': float(np.mean(fl))}\n"
              "print('LTRZS ' + json.dumps(out))\n")
    args = [f"{ZS['ftT']}:{p}" for p in PROBES] + [f"{ZS['ftTL'][p]}:{p}" for p in PROBES]
    r = site_python(script, args, "LTRZS", site="jeanzay")
    for k, v in r.items():
        assert v is None or v["med_abs_ln"] < 1.05 * v["med_abs_ln_lo"], f"zeroshot: {k}: the floor moves the median ({v})"
    out = {"src": "analysis/loop_transfer_uudd/transfer_read.py zeroshot", "split": "test", "cells": {}}
    for p in PROBES:
        out["cells"][p] = {"ftT": r[f"{ZS['ftT']}:{p}"], "ftTL": r[f"{ZS['ftTL'][p]}:{p}"]}
    json.dump(out, open(ZSJ, "w"), indent=1)
    print(json.dumps(out["cells"], indent=1))

def sofar():
    """The results so far (Joaquin 2026-12-03 'can you show the results we have for now?'), one figure per target
    (Joaquin 2026-12-03 'can you just send the new runs? those plots you sent are unreadable'): median |ln| on the test
    events against D_train for scratch on R and the two fine-tunes, the median over seeds 42-44 (each search's
    first-8 best and its two reruns) with their min-max band, the D746
    rerun only (shared standardization, parent_shared; data/transfer_read_shstd.npz); an unread cell is a gap; each
    parent's zero shot (data/transfer_zeroshot.json, zeroshot()) a dashed horizontal line in its fine-tune's colour. Numbers
    in data/transfer_sofar.json, the first run's (per-process standardization; data/transfer_read.npz) beside them.
    Training steps differ by cell (each cell's own, recorded as "steps"): the rerun's D_train 10^3.5 and 10^4 cells are
    the 16000-step searches (sweep_of), drawn on a dotted segment with their own legend key; a cell whose 16000-step
    search has no test read yet shows its 8000-step search instead, on a dashed segment with its own key (cell_sweeps)."""
    import matplotlib.pyplot as plt
    import plot_style as ps
    STY = {"scr": dict(color=ps.C.blue, marker="o"), "scrvb": dict(color=ps.C.orange, marker="s"),
           "ftT": dict(color=ps.C.green, marker="^"), "ftTL": dict(color=ps.C.vermillion, marker="D"),
           "ftTvb": dict(color=ps.C.sky, marker="v"), "ftTLvb": dict(color=ps.C.purple, marker="P")}
    runs = {"new": ("ltumk_shstd_", "transfer_read_shstd.npz"), "old": ("ltumk_slim_", "transfer_read.npz")}
    # `sofar vb`: the V/B arms beside the R arms (Joaquin 2026-12-04 'Can you send the results that are there already
    # for V/B??'), its own figure: ltr_sofar_<target> stays the standardization comparison already sent
    BASE = "ltr_vb_sofar" if sys.argv[2:3] == ["vb"] else "ltr_sofar"
    # --from <commit>: redraw the points of transfer_sofar.json at <commit> (a style change that must not move a point,
    # Joaquin 2026-12-04 'why would that make the points change???'), into <BASE>_<--as name>; the json is not rewritten
    FROM = None
    if "--from" in sys.argv:
        import subprocess
        FROM = json.loads(subprocess.run(["git", "show", sys.argv[sys.argv.index("--from") + 1]
                                          + ":analysis/loop_transfer_uudd/data/transfer_sofar.json"], cwd=ROOT,
                                         capture_output=True, text=True, check=True).stdout)["cells"]
        BASE += "_" + sys.argv[sys.argv.index("--as") + 1]
    out = {"src": "analysis/loop_transfer_uudd/transfer_read.py sofar", "seeds": [42, 43, 44], "cells": {}}
    # shared standardization only (Joaquin 2026-12-03 'can you just send the new runs? those
    # plots you sent are unreadable'); the per-process-standardization cells stay in the json only
    d = np.array([10 ** (k / 2) for k in KS])
    os.makedirs(FIG, exist_ok=True)
    # one figure, one panel per target in one column (figure-style: three panels never 3 or 4 across, and a legend in
    # a spare cell is refused, Joaquin 2026-11-30, plot_style.layout_record); the legend in one panel in two columns of
    # the compact names, so the y range stays near the data
    fig, panels = ps.figure(1, 3)
    any_part = any16 = any8 = any_short = False
    part_marker = "o"
    for p, ax in zip(PROBES, panels):
        for a in STY:
            for which, (fam, f) in runs.items():
                z = np.load(os.path.join(HERE, "data", f))
                m, lo, hi, n, steps, short = [], [], [], [], [], []
                for k in KS:
                    for s in cell_sweeps(fam, a, p, k):   # the 16000-step search once it has a read, else the 8000-step one
                        b = best(s)
                        # seeds 42-44: the search's first-8 best and its two reruns; only those with a test read count
                        ts = seed_tags(s, b, set(z.files)) if b else []   # D774 short reruns replace a poorly trained cell
                        if ts:
                            break
                    steps.append(steps_of(s))
                    vs = [measures(z[f"{t}/vt"], z[f"{t}/vp"], z[f"{t}/born"])["med_abs_ln"] for t in ts]
                    st = seed_stats(vs) if vs else None
                    if FROM is not None:   # --from <commit>: the points exactly as that commit's json has them
                        st = (FROM.get(f"{p}/{a}/d{k}/{which}") or {}).get("med_abs_ln")
                    m.append(st["median"] if st else np.nan)
                    lo.append(st["min"] if st else np.nan); hi.append(st["max"] if st else np.nan)
                    n.append(st["n"] if st else 0)
                    short.append(bool(ts) and "_rerunshort_" in ts[0])
                    out["cells"][f"{p}/{a}/d{k}/{which}"] = {"runs": ts, "med_abs_ln": st, "steps": steps[-1]}
                    if ts and "_rerunshort_" in ts[0]:   # the searched runs it replaces, beside it (D774's comparison)
                        sr = seed_tags(s, b, {f for f in z.files if "_rerunshort_" not in f})
                        out["cells"][f"{p}/{a}/d{k}/{which}"].update(steps=SHORTS[f"{s}__{b[0]}"]["n"], searched={
                            "runs": sr, "steps": steps[-1], "med_abs_ln": seed_stats(
                                [measures(z[f"{t}/vt"], z[f"{t}/vp"], z[f"{t}/born"])["med_abs_ln"] for t in sr]) if sr else None})
                if which == "new" and any(n):   # an arm with no cell read yet stays out of the legend
                    full = [i for i, c in enumerate(n) if c >= 3]
                    part = [i for i, c in enumerate(n) if 0 < c < 3]
                    m = np.array(m)
                    # one solid line per arm, training length not marked (Joaquin 2026-12-04 "I dont care about the different
                    # lenghts, don't clutter the figure"); a small x offset per arm keeps the points apart (cold read: crowded at 10^2)
                    dx = d * 10 ** (0.025 * (list(STY).index(a) - 2.5))
                    ax.plot(dx, m, ls="-", label=TINY[a], markevery=full, **STY[a])
                    # a cell with fewer than 3 seeds read: hollow marker (no face: a filled point of another arm under it stays visible)
                    ax.plot(dx[part], m[part], ls="none", mfc="none", mew=1.0, ms=1.4 * plt.rcParams["lines.markersize"], zorder=10, **STY[a])
                    if part and not any_part:
                        part_marker = STY[a]["marker"]   # the key shows the shape the open markers have
                    any_part = any_part or bool(part)
                    ax.fill_between(dx, lo, hi, color=STY[a]["color"], alpha=0.1, lw=0)
        zs = json.load(open(ZSJ))["cells"].get(p, {}) if os.path.exists(ZSJ) else {}
        for a in ():   # zero-shot lines removed (Joaquin 2026-12-03 "Remove the zero shot line"); numbers stay in the json: one number per target, drawn across D_train
            if (zs.get(a) or {}).get("med_abs_ln") is not None:
                # a plotted segment, not axhline, so the y range takes it in
                ax.plot(d[[0, -1]], [zs[a]["med_abs_ln"]] * 2, color=STY[a]["color"], ls="--", label=ZSHORT[a])
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"training events $D_{\rm train}$"); ax.set_ylabel(YLAB)
        ps.process_label(ax, LAB[p])
    ax = panels[0]   # the open-marker key, once (an empty line: no effect on the limits)
    if any_part:   # legend key for the open markers
        ax.plot([], [], ls="none", marker=part_marker, mfc="none", color="grey", label=r"$n_{\rm seed}<3$")
    hl = {}
    for a_ in panels:
        for h, l in zip(*a_.get_legend_handles_labels()):
            hl.setdefault(l, h)
    ps.layout(fig); ps.apply_headroom(fig)   # legend_free needs the final plot box
    ps.legend_free(panels[0], handles=list(hl.values()), labels=list(hl), ncol=2)
    ps.save(fig, os.path.join(FIG, BASE)); plt.close(fig)
    if FROM is None:
        json.dump(out, open(os.path.join(HERE, "data", "transfer_sofar.json"), "w"), indent=1)
    if "--against" in sys.argv:
        print("\n".join(sofar_changes(sys.argv[sys.argv.index("--against") + 1], out["cells"])))


def sofar_changes(commit, new):
    """Changed points (Joaquin 2026-12-04: 'the scratch V/B is lower in the new one with no explanation'): every
    plotted cell (shared standardization) whose 3-seed median or seed count differs from transfer_sofar.json at
    `commit`, its old and new values and why: a D774 rerun chosen (or dropped) on validation loss, a 16000-step run
    replacing an 8000-step one, new seeds read, or the same runs re-read."""
    import subprocess
    old = json.loads(subprocess.run(["git", "show", f"{commit}:analysis/loop_transfer_uudd/data/transfer_sofar.json"],
                                    cwd=ROOT, capture_output=True, text=True, check=True).stdout)["cells"]
    rows = []
    for key in sorted(new):
        if not key.endswith("/new"):
            continue
        a, b = (old.get(key) or {}), new[key]
        qa, qb = a.get("med_abs_ln"), b.get("med_abs_ln")
        if qb is None or (qa and qa["n"] == qb["n"] and abs(qa["median"] - qb["median"]) <= 1e-12 * qb["median"]):
            continue
        ra, rb = a.get("runs") or [], b.get("runs") or []
        sa, sb = any("_rerunshort_" in r for r in ra), any("_rerunshort_" in r for r in rb)
        why = []
        if sb and not sa:
            why.append("D774 rerun chosen on validation loss")
        if sa and not sb:
            why.append("searched run chosen back on validation loss")
        if b.get("steps") == 16000 and a.get("steps") not in (None, 16000) and not sb:
            why.append("16000-step run replaces the 8000-step one")
        if not why and qa and qb["n"] != qa["n"]:
            why.append(f"new seeds read ({qa['n']} -> {qb['n']})")
        if not why:
            why.append("not plotted before" if not qa else "same runs re-read" if set(ra) == set(rb) else "other runs")
        p, arm, d, _ = key.split("/")
        olds = f"{qa['median']:.3g} ({qa['n']} seeds, {a.get('steps')} steps)" if qa else "none"
        rows.append(f"{p} {arm} D_train 10^{int(d[1:]) / 2:g}: {olds} -> {qb['median']:.3g} ({qb['n']} seeds, "
                    f"{b.get('steps')} steps): {'; '.join(why)}")
    return rows or [f"no plotted point differs from {commit}"]

# step 21 (design passed 2026-12-03 16:59): why the D746 rerun is worse; per cell the first run's best trial
RG_CELLS = (("uubar_ZZ_nlo", "scr", 6, "trial_0128"), ("uubar_ZZ_nlo", "ftT", 6, "trial_0057"),
            ("gg_ttbar_nlo", "ftT", 8, "trial_0016"))
RG_RETRY = {("ftT", "uubar_ZZ_nlo", "rgB_s42"): "rgB_s42r", ("ftT", "gg_ttbar_nlo", "rgA_s42"): "rgA_s42r"}   # node losses
RG_LAB = {"old": "per-process std.", "new": "shared std.", "A": "shared std., lr and\nbatch of per-process",
          "B": "shared std., lr, batch,\n$\\lambda_{\\rm Muon}$, $\\eta_{\\min}$ of per-process"}


def _gpu(tag):
    """The GPU model a run trained on: a search trial's from its driver result, a rerun's from its RUN_SUMMARY in the
    run registry."""
    import re, sqlite3, subprocess
    sweep, trial = tag.split("__")
    if "_rerun" not in trial:
        r = [json.load(open(f)) for f in glob.glob(os.path.join(ROOT, "sweeps_local", sweep, "results", "*.json"))]
        return next((x.get("gpu") for x in r if os.path.basename(x["run_dir"].rstrip("/")) == trial), None)
    db = sqlite3.connect(os.path.expanduser("~/.local/share/ccorch/runs.db"))
    for (sm,) in db.execute("select summary from runs where state='COMPLETED' and summary like ?",
                            (f'%{sweep}/{trial}"%',)):
        m = re.search(r'"gpu": "([^"]+)"', sm)
        if m:
            return m.group(1)
    # a run whose summary the registry never stored: its log, found by the rerun's arguments in its note or launch
    for (rid,) in db.execute("select id from runs where state='COMPLETED' and summary is null and job like "
                             "'%rerun_trial%' and item='loop_transfer_uudd'"):
        log = subprocess.run(["site", "logs", rid, "-n", "100000"], capture_output=True, text=True).stdout
        if f"{sweep}/{trial}\"" in log:
            m = re.search(r'"gpu": "([^"]+)"', log)
            return m.group(1) if m else None
    return None


def regress():
    """Step 21's read: per cell med|ln| on the test events of old (first run), new (D746 rerun), A (rerun setup at the
    old trial's lr and batch), B (A with the old trial's muon weight decay and eta_min), seeds 42-44, the GPU of each
    run; each step's share of ln(new/old), 0 inside its band (larger 3-seed max/min of the two arms). One strip figure
    per cell (tools/plot.py), numbers in data/step21_regress.json."""
    import subprocess
    zo, zn = np.load(NPZ), np.load(os.path.join(HERE, "data", "transfer_read_shstd.npz"))
    out = {"src": "analysis/loop_transfer_uudd/transfer_read.py regress", "cells": {}}
    for p, a, k, trial in RG_CELLS:
        so, sn = f"ltumk_slim_{a}_{p}_d{k}", f"ltumk_shstd_{a}_{p}_d{k}"
        assert best(so)[0] == trial, (so, best(so))
        tn = best(sn)[0]
        tags = {"old": [(zo, f"{so}__{trial}{x}") for x in SEEDS.values()],
                "new": [(zn, f"{sn}__{tn}{x}") for x in SEEDS.values()]}
        for v in "AB":
            tags[v] = [(zo, f"{so}__{trial}_rerun{RG_RETRY.get((a, p, f'rg{v}_s{sd}'), f'rg{v}_s{sd}')}")
                       for sd in SEEDS]
        arm = {}
        for v, ts in tags.items():
            vals = {t: measures(z[f"{t}/vt"], z[f"{t}/vp"], z[f"{t}/born"])["med_abs_ln"] for z, t in ts
                    if f"{t}/vt" in z.files}
            arm[v] = {"runs": {t: {"med_abs_ln": x, "gpu": _gpu(t)} for t, x in vals.items()},
                      "med_abs_ln": seed_stats(list(vals.values())) if vals else None}
        med = {v: arm[v]["med_abs_ln"]["median"] for v in arm if arm[v]["med_abs_ln"]}
        steps = {}
        if len(med) == 4:
            tot = np.log(med["new"] / med["old"])
            for x, y in (("new", "A"), ("A", "B"), ("B", "old")):
                band = max(arm[v]["med_abs_ln"]["max"] / arm[v]["med_abs_ln"]["min"] for v in (x, y))
                r = med[x] / med[y]
                beyond = max(r, 1 / r) > band
                steps[f"{x}->{y}"] = {"ratio": r, "band": band, "beyond": bool(beyond),
                                      "share": float(np.log(r) / tot) if beyond else 0.0}
        out["cells"][f"{p}/{a}/d{k}"] = {"arms": arm, "steps": steps}
        recs = [{"arm": v, "y": x["med_abs_ln"]} for v in ("old", "new", "A", "B") for x in arm[v]["runs"].values()]
        col = {"old": "blue", "new": "vermillion", "A": "green", "B": "orange"}
        spec = {"kind": "strip", "out": os.path.join(FIG, f"ltr_regress_{p}_{a}_d{k}"), "records": recs,
                "arms": {v: {"label": RG_LAB[v], "color": col[v], "marker": "o"} for v in ("old", "new", "A", "B")},
                "ylabel": YLAB, "yscale": "log", "process": LAB[p], "legend": "upper left",
                "process_loc": "lower right", "ylim": [min(r["y"] for r in recs) / 8, None]}   # room under the points for the label
        sp = os.path.join(HERE, "data", f"step21_{p}_{a}_d{k}.spec.json")
        json.dump(spec, open(sp, "w"), indent=1)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), sp], check=True)
    json.dump(out, open(os.path.join(HERE, "data", "step21_regress.json"), "w"), indent=1)
    for c, v in out["cells"].items():
        print(c, {a: (x["med_abs_ln"] or {}).get("median") for a, x in v["arms"].items()},
              {s: (round(x["ratio"], 2), round(x["band"], 2), round(x["share"], 2)) for s, x in v["steps"].items()})
        print("  gpus", {a: sorted({r["gpu"] for r in x["runs"].values()}, key=str) for a, x in v["arms"].items()})


def lrsearch():
    """The learning-rate searches (Joaquin 2026-12-04 'Can you also please send me the figured for the lr
    optimization ...'; redrawn after 'The lr plots are mot readable with every D in the same plot' and, of one figure per
    D_train with every arm, 'That is completely unreadable'): one figure per target and arm, one panel per D_train,
    each panel the search's first 8 trials' validation loss (the driver's val_loss: val_loss_no_reg at the best
    checkpoint, the HPO objective) against its lr, the selected trial (best()) a star. At D_train 10^3.5, 10^4 the
    16000-step search once its first 8 trials have ended (finished()), else the 8000-step one, said in the panel
    (Joaquin 2026-12-04 'Until we have the 16k results use the 8k ones'); a search still running is drawn without a
    star, with its count of ended trials. One tools/plot.py spec per figure (data/lr_specs/), figures
    figs_lr/ltr_lr_<family>_<arm>_<target>."""
    import subprocess
    col = {"scr": "blue", "scrvb": "orange", "ftT": "green", "ftTL": "vermillion", "ftTvb": "sky", "ftTLvb": "purple"}
    fams = [("shstd", "ltumk_shstd_", a, SHORT[a]) for a in ARMS] + \
           [("maitre", "ltumk_maitre_", a, "Maitre: " + SHORT[a]) for a in ("scr", "ftT", "ftTL")]   # D761
    os.makedirs(os.path.join(HERE, "data", "lr_specs"), exist_ok=True)
    made = []
    cf = os.path.join(HERE, "data", "train_curves_cells.json")
    cur = json.load(open(cf)) if os.path.exists(cf) else {}
    for fn, fam, a, lab in fams:
        for p in PROBES:
            recs, panels, notes = [], [], []
            for k in KS:
                st = [(s, *finished(s)) for s in cell_sweeps(fam, a, p, k)]
                for s, ok, why in st:
                    if why and why != "no search state":
                        print(f"{s}: {why}")   # failed or lost trials, and searches still running, listed apart
                used = next((s for s, ok, _ in st if ok), None)
                done = used is not None
                if not done:
                    used = next((s for s, _, why in st if why != "no search state"), None)
                f8 = [t for t in json.load(open(os.path.join(ROOT, "sweeps_local", used, "driver_state.json")))["trials"].values()
                      if int(t["idx"]) < 8] if used else []
                tr = [t for t in f8 if t.get("val_loss") is not None and np.isfinite(t["val_loss"])]
                if not tr:
                    continue
                bad = [t for t in f8 if t.get("status") in ("failed", "lost")]
                if bad:
                    notes.append(f"D_train 10^{k / 2:g}: " + ", ".join(f"lr {float(t['hp']['training.lr']):.3g} {t['status']}"
                                                                     for t in bad) + " (no validation loss, not drawn)")
                i = len(panels)
                extra = ([r"$N_{\rm steps}=8000$"] if k >= 7 and steps_of(used) == 8000 and fn == "shstd" else []) + \
                        ([] if done else [f"{sum(t.get('status') in ('observed', 'failed', 'lost') for t in f8)} of 8 trials"])
                xs = [float(t["hp"]["training.lr"]) for t in tr]
                # the sparsest 1-2-5 tick set with two ticks in the panel's range (labels must not touch), else one tick
                sets = [[m * 10.0 ** e for e in range(-5, 0) for m in ms if min(xs) / 1.1 <= m * 10.0 ** e <= max(xs) * 1.1]
                        for ms in ((1,), (1, 3), (1, 2, 5), (1, 2, 3, 5))]
                ticks = next((t for t in sets if len(t) >= 2), sets[-1][:1] or [float(f"{np.sqrt(min(xs) * max(xs)):.1g}")])
                panels.append({"label": f"$D_{{\\rm train}}=10^{{{k / 2:g}}}$" + "".join("\n" + e for e in extra),
                               "xticks": ticks})
                recs += [{"panel": i, "arm": "t", "x": float(t["hp"]["training.lr"]), "y": float(t["val_loss"])} for t in tr]
                b = best(used) if done else None   # a running search has no selected trial yet
                recs += [{"panel": i, "arm": "sel", "x": float(t["hp"]["training.lr"]), "y": float(t["val_loss"])}
                         for t in tr if b and b[0].split("_r")[0] == f"trial_{int(t['hp_idx']):04d}"]   # a retried best is trial_N_r1
                # D774: the cell's short reruns (seeds 42-44 at the law's lr), each at its lowest validation loss, from
                # train_curves.py's collected result files
                c = SHORTS.get(f"{used}__{b[0]}") if b else None
                for sd, x in (SSEEDS.items() if c else ()):
                    v = cur.get(f"runs/{used}/{b[0]}{x}/result.json", {}).get("val_curve")
                    if v and np.isfinite(np.asarray(v, float)).any():
                        recs.append({"panel": i, "arm": "short", "x": float(c["lr_law"]), "y": float(np.nanmin(np.asarray(v, float)))})
            if not recs:
                continue
            arms = {"t": {"label": lab, "color": col[a], "marker": "o", "line": "", "open": fn == "maitre"},
                    "sel": {"label": "selected trial", "color": "black", "marker": "*", "line": "", "ms": 13, "key": True}}
            if any(r["arm"] == "short" for r in recs):
                arms["short"] = {"label": r"$\eta_{\rm law}$, $N_{\rm steps}=1.05\,N_{\rm min}$", "color": "black",
                                 "marker": "x", "line": "", "key": True}
            base = f"ltr_lr_{fn}_{a}_{p}"
            ys = [r["y"] for r in recs]
            sp = max(ys) - min(ys) or 1.0
            # figure-style grid rule (a canvas is 1x1, 1x2 or 2x2): the first four D_train in a 2x2 (<base>), a fifth
            # in its own 1x1 (<base>_e), each with its legend; one y range for both so they read together
            for sfx, idx in (("", range(min(4, len(panels)))), ("_e", range(4, len(panels)))):
                if not idx:
                    continue
                ren = {o: n for n, o in enumerate(idx)}
                spec = {"kind": "panels", "out": os.path.join(HERE, "figs_lr", base + sfx),
                        "records": [dict(r, panel=ren[r["panel"]]) for r in recs if r["panel"] in ren], "arms": arms,
                        "panels": [panels[o] for o in idx], "ncols": 2, "panel_loc": "lower right",
                        "process": LAB[p], "process_loc": "lower left",
                        "legend": "upper left", "ylim": [min(ys) - 0.45 * sp, max(ys) + 0.55 * sp], "room": True,
                        "xlabel": r"learning rate $\eta$", "xscale": "log",
                        "ylabel": r"$\langle(\mu-y)^2/2\sigma^2+\ln\sigma\rangle_{\rm val}$"}
                sf = os.path.join(HERE, "data", "lr_specs", base + sfx + ".json")
                json.dump(spec, open(sf, "w"), indent=0)
                subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), sf], check=True)
                made.append(spec["out"])
            if notes:
                print(base + " NOTE " + "; ".join(notes))
    print("\n".join(made))


def lrflat():
    """Joaquin 2026-12-04 'seems like the searches are not wide enough, that might also be why the one loop searches
    also looked flat': per finished search (every cell lrsearch draws: shstd arms and Maitre, its first 8 trials), the
    landscape in val_loss_no_reg at the best checkpoint against lr. flat: worst - best <= the cell's seed spread
    (max - min of the selected trial's val_loss at seeds 42, 43, 44: the search's own run and its _reruns43/_reruns44
    minima of val_curve, train_curves_cells.json); None when the reruns are not collected. bracketed: a worse trial at a
    lower and at a higher lr than the best (a first-8 trial without a finite validation loss, failed, lost or diverged,
    counts as worse on its side and is listed in `unfinished`); bracketed_beyond_spread: on each side a trial worse by
    more than the spread. pos: the best lr's place in the first 8 trials' window in ln lr (0 low edge, 1 high edge;
    edge_trials.window, pos). Writes data/lr_flatness.json; prints the counts."""
    from edge_trials import window, pos
    cur = json.load(open(os.path.join(HERE, "data", "train_curves_cells.json")))
    fams = [("shstd", "ltumk_shstd_", a) for a in ARMS] + [("maitre", "ltumk_maitre_", a) for a in ("scr", "ftT", "ftTL")]
    out = []
    for fn, fam, a in fams:
        for p in PROBES:
            for k in KS:
                s = next((s for s in cell_sweeps(fam, a, p, k) if finished(s)[0]), None)
                if s is None:
                    continue
                f8 = [t for t in json.load(open(os.path.join(ROOT, "sweeps_local", s, "driver_state.json")))["trials"].values()
                      if int(t["idx"]) < 8]
                tr = [t for t in f8 if t.get("val_loss") is not None and np.isfinite(t["val_loss"])]
                nf = [t for t in f8 if t not in tr]
                b = best(s)
                if len(tr) < 2 or not b:
                    continue
                lr = np.array([float(t["hp"]["training.lr"]) for t in tr]); v = np.array([float(t["val_loss"]) for t in tr])
                i = int(np.argmin(v)); vb = v[i]
                seeds = [float(b[1])]
                for x in ("_reruns43", "_reruns44"):
                    c = cur.get(f"runs/{s}/{b[0]}{x}/result.json", {}).get("val_curve")
                    if c is not None and np.isfinite(np.asarray(c, float)).any():
                        seeds.append(float(np.nanmin(np.asarray(c, float))))
                spread = max(seeds) - min(seeds) if len(seeds) == 3 else None
                lo_, hi_ = lr < lr[i], lr > lr[i]
                lr_nf = np.array([float(t["hp"]["training.lr"]) for t in nf])   # no finite loss: worse on its side
                gap = spread if spread is not None else 0.0
                w = window(s)
                out.append({"family": fn, "arm": a, "target": p, "k": k, "sweep": s, "n": len(tr), "lr_best": lr[i],
                            "range": float(v.max() - vb), "spread": spread,
                            "flat": None if spread is None else bool(v.max() - vb <= spread),
                            "bracketed": bool((lo_.any() or (lr_nf < lr[i]).any()) and (hi_.any() or (lr_nf > lr[i]).any())),
                            "bracketed_beyond_spread": None if spread is None else
                            bool(((v[lo_] > vb + gap).any() or (lr_nf < lr[i]).any()) and
                                 ((v[hi_] > vb + gap).any() or (lr_nf > lr[i]).any())),
                            "unfinished": [[float(t["hp"]["training.lr"]), t.get("status")] for t in nf],
                            "pos": float(pos(lr[i], w[0], w[1])), "lr_window": [w[0], w[1]]})
    json.dump(out, open(os.path.join(HERE, "data", "lr_flatness.json"), "w"), indent=0)
    for r in out:
        print(f"{r['sweep']:52s} n={r['n']} range={r['range']:.3f} spread={'-' if r['spread'] is None else round(r['spread'], 3)} "
              f"flat={r['flat']} bracketed={r['bracketed']} beyond={r['bracketed_beyond_spread']} pos={r['pos']:.2f}")
    sp = [r for r in out if r["spread"] is not None]
    print(f"LRFLAT cells {len(out)}, with seed spread {len(sp)}: flat {sum(r['flat'] for r in sp)}, "
          f"bracketed {sum(r['bracketed'] for r in out)} of {len(out)}, bracketed beyond spread "
          f"{sum(r['bracketed_beyond_spread'] for r in sp)} of {len(sp)}, cells with an unfinished first-8 trial "
          f"{sum(bool(r['unfinished']) for r in out)}")


def vbbests():
    """Step 32 (D791, D792): each V/B scratch and fine-tune search after its widening to [c/10, 10c] and 16 trials,
    its best observed trial over all 16 (lowest val_loss_no_reg, the search's objective): lr, batch, hp index, run
    directory, ln-lr position in the widened window (0 low, 1 high) and whether it came from trials 9-16 (the
    extension). The hyperparameters loop_r's matched tests (its steps 2, 5) start from. Writes data/vb_widened_bests.json."""
    from edge_trials import window, pos
    out = []
    for a in ("scrvb", "ftTvb", "ftTLvb"):
        for p in PROBES:
            for k in KS:
                s = sweep_of("ltumk_shstd_", a, p, k)
                d = os.path.join(ROOT, "sweeps_local", s or "", "driver_state.json")
                if not s or not os.path.exists(d):
                    continue
                st = [t for t in json.load(open(d))["trials"].values()
                      if t.get("status") == "observed" and t.get("val_loss") is not None and np.isfinite(t["val_loss"])]
                if not st:
                    continue
                b = min(st, key=lambda t: t["val_loss"])
                rd = {int(json.load(open(f))["hp_idx"]): json.load(open(f))["run_dir"]
                      for f in glob.glob(os.path.join(ROOT, "sweeps_local", s, "results", "*.json"))}
                w = window(s)
                lo, hi = (w[3] or w[0]), (w[2] or w[1])
                out.append({"arm": a, "target": p, "k": k, "sweep": s, "n_observed": len(st), "idx": int(b["idx"]),
                            "hp_idx": int(b["hp_idx"]), "val_loss": float(b["val_loss"]),
                            "lr": float(b["hp"]["training.lr"]), "batchsize": b["hp"].get("training.batchsize"),
                            "run_dir": rd.get(int(b["hp_idx"])), "lr_window": [lo, hi],
                            "pos": float(pos(float(b["hp"]["training.lr"]), lo, hi)), "from_extension": int(b["idx"]) >= 8})
    json.dump(out, open(os.path.join(HERE, "data", "vb_widened_bests.json"), "w"), indent=0)
    for r in out:
        print(f"{r['sweep']:52s} n={r['n_observed']} best idx {r['idx']} lr {r['lr']:.4g} bs {r['batchsize']} "
              f"val {r['val_loss']:.3f} pos {r['pos']:.2f} ext {r['from_extension']}")


def signs():
    """Step 22: the sign head's errors on the test events of every read run (searched best and reruns, R and V/B arms):
    per target and D_train the median and max over runs of the share of events whose predicted sign of V is wrong, and
    the median share of those events with |V_true| below its 10% quantile (near the zero crossing). Into
    data/sign_read<SFX>.json."""
    import re
    z = np.load(NPZ)
    tags = sorted({f.rsplit("/", 1)[0] for f in z.files if f.endswith("/vt")})
    by = {}
    for t in tags:
        vt, vp = z[f"{t}/vt"], z[f"{t}/vp"]
        w = np.sign(vp) != np.sign(vt)
        near = float(np.mean(np.abs(vt[w]) < np.quantile(np.abs(vt), 0.1))) if w.any() else np.nan
        p = next(p for p in PROBES if p in t)
        by.setdefault(p, {}).setdefault(int(re.search(r"_d(\d)__", t).group(1)), []).append((float(w.mean()), near, float(np.mean(vt < 0))))
    out = {"src": "analysis/loop_transfer_uudd/transfer_read.py signs", "fam": FAM, "cells": {}}
    for p, ds in by.items():
        for k, v in sorted(ds.items()):
            a = np.array(v)
            out["cells"][f"{p}/d{k}"] = {"runs": len(a), "wrong_sign_median": float(np.median(a[:, 0])),
                                         "wrong_sign_max": float(a[:, 0].max()), "near_zero_share": float(np.nanmedian(a[:, 1])),
                                         "negative_truth_share": float(np.median(a[:, 2]))}
            print(p, k, out["cells"][f"{p}/d{k}"])
    json.dump(out, open(os.path.join(HERE, "data", f"sign_read{SFX}.json"), "w"), indent=1)


TOT = r'''
import json, sys
out = {}
for f in sys.argv[1:]:
    try:
        r = json.load(open(f))
        out[f] = {k: r.get(k) for k in ("val_loss", "val_total")}
    except Exception as e:
        out[f] = {"err": repr(e)}
print("LTTOT " + json.dumps(out))
'''
TOTJ = os.path.join(HERE, "data", "totsel.json")
TOTEV = r'''
import glob, json, os
out = {}
for f in glob.glob(os.path.expandvars("$SCRATCH/zz_totsel/*/eval_delta.json")):
    r = json.load(open(f))
    out[os.path.basename(os.path.dirname(f))] = {k: r.get(k) for k in ("val_loss_rebuilt", "val_total_rebuilt", "gpu", "tf32")}
print("LTTOTEV " + json.dumps(out))
'''
TOTEVJ = os.path.join(HERE, "data", "totsel_evals.json")


def totsel():
    """Sign-head selection check (D296, D298): on u u~ -> d d~ at D_train 10^2, 10^2.5, each search's first 8 trials'
    val_total (magnitude NLL + sign BCE at the best checkpoint, experiment.py 5571-5575) beside val_loss (the
    magnitude NLL the search selected on), read from their result files on `site` (argv[2]; CC as a CPU job: call
    again once it ended); `totsel report` says per search whether val_total selects another trial."""
    from common.readers import site_python
    have = json.load(open(TOTJ)) if os.path.exists(TOTJ) else {}
    files = {}
    for fam, arms in (("ltumk_shstd_", ARMS), ("ltumk_maitre_", ("scr", "ftT", "ftTL"))):
        for a in arms:
            for k in (4, 5):
                sw = f"{fam}{a}_uubar_ddbar_qcdborn_nlo_d{k}"
                f = os.path.join(ROOT, "sweeps_local", sw, "driver_state.json")
                if not os.path.exists(f):
                    continue
                # every trial with its index: the first 8 (transfer_read.best) and, for the widened V/B searches
                # (D791/D792), all 16
                idx = {int(t["hp_idx"]): int(t["idx"]) for t in json.load(open(f))["trials"].values()}
                for g in glob.glob(os.path.join(ROOT, "sweeps_local", sw, "results", "*.json")):
                    r = json.load(open(g))
                    if int(r["hp_idx"]) in idx:
                        files[r["result_path"]] = {"sweep": sw, "trial": os.path.basename(r["run_dir"].rstrip("/")),
                                                   "val_loss_driver": r.get("val_loss"), "idx": idx[int(r["hp_idx"])]}
    site_of = lambda f: "jeanzay" if f.startswith("/lustre/") else "ccin2p3" if f.startswith("/sps/") else "lxplus"
    if sys.argv[2] == "lists":   # step 28: one eval_delta run-dir list per search, for scripts/job_eval_delta.sh --list
        os.makedirs(os.path.join(HERE, "data", "totsel_lists"), exist_ok=True)
        # per search and site; argv[3:] = trials moved (sweep/trial=site) where the result file's site no longer runs them
        moved = dict(a.split("=") for a in sys.argv[3:])
        by = {}
        for f, m in files.items():
            rd = f"{m['sweep']}/{m['trial']}"
            by.setdefault((m["sweep"], moved.get(rd, site_of(f))), []).append("runs/" + rd)
        for (sw, st), rds in by.items():
            open(os.path.join(HERE, "data", "totsel_lists", f"{sw}@{st}.txt"), "w").write("\n".join(sorted(rds)) + "\n")
        return
    if sys.argv[2] == "evals":   # step 28: val_total_rebuilt / val_loss_rebuilt of the eval-only re-read, on site argv[3]
        ev = site_python(TOTEV, [], "LTTOTEV", site=sys.argv[3])
        old = json.load(open(TOTEVJ)) if os.path.exists(TOTEVJ) else {}
        old.update(ev)
        json.dump(old, open(TOTEVJ, "w"), indent=0)
        print(f"{sys.argv[3]}: {len(ev)} eval_delta.json read")
        return
    if sys.argv[2] == "report":
        if os.path.exists(TOTEVJ):   # the eval-only re-read (step 28) replaces the empty result-file fields
            ev = json.load(open(TOTEVJ))
            for f, m in files.items():
                r = ev.get(f"{m['sweep']}__{m['trial']}")
                if r:
                    have[f] = {"val_loss": r["val_loss_rebuilt"], "val_total": r["val_total_rebuilt"]}
        by = {}
        for f, m in files.items():
            by.setdefault(m["sweep"], []).append(dict(m, **have.get(f, {})))
        out = {"src": "analysis/loop_transfer_uudd/transfer_read.py totsel report", "searches": {}}
        for sw, ts0 in sorted(by.items()):
            for n in sorted({8, len(ts0)}):   # first 8, and all 16 where the search was widened
                ts = [t for t in ts0 if t["idx"] < n]
                ok = [t for t in ts if t.get("val_total") is not None and t.get("val_loss") is not None]
                sel = min(ok, key=lambda t: t["val_loss"])["trial"] if ok else None
                tot = min(ok, key=lambda t: t["val_total"])["trial"] if ok else None
                drv = min((t for t in ts if t.get("val_loss_driver") is not None), key=lambda t: t["val_loss_driver"])["trial"]
                # models/ holds the model after the sigma fit (run.py:107-123), the driver's val_loss the checkpoint
                # before it; the fit trains only the sigma rows (experiment.py _freeze_all_but_sigma_head zeroes the mu
                # and sign rows' grads), so the sign BCE = val_total - val_loss carries over to the searched checkpoint
                pre = [t for t in ok if t.get("val_loss_driver") is not None]
                tpre = min(pre, key=lambda t: t["val_loss_driver"] + t["val_total"] - t["val_loss"])["trial"] if pre else None
                out["searches"][f"{sw}/first{n}"] = {"read": len(ok), "of": len(ts), "selected": sel,
                                                     "driver_selected": drv, "val_total_selects": tot,
                                                     "same": sel == tot if ok else None,
                                                     "val_total_presigma_selects": tpre,
                                                     "same_presigma": drv == tpre if pre else None,
                                                     "bce": {t["trial"]: t["val_total"] - t["val_loss"] for t in ok}}
                o = out["searches"][f"{sw}/first{n}"]
                tz = os.path.join(HERE, "data", "transfer_read_totsel.npz")   # LTR_FAM=ltumk_totsel_ LTR_EVDIR=zz_totsel collect
                if tpre and tpre != drv and os.path.exists(tz):
                    z = np.load(tz)
                    m = {t: measures(z[f"{sw}__{t}/vt"], z[f"{sw}__{t}/vp"], z[f"{sw}__{t}/born"])
                         for t in (drv, tpre) if f"{sw}__{t}/vt" in z.files}
                    if len(m) == 2:
                        fam, rest = sw.split("_", 2)[1], sw.split("_", 2)[2]   # shstd|maitre, <arm>_uubar_..._d<k>
                        arm, k = rest.split("_uubar")[0], rest.rsplit("_d", 1)[1]
                        c = json.load(open(os.path.join(HERE, "data", f"transfer_read_{fam}.json")))["cells"].get(
                            f"uubar_ddbar_qcdborn_nlo/{arm}/d{k}", {}).get("med_abs_ln", {})
                        band = c["max"] / c["min"] if c.get("n", 0) >= 3 else None   # design: 3-seed max/min, else none
                        r = m[drv]["med_abs_ln"] / m[tpre]["med_abs_ln"]   # > 1: the val_total pick is better
                        o["test"] = {"nll_pick": m[drv], "val_total_pick": m[tpre], "ratio_nll_over_total": r, "band": band,
                                     "verdict": "no seed band" if band is None else "val_total pick better" if r > band
                                     else "NLL pick better" if 1 / r > band else "within"}
                print(sw, n, {k: v for k, v in o.items() if k != "bce"})
        json.dump(out, open(os.path.join(HERE, "data", "totsel_report.json"), "w"), indent=1)
        return
    fs = sorted(f for f in files if site_of(f) == sys.argv[2])
    w = 20 if sys.argv[2] == "jeanzay" else max(len(fs), 1)   # Jean Zay's ssh path corrupts long commands
    for i in range(0, len(fs), w):
        have.update(site_python(TOT, fs[i:i + w], "LTTOT", site=sys.argv[2]))
    json.dump(have, open(TOTJ, "w"), indent=0)
    print(f"{sys.argv[2]}: {len(fs)} result files read")


def shortcmp():
    """D774's verdict per cell (design 2026-12-04 02:14): the short reruns (seeds 42-44, lr from the law, N_steps =
    1.05 x the flagged seeds' minimum step) against the searched runs of the same cell (first-8 best and its seed reruns),
    med|ln(|V_pred|/|V_true|)| on test, 3-seed median; band = the larger of the two 3-seed max/min ratios; rerun better
    beyond it, worse beyond it, or within. Both families. Into data/short_verdict.json; one figure per family and target,
    one panel per arm, figs_short/ltr_short_<family>_<target>."""
    import subprocess
    col = {"scr": "blue", "scrvb": "orange", "ftT": "green", "ftTL": "vermillion", "ftTvb": "sky", "ftTLvb": "purple"}
    out = {"src": "analysis/loop_transfer_uudd/transfer_read.py shortcmp", "cells": {}}
    recs = {}
    for fam in ("ltumk_shstd_", "ltumk_maitre_"):
        z = np.load(os.path.join(HERE, "data", f"transfer_read_{fam[6:].strip('_')}.npz"))
        for key, c in SHORTS.items():
            if not c["sweep"].startswith(fam):
                continue
            rest = c["sweep"][len(fam):]
            a, p, k = rest.split("_")[0], rest[len(rest.split("_")[0]) + 1:-3], int(rest[-1])
            med = lambda sfx: [measures(z[f"{key}{x}/vt"], z[f"{key}{x}/vp"], z[f"{key}{x}/born"])["med_abs_ln"]
                               for x in sfx.values() if f"{key}{x}/vt" in z.files]
            r, s = med(SSEEDS), med(SEEDS)
            if not (r and s):
                print(f"{key}: reruns read {len(r)}, searched read {len(s)}: no verdict")
                continue
            R, S = seed_stats(r), seed_stats(s)
            ratio, band = S["median"] / R["median"], max(R["max"] / R["min"], S["max"] / S["min"])
            v = "rerun better" if ratio > band else "rerun worse" if 1 / ratio > band else "within"
            out["cells"][f"{fam}{a}/{p}/d{k}"] = {"trial": c["trial"], "steps": c["steps"], "n": c["n"],
                                                  "lr_search": c["lr_search"], "lr_law": c["lr_law"], "rerun": R,
                                                  "searched": S, "searched_over_rerun": ratio, "band": band, "verdict": v}
            print(f"{fam}{a:7s} {p:24s} d{k}: searched {S['median']:.3g} [{S['min']:.3g}, {S['max']:.3g}] "
                  f"rerun {R['median']:.3g} [{R['min']:.3g}, {R['max']:.3g}] ratio {ratio:.2f} band {band:.2f} -> {v}")
            for arm, st in (("searched", S), ("rerun", R)):
                recs.setdefault((fam, p), {}).setdefault(a, []).append(
                    {"arm": arm, "x": 10 ** (k / 2), "y": st["median"], "yerr": [st["median"] - st["min"], st["max"] - st["median"]]})
    json.dump(out, open(os.path.join(HERE, "data", "short_verdict.json"), "w"), indent=1)
    vs = [c["verdict"] for c in out["cells"].values()]
    print(f"{len(vs)} cells: " + ", ".join(f"{v} {vs.count(v)}" for v in ("rerun better", "within", "rerun worse")))
    os.makedirs(os.path.join(HERE, "data", "short_specs"), exist_ok=True)
    for (fam, p), by in recs.items():
        arms = [a for a in ARMS if a in by]
        fn = fam[6:].strip("_")
        rr = [dict(d, panel=i) for i, a in enumerate(arms) for d in by[a]]
        base = f"ltr_short_{fn}_{p}"
        spec = {"kind": "panels", "out": os.path.join(HERE, "figs_short", base), "records": rr,
                "arms": {"searched": {"label": r"$\eta_{\rm search}$, $N_{\rm steps}$", "color": "grey", "marker": "o",
                                      "line": "", "open": True},
                         "rerun": {"label": r"$\eta_{\rm law}$, $N_{\rm steps}=1.05\,N_{\rm min}$", "color": "black",
                                   "marker": "s", "line": ""}},
                "panels": [{"label": SHORT[a],   # the Maitre target is named in the caption: every panel of the figure has it
                            "xticks": [10 ** (k / 2) for k in (4, 5, 6)]} for a in arms],
                "panel_loc": "upper right" if len(arms) > 3 else "lower right", "process": LAB[p], "process_loc": "lower left", "legend": "upper left",
                "room": True, "ncols": 3 if len(arms) > 3 else len(arms), "xlabel": r"$D_{\rm train}$", "xscale": "log", "xlim": [70, 1450], "yscale": "log", "ylabel": YLAB}
        sf = os.path.join(HERE, "data", "short_specs", base + ".json")
        json.dump(spec, open(sf, "w"), indent=0)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), sf], check=True)
        print(spec["out"])


def smixfig():
    """Step 34 (D799, D818): LTR_FAM=ltumk_smix_ after `read`: one figure per target, median |ln| on the _smix test
    set against D_train, the six arms, 3-seed median with min-max bars (tools/plot.py metric specs)."""
    import subprocess
    assert SMIX, "LTR_FAM=ltumk_smix_"
    C = json.load(open(OUT))["cells"]
    col = {"scr": "blue", "scrvb": "orange", "ftT": "green", "ftTL": "vermillion", "ftTvb": "sky", "ftTLvb": "purple"}
    mk = {"scr": "o", "scrvb": "s", "ftT": "^", "ftTL": "D", "ftTvb": "v", "ftTLvb": "P"}
    os.makedirs(os.path.join(HERE, "data", "smix_specs"), exist_ok=True)
    for p in PROBES:
        recs = [{"arm": a, "x": 10 ** (k / 2), "y": c["median"], "yerr": [c["median"] - c["min"], c["max"] - c["median"]],
                 "n_seeds": c["n"]} for a in ARMS for k in KS if (c := C.get(f"{p}/{a}/d{k}", {}).get("med_abs_ln"))]
        spec = {"kind": "metric", "out": os.path.join(FIG, f"ltr_smix_{p}"), "process": LAB[p], "records": recs,
                "arms": {a: {"color": col[a], "marker": mk[a], "label": TINY[a]} for a in ARMS},
                "legend": "lower left", "xlabel": r"$D_{\rm train}$", "xscale": "log", "yscale": "log", "ylabel": YLAB}
        f = os.path.join(HERE, "data", "smix_specs", f"ltr_smix_{p}.json")
        json.dump(spec, open(f, "w"), indent=0)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


if __name__ == "__main__":
    {"smixfig": smixfig, "shortcmp": shortcmp, "totsel": totsel, "signs": signs, "collect": collect, "read": read, "batchread": batch_read,
     "batchcollect": batch_collect, "summarize": summarize, "plot": plot, "sofar": sofar, "zeroshot": zeroshot, "regress": regress, "lrsearch": lrsearch, "lrflat": lrflat, "vbbests": vbbests}[sys.argv[1]]()
