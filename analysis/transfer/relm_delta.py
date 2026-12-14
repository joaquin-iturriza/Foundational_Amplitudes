"""The test-split Delta = pred/true - 1 of the transfer study's runs (tools/eval_delta.py, packed by collect_delta.py
into delta_data/*.npz, keyed <sweep>__trial_NNNN) and the median |ln(|M|^2_pred/|M|^2_true)| read from it (D627, D636).
An evaluation stands for its run only if its rebuilt validation MSE is within TOL of the recorded one; the others are
listed in SKIPPED, never read. Shared by transfer_relmeasure.py and the cells.py figures under TP_MEASURE=relm."""
import glob, json, os, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOL = 1.2


def load():
    d, meta = {}, {}
    for f in sorted(glob.glob(os.path.join(HERE, "delta_data", "*.npz"))):
        with np.load(f) as z:
            for k in z.files:
                if k == "_meta":
                    meta.update(json.loads(z[k].tobytes().decode()))
                else:
                    d[k] = z[k]
    return d, meta


DELTA, META = load()


SKIPPED = []   # (cell, why): evaluations missing or not reproducing their recorded MSE
RERUN = {}     # cell -> the retrained trial's record over the original trial's record


def delta_of(key_base, rec, cell):
    """The test Delta of one run: the evaluation whose rebuilt MSE is nearest the recorded one, None (listed) when
    none exists or none is within TOL."""
    cands = [k for k in DELTA if k == key_base or re.fullmatch(re.escape(key_base) + r"(_rerun\d*|_r\d+)?(_tf32o(n|ff))?", k)]
    if not cands:
        SKIPPED.append((cell, "no evaluation"))
        return None
    with_meta = [k for k in cands if META.get(k)]
    if not with_meta:
        SKIPPED.append((cell, "no rebuilt MSE to check"))
        return None
    k = min(with_meta, key=lambda c: abs(np.log(META[c] / rec)))
    own = META.get(k + "@rec")   # a retrained trial (job_rerun_trial.sh): precision checked against its own record
    if abs(np.log(META[k] / (own or rec))) > np.log(TOL):
        SKIPPED.append((cell, f"rebuilt MSE {META[k]:.3g} against recorded {own or rec:.3g}"))
        return None
    if own:
        RERUN[cell] = own / rec
    return DELTA[k]


def cell_delta(b, cell):
    if b is None:
        SKIPPED.append((cell, "no trial"))
        return None
    rec, sw, hp = b
    # a fixed run (hp -1, <cell>_lad) has no trial level: eval_delta.py keys it by its run dir, runs__<sweep>
    for kb in ([f"runs__{sw}"] if hp < 0 else [f"{s}__trial_{hp:04d}" for s in (sw, sw + "_002")]):
        if any(k.startswith(kb) for k in DELTA):
            return delta_of(kb, rec, cell)
    SKIPPED.append((cell, "no evaluation"))
    return None


def abs_ln(delta):
    """|ln(pred/true)| per event. pred/true <= 0 (a wrong sign, possible on the sign-changing EW one-loop target) and a
    non-finite Delta have no log ratio: both are scored inf, the worst error, never dropped, and counted by stats()."""
    r = 1.0 + delta.astype(np.float64)
    out = np.full(r.shape, np.inf)
    ok = np.isfinite(r) & (r > 0)
    out[ok] = np.abs(np.log(r[ok]))
    return out


def stats(delta):
    r = 1.0 + delta.astype(np.float64)
    return {"med_abs_ln": float(np.median(abs_ln(delta))), "med_abs_delta": float(np.median(np.where(np.isfinite(r), np.abs(r - 1), np.inf))),
            "frac_wrong_sign": float(np.mean(np.isfinite(r) & (r <= 0))), "n_nonfinite": int((~np.isfinite(r)).sum())}


# a retrained trial whose record is off the original's beyond the seed band is not read (transfer_relmeasure's passed
# design, 2026-11-30): its (sweep, hp), from the cells transfer_relmeasure.py marks apart
APART = {(c["sweep"], c["hp"]) for c in json.load(open(os.path.join(HERE, "relmeasure_cells.json")))["cells"].values()
         if c and c.get("apart")}


def report():
    """Every trial a relative-measure figure could not read, and why (printed when such a figure is drawn)."""
    for c, why in SKIPPED:
        print(f"relm: not drawn: {c}: {why}")


def med(sweep, hp, rec):
    """median |ln(pred/true)| of one trial (rec: its recorded MSE of log|M|^2), None when it has no evaluation that
    reproduces it (listed in SKIPPED)."""
    if (sweep.removesuffix("_002"), hp) in APART:
        SKIPPED.append((f"{sweep} hp{hp}", "rerun record off the original beyond the seed band"))
        return None
    d = cell_delta((rec, sweep, hp), f"{sweep} hp{hp}")
    return None if d is None else float(np.median(abs_ln(d)))
