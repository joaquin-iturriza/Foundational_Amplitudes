"""D844 step 39b ('We need to understand why nothing is transfering here in this example'): the one-loop 2->2 parent
ltu_pre_vb_L22 read on its own, before any fine-tune.

    python analysis/loop_transfer_uudd/uuddg_zeroshot.py zeroshot   # after transfer_read collect of the _zs tag
    python analysis/loop_transfer_uudd/uuddg_zeroshot.py parent     # CC CPU job; call again once it has ended
    python analysis/loop_transfer_uudd/uuddg_zeroshot.py parent runs/ltu_pre_vb_L22ddg/trial_0000 jeanzay _L22ddg   # another parent, site, output suffix

zeroshot: the parent's zero-shot on the 5000 u u~ -> d d~ g test events (tools/eval_delta.py --zero-shot of the d4
MSE-search fine-tune trial_0956, tag <run>_zs in data/transfer_read_masks.npz: LTR_FAM=ltumk_masks_ LTR_EVDIR=zz_delta_masks transfer_read.py collect). r = ln(|V_pred|/|V_true|):
raw med|r|, shifted med|r - k_r| (the parent with its own best constant offset k_r = argmin_k med|r - k|, the shorth midpoint), level share mean(r)^2/mean(r^2);
against the best constant on V/B, med|c - k_c| with c = ln|V_true/B| (0.628 with the median for k_c); a paired bootstrap (2000 resamples of
the test events, the medians re-estimated in each) of shifted minus constant, its 2.5-97.5% interval the band; and
med ln|V/B| per E_g/sqrt(s_hat) decile, true against the zero-shot. data/uuddg_zeroshot.json, figure
figs_uuddg/uuddg_zeroshot_x_g.

parent: per-process val_loss_no_reg against step (runs/ltu_pre_vb_L22/trial_0000/plots_0/per_process_metrics.json,
the training before the sigma stage), the kept checkpoint (lowest aggregate val_loss_no_reg) marked, and each
process's test med|ln(|pred|/|truth|)| of the final post-sigma model (sigma_stage/preds_test.npz, raw space).
data/uuddg_parent.json, figure figs_uuddg/uuddg_parent_nll (no mu-MSE curve exists for this parent).
"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "analysis"))
import uuddg_read as U  # noqa: E402  (sets LTR_FAM before transfer_read)

T, PC = U.T, U.PC
CHILD = U.tag("ftLvbmsesrch", 4, 42)   # ..._d4__trial_0956: any child gives the same zero-shot (parent_shared stats)
PARENT = "runs/ltu_pre_vb_L22/trial_0000"
NB = 2000


def best_k(x):
    """The constant k minimising med|x - k|: the midpoint of the shortest interval holding half the points (shorth)."""
    s = np.sort(x)
    m = len(s) // 2 + 1
    w = s[m - 1:] - s[:len(s) - m + 1]
    i = int(np.argmin(w))
    return 0.5 * (s[i] + s[i + m - 1])


def reads(vt, vp, b):
    r, c = np.log(np.abs(vp) / np.abs(vt)), np.log(np.abs(vt / b))
    kr, kc = best_k(r), best_k(c)
    return {"raw": float(np.median(np.abs(r))), "shifted": float(np.median(np.abs(r - kr))),
            "const": float(np.median(np.abs(c - kc))), "level_share": float(np.mean(r) ** 2 / np.mean(r ** 2)),
            "offset": float(kr), "mse_ln": float(np.mean(r ** 2)), "wrong_sign": float(np.mean(np.sign(vp) != np.sign(vt)))}


def band(vt, vp, b, seed=0):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(NB):
        i = rng.integers(0, len(vt), len(vt))
        q = reads(vt[i], vp[i], b[i])
        d.append(q["shifted"] - q["const"])
    return [float(x) for x in np.quantile(d, [0.025, 0.975])]


def _selfcheck():
    rng = np.random.default_rng(1)
    vt = np.exp(rng.normal(2, 1, 4000)); b = np.ones_like(vt)
    q = reads(vt, vt * np.e, b)            # a pure offset: shifted 0, level share 1
    assert abs(q["shifted"]) < 1e-12 and abs(q["level_share"] - 1) < 1e-12 and abs(q["raw"] - 1) < 1e-12
    q = reads(vt, np.full_like(vt, 7.0), b)   # a constant prediction: shifted equals the constant's read
    assert abs(q["shifted"] - q["const"]) < 1e-12
    x = rng.lognormal(0, 1, 4001)              # skewed: the shorth constant beats the median's
    k = best_k(x)
    assert np.median(np.abs(x - k)) <= np.median(np.abs(x - np.median(x))) + 1e-12
    assert all(np.median(np.abs(x - k)) <= np.median(np.abs(x - k + d)) + 1e-12 for d in np.linspace(-0.5, 0.5, 41))


def zeroshot():
    _selfcheck()
    # the read with the propagator input (masks 1/1, FA-ccin2p3-fd99d5f0, step 31): the earlier CC read lacked the sidecar
    z = np.load(T.NPZ.replace("_uuddg.npz", "_masks.npz"))
    zs = CHILD + "_zs"
    if f"{zs}/vt" not in z.files:
        sys.exit(f"{zs} not collected: transfer_read.py collect {zs}@{U.P}")
    vt, b, vp = z[f"{zs}/vt"], z[f"{zs}/born"], z[f"{zs}/vp"]
    assert np.allclose(vt, z[f"{CHILD}/vt"]), "zero-shot test events differ from the child's"
    out = {"run": zs, **reads(vt, vp, b), "band_shifted_minus_const": band(vt, vp, b)}
    x = PC.measures(z[f"{zs}/mom"].reshape(len(vt), -1))["x_g"]
    e = np.quantile(x, np.linspace(0, 1, 11))
    i = np.clip(np.digitize(x, e[1:-1]), 0, 9)
    lt, lp = np.log(np.abs(vt / b)), np.log(np.abs(vp / b))
    out["x_g"] = [float(np.median(x[i == n])) for n in range(10)]
    out["true"] = [float(np.median(lt[i == n])) for n in range(10)]
    out["zero_shot"] = [float(np.median(lp[i == n])) for n in range(10)]
    out["zero_shot_shifted"] = [float(v - out["offset"]) for v in out["zero_shot"]]
    json.dump(out, open(os.path.join(HERE, "data", "uuddg_zeroshot.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items()}, indent=1))
    arms = {"true": {"color": "black", "marker": "o", "label": "true"},
            "zs": {"color": "vermillion", "marker": "P", "label": "one-loop $2\\to2$ pretrained, zero-shot"},
            "zss": {"color": "vermillion", "marker": "P", "open": True, "line": "--",
                    "label": "zero-shot $-\\,k_r$"}}   # k_r = argmin_k med|r - k| (best_k), in the caption
    recs = [{"arm": a, "x": xx, "y": yy} for a, k in (("true", "true"), ("zs", "zero_shot"), ("zss", "zero_shot_shifted"))
            for xx, yy in zip(out["x_g"], out[k])]
    spec = {"kind": "metric", "out": os.path.join(U.FIG, "uuddg_zeroshot_x_g"), "arms": arms, "records": recs,
            "process": U.LAB, "xlabel": U.REG["x_g"], "ylabel": r"$\mathrm{med}\,\ln|V/B|$ per bin", "legend": "upper right",
            "room": True}
    f = os.path.join(U.SPECS, "uuddg_zeroshot_x_g.json")
    json.dump(spec, open(f, "w"), indent=0)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


REMOTE = r'''
import glob, json, os, sys
import numpy as np
d = sys.argv[1]
m = json.load(open(os.path.join(d, "plots_0", "per_process_metrics.json")))
p = np.load(os.path.join(d, "sigma_stage", "preds_test.npz"))
names, pid = [str(n) for n in p["names"]], p["process_id"]
r = np.log(np.abs(p["raw_pred"].ravel()) / np.abs(p["raw_truth"].ravel()))
test = {n: {"n": int((pid == k).sum()), "med_abs_ln": float(np.median(np.abs(r[pid == k])))} for k, n in enumerate(names)}
keep = ("val_loss_no_reg", "proc_val_losses_no_reg", "val_steps")
import re
log = open(os.path.join(d, "out_0.log")).read()
mse = {k: float(v) for k, v in re.findall(r"MSE \(prepd\) (\w+ combined): ([-+0-9.eE]+)", log)}
print("UUDDGPARENT " + json.dumps({"keys": sorted(m), "metrics": {k: m[k] for k in keep if k in m}, "test": test,
                                   "final_mse_prepd": mse}))
'''
LAB = {"ee_uu_nlo": r"$e^+e^-\to u\bar u$ ($R$)", "uubar_ddbar_qcdborn_nlo": r"$u\bar u\to d\bar d$",
       "uubar_ZZ_nlo": r"$u\bar u\to ZZ$", "uubar_ttbar_qcdborn_nlo": r"$u\bar u\to t\bar t$",
       "gg_ttbar_nlo": r"$gg\to t\bar t$", "ee_ddg_nlo": r"$e^+e^-\to d\bar d g$"}
COLS = ["blue", "orange", "green", "vermillion", "purple", "sky"]


def diag(c, st):
    """Steadiness by differences (the NLL can be negative): first, minimum and its step, last minus minimum, the
    largest rise between two consecutive validations."""
    c = np.asarray(c, float)
    k = int(np.nanargmin(c))
    return {"first": float(c[0]), "min": float(c[k]), "min_step": float(st[k]), "last": float(c[-1]),
            "last_minus_min": float(c[-1] - c[k]), "max_rise": float(np.nanmax(np.diff(c)))}


def parent():
    """The parent ltu_pre_vb_L22 (HETEROSC, heterosc_select nll): its per-process validation NLL (val_loss_no_reg of a
    HETEROSC run, experiment.py ~5697-5702) against step on a linear axis, the kept checkpoint marked, judged by
    differences. It ran outside a sweep, so no validation mu-MSE curve exists for it (design review 2026-12-07): only
    its final mu-MSE (MSE (prepd) train/val/test combined, out_0.log) is read, as context."""
    from common.readers import site_python
    run, site, sfx = (sys.argv[2:5] + [PARENT, "ccin2p3", ""][len(sys.argv[2:5]):])
    got = site_python(REMOTE, [run], "UUDDGPARENT", site=site, timeout=600)
    m = got["metrics"]
    assert "val_steps" in m, f"no val_steps in per_process_metrics.json (keys {got['keys']})"
    assert got["final_mse_prepd"], "no 'MSE (prepd) ... combined' line in out_0.log"
    st = np.array(m["val_steps"], float)
    v = np.array(m["val_loss_no_reg"], float)
    j = int(np.nanargmin(v))
    procs = m["proc_val_losses_no_reg"]
    assert len(procs) <= len(COLS), f"{len(procs)} processes, {len(COLS)} colours"
    out = {"keys": got["keys"], "kept_step": float(st[j]), "n_val": len(v), "test": got["test"],
           "final_mse_prepd": got["final_mse_prepd"],
           "nll": {p: {**diag(c, st), "kept": float(c[j])} for p, c in procs.items()}, "nll_pooled": diag(v, st)}
    json.dump({**out, "curves": {p: list(map(float, c)) for p, c in procs.items()}, "steps": st.tolist()},
              open(os.path.join(HERE, "data", f"uuddg_parent{sfx}.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))
    arms, recs = {}, []
    for (p, c), col in zip(procs.items(), COLS):
        arms[p] = {"label": LAB.get(p, p), "color": col, "marker": None, "line": "-"}
        recs += [{"arm": p, "x": float(x), "y": float(y)} for x, y in zip(st, c) if np.isfinite(y)]
        recs.append({"arm": "kept", "x": float(st[j]), "y": float(c[j])})
    arms["kept"] = {"label": "kept checkpoint", "color": "black", "marker": "o", "line": ""}
    if "ee_ddg_nlo" in procs:   # the pools name themselves in the legend (no process label over the curves); the legend
        # below the curves (upper right it sat on them), y range from the curves (was -25..18, half empty)
        lo, hi = min(r["y"] for r in recs), max(r["y"] for r in recs)
        _draw(f"uuddg_parent_nll{sfx}", arms, recs, r"$\mathrm{NLL}_{\rm val}$", "linear", None,
              legend="lower left", room=False, ylim=[lo - 1.1 * (hi - lo), hi + 0.1 * (hi - lo)])
    else:
        _draw(f"uuddg_parent_nll{sfx}", arms, recs, r"$\mathrm{NLL}_{\rm val}$", "linear")


def _draw(name, arms, recs, ylabel, yscale, process="one-loop $2\\to2$ pretraining", **extra):
    spec = {"kind": "metric", "out": os.path.join(U.FIG, name), "arms": arms, "records": recs,
            "process": process, "xlabel": "training step", "yscale": yscale,
            "ylabel": ylabel, "legend": "upper right", "room": True, **extra}
    f = os.path.join(U.SPECS, name + ".json")
    json.dump(spec, open(f, "w"), indent=0)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


if __name__ == "__main__":
    {"zeroshot": zeroshot, "parent": parent, "selfcheck": _selfcheck}[sys.argv[1]]()
