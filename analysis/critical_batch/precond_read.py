"""critical_batch (Joaquin 2026-11-28): the noise scale in the optimizer's own metric along one run, against the
batch-size scan's B_crit, from a run with BS_finding.precond (base_experiment._precond_terms, _noise_update with
_precond_map).

    python analysis/critical_batch/precond_read.py <noise_scale.json> <result.json> [--name pretrain_precond]

Per window of `window` chunk measurements (200 steps), the parameter sets summed, each term averaged over the window
before the ratio (noise_read.py's rule):
  B_simple   = tr Sigma / |G|^2                           (Euclidean, McCandlish et al. eq. 2.8)
  B_P        = tr(P Sigma) / G.P G                         (P the optimizer's frozen metric: Adam lr / (sqrt v_hat +
                                                            eps), Muon U lr muon_scale f(S)/S U^T of its momentum)
  B_noise^P  = tr(P H P Sigma) / G.P H P G                 (eq. 2.7 in the metric P)
  B_noise^E  = tr(H Sigma) / G.H G                         (eq. 2.7, the paper's B_noise)
B_noise from the curvature reads: Q(b) = -(dL(+h) + dL(-h)) / (2 h^2) = 1/2 d.H d along d = P g_b (or alpha g_b),
g_b the mean of m chunk gradients (b = 2048, 4096, 8192), H read on the other chunks; E Q(b) = C (1 + B_noise / b),
C and C B_noise from a least-squares line of the window's mean Q(b) in 1/b. Brute checks (16 independent batches):
B_simple and B_P from the batches themselves, the reference for the chunk values. Each window is placed at the run's
validation loss at its centre step (linear in the validation steps, a validation spike left out and listed). Readout at the windows holding the run's own
crossings (first validation step at or below the target; a short last window of half a window or more kept)
of the scan's targets, each estimator over the scan's B_crit there.
Listed apart, never fitted (rules fixed before the run, dl_read.py's): a window holding a curvature read with
max(|dL|, |A|) over its b above 100x the median of that over the window's reads of its direction (an exploding
read, dl_read.py's rule); a window
with C <= 0; a window whose quadratic check fails (Q(h/2) / Q(h) outside [0.8, 1.25] at any b, read every 4th
read). A target whose crossing window has no value for an estimator counts as no value there."""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from noise_scale import noise_scale_terms  # noqa: E402

TARGETS = (-1.66, -2.08, -2.30)
BS = (2048, 4096, 8192)
TOP = 1e6   # the figure's upper edge: a window above it is drawn there as off scale


def st(r, tag=""):
    """(tr Sigma, |G|^2) of one record in the metric tag ('' Euclidean, '_P' preconditioned), summed over sets."""
    sets = sorted({k[:-len(f"{tag}_g2_small")] for k in r if k.endswith(f"{tag}_g2_small") and (tag or "_P_" not in k)})
    t = [noise_scale_terms(r[f"{s}{tag}_g2_small"], r[f"{s}{tag}_g2_big"], r["b_small"], r["b_big"]) for s in sets]
    return sum(a for a, _ in t), sum(b for _, b in t)


def curv(r, pre, h):
    """{b: Q(b)} of one update record along prefix pre ('P_' or 'E_'), None when it holds no curvature read."""
    k = lambda s, b: f"{pre}dL_s{s:g}_b{b}"
    if k(h, BS[0]) not in r:
        return None
    return {b: -(r[k(h, b)] + r[k(-h, b)]) / (2 * h * h) for b in BS}


def size(r, pre, h):
    """max(|dL|, |A|) of one curvature read over its b and signs, A summed over the parameter sets (dl_read.py's
    exploding-read measure)."""
    if not curv(r, pre, h):
        return None
    A = lambda b: abs(sum(v for k, v in r.items() if k.startswith(pre) and k.endswith(f"_A_b{b}")))
    return max(max(max(abs(r[f"{pre}dL_s{s:g}_b{b}"]) for s in (h, -h)), A(b)) for b in BS)


def quad_ok(r, pre, h):
    """The quadratic check of a read holding the h/2 pair: Q(h/2)/Q(h) in [0.8, 1.25] at every b; None without it."""
    q2 = curv(r, pre, h / 2)
    if q2 is None:
        return None
    q = curv(r, pre, h)
    return all(q[b] != 0 and 0.8 <= q2[b] / q[b] <= 1.25 for b in BS)


def b_noise(qs):
    """B_noise from the mean Q(b) of a window: the line Q = C + D / b, B_noise = D / C (None when C <= 0)."""
    q = np.array([[x[b] for b in BS] for x in qs]).mean(0)
    D, C = np.polyfit(1.0 / np.array(BS, float), q, 1)
    return (float(D / C) if C > 0 else None), q.tolist()


def val_at(result, step):
    x, v = val_points(result)
    return float(np.interp(step, x, v))


def val_points(result):
    """(steps, values) of the validation curve, without its spikes (a point above the run's first validation loss, a
    single validation blow-up of the HETEROSC loss the next point recovers from; listed in spikes())."""
    every = result["validate_every"]
    v = np.asarray(result["val_curve"], float)
    x = every * np.arange(1, len(v) + 1)
    keep = v <= v[0]
    return x[keep], v[keep]


def spikes(result):
    every = result["validate_every"]
    v = np.asarray(result["val_curve"], float)
    return [[int(every * (i + 1)), float(y)] for i, y in enumerate(v) if y > v[0]]


def read(recs, result, window, h):
    ch = [r for r in recs if r["kind"] == "chunk"]
    out = {"windows": [], "brute": [], "val_points": [list(map(float, a)) for a in val_points(result)],
           "val_spikes": spikes(result)}
    # the run's last window may be short (it stops at a target): kept when it holds half a window of reads
    for i in range(0, len(ch) - window // 2 + 1, window):
        w = ch[i:i + window]
        # step_end: where the window's span ends (a short last window spans as a full one: the run stopped in it)
        row = {"step_lo": w[0]["step"], "step_hi": w[-1]["step"],
               "step_end": w[0]["step"] + window * (ch[1]["step"] - ch[0]["step"])}
        row["val"] = val_at(result, (row["step_lo"] + row["step_hi"]) / 2)
        for tag, name in (("", "B_simple"), ("_P", "B_P")):
            if not all(f"{s}{tag}_g2_small" in w[0] for s in ("muon", "adamw")) and tag:
                row[name] = None
                continue
            a = np.array([st(r, tag) for r in w if (not tag or "muon_P_g2_small" in r)])
            row[name] = float(a[:, 0].mean() / a[:, 1].mean()) if len(a) and a[:, 1].mean() > 0 else None
        for pre, name in (("P_", "B_noise_P"), ("E_", "B_noise_E")):
            rs = [r for r in w if curv(r, pre, h)]
            qs = [curv(r, pre, h) for r in rs]
            row[f"n_curv_{pre[0]}"] = len(qs)
            med = float(np.median([size(r, pre, h) for r in rs])) if rs else np.inf
            row[f"exploding_{pre[0]}"] = sum(size(r, pre, h) > 100 * med for r in rs)
            row[f"quad_fail_{pre[0]}"] = sum(quad_ok(r, pre, h) is False for r in rs)
            bn, row[f"Q_{pre[0]}"] = b_noise(qs) if qs else (None, None)
            row[f"C_le0_{pre[0]}"] = bool(qs) and bn is None
            row[name] = None if row[f"exploding_{pre[0]}"] or row[f"quad_fail_{pre[0]}"] else bn
        out["windows"].append(row)
    for r in (r for r in recs if r["kind"] == "brute"):
        x = {"step": r["step"], "val": val_at(result, r["step"])}
        for tag, name in (("", "B_simple"), ("_P", "B_P")):
            S, G2 = st(r, tag)
            x[name] = S / G2 if G2 > 0 else None
        out["brute"].append(x)
    return out


def readout(out, scan):
    """Each estimator at the window holding the run's first crossing of each target (the first validation step at or
    below it), over the scan's B_crit there."""
    res = {}
    x, v = out["val_points"]
    for L in TARGETS:
        cross = next((int(s_) for s_, y in zip(x, v) if y <= L), None)
        w = next((r for r in out["windows"] if cross is not None and r["step_lo"] <= cross < r["step_end"]), None)
        bc = scan[str(L)]["B_crit"]
        res[str(L)] = {"B_crit": bc, "crossing_step": cross, "window": w and [w["step_lo"], w["step_hi"]],
                       **{k: (w[k] / bc if w and w.get(k) else None) for k in ("B_simple", "B_P", "B_noise_P", "B_noise_E")}}
    return res


def draw(out, scan, name):
    import matplotlib.pyplot as plt
    sys.path.insert(0, os.path.join(HERE, "..", ".."))
    import plot_style as ps
    fig, axs = ps.figure(ncols=2)
    ax, cell = axs[0], axs[1]
    W = out["windows"]
    for key, c, m, lab in (("B_simple", ps.C.grey, "o", r"$B_{\rm simple}$"),
                           ("B_P", ps.C.blue, "o", r"$B_{P}$"),
                           ("B_noise_E", ps.C.green, "s", r"$B_{\rm noise}$"),
                           ("B_noise_P", ps.C.vermillion, "s", r"$B_{{\rm noise},P}$")):
        pts = [(x["val"], x[key]) for x in W if x.get(key) and 0 < x[key] <= TOP]
        if pts:
            ax.plot(*zip(*pts), m + "-", color=c, ms=3, lw=0.8, label=lab)
        off = [x["val"] for x in W if x.get(key) and x[key] > TOP]   # a window set by one exploding chunk read
        if off:
            ax.plot(off, [0.6 * TOP] * len(off), "^", color=c, ms=6)
    for key, c, lab in (("B_simple", ps.C.grey, r"$B_{\rm simple}$, independent batches"),
                        ("B_P", ps.C.blue, r"$B_{P}$, independent batches")):
        pts = [(x["val"], x[key]) for x in out["brute"] if x.get(key) and x[key] > 0]
        if pts:
            ax.plot(*zip(*pts), "D", mfc="none", color=c, label=lab)
    Ls = [float(L) for L in TARGETS]
    bc = [scan[str(L)]["B_crit"] for L in TARGETS]
    lo = [scan[str(L)]["B_crit"] - scan[str(L)]["B_crit_trial_q16_50_84"][0] for L in TARGETS]
    hi = [scan[str(L)]["B_crit_trial_q16_50_84"][2] - scan[str(L)]["B_crit"] for L in TARGETS]
    ax.errorbar(Ls, bc, yerr=[lo, hi], fmt="*", ms=9, color="k", label=r"$B_{\rm crit}$, batch-size scan")
    ax.axhline(16384, color=ps.C.purple, ls=":", label="canonical batch 16384")
    if any(x.get(k) and x[k] > TOP for x in W for k in ("B_simple", "B_P", "B_noise_E", "B_noise_P")):
        ax.plot([], [], "^", color="k", ms=6, label=r"off scale ($>10^6$)")
    ax.set_yscale("log")
    ax.set_ylim(1, TOP)
    ax.invert_xaxis()
    ax.set_xlabel(r"validation loss $\mathcal{L}_{\rm val}$")
    ax.set_ylabel(r"batch size $B$")
    ps.legend_cell(cell, [ax])
    ps.save(fig, f"{HERE}/figs/{name}")


def selfcheck():
    # a window whose Q(b) = 2 (1 + 500 / b) gives B_noise 500; curv() inverts the symmetric pair
    qs = [{b: 2 * (1 + 500 / b) for b in BS}] * 3
    assert abs(b_noise(qs)[0] / 500 - 1) < 1e-9
    r = {f"P_dL_s0.1_b{b}": 0.1 * 3 - 0.01 * 2 for b in BS}
    r.update({f"P_dL_s-0.1_b{b}": -0.1 * 3 - 0.01 * 2 for b in BS})
    assert all(abs(v - 2) < 1e-9 for v in curv(r, "P_", 0.1).values())
    rec = {"b_small": 10, "b_big": 80, "muon_g2_small": 3.0, "muon_g2_big": 1.25, "adamw_g2_small": 0.0,
           "adamw_g2_big": 0.0, "muon_P_g2_small": 6.0, "muon_P_g2_big": 2.5, "adamw_P_g2_small": 0.0,
           "adamw_P_g2_small": 0.0, "adamw_P_g2_big": 0.0}
    assert st(rec) == noise_scale_terms(3.0, 1.25, 10, 80) and st(rec, "_P") == noise_scale_terms(6.0, 2.5, 10, 80)
    # the listed-apart rules: an exploding read and a failed quadratic check empty their window's B_noise
    def rec_(q, h=0.1, A=3.0, half=None):
        r = {"kind": "chunk", "step": 0, "b_small": 2048, "b_big": 16384}
        for b in BS:
            for s_ in (h, -h):
                r[f"P_dL_s{s_:g}_b{b}"] = s_ * A - s_ * s_ * q(b)
            if half is not None:
                for s_ in (h / 2, -h / 2):
                    r[f"P_dL_s{s_:g}_b{b}"] = s_ * A - s_ * s_ * half(b)
        return r
    good = lambda b: 2 * (1 + 500 / b)
    res = {"validate_every": 10, "val_curve": [-1.0, -2.0]}
    recs = [rec_(good) for _ in range(19)] + [rec_(good, A=1e6)]
    for r in recs:   # A on one set, as the run writes it; the exploding read explodes in A and dL
        r.update({f"P_muon_A_b{b}": 3.0 for b in BS})
    recs[-1].update({f"P_muon_A_b{b}": 1e6 for b in BS})
    w = read(recs, res, 20, 0.1)["windows"][0]
    assert w["exploding_P"] == 1 and w["B_noise_P"] is None, w
    w = read([rec_(good) for _ in range(19)] + [rec_(good, half=lambda b: 2 * good(b))], res, 20, 0.1)["windows"][0]
    assert w["quad_fail_P"] == 1 and w["B_noise_P"] is None, w
    w = read([rec_(good) for _ in range(19)] + [rec_(good, half=good)], res, 20, 0.1)["windows"][0]
    assert w["quad_fail_P"] == 0 and abs(w["B_noise_P"] / 500 - 1) < 1e-6, w
    # a validation spike is left out of the curve; the crossing window is the one holding the first step at or
    # below the target; a short last window (half a window or more) is kept
    res = {"validate_every": 10, "val_curve": [0.0, -1.0, 5e7, -1.7, -2.1]}
    assert spikes(res) == [[30, 5e7]] and val_at(res, 30) == -1.35
    chunk = lambda st_: {"kind": "chunk", "step": st_, "b_small": 2048, "b_big": 16384}
    o = read([chunk(10 * i) for i in range(29)], res, 20, 0.1)
    assert [(w["step_lo"], w["step_hi"]) for w in o["windows"]] == [(0, 190)]   # 9 reads left: dropped
    o = read([chunk(10 * i) for i in range(30)], res, 20, 0.1)
    assert [(w["step_lo"], w["step_hi"]) for w in o["windows"]] == [(0, 190), (200, 290)]
    o = read([chunk(10 * i) for i in range(30)], res, 10, 0.1)
    assert [(w["step_lo"], w["step_hi"]) for w in o["windows"]] == [(0, 90), (100, 190), (200, 290)]
    rd = readout(o, {str(L): {"B_crit": 1.0} for L in TARGETS})
    assert rd["-1.66"]["crossing_step"] == 40 and rd["-1.66"]["window"] == [0, 90], rd
    assert rd["-2.08"]["crossing_step"] == 50 and rd["-2.3"]["window"] is None, rd
    o = read([chunk(10 * i) for i in range(30)], {"validate_every": 10, "val_curve": [0.0] * 29 + [-2.4]}, 20, 0.1)
    assert readout(o, {str(L): {"B_crit": 1.0} for L in TARGETS})["-2.3"]["window"] == [200, 290]  # stop at 300
    print("selfcheck OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("noise", nargs="?")
    ap.add_argument("result", nargs="?")
    ap.add_argument("--name", default="pretrain_precond")
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--h", type=float, default=0.1)
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    if a.selfcheck:
        selfcheck()
        sys.exit(0)
    scan = json.load(open(f"{HERE}/data/cbs_readout.json"))
    out = read(json.load(open(a.noise)), json.load(open(a.result)), a.window, a.h)
    out["readout"] = readout(out, scan)
    json.dump(out, open(f"{HERE}/data/{a.name}.json", "w"), indent=1)
    for x in out["windows"]:
        print(f"{x['step_lo']:5d}-{x['step_hi']:5d} val {x['val']:.3f} " + " ".join(
            f"{k} {x[k]:.4g}" if x.get(k) is not None else f"{k} -" for k in ("B_simple", "B_P", "B_noise_E", "B_noise_P")))
    for x in out["brute"]:
        print("brute", x)
    out["listed_apart"] = {k: sum(bool(x.get(k)) for x in out["windows"])
                           for k in ("exploding_P", "exploding_E", "quad_fail_P", "quad_fail_E", "C_le0_P", "C_le0_E")}
    print("LISTED_APART " + json.dumps(out["listed_apart"]))
    print("READOUT " + json.dumps(out["readout"]))
    draw(out, scan, a.name)
    # last line: the claims' JSON (verify_claims.py), targets keyed without a dot
    print(json.dumps({**{"t" + str(L).replace("-", "").replace(".", "").ljust(3, "0"): v
                         for L, v in zip(TARGETS, out["readout"].values())},
                      "B_P": [x["B_P"] for x in out["windows"]], "val": [x["val"] for x in out["windows"]],
                      "val_spikes": out["val_spikes"], "listed_apart": out["listed_apart"]}))
