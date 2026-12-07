"""Corner plot of the one-loop pools in s, t, u with V/B and V/B - U (plan loop_transfer_uudd step 32; Joaquin
2026-12-07 17:22, D876: "Can you do a corner plot of the distributions of 2 to 2 1 loop data in terms of s t and u after
doing V/B (and maybe V/B-U) to see if there is anything to transfer?").

Pools: the parent ltu_pre_vb_L22's five one-loop 2->2 pools (recipes/ltu_mk_L22.yaml) and the u u~ -> d d~ g target
(recipes/transfer_probe_uubar_ddbarg_qcdborn_nlo.yaml), their test role (5000 events each), the exact files
datagen.pool_path names. Per event, rows in pool order (beams first): s_hat = (p1+p2)^2, t = (p1-p3)^2, u = (p1-p4)^2
(p3, p4 the first two final legs: d d~ in the target), V/B from the pool's Born sidecar, U = loop_factor's U with the
flags of the V/B - U runs (forward true, soft_x0 0.7; the target's colour correlations from its .cc_born.npy sidecar).

    python analysis/loop_transfer_uudd/stu_corner.py read    # on CC, as a CPU job: site run --job ccin2p3 FA -- ...
    python analysis/loop_transfer_uudd/stu_corner.py plot    # locally, from data/stu_corner.npz
"""
import base64
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
NPZ = os.path.join(HERE, "data", "stu_corner.npz")
PARENT_SPEC, TARGET_SPEC = "recipes/ltu_mk_L22.yaml", "recipes/transfer_probe_uubar_ddbarg_qcdborn_nlo.yaml"
LAB = {"ee_uu_nlo": r"$e^+e^-\to u\bar u$", "uubar_ddbar_qcdborn_nlo": r"$u\bar u\to d\bar d$",
       "uubar_ZZ_nlo": r"$u\bar u\to ZZ$", "uubar_ttbar_qcdborn_nlo": r"$u\bar u\to t\bar t$",
       "gg_ttbar_nlo": r"$gg\to t\bar t$", "uubar_ddbarg_qcdborn_nlo": r"$u\bar u\to d\bar d g$"}


def dot(a, b):
    return a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)


def read():
    import yaml
    import datagen
    from loop_factor import loop_factor
    out, info = {}, {}
    for spec in (PARENT_SPEC, TARGET_SPEC):
        for pr in yaml.safe_load(open(os.path.join(ROOT, spec)))["processes"]:
            name = pr["name"]
            f = datagen.pool_path(name, *pr["sqrts"], "test", spec=os.path.join(ROOT, spec))
            assert os.path.exists(f), f"no test pool {f}"
            a = np.load(f, mmap_mode="r")
            n = (a.shape[1] - 1) // 5
            p = np.asarray(a[:, :4 * n], np.float64).reshape(len(a), n, 4)
            pdg = np.asarray(a[:, 4 * n:5 * n])
            V = np.asarray(a[:, -1], np.float64)
            bp = f[:-4] + ".born.npy"
            assert os.path.exists(bp), f"no Born sidecar {bp}"
            B = np.load(bp).astype(np.float64)
            assert len(B) == len(V), f"{bp}: {len(B)} rows, pool {len(V)}"
            s = dot(p[:, 0] + p[:, 1], p[:, 0] + p[:, 1])
            t = dot(p[:, 0] - p[:, 2], p[:, 0] - p[:, 2])
            u = dot(p[:, 0] - p[:, 3], p[:, 0] - p[:, 3])
            cp = f[:-4] + ".cc_born.npy"
            cc, legs = (None, None)
            if os.path.exists(cp):
                cc, legs = np.load(cp), json.load(open(cp + ".json"))["legs"]
            parts = {}
            try:
                loop_factor(p.reshape(len(p), -1), pdg, soft_x0=0.7, forward=True, cc=cc, cc_legs=legs, parts=parts)
                U = sum(np.broadcast_to(np.asarray(v, np.float64), V.shape) for v in parts.values()) if parts \
                    else np.zeros_like(V)
                uerr = None
            except (ValueError, AssertionError) as e:   # no closed form and no sidecar: U unknown, not zero
                U, uerr = np.full_like(V, np.nan), str(e)
            out[name] = np.stack([s, t / s, u / s, V / B, U], 1).astype(np.float32)
            info[name] = {"file": os.path.basename(f), "n": int(len(V)), "cc_sidecar": cc is not None,
                          "U_terms": sorted(parts), "U_error": uerr, "pdg": [int(x) for x in pdg[0]]}
    buf = io.BytesIO()
    np.savez_compressed(buf, info=json.dumps(info), **out)
    print("STUCORNER_INFO", json.dumps(info))
    print("STUCORNER", base64.b64encode(buf.getvalue()).decode())


def plot():
    # plot.py cannot: a corner grid (the lower triangle of a 5x5, every pair of variables), one file
    import plot_style as ps
    z = np.load(NPZ)
    names = list(LAB)
    cols = dict(zip(names, [ps.C.sky, ps.C.blue, ps.C.green, ps.C.orange, ps.C.purple, "black"]))
    data = {k: np.c_[np.sqrt(z[k][:, 0]), z[k][:, 1], z[k][:, 2], z[k][:, 3], z[k][:, 3] - z[k][:, 4]].astype(float)
            for k in names}
    lab = [r"$\sqrt{\hat s}$ [GeV]", r"$t/\hat s$", r"$u/\hat s$", r"$V/B$", r"$V/B-U$"]
    dvar = [r"\sqrt{\hat s}", r"(t/\hat s)", r"(u/\hat s)", r"(V/B)", r"(V/B-U)"]
    nv = len(lab)
    fig, axs = ps.figure(nv, nv)
    fig._ps_scaled = True   # read on screen as one grid, as rung_grid.py
    lo = [min(data[k][:, j].min() for k in names) for j in range(nv)]
    hi = [max(data[k][:, j].max() for k in names) for j in range(nv)]
    for i in range(nv):
        for j in range(nv):
            ax = axs[i][j]
            if j > i:
                ax.remove()   # the corner's upper triangle
                continue
            for k in names:
                x = data[k][:, j]
                if i == j:
                    ax.hist(x, bins=np.linspace(lo[j], hi[j], 41), density=True, histtype="step", color=cols[k],
                            label=LAB[k])
                else:
                    ax.scatter(x, data[k][:, i], s=1, alpha=0.3, color=cols[k], rasterized=True, linewidths=0)
            ax.set_xlim(lo[j], hi[j])
            ax.set_xlabel(lab[j])
            if i == j:
                ax.set_yscale("log")
                ax.set_ylabel(r"$(1/N)\,dN/d" + dvar[j] + "$")
            else:
                ax.set_ylim(lo[i], hi[i])
                ax.set_ylabel(lab[i])
    ps.legend(axs[0][0], "upper left")
    # the numbers beside the figure: per pool median and 5-95% of V/B and V/B - U, and the target's share inside the
    # 2->2 pools' joint range (min to max over the five parent pools) of each
    summ = {k: {lab[c]: [float(np.quantile(data[k][:, c], q)) for q in (0.05, 0.5, 0.95)] for c in (3, 4)} for k in names}
    par, tgt = names[:-1], data[names[-1]]
    for c in (3, 4):
        a, b = min(data[k][:, c].min() for k in par), max(data[k][:, c].max() for k in par)
        summ["target_inside_parent_range"] = summ.get("target_inside_parent_range", {}) | \
            {lab[c]: [a, b, float(np.mean((tgt[:, c] >= a) & (tgt[:, c] <= b)))]}
    json.dump(summ, open(os.path.join(HERE, "data", "stu_corner.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))
    ps.save(fig, os.path.join(HERE, "figs_uuddg", "uuddg_stu_corner"))


if __name__ == "__main__":
    {"read": read, "plot": plot}[sys.argv[1]]()
