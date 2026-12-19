"""extrap_explain step 10 (c) follow-up: why the fine-tunes do not recover e-e+ -> nu_e nubar_e H H's fixed-energy
dsigma reads (2026-12-18). The lead: the fine-tuning events spread over the recipe's sqrt(s) window (250-6000 GeV,
mixture sampler) while the dsigma events sit at 365/500/1000/3000 GeV. The check: on the target's own test pool (same
sampler as its training events), the per-event log ratio r = ln(|M|^2_pred/|M|^2_true) binned in sqrt(s), against the
same quantity on the fixed-energy dsigma events. Own pool in the bin holding 3000 GeV as far off as the dsigma read:
the fine-tune's error at that energy; own pool fine there but dsigma off: the two pools differ, not the coverage.
The own pool is a mixture sample, not unweighted: it gives median r and median |r| per bin, never a rate; the rate
ratio ln(mean e^r) is read on the unweighted dsigma events only. The one display choice: 14 log-spaced sqrt(s) bins
over the recipe's window (each about +-12% wide), each dsigma energy compared with the bin it falls in.

  remote --site S   on S: reads the step 10 (c) npz files ($SCRATCH/zz_s4bft_dsigma/<sweep>/) of every e-e+ cell
                    there (storyline4b.load_cell_reads' checks), prints one EE_ENERGY line
  region --site S   the same cells: which region carries the dsigma events' offset. Per dsigma energy E, the dsigma
                    events and the own-pool events in the sqrt(s) bin holding E, binned in each of REGION's observables
                    on the dsigma events' deciles at E: per bin n and median r of each pool. An observable along which
                    the two pools agree bin by bin while the dsigma events sit where the own pool has few explains the
                    offset by coverage. Prints one EE_REGION line.
  selftest
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import storyline4b as S  # noqa: E402

T = "v4_epem_hhvevex"
NBINS = 14


def edges():
    import yaml
    lo, hi = yaml.safe_load(open(os.path.join(ROOT, f"recipes/catalog_v4_datasaving_{T}.yaml")))["processes"][0]["sqrts"]
    return np.geomspace(float(lo), float(hi), NBINS + 1)


def stats(r, rate=False):
    """r: per-event ln ratio -> n, median r, median |r|; with rate (unweighted events at one energy only) also
    ln(mean e^r), the log of the predicted over the true total"""
    r = np.asarray(r, float)
    if not len(r):
        return {"n": 0}
    o = {"n": int(len(r)), "med": float(np.median(r)), "m": float(np.median(np.abs(r)))}
    if rate:
        o["ln_rate"] = float(np.log(np.mean(np.exp(r))))
    return o


def by_energy(sh, r, e):
    i = np.digitize(sh, e) - 1
    return [stats(r[i == b]) for b in range(len(e) - 1)]


def read_cell(d, e):
    z = S.load_cell_reads(d, T)
    own, ds = z[T], z[S.DSIGMA[T]]
    sh_o, r_o = S.read_momenta(own)[2], np.asarray(own["q"], float) - np.asarray(own["t"], float)
    sh_d, r_d = S.read_momenta(ds)[2], np.asarray(ds["q"], float) - np.asarray(ds["t"], float)
    E = np.unique(np.round(sh_d))
    return {"own_bins": by_energy(sh_o, r_o, e), "own_all": stats(r_o),
            "bin_of": {str(int(x)): int(np.digitize(x, e) - 1) for x in E},   # the own-pool bin holding each energy
            "dsigma": {str(int(x)): stats(r_d[np.round(sh_d) == x], rate=True) for x in E}}


def remote(site, read=None, tag="EE_ENERGY"):
    import siteconf
    e = edges()
    cells = {k: v for k, v in json.load(open(S.FT_CELLS)).items() if v["site"] == site and f"_{T}_" in k}
    out = {}
    for k in sorted(cells):
        try:
            out[k] = (read or read_cell)(os.path.join(siteconf.SCRATCH, S.FT_DSIGMA, k), e)
        except (OSError, KeyError, ValueError) as x:   # listed by name, never dropped
            out[k] = {"error": f"{type(x).__name__}: {x}"}
    print(tag + " " + json.dumps({"site": site, "edges": e.tolist(), "cells": out}))


MZ = 91.1876
# the neutrino pair's mass over m_Z (Z H H with Z -> nu nu~ at 1, W W fusion far above), the more forward neutrino's
# 1 - |cos theta| to the beam (W W fusion's neutrinos go forward), the Higgs pair's mass over sqrt(s) and its rapidity
REGION = ("m_nn_over_mZ", "fwd_nu", "m_hh_over_sqrts", "y_hh")
# fwd_nu on fixed log bins (the dsigma events' deciles crowd within 1e-3 of the beam at 3000 GeV, first read
# FA-ccin2p3-397ca91d), so both pools' coverage reads off one axis; open below and above
FIXED = {"fwd_nu": np.geomspace(1e-7, 1, 15)}


def region_obs(mom, fin, sh):
    fs = mom[:, 2:]
    nn = fs[:, np.isin(fin, (12, -12))]
    if nn.shape[1] != 2:
        raise ValueError(f"final PDG ids {fin.tolist()}: not two nu_e")
    q = nn.sum(1)
    m = lambda v: np.sqrt(np.maximum(v[..., 0] ** 2 - (v[..., 1:] ** 2).sum(-1), 0))
    # 1 - |cos theta| = p_T^2 / (|p| (|p| + |p_z|)): no cancellation for a neutrino along the beam
    p = np.linalg.norm(nn[..., 1:], axis=-1)
    fwd = (nn[..., 1] ** 2 + nn[..., 2] ** 2) / np.maximum(p * (p + np.abs(nn[..., 3])), 1e-300)
    hh = S.observables(mom, fin, "multih")
    return {"m_nn_over_mZ": m(q) / MZ, "fwd_nu": fwd.min(1), "m_hh_over_sqrts": hh["msys"] / sh, "y_hh": hh["y_hh"]}


def region_cell(d, e):
    z = S.load_cell_reads(d, T)
    own, ds = z[T], z[S.DSIGMA[T]]
    (mo, po, so), (md, pd, sd) = S.read_momenta(own), S.read_momenta(ds)
    ro, rd = np.asarray(own["q"], float) - np.asarray(own["t"], float), np.asarray(ds["q"], float) - np.asarray(ds["t"], float)
    Oo, Od = region_obs(mo, po[0, 2:], so), region_obs(md, pd[0, 2:], sd)
    out = {}
    for E in np.unique(np.round(sd)):
        b = np.digitize(E, e) - 1
        so_, sd_ = (np.digitize(so, e) - 1) == b, np.round(sd) == E
        per = {}
        for k in REGION:
            if k in FIXED:
                ed = np.concatenate([[-np.inf], FIXED[k], [np.inf]])
            else:
                ed = np.unique(np.quantile(Od[k][sd_], np.linspace(0, 1, 11)))
                ed[0], ed[-1] = -np.inf, np.inf
            io, idd = np.digitize(Oo[k][so_], ed) - 1, np.digitize(Od[k][sd_], ed) - 1
            per[k] = {"edges": ed[1:-1].tolist(), "own": [stats(ro[so_][io == i]) for i in range(len(ed) - 1)],
                      "dsigma": [stats(rd[sd_][idd == i]) for i in range(len(ed) - 1)],
                      "own_q": np.quantile(Oo[k][so_], (0.1, 0.5, 0.9)).tolist() if so_.any() else None}
        out[str(int(E))] = {"own_n": int(so_.sum()), "obs": per}
    return out


from mimic_measure import NMIN as NMIN_FIG   # a bin's median drawn from at least this many events (the study's profile rule, 10)
SITES = ("ccin2p3", "jeanzay")


def region_cells():
    """every e-e+ cell read (both sites' data/ee_region_<site>.json; 6 pretrainings and 2 from-scratch arms x 3 D)"""
    c = {}
    for s in SITES:
        c.update(json.load(open(os.path.join(HERE, "data", f"ee_region_{s}.json")))["cells"])
    return c


def region_ylim(cells, energies=("1000", "3000")):
    """one median-panel y range over every cell drawn (repo review: a fixed range clipped D = 10)"""
    y = [x["med"] for v in cells.values() for E in energies for pool in ("own", "dsigma")
         for x in v[E]["obs"]["fwd_nu"][pool] if x["n"] >= NMIN_FIG]
    lo, hi = min(y + [0.0]), max(y + [0.0])
    return [lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo)]


def region_fig(cell, cells, ylim, energies=("1000", "3000")):
    """figs/ee_region_fwd_nu: per dsigma energy (columns), the median r = ln(|M|^2_pred/|M|^2_true) per bin of
    1 - |cos theta| of the more forward neutrino (top) and each pool's share of its events per bin (bottom), for the
    fixed-energy MadEvent dsigma events and the own test pool's events in the sqrt(s) bin holding that energy"""
    from tools.plot import draw as pdraw
    v = cells[cell]
    arms = {"own": {"label": "own test pool, $\\sqrt{s}$ bin of this energy",
                    "color": "blue", "marker": "o"},
            "dsigma": {"label": "MadEvent events at this energy", "color": "vermillion", "marker": "s", "line": "--"}}
    recs, panels = [], []
    for row in ("med", "share"):
        for E in energies:
            o = v[E]["obs"]["fwd_nu"]
            ed = np.concatenate([[FIXED["fwd_nu"][0] / np.sqrt(10)], o["edges"], [FIXED["fwd_nu"][-1] * np.sqrt(10)]])
            xc = np.sqrt(ed[:-1] * ed[1:])
            i = len(panels)
            for pool in ("own", "dsigma"):
                st = o[pool]
                N = sum(x["n"] for x in st)
                for b, x in enumerate(st):
                    if row == "med" and x["n"] >= NMIN_FIG:
                        recs.append({"panel": i, "arm": pool, "x": float(xc[b]), "y": x["med"]})
                    elif row == "share" and x["n"] > 0:
                        recs.append({"panel": i, "arm": pool, "x": float(xc[b]), "y": x["n"] / N})
            panels.append({"label": f"$\\sqrt{{s}}={E}$ GeV", "xlabel": r"$1-|\cos\theta_\nu|$ of the more forward neutrino",
                           "ylabel": {"med": r"$\mathrm{med}\,\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})$ in the bin",
                                      "share": "share of the sample's events in the bin"}[row],
                           **({"yscale": "log"} if row == "share" else {"ylim": ylim})})   # one y range over every figure (cold read, repo review)
    base = os.path.join(HERE, "figs", "ee_region_fwd_nu_" + cell[len("s4bft_"):])
    pdraw({"kind": "panels", "out": base, "records": recs, "arms": arms, "panels": panels, "ncols": len(energies),
           "sharey": False, "xscale": "log", "xlim": [2e-5, 1], "panel_loc": "lower right", "legend_panel": 2, "legend": "upper left"})
    return base


def region_figs():
    c = region_cells()
    # one y range over the 18 fine-tunes, one over the 6 from-scratch reads (theirs reach -18: shared, they flatten the fine-tunes)
    yl = {g: region_ylim({k: v for k, v in c.items() if k.startswith("s4bft_scr_") == g}) for g in (True, False)}
    return [os.path.basename(region_fig(k, c, yl[k.startswith("s4bft_scr_")])) for k in sorted(c)]


def selftest():
    e = edges()
    assert np.isclose(e[0], 250) and np.isclose(e[-1], 6000) and len(e) == NBINS + 1
    sh = np.array([300, 350, 2600, 2900, 5000.])
    b = by_energy(sh, np.log([1, 1, 0.5, 0.5, 2]), e)
    assert sum(x["n"] for x in b) == 5 and b[np.digitize(2600, e) - 1]["n"] == 2 and "ln_rate" not in b[0]
    s = stats(np.log([0.5, 0.5]), rate=True)
    assert np.isclose(s["ln_rate"], np.log(0.5)) and np.isclose(s["m"], np.log(2))
    # one event: e+ e- -> H H nu nu~ with the neutrinos back to back along z (1 - |cos| = 0, m_nn = their energy sum)
    E = 500.
    mom = np.zeros((1, 6, 4))
    mom[0, 0] = [E / 2, 0, 0, E / 2]; mom[0, 1] = [E / 2, 0, 0, -E / 2]
    mom[0, 2] = [100, 0, 30, 0]; mom[0, 3] = [100, 0, -30, 0]
    mom[0, 4] = [50, 0, 0, 50]; mom[0, 5] = [50, 0, 0, -50]
    o = region_obs(mom, np.array([25, 25, 12, -12]), np.array([E]))
    assert o["fwd_nu"][0] == 0 and np.isclose(o["m_nn_over_mZ"][0], 100 / MZ) and np.isclose(o["m_hh_over_sqrts"][0], 0.4)
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["remote", "region", "region_fig", "selftest"])
    ap.add_argument("--site")
    a = ap.parse_args()
    {"selftest": selftest, "remote": lambda: remote(a.site), "region": lambda: remote(a.site, region_cell, "EE_REGION"),
     "region_fig": lambda: print(region_figs())}[a.cmd]()
