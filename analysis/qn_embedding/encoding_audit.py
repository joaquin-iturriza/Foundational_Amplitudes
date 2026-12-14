"""What each entry of the particle encoding (Def. def:enc) adds, over the species the catalog_v4 pretraining encodes.

The canonical encoding (fa-canonical-setup: spin, colour, generation one-hot, massless flag, standardized; the linear
embed, particle_encoder_hidden 0) is built by particle_ids.build_property_matrix. Over the species rows (the SM table
with catalog_v4's massless b, D130, and the top at the heavy-quark layer's masses, D102) it reports per entry:
  unique_pairs: the species pairs whose encoded vectors differ in this entry's columns only (removing it merges them);
  unexplained: the share of the entry's variance over the species that no affine function of the other entries'
    columns reproduces (1 - R^2 of a least-squares fit, summed over the entry's columns). 0 means that, through the
    linear embed W x + b, the entry adds no direction the others do not already span: removing it leaves the set of
    reachable embeddings unchanged;
  the rank of the centred matrix after each candidate removal (a pID token per species has rank n_species - 1).
The mass column is read as its table value; under data.dimensionless_inputs every massive row of an event is shifted
by the same -log10 sqrt(s_hat) (wrappers._apply_dimless_mass), which leaves within-event separations as they are.

    python3 analysis/qn_embedding/encoding_audit.py [--out analysis/qn_embedding/out]
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
import particle_ids as P  # noqa: E402
sys.path.insert(0, os.path.join(REPO, "tools"))

NAMES = {21: "g", 22: "gamma", 23: "Z", 24: "W+", -24: "W-", 25: "H", 1: "d", -1: "dbar", 2: "u", -2: "ubar",
         3: "s", -3: "sbar", 4: "c", -4: "cbar", 5: "b(4.7)", -5: "bbar(4.7)", 6: "t", -6: "tbar",
         11: "e-", -11: "e+", 13: "mu-", -13: "mu+", 15: "tau-", -15: "tau+",
         12: "nu_e", -12: "nu_e~", 14: "nu_mu", -14: "nu_mu~", 16: "nu_tau", -16: "nu_tau~",
         P.MASSLESS_B_PDG: "b", -P.MASSLESS_B_PDG: "bbar"}
for _m in P.HEAVY_QUARK_MASSES_GEV:
    NAMES[6000000 + _m], NAMES[-(6000000 + _m)] = f"t({_m})", f"tbar({_m})"

# the 9 physical entries of Def. def:enc and the canonical columns each became (C2(R) and the colour charge are
# replaced by the colour-rep one-hot, expand_color_onehot)
ENTRY_OF = {"charge": "Q", "log10_mass_gev": "mass", "is_massless": "mass", "weak_isospin_t3": "T3",
            "baryon_number": "B", "lepton_number": "L"}
ENTRIES = ["Q", "spin", "mass", "T3", "B", "L", "colour rep.", "generation"]


def entry(col):
    if col.startswith("spin_"):
        return "spin"
    if col.startswith("color_"):
        return "colour rep."
    if col.startswith("gen_is_"):
        return "generation"
    return ENTRY_OF[col]


def species(v4=True, heavy_tops=True):
    """catalog_v4's species: the SM rows, the b massless (D130), plus the top at 50/300/600 GeV (H3, D102)"""
    pdgs = [p for p in P.SM_PDGS if not (v4 and abs(p) == 5)]
    if v4:
        pdgs += [P.MASSLESS_B_PDG, -P.MASSLESS_B_PDG]
    if heavy_tops:
        pdgs += [s * (6000000 + m) for m in P.HEAVY_QUARK_MASSES_GEV for s in (1, -1)]
    return pdgs


def unexplained(X, cols, others):
    """1 - R^2 of the affine least-squares fit of X[:, cols] on X[:, others], over the columns' summed variance"""
    Y = X[:, cols] - X[:, cols].mean(0)
    tot = float((Y ** 2).sum())
    if tot < 1e-12:
        return None          # constant over the species: carries nothing
    A = np.column_stack([X[:, others], np.ones(len(X))])
    res = Y - A @ np.linalg.lstsq(A, Y, rcond=None)[0]
    return float((res ** 2).sum()) / tot


def crank(X):
    return int(np.linalg.matrix_rank(X - X.mean(0), tol=1e-6))


def audit(pdgs):
    mat, names = P.build_property_matrix(spin_onehot=True, color_onehot=True, is_massless=True, standardize=True,
                                         generation_onehot=True)
    X = np.array([mat[P.GLOBAL_PDG_IDX[p]] for p in pdgs], dtype=np.float64)
    groups = {e: [j for j, c in enumerate(names) if entry(c) == e] for e in ENTRIES}
    dead = [names[j] for j in range(len(names)) if np.ptp(X[:, j]) < 1e-9]
    out = {"species": [NAMES[p] for p in pdgs], "columns": names, "constant_columns": dead,
           "rank_qn": crank(X), "rank_pid": len(pdgs) - 1, "entries": {}}
    same = [(a, b) for a, b in itertools.combinations(range(len(pdgs)), 2) if np.allclose(X[a], X[b])]
    out["identical_pairs"] = [[NAMES[pdgs[a]], NAMES[pdgs[b]]] for a, b in same]
    for e, cols in groups.items():
        others = [j for j in range(len(names)) if j not in cols]
        pairs = [[NAMES[pdgs[a]], NAMES[pdgs[b]]] for a, b in itertools.combinations(range(len(pdgs)), 2)
                 if np.allclose(X[a, others], X[b, others]) and not np.allclose(X[a, cols], X[b, cols])]
        out["entries"][e] = {"columns": [names[j] for j in cols], "unique_pairs": pairs,
                             "unexplained": unexplained(X, cols, others),
                             "rank_without": crank(X[:, others])}
    # candidate removals, cumulative: the linear relations Q = T3 + (B - L)/2 and B = (n_3 - n_3bar)/3
    keep = lambda drop: [j for j in range(len(names)) if entry(names[j]) not in drop and names[j] not in dead]
    out["removals"] = {"+".join(d) or "none": {"rank": crank(X[:, keep(d)]),
                                               "distinct": len({tuple(np.round(r, 6)) for r in X[:, keep(d)]})}
                       for d in [(), ("B",), ("B", "L"), ("Q", "B"), ("Q", "L"), ("B", "L", "Q")]}
    # the relations themselves, on the raw table (unstandardized)
    raw = {p: P.PARTICLE_PROPERTIES[p] for p in pdgs}
    rel = max(abs(v[0] - (v[3] + (v[4] - v[5]) / 2)) for v in raw.values())
    relB = max(abs(v[4] - v[6] / 3) for v in raw.values())
    out["max_abs_Q_minus_T3_plus_halfBminusL"] = rel
    out["max_abs_B_minus_colourcharge_over_3"] = relB
    out["n_species"] = len(pdgs)
    return out, X, names


def figure(res, base):
    import plot_style as ps
    fig, (a, b) = ps.figure(ncols=2)
    labels = [r"$Q$", r"$s$", r"$m$", r"$T_3$", r"$B$", r"$L$", "col", "gen"]
    x = np.arange(len(ENTRIES))
    n = [len(res["entries"][e]["unique_pairs"]) for e in ENTRIES]
    u = [res["entries"][e]["unexplained"] or 0.0 for e in ENTRIES]
    a.bar(x, n, color=ps.C.blue, label="species pairs only\nthis entry tells apart")
    a.set_xticks(x, labels)
    a.set_ylabel("species pairs")
    ps.legend(a, "upper left")
    b.bar(x, u, color=ps.C.vermillion, label="share of the entry's variance\nno linear map of the others gives")
    b.set_xticks(x, labels)
    b.set_ylabel(r"unexplained share $1-R^2$")
    ps.legend(b, "upper left")
    for ax in (a, b):
        ax.set_xlabel(r"entry ($s$ spin, $m$ mass)")
    ps.save(fig, base)


TEX = {21: "g", 22: r"\gamma", 23: "Z", 24: "W^+", -24: "W^-", 25: "H", 1: "d", -1: r"\bar d", 2: "u",
       -2: r"\bar u", 3: "s", -3: r"\bar s", 4: "c", -4: r"\bar c", 6: "t_{172.5}", -6: r"\bar t_{172.5}",
       11: "e^-", -11: "e^+", 13: r"\mu^-", -13: r"\mu^+", 15: r"\tau^-", -15: r"\tau^+", 12: r"\nu_e",
       -12: r"\bar\nu_e", 14: r"\nu_\mu", -14: r"\bar\nu_\mu", 16: r"\nu_\tau", -16: r"\bar\nu_\tau",
       P.MASSLESS_B_PDG: "b", -P.MASSLESS_B_PDG: r"\bar b"}
for _m in P.HEAVY_QUARK_MASSES_GEV:
    TEX[6000000 + _m], TEX[-(6000000 + _m)] = f"t_{{{_m}}}", rf"\bar t_{{{_m}}}"
XT = [r"$Q$", r"$s$", r"$m$", r"$T_3$", r"$B$", r"$L$", r"$R_c$", r"$n_g$"]   # ENTRIES' order


def pair_rows(pdgs, X, names, most=2):
    """The species pairs that differ in at most `most` entries, each with the entries it differs in: removing every
    one of them merges the pair (Joaquin 2026-11-28: "which particles they differentiate from each other"). A pair and
    its charge conjugate are one row (the same entries tell both apart); rows ordered by the entries they differ in."""
    groups = {e: [j for j, c in enumerate(names) if entry(c) == e] for e in ENTRIES}
    conj = lambda p: p if p in (21, 22, 23, 25) else -p
    seen, rows = set(), []
    for a, b in itertools.combinations(range(len(pdgs)), 2):
        d = [e for e in ENTRIES if not np.allclose(X[a, groups[e]], X[b, groups[e]])]
        pa, pb = pdgs[a], pdgs[b]
        key, ckey = frozenset((pa, pb)), frozenset((conj(pa), conj(pb)))
        if len(d) > most or key in seen:
            continue
        seen |= {key, ckey}
        if sum(p > 0 for p in (pa, pb)) < sum(conj(p) > 0 for p in (pa, pb)):   # the particle side of the two
            pa, pb = conj(pa), conj(pb)
        pa, pb = sorted((pa, pb), key=lambda p: (abs(p) if abs(p) < 10 ** 6 else 6 + abs(p) % 10 ** 6 / 1e3, p < 0))
        rows.append({"pair": f"${TEX[pa]}$, ${TEX[pb]}$", "entries": d})
    return sorted(rows, key=lambda r: (len(r["entries"]), [ENTRIES.index(e) for e in r["entries"]]))


def pair_figure(rows, base):
    from tools.plot import draw
    recs = [{"panel": 0, "row": r["pair"], "arm": "alone" if len(r["entries"]) == 1 else "two",
             "x": ENTRIES.index(e)} for r in rows for e in r["entries"]]
    draw({"kind": "rows", "out": base, "records": recs, "panels": [{}], "row_in": 0.15, "band": 3,
          # grey and black: the ablation figures' arm colours mean encodings, these mark how many entries differ
          "arms": {"alone": {"label": "only entry that differs", "color": "black", "marker": "o"},
                   "two": {"label": "one of two entries that differ", "color": "grey", "marker": "D",
                           "open": True}},
          "xticks": list(range(len(ENTRIES))), "xticklabels": XT, "xlim": [-0.5, len(ENTRIES) - 0.5],
          "legend": "upper right", "legend_pt": "min"})   # x: the entries by their symbols, no axis phrase


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "analysis/qn_embedding/out"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    res, X, names = audit(species())
    res_sm, _, _ = audit(species(v4=False, heavy_tops=False))
    json.dump({"catalog_v4": res, "sm_table_v3_b": res_sm}, open(os.path.join(args.out, "encoding_audit.json"), "w"),
              indent=1)
    with open(os.path.join(args.out, "encoding_table.tsv"), "w") as f:
        f.write("species\t" + "\t".join(names) + "\n")
        for s, r in zip(res["species"], X):
            f.write(s + "\t" + "\t".join(f"{v:.3f}" for v in r) + "\n")
    for e in ENTRIES:
        d = res["entries"][e]
        print(f"{e:12s} unexplained={d['unexplained']} rank_without={d['rank_without']} "
              f"unique={len(d['unique_pairs'])}: {d['unique_pairs']}")
    print("rank qn", res["rank_qn"], "rank pid", res["rank_pid"], "constant", res["constant_columns"])
    print("identical", res["identical_pairs"])
    print("removals", res["removals"])
    print("Q-(T3+(B-L)/2)", res["max_abs_Q_minus_T3_plus_halfBminusL"], "B-col/3", res["max_abs_B_minus_colourcharge_over_3"])
    figure(res, os.path.join(args.out, "qn_entry_audit"))
    rows = pair_rows(species(), X, names)
    res["pair_rows"] = rows
    json.dump({"catalog_v4": res, "sm_table_v3_b": res_sm}, open(os.path.join(args.out, "encoding_audit.json"), "w"),
              indent=1)
    for r in rows:
        print(f"{r['pair']:40s} {' '.join(r['entries'])}")
    assert not any(e == "B" for r in rows for e in r["entries"]), "B now tells a pair apart: revisit D630's removal"
    pair_figure(rows, os.path.join(args.out, "qn_entry_pairs"))


if __name__ == "__main__":
    main()
