#!/usr/bin/env python3
"""Colour-correlated Borns of a one-loop pool (plan loop_r step 8): per event <M0|T_I.T_J|M0>/<M0|M0> for every pair of
coloured legs, the matrix loop_factor.colour_matrix holds in closed form where the Born has one colour structure.

Route: MadGraph's own Born, its colour-flow amplitudes JAMP_a per helicity from MadGraph's Python export (the `check`
command's evaluator, process_checks.MatrixElementEvaluator, output='jamp') in MadGraph's colour basis {c_a}; each c_a
is built as an explicit SU(3) tensor over the external colour indices, the colour charges act on it as the generators
of each leg's representation (3: t, 3bar: -t^T, 8: -i f; an incoming leg is its crossed outgoing one, as MadGraph's
basis already writes it), and
    <M0|T_I.T_J|M0> = sum_hel sum_ab JAMP_a^* <c_a|T_I.T_J|c_b> JAMP_b,   <M0|M0> = the same with <c_a|c_b>.
Chosen over MadFKS's sborn_sf (it needs an aMC@NLO output and its Fortran per process; its link normalisation carries
MadDipole's signs and 1/2) because it needs no compilation and every number is checked here: <c_a|c_b> against
MadGraph's colour matrix, <M0|M0> against MadGraph's |M|^2 and against the pool's Born sidecar (MadLoop's Born, so the
amplitude and the parameters are the pool's), colour conservation sum_J T_I.T_J = 0 (diagonal T_I^2 = C_I) per event.

Sidecar: <pool>.cc_born.npy, float64 (N, n_col, n_col), the coloured legs (massive ones too) in the pool's row order,
row i of the pool -> sidecar[i]; identity record <pool>.cc_born.npy.json {pool_identity, n_rows, legs (row indices of
the coloured legs), pdg, process, checks}.

    python tools/colour_born.py <mg entry> [<pool.npy> ...]   (mg5_pipeline_final names, e.g. v4_uu_guu_qcdborn_nlo;
                                                               no pool: every pool of the entry on this site)
    python tools/colour_born.py --report                       (every written sidecar re-read: its checks, one line)
A sidecar is written only when every row passes every check (TOL, BORN_TOL; with --n, none is written).
"""
import argparse
import json
import os
import re
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mg5_pipeline_final as mg   # noqa: E402
import nlo_conventions as C       # noqa: E402
import nlo_virtual_pipeline as V  # noqa: E402

TOL = 1e-10   # colour conservation and the Casimir, per event, relative to <M0|M0>
# |M0|^2 here against the pool's Born sidecar (MadLoop's), relative: measured on CC (CPU job ccj_824330f36873, 200 rows
# of the 8 of its 9 entries that have a Born sidecar, 2->2 to 2->3, pure QCD, QCD+Z, QED<=3 with a Higgs, single top): at most 8.1e-15
BORN_TOL = 1e-10


def _su3():
    lam = np.zeros((8, 3, 3), complex)
    for a, (i, j) in enumerate([(0, 1), (0, 2), (1, 2)]):
        lam[[0, 3, 5][a], i, j] = lam[[0, 3, 5][a], j, i] = 1
        lam[[1, 4, 6][a], i, j], lam[[1, 4, 6][a], j, i] = -1j, 1j
    lam[2] = np.diag([1, -1, 0])
    lam[7] = np.diag([1, 1, -2]) / np.sqrt(3)
    t = lam / 2
    f = (-2j * np.einsum("aij,bjk,cki->abc", t, t, t) + 2j * np.einsum("bij,ajk,cki->abc", t, t, t)).real
    d = (2 * np.einsum("aij,bjk,cki->abc", t, t, t) + 2 * np.einsum("bij,ajk,cki->abc", t, t, t)).real
    return t, f, d


T, F, D = _su3()


def _chain(n):
    """(T^{a1}...T^{an})_{ij} as an array (8,)*n + (3, 3)."""
    m = np.eye(3, dtype=complex)
    for _ in range(n):
        m = np.einsum("...ij,ajk->...aik", m, T)
    return m


def basis_tensor(key, ext):
    """One colour-basis element (MadGraph's immutable colour string: ((name, indices), ...)) as an array over the
    external colour indices `ext` (leg numbers, in that order)."""
    ops, labels = [], {}
    lab = lambda i: labels.setdefault(i, len(labels))
    for name, idx in key:
        idx = tuple(idx)
        if name == "T":       # T(a1..an, i, j): i in 3, j in 3bar
            arr = _chain(len(idx) - 2)
        elif name == "f":
            arr = F
        elif name == "d":
            arr = D
        elif name == "Tr":
            arr = np.trace(_chain(len(idx)), axis1=-2, axis2=-1) if idx else np.array(3.0 + 0j)
        else:
            raise ValueError(f"colour object {name} not handled (SM Borns have T, f, d, Tr only)")
        ops += [arr, [lab(i) for i in idx]]
    out = [lab(i) for i in ext]
    assert len(labels) <= 52, key
    return np.einsum(*ops, out, optimize=True) if ops else np.array(1.0 + 0j)


def leg_kind(key_list, leg, colour):
    """'3', '3b' or '8' for the index of leg `leg` in the basis (|colour| from the model; for a quark the slot it sits in
    the T chains: first fundamental index 3, second 3bar)."""
    if abs(colour) == 8:
        return "8"
    for key in key_list:
        for name, idx in key:
            if name == "T" and leg in idx[-2:]:
                return "3" if idx[-2] == leg else "3b"
    raise ValueError(f"leg {leg} (colour {colour}) is in no T of the basis")


def charge(c, axis, kind):
    """sum over the generator index x of T^x_leg acting on the basis tensors c (n_b, ...) at `axis` -> (8, n_b, ...)."""
    g = {"3": T, "3b": -np.transpose(T, (0, 2, 1)), "8": -1j * F}[kind]   # (x, new, old)
    out = np.tensordot(g, c, axes=([2], [axis + 1]))                       # (x, new, n_b, ... without axis)
    return np.moveaxis(out, 1, axis + 2)


def colour_operators(keys, ext, kinds):
    """(C0, CC): C0[a, b] = <c_a|c_b>, CC[I, J, a, b] = <c_a|T_I.T_J|c_b>, and the largest |sum_I T_I c_a| (colour
    conservation of the basis, 0 for colour-singlet tensors)."""
    c = np.stack([basis_tensor(k, ext) for k in keys])             # (n_b, d_1, ..., d_n)
    nb = len(keys)
    A = [charge(c, i, kinds[i]).reshape(8, nb, -1) for i in range(len(ext))]
    cons = np.abs(sum(A)).max() / max(np.abs(c).max(), 1e-300)
    cf = c.reshape(nb, -1)
    C0 = cf.conj() @ cf.T
    CC = np.array([[np.einsum("xad,xbd->ab", a.conj(), b) for b in A] for a in A])
    return C0, CC, float(cons)


def born_process(cfg):
    """The Born generate string of a one-loop entry: its MadLoop string without the loop bracket."""
    s = re.sub(r"\s*\[[^\]]*\]", "", cfg["mg5"]).strip()
    assert s.startswith("generate ") and "[" not in s, cfg["mg5"]
    return s


class Born:
    """MadGraph's Born of a one-loop entry in Python: model, card (the standalone's patches), JAMPs per helicity."""

    def __init__(self, entry, alphas=0.118):
        # MadGraph's vendored ply writes its parser table as py.py into the working directory, which shadows the `py`
        # module (pytest breaks); everything MadGraph does here runs in a temporary directory, removed after
        cwd, tmp = os.getcwd(), tempfile.mkdtemp(prefix="ccborn_")
        os.chdir(tmp)
        try:
            self._init(entry, alphas, tmp)
        finally:
            os.chdir(cwd)
            import shutil
            shutil.rmtree(tmp)

    def _init(self, entry, alphas, tmp):
        self.cfg = V.VIRT_PROCESSES[mg.PROCESSES[entry]["virt_base"]]
        mgroot = os.path.dirname(os.path.dirname(os.path.abspath(mg.MG5_BIN)))
        if mgroot not in sys.path:
            sys.path.insert(0, mgroot)
        import logging
        logging.getLogger("madgraph").setLevel(logging.ERROR)
        import madgraph.interface.master_interface as mi
        import madgraph.core.helas_objects as ho
        from madgraph.various import process_checks as pc
        from models.write_param_card import ParamCardWriter
        cmd = mi.MasterCmd()
        cmd.exec_cmd(f"import model {self.cfg.get('model', 'loop_sm')}", printcmd=False)
        cmd.exec_cmd(born_process(self.cfg), printcmd=False)
        amp = cmd._curr_amps[0]
        self.me = ho.HelasMatrixElement(amp, gen_color=True)
        # the card MadLoop runs with (build_virt_standalone's patches), alpha_s as GET_ME_FULL is called (0.118)
        self.card = os.path.join(tmp, "param_card.dat")
        ParamCardWriter(cmd._curr_model, self.card)
        V.patch_param_card_slha(self.card, {**C.PARAM_CARD_PATCHES, **self.cfg.get("param_card_patches", {}),
                                            "aS": alphas})
        self.ev = pc.MatrixElementEvaluator(cmd._curr_model, param_card=self.card, auth_skipping=False, reuse=True)
        legs = amp.get("process").get("legs")
        model = cmd._curr_model
        self.slots = [(l.get("number"), model.get_particle(l.get("id")).get("color"), l.get("state")) for l in legs]
        self.swap = mg.row_to_slot_perm(self.cfg["pdg_ids"], self.cfg["mg5"])   # rows -> MadGraph slots
        self.jamps(np.zeros((len(legs), 4)), first=True)

    def jamps(self, mom_slots, first=False):
        """(m2 as MadGraph returns it, JAMP array (n_hel, n_b)) at one point, momenta in MadGraph slot order."""
        p = [[float(x) for x in row] for row in mom_slots]
        if first:   # the first call builds the colour basis and the Python code; a null point is enough for that
            try:
                self.ev.evaluate_matrix_element(self.me, p=p, output="jamp")
            except (ZeroDivisionError, ValueError):
                pass
            return None
        # the class the first call exec'd into process_checks; called directly, since evaluate_matrix_element's reuse
        # path runs smatrix twice per point
        if not hasattr(self, "mat"):
            from madgraph.various import process_checks as pc
            self.mat = vars(pc)["Matrix_%s" % self.me.get("processes")[0].shell_string()]()
        m2 = self.mat.smatrix(p, self.ev.full_model)
        return m2, np.array(self.mat.jamp, complex)


def setup(entry):
    """The Born and its colour operators in the pool's row order of the coloured legs."""
    b = Born(entry)
    keys = sorted(b.me.get("color_basis").keys())   # the JAMP order of MadGraph's export (ColorMatrix sorts the same)
    col = [(n, c) for n, c, _ in b.slots if abs(c) > 1]
    ext = [n for n, _ in col]
    kinds = [leg_kind(keys, n, c) for n, c in col]
    C0, CC, cons = colour_operators(keys, ext, kinds)
    cm = b.me.get("color_matrix").col_matrix_fixed_Nc
    mgC0 = np.array([[complex(float(cm[(i, j)][0]), float(cm[(i, j)][1])) for j in range(len(keys))]
                     for i in range(len(keys))])
    c0_err = float(np.abs(C0 - mgC0).max() / np.abs(mgC0).max())
    # slot (leg number - 1) -> row: swap[slot] = row
    rows = [int(b.swap[n - 1]) for n in ext]
    order = np.argsort(rows)
    CC = CC[order][:, order]
    return b, C0, CC, sorted(rows), {"basis_size": len(keys), "basis_conservation": cons, "C0_vs_madgraph": c0_err,
                                      "kinds": [kinds[i] for i in order]}


def colour_correlations(b, C0, CC, mom_rows):
    """(cc (n_col, n_col) = <T_I.T_J>/<M0|M0>, <M0|M0> in MadGraph's |M|^2 normalisation (averaged), MadGraph's m2)."""
    m2, J = b.jamps(np.asarray(mom_rows)[b.swap])
    den = np.einsum("ha,ab,hb->", J.conj(), C0, J).real
    num = np.einsum("ha,ijab,hb->ij", J.conj(), CC, J)
    assert np.abs(num.imag).max() <= 1e-12 * abs(den), "imaginary colour correlation"
    return num.real / den, den, m2


def cc_of_pool(entry, pool_file, write=True, n_events=None, prepared=None):
    """Write <pool>.cc_born.npy (and its record) after every check passes; returns (summary, array). prepared: setup(entry)
    (one MadGraph process per Python process: the pools of one entry share it)."""
    b, C0, CC, rows, info = prepared or setup(entry)
    cfg = b.cfg
    casimir = np.array([C.CF if abs(int(cfg["pdg_ids"][r])) != 21 else C.CA for r in rows])
    d = np.load(pool_file, mmap_mode="r")
    n = d.shape[0] if n_events is None else min(n_events, d.shape[0])
    npart = len(cfg["pdg_ids"])
    bp = V.born_path(pool_file)
    born = np.load(bp, mmap_mode="r") if os.path.exists(bp) else None
    out = np.empty((n, len(rows), len(rows)))
    norm_ratio = np.empty(n)   # <M0|M0> / denominator against MadGraph's m2
    born_rel = np.full(n, np.nan)
    cons, cas = 0.0, 0.0
    t0 = time.perf_counter()
    for i in range(n):
        mom = np.asarray(d[i, :npart * 4], np.float64).reshape(npart, 4)
        cc, den, m2 = colour_correlations(b, C0, CC, mom)
        out[i] = cc
        norm_ratio[i] = den / m2
        cons = max(cons, float(np.abs(cc.sum(1)).max()))
        cas = max(cas, float(np.abs(np.diag(cc) - casimir).max()))
        if born is not None:
            born_rel[i] = m2 / float(born[i]) - 1
    summary = {"entry": entry, "pool": os.path.basename(pool_file), "n_rows": int(d.shape[0]), "n_evaluated": int(n),
               "legs": rows, "pdg": [int(cfg["pdg_ids"][r]) for r in rows], **info,
               "conservation_max": cons, "casimir_max": cas,
               "norm_spread": float(norm_ratio.max() / norm_ratio.min() - 1),
               "born_sidecar": born is not None,
               "born_rel_max": float(np.nanmax(np.abs(born_rel))) if born is not None else None,
               "born_rel_median": float(np.nanmedian(born_rel)) if born is not None else None,
               "sec_per_event": (time.perf_counter() - t0) / max(n, 1)}
    try:   # loop_factor's closed form where it has one (u u~ -> d d~, q q~ g, q q~): the same matrix on its legs
        import loop_factor as LF
        lcol, M = LF.colour_matrix(cfg["pdg_ids"])
        sel = [rows.index(r) for r in lcol]
        summary["closed_form_max"] = float(np.abs(out[:, sel][:, :, sel] - M).max()) if len(lcol) == len(rows) else None
    except (ValueError, AssertionError):
        summary["closed_form_max"] = None
    ok = (cons < TOL and cas < TOL and info["C0_vs_madgraph"] < 1e-12 and info["basis_conservation"] < 1e-12
          and summary["norm_spread"] < 1e-9 and (born is None or summary["born_rel_max"] < BORN_TOL))
    summary["ok"] = bool(ok)
    if write and ok and n == d.shape[0]:
        from keyed_aug import pool_identity
        side = cc_path(pool_file)
        tmp = f"{side}.tmp{os.getpid()}.npy"
        np.save(tmp, out)
        os.replace(tmp, side)
        with open(side + ".json", "w") as fh:
            json.dump({"pool_identity": pool_identity(os.path.abspath(pool_file)), "n_rows": int(d.shape[0]),
                       "legs": rows, "pdg": summary["pdg"], "process": entry, "checks": summary}, fh)
        summary["sidecar"] = side
    return summary, out


def pools_of(entry):
    """Every pool file of a one-loop entry on this site: <entry>_<lo>-<hi>GeV_<role>[_tag]_amplitudes.npy in the frozen
    pools' directory and the train cache (datagen.dest_for_role), sidecars excluded."""
    import datagen
    pat = re.compile(re.escape(entry) + r"_[0-9.]+-[0-9.]+GeV_(train|val|test)[A-Za-z0-9_]*\.npy$")
    out = []
    for d in dict.fromkeys([datagen.frozen_dir(), datagen.train_cache_dir()]):
        out += sorted(os.path.join(d, f) for f in os.listdir(d) if pat.match(f))
    return out


def cc_path(pool_file):
    return pool_file[:-len(".npy")] + ".cc_born.npy" if pool_file.endswith(".npy") else pool_file + ".cc_born.npy"


def report():
    """Every written sidecar on this site re-read from its array (not its record): per pool the largest
    |sum_J cc[I,J]| and |cc[I,I] - C_I| over its events, |cc - loop_factor's closed form| where one exists, and the
    record's |m2/Born sidecar - 1|; the totals over all pools. Printed as one CC_REPORT line."""
    import datagen
    import loop_factor as LF
    rows = []
    for d in dict.fromkeys([datagen.frozen_dir(), datagen.train_cache_dir()]):
        for f in sorted(os.listdir(d)):
            if not f.endswith(".cc_born.npy"):
                continue
            rec = json.load(open(os.path.join(d, f + ".json")))
            cc = np.load(os.path.join(d, f), mmap_mode="r")
            pdg = rec["pdg"]
            cas = np.array([C.CA if abs(x) == 21 else C.CF for x in pdg])
            r = {"pool": f[:-len(".cc_born.npy")], "process": rec["process"], "n": int(cc.shape[0]), "legs": rec["legs"],
                 "conservation_max": 0.0, "casimir_max": 0.0, "born_rel_max": rec["checks"].get("born_rel_max"),
                 "closed_form_max": None}
            try:
                full = np.load(os.path.join(d, f[:-len(".cc_born.npy")] + ".npy"), mmap_mode="r")
                npart = (full.shape[1] - 1) // 5
                pool_pdg = [int(x) for x in full[0, 4 * npart:5 * npart]]
                col, M = LF.colour_matrix(pool_pdg)
                if len(col) != len(rec["legs"]):   # a massive coloured leg: no closed form for the whole matrix
                    col, M = None, None
            except (ValueError, AssertionError):
                col, M = None, None
            for a in range(0, cc.shape[0], 20000):
                x = np.asarray(cc[a:a + 20000])
                r["conservation_max"] = max(r["conservation_max"], float(np.abs(x.sum(-1)).max()))
                r["casimir_max"] = max(r["casimir_max"],
                                       float(np.abs(np.diagonal(x, axis1=1, axis2=2) - cas).max()))
                if M is not None:
                    sel = [rec["legs"].index(i) for i in col]
                    dev = float(np.abs(x[:, sel][:, :, sel] - M).max())
                    r["closed_form_max"] = max(r["closed_form_max"] or 0.0, dev)
            rows.append(r)
    tot = {"pools": len(rows), "processes": len({r["process"] for r in rows}), "rows": sum(r["n"] for r in rows),
           "conservation_max": max((r["conservation_max"] for r in rows), default=None),
           "casimir_max": max((r["casimir_max"] for r in rows), default=None),
           "pools_with_born_check": sum(r["born_rel_max"] is not None for r in rows),
           "born_rel_max": max((r["born_rel_max"] for r in rows if r["born_rel_max"] is not None), default=None),
           "closed_form_pools": [r["pool"] for r in rows if r["closed_form_max"] is not None],
           "closed_form_max": max((r["closed_form_max"] for r in rows if r["closed_form_max"] is not None),
                                  default=None)}
    print("CC_REPORT " + json.dumps({"total": tot, "pools": rows}), flush=True)


def main():
    if sys.argv[1:] == ["--report"]:
        return report()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("entry")
    ap.add_argument("pools", nargs="*", help="pool files; none: every pool of the entry on this site (pools_of)")
    ap.add_argument("--n", type=int, default=None, help="only the first n rows (a check; no sidecar written)")
    a = ap.parse_args()
    pools = a.pools or pools_of(a.entry)
    if not pools:
        sys.exit(f"{a.entry}: no pool on this site")
    prep = setup(a.entry)
    bad = 0
    for p in pools:
        s, _ = cc_of_pool(a.entry, p, write=a.n is None, n_events=a.n, prepared=prep)
        print("CC_BORN " + json.dumps(s), flush=True)
        bad += not s["ok"]
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
