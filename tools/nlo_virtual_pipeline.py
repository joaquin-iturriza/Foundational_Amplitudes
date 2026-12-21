#!/usr/bin/env python3
r"""
nlo_virtual_pipeline.py — generate NLO QCD *virtual* datasets with MadGraph in
the locked convention (tools/nlo_conventions.py), pole-certified per process.

Mirrors the LO pipeline (mg5_pipeline_final.py) but for the one-loop virtual:
  build_virt_standalone(proc)   -> $WORK/mg5amcnlo/<proc>_virt_standalone
                                   ( [virt=QCD] standalone + GET_ME_FULL f2py
                                     wrapper + locked param_card + matrix2py.so )
  pole_certify(proc)            -> universal IR-pole check (nlo_pole_check)
  generate_virt_dataset(proc..) -> 21-col virt_e4 dataset by phase-space sampling

Amplitude column stored (matches the existing *_nlo_virt_e4.npy semantics):
    virt_e4 = c0 * born_MG   (pools before the D111 fix: (c0 + mass_scheme_shift) * born_MG)
            = finite_MG / (alpha_s/2pi)
i.e. the absolute one-loop finite part (NO alpha_s prefactor), MadGraph couplings,
MadLoop's own finite part, no mass-scheme shift on any leg (D111; stored_shift_mass for older pools).

Reuses mg5_pipeline_final for: RAMBO sampler, alpha_s, MG5_BIN/WORK_DIR.
CPU-only (login-node safe). Build is a one-time cost per process.
"""

import argparse
import contextlib
import glob
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import mg5_pipeline_final as mg          # RAMBO sampler, alpha_s, paths
import nlo_conventions as C
import nlo_pole_check as PC

# ---------------------------------------------------------------------------
# Process table (extend freely; mass>0 final quarks get the mass-scheme shift)
# ---------------------------------------------------------------------------
VIRT_PROCESSES = {
    # 2->2 qqbar (QED born, α_s-independent): the loop is the only α_s — fast, robust.
    "ee_uu":    {"mg5": "generate e+ e- > u u~ [virt=QCD]", "pdg_ids": [11, -11,  2, -2], "m_finals": [0.0, 0.0]},
    "ee_dd":    {"mg5": "generate e+ e- > d d~ [virt=QCD]", "pdg_ids": [11, -11,  1, -1], "m_finals": [0.0, 0.0]},
    "ee_ss":    {"mg5": "generate e+ e- > s s~ [virt=QCD]", "pdg_ids": [11, -11,  3, -3], "m_finals": [0.0, 0.0]},
    "ee_cc":    {"mg5": "generate e+ e- > c c~ [virt=QCD]", "pdg_ids": [11, -11,  4, -4], "m_finals": [0.0, 0.0]},
    "ee_bb":    {"mg5": "generate e+ e- > b b~ [virt=QCD]", "pdg_ids": [11, -11,  5, -5], "m_finals": [4.7, 4.7]},   # MB = model default, matches the card
    "ee_ttbar": {"mg5": "generate e+ e- > t t~ [virt=QCD]", "pdg_ids": [11, -11,  6, -6], "m_finals": [172.5, 172.5]},
    # 2->3 qqg: born already carries α_s — distinct topology (real radiation kinematics
    # + 2->3 one-loop). Heavier to build/generate; the running-α_s evaluation makes the
    # born scale correctly (target ∝ α_s²).
    "ee_uug":   {"mg5": "generate e+ e- > u u~ g [virt=QCD]", "pdg_ids": [11, -11,  2, -2, 21], "m_finals": [0.0, 0.0, 0.0]},
    "ee_ddg":   {"mg5": "generate e+ e- > d d~ g [virt=QCD]", "pdg_ids": [11, -11,  1, -1, 21], "m_finals": [0.0, 0.0, 0.0]},
    "ee_bbg":   {"mg5": "generate e+ e- > b b~ g [virt=QCD]", "pdg_ids": [11, -11,  5, -5, 21], "m_finals": [4.7, 4.7, 0.0]},
    "ee_ttbarg":{"mg5": "generate e+ e- > t t~ g [virt=QCD]", "pdg_ids": [11, -11,  6, -6, 21], "m_finals": [172.5, 172.5, 0.0]},
    # quark-initiated one-loop QCD interference (parton level, no PDFs). The pole check
    # certifies the double pole only (coloured beams: no closed-form single pole).
    "uubar_gg":    {"mg5": "generate u u~ > g g [virt=QCD]",             "pdg_ids": [2, -2, 21, 21],  "m_finals": [0.0, 0.0]},
    "uubar_uubar": {"mg5": "generate u u~ > u u~ QED<=2 [virt=QCD]",     "pdg_ids": [2, -2, 2, -2],   "m_finals": [0.0, 0.0]},
    "uubar_ttbar": {"mg5": "generate u u~ > t t~ QED<=2 [virt=QCD]",     "pdg_ids": [2, -2, 6, -6],   "m_finals": [172.5, 172.5]},   # same mixed born as the tree entry
    # QCD only at the pure-QCD born (no QED bound: MadGraph's minimal QED order), MT 172.5, the card's WT 1.4915: plan loop_transfer_uudd
    "uubar_ddbar_qcdborn": {"mg5": "generate u u~ > d d~ [virt=QCD]", "qcd_born": True, "pdg_ids": [2, -2, 1, -1], "m_finals": [0.0, 0.0]},
    "uubar_ddbarg_qcdborn": {"mg5": "generate u u~ > d d~ g [virt=QCD]", "qcd_born": True, "pdg_ids": [2, -2, 1, -1, 21],
                             "m_finals": [0.0, 0.0, 0.0]},   # Kraemer 2026-12-04 (5), D782: the 2 -> 3 target
    "uubar_ttbar_qcdborn": {"mg5": "generate u u~ > t t~ [virt=QCD]", "qcd_born": True, "no_shift": True,
                            "pdg_ids": [2, -2, 6, -6], "m_finals": [172.5, 172.5]},
    "gg_ttbar":    {"mg5": "generate g g > t t~ [virt=QCD]", "no_shift": True,
                    "pdg_ids": [21, 21, 6, -6], "m_finals": [172.5, 172.5]},
    "uubar_mumu":  {"mg5": "generate u u~ > mu+ mu- [virt=QCD]",         "pdg_ids": [2, -2, -13, 13], "m_finals": [0.0, 0.0]},
    "uubar_Zg":    {"mg5": "generate u u~ > z g [virt=QCD]",             "pdg_ids": [2, -2, 23, 21],  "m_finals": [91.1880, 0.0]},
    "udbar_tbbar": {"mg5": "generate u d~ > t b~ [virt=QCD]",            "pdg_ids": [2, -1, 6, -5],   "m_finals": [172.5, 4.7]},
    # ELECTROWEAK one loop ([virt=QED], loop_qcd_qed_sm; `ew`): the stored target is the alpha-stripped
    # finite part fin/(alpha/2pi), alpha = 1/aEWM1 of the locked card, at mu^2 = s; the per-event guard and the
    # certification check the universal double pole -sum Q_i^2 over the massless charged legs (in alpha/2pi,
    # normalised to the born). It carries the electroweak Sudakov log^2(s/M_W^2) (tools/ew_sudakov_check.py:
    # finite/born -6% at 200 GeV to -29% at 3 TeV for ee -> dd~ at 90 degrees). The Sudakov star arm (2026-10-04).
    "ee_dd_ew":   {"mg5": "generate e+ e- > d d~ [virt=QED]", "model": "loop_qcd_qed_sm", "ew": True,
                   "pdg_ids": [11, -11, 1, -1], "m_finals": [0.0, 0.0]},
    "ee_uu_ew":   {"mg5": "generate e+ e- > u u~ [virt=QED]", "model": "loop_qcd_qed_sm", "ew": True,
                   "pdg_ids": [11, -11, 2, -2], "m_finals": [0.0, 0.0]},
    "ee_mumu_ew": {"mg5": "generate e+ e- > mu+ mu- [virt=QED]", "model": "loop_qcd_qed_sm", "ew": True,
                   "pdg_ids": [11, -11, -13, 13], "m_finals": [0.0, 0.0]},
    # e+e- -> Z Z has no QCD virtual; its one loop is electroweak (plan loop_transfer_uudd, the user 2026-11-28)
    "ee_ZZ_ew":   {"mg5": "generate e+ e- > z z [virt=QED]", "model": "loop_qcd_qed_sm", "ew": True,
                   "pdg_ids": [11, -11, 23, 23], "m_finals": [91.188, 91.188]},
    # LOOP-INDUCED (no tree): the target is |M_1|^2 itself, evaluated at the running
    # ([sqrvirt=...]: the [noborn=...] spelling trips an MG5 3.7.0 bug in `output standalone`)
    # alpha_s(sqrt s) like a tree; certification = the IR poles vanish. EW loops need
    # the loop_qcd_qed_sm model. `order` is the 4-vector of the stored target
    # ([L_QCD, L_EW, alpha_s_max, alpha_ew_max], twice the loop amplitude's powers).
    # NOT CERTIFIED: MadLoop 3.7.0 returns a non-vanishing single pole (e1/fin ~ 0.14 at every
    # point, e2/fin ~ 0.008) for this tree-less EW process, while ee_HH in the same model gives
    # exactly zero. Physically |M_1|^2 must be finite here (no tree => no IR poles), so this is
    # a tool/model problem to understand before the entry can carry a target. Kept out of the
    # recipes; build/certify still run so the FAIL is reproducible.
    "ee_aH":     {"mg5": "generate e+ e- > h a [sqrvirt=QED]", "model": "loop_qcd_qed_sm", "loopind": True,
                  "pdg_ids": [11, -11, 25, 22], "m_finals": [125.0, 0.0], "order": [0, 1, 0, 4],
                  "certified": False},
    "ee_HH":     {"mg5": "generate e+ e- > h h [sqrvirt=QED]", "model": "loop_qcd_qed_sm", "loopind": True,
                  "pdg_ids": [11, -11, 25, 25], "m_finals": [125.0, 125.0], "order": [0, 1, 0, 4]},
    "uubar_Hg":  {"mg5": "generate u u~ > h g [sqrvirt=QCD]", "loopind": True,
                  "pdg_ids": [2, -2, 25, 21], "m_finals": [125.0, 0.0], "order": [1, 0, 3, 1]},
    # PHYSICALLY VANISHING: the gamma*/Z* -> gg pieces cancel (Furry / Landau-Yang), MadLoop
    # returns |M_1|^2 ~ 1e-37 with an alpha_s scaling of 2.7-5.1 instead of 4, i.e. numerical
    # noise. Not a target; kept out of the recipes.
    "ee_gg":     {"mg5": "generate e+ e- > g g [sqrvirt=QCD]", "loopind": True,
                  "pdg_ids": [11, -11, 21, 21], "m_finals": [0.0, 0.0], "order": [1, 0, 2, 2],
                  "certified": False},
}


def _load_catalog_v2_virt():
    """Append the generated one-loop table entries (recipes/gen_catalog_v2.py --write)."""
    import yaml as _yaml
    path = os.path.join(ROOT, "recipes", "catalog_v2_processes.yaml")
    if not os.path.exists(path):
        return 0
    with open(path) as f:
        d = _yaml.safe_load(f) or {}
    n = 0
    for name, entry in (d.get("virt") or {}).items():
        if name in VIRT_PROCESSES:
            if VIRT_PROCESSES[name]["mg5"] != entry["mg5"]:
                raise KeyError(f"catalog_v2 one-loop entry {name} collides with a hand-written one ({VIRT_PROCESSES[name]['mg5']} vs {entry['mg5']})")
            continue
        VIRT_PROCESSES[name] = dict(entry, _v2=True); n += 1
    return n

CATALOG_V2_VIRT = _load_catalog_v2_virt()


def _load_catalog_v3_virt():
    """catalog_v3's MadLoop strings (recipes/gen_catalog_v3.py --write-loops; D102 stage 2), keys v3_*"""
    import yaml as _yaml
    n = 0
    # the layer, and the sign transfer's extension (gen_catalog_v3.py --write-loops-signext)
    for f in ("catalog_v3_loops.yaml", "catalog_v3_loops_signext.yaml"):
        path = os.path.join(ROOT, "recipes", f)
        if not os.path.exists(path):
            continue
        d = _yaml.load(open(path), Loader=getattr(_yaml, "CSafeLoader", _yaml.SafeLoader)) or {}
        for name, entry in (d.get("virt") or {}).items():
            if name in VIRT_PROCESSES:
                raise KeyError(f"catalog_v3 one-loop entry {name} collides with an existing one")
            VIRT_PROCESSES[name] = dict(entry, _v3=True); n += 1
    return n

CATALOG_V3_VIRT = _load_catalog_v3_virt()


def _load_catalog_v4_virt():
    """catalog_v4's MadLoop strings (recipes/gen_catalog_v4.py --write; D130), keys v4_*. Each carries its own
    fiducial_cuts, sqrts_measure, beam_masses (the five-flavour scheme: none massive) and param_card_patches (the top
    width at 172.5), read below in place of the global ones; no earlier entry has them."""
    import yaml as _yaml
    n = 0
    # the layer, and the one-loop sign extension (gen_catalog_v4.py --write-loops-signext)
    for f in ("catalog_v4_loops.yaml", "catalog_v4_loops_signext.yaml", "catalog_v4_loops_kit.yaml"):
        path = os.path.join(ROOT, "recipes", f)
        if not os.path.exists(path):
            continue
        d = _yaml.load(open(path), Loader=getattr(_yaml, "CSafeLoader", _yaml.SafeLoader)) or {}
        for name, entry in (d.get("virt") or {}).items():
            if name in VIRT_PROCESSES:
                raise KeyError(f"catalog_v4 one-loop entry {name} collides with an existing one")
            VIRT_PROCESSES[name] = dict(entry, _v4=True); n += 1
    return n

CATALOG_V4_VIRT = _load_catalog_v4_virt()


def beam_masses(cfg):
    """the beams' masses of a one-loop entry: its own beam_masses (catalog_v4), else the pipeline's BEAM_MASS"""
    return mg.BEAM_MASS if cfg.get("beam_masses") is None else cfg["beam_masses"]

ALPHA_EW = 1.0 / C.PARAM_CARD_PATCHES["aEWM1"]     # the locked card's alpha, MadLoop's QED normalisation


def ew_double_pole(pdg_ids, masses):
    """The universal QED 1/eps^2 coefficient in alpha/2pi, normalised to the born: -sum Q_i^2 over the massless
    charged legs (checked: -0.002669 = -(alpha/2pi)(1+1+1/9+1/9) for ee -> dd~ at every point)."""
    import particle_ids as P
    return -sum(P.PARTICLE_PROPERTIES[p][0] ** 2 for p, m in zip(pdg_ids, masses) if not m or m <= 0)

# Fortran subroutine appended to each standalone's f2py_wrapper.f so the f2py
# module exposes the full Laurent array (born, finite, 1/eps, 1/eps^2).
GET_ME_FULL_F = r"""

      SUBROUTINE GET_ME_FULL(P, ALPHAS, MU_R2, NHEL, ANS, RETURNCODE)
C     ANS(0)=Born  ANS(1)=finite  ANS(2)=1/eps  ANS(3)=1/eps^2 ; MU_R2 = mu_R^2.
      IMPLICIT NONE
      REAL*8 ZERO
      PARAMETER (ZERO=0D0)
      INCLUDE 'nexternal.inc'
      INCLUDE 'coupl.inc'
      REAL*8 PMASS(NEXTERNAL)
      INCLUDE 'ngraphs.inc'
      INCLUDE 'nsquaredSO.inc'
      INTEGER I
      REAL*8 P(0:3,NEXTERNAL)
      INTEGER MATELEM_ARRAY_DIM
      REAL*8 , ALLOCATABLE :: MATELEM(:,:)
      INTEGER RETURNCODE
      INTEGER NSQUAREDSO_LOOP
      REAL*8 , ALLOCATABLE :: PREC_FOUND(:)
      DOUBLE PRECISION ANS(0:3)
      INTEGER NHEL
      DOUBLE PRECISION ALPHAS, MU_R2
CF2PY INTENT(OUT) :: ANS(0:3)
CF2PY INTENT(OUT) :: RETURNCODE
CF2PY INTENT(IN) :: NHEL
CF2PY INTENT(IN) :: P(0:3,NEXTERNAL)
CF2PY INTENT(IN) :: ALPHAS
CF2PY INTENT(IN) :: MU_R2
      INTEGER NLOOPCHOSEN
      CHARACTER*20 CHOSEN_LOOP_SO_INDICES(NSQUAREDSO)
      LOGICAL CHOSEN_LOOP_SO_CONFIGS(NSQUAREDSO)
      COMMON/ML5_0_CHOSEN_LOOP_SQSO/CHOSEN_LOOP_SO_CONFIGS

      CALL ML5_0_FORCE_STABILITY_CHECK(.TRUE.)
      CALL ML5_0_GET_ANSWER_DIMENSION(MATELEM_ARRAY_DIM)
      ALLOCATE(MATELEM(0:3,0:MATELEM_ARRAY_DIM))
      CALL ML5_0_GET_NSQSO_LOOP(NSQUAREDSO_LOOP)
      ALLOCATE(PREC_FOUND(0:NSQUAREDSO_LOOP))
      INCLUDE 'pmass.inc'
      NLOOPCHOSEN=0
      DO I=1,NSQUAREDSO
        IF (CHOSEN_LOOP_SO_CONFIGS(I)) THEN
          NLOOPCHOSEN=NLOOPCHOSEN+1
          WRITE(CHOSEN_LOOP_SO_INDICES(NLOOPCHOSEN),'(I3,A2)') I,'L)'
        ENDIF
      ENDDO
      CALL UPDATE_AS_PARAM2(MU_R2, ALPHAS)
      CALL ML5_0_SLOOPMATRIX_THRES(P,MATELEM,-1.0D0, PREC_FOUND,
     $  RETURNCODE)
      DO I=0,3
        ANS(I) = MATELEM(I,0)
      ENDDO
      DEALLOCATE(MATELEM)
      DEALLOCATE(PREC_FOUND)
      END
"""


def virt_standalone_dir(process):
    return f"{mg.WORK_DIR}/{process}_virt_standalone"


def find_p0(standalone_dir):
    hits = sorted(glob.glob(f"{standalone_dir}/SubProcesses/P0_*"))
    if not hits:
        raise FileNotFoundError(f"no P0_* subprocess in {standalone_dir}")
    return hits[0]


def patch_param_card_slha(card_path, patches):
    """Patch an SLHA param_card: the value is the last token before the '# NAME'
    comment; NAME is matched case-insensitively against the patch keys."""
    want = {k.lower(): v for k, v in patches.items()}
    out, done = [], set()
    for line in open(card_path):
        if "#" in line and line.split("#", 1)[0].strip():
            code, comment = line.split("#", 1)
            name = comment.strip().split()[0].lower() if comment.strip() else ""
            if name in want and name not in done:
                toks = code.rstrip("\n").rstrip().split()
                toks[-1] = f"{want[name]:.6e}"
                # a DECAY line must start in column 1: MadGraph's lha_read.f skips an indented one (compiled default
                # width, whatever the card says), as mg5_pipeline_final.patch_param_card_slha
                lead = "" if toks[0].upper() == "DECAY" else " "
                out.append(lead + " ".join(toks) + " #" + comment)
                done.add(name)
                continue
        out.append(line)
    open(card_path, "w").writelines(out)
    missing = set(want) - done
    if missing:
        print(f"  [WARN] param_card keys not found: {sorted(missing)}")


def build_virt_standalone(process, force=False):
    """Generate the [virt=QCD] standalone, inject GET_ME_FULL, patch the
    param_card to the locked convention, and build matrix2py.so. Idempotent."""
    cfg = VIRT_PROCESSES[process]
    sa = virt_standalone_dir(process)
    import sysconfig
    ext = sysconfig.get_config_var("EXT_SUFFIX")   # e.g. .cpython-311-x86_64-linux-gnu.so
    p0_glob = glob.glob(f"{sa}/SubProcesses/P0_*/matrix2py{ext}")
    stale = [f for f in glob.glob(f"{sa}/SubProcesses/P0_*/matrix2py*.so") if not f.endswith(ext)]
    if stale and not p0_glob:
        print(f"[BUILD] {process}: module(s) built for another Python ({[os.path.basename(f) for f in stale]}) -- rebuilding")
        force = True
    # a standalone built from a different generate string (e.g. the born changed from pure
    # QCD to QED<=2) must not be reused: the string is recorded next to the build
    tag = os.path.join(sa, ".mg5_string")
    if p0_glob and not force and os.path.exists(tag) and open(tag).read().strip() != cfg["mg5"].strip():
        print(f"[BUILD] {process}: built from a different generate string ({open(tag).read().strip()!r}) -- rebuilding")
        force = True
    if p0_glob and not force:
        # an entry's width_override (catalog_v4, gen_catalog_v4.WIDTH_OVERRIDE) set after its standalone was built:
        # MadLoop reads Cards/param_card.dat at run time, so the card is re-patched (column-1 DECAY line), no rebuild
        card = f"{sa}/Cards/param_card.dat"
        want = {k.lower(): float(v) for k, v in (cfg.get("width_override") or {}).items()}
        if want and os.path.exists(card):
            restore_stale_card(card)
            got = {}
            for line in open(card):
                m = re.match(r"DECAY\s+-?\d+\s+(\S+)\s*#\s*(\w+)", line, re.I)   # column 1 only: what MadGraph reads
                if m:
                    got[m.group(2).lower()] = float(m.group(1).replace("d", "e").replace("D", "e"))
            if any(k not in got or abs(got[k] - v) > 1e-9 for k, v in want.items()):
                print(f"[BUILD] {process}: card widths {got} differ from width_override {want} -- re-patching the card")
                patch_param_card_slha(card, {**C.PARAM_CARD_PATCHES, **cfg.get("param_card_patches", {})})
        print(f"[BUILD] {process}: standalone+module exist ({sa}) — skipping.")
        return sa
    if force and os.path.exists(sa):
        import shutil
        shutil.rmtree(sa)

    model = cfg.get("model", "loop_sm")
    print(f"[BUILD] {process}: generating one-loop standalone ({model}) at {sa}")
    script = f"import model {model}\n{cfg['mg5']}\noutput standalone {sa}\n"
    r = subprocess.run([mg.MG5_BIN], input=script, text=True)
    if r.returncode != 0 or not os.path.isdir(sa):
        sys.exit(f"[BUILD] MG5 generation failed for {process}")
    open(os.path.join(sa, ".mg5_string"), "w").write(cfg["mg5"].strip() + "\n")

    p0 = find_p0(sa)
    wrapper = f"{p0}/f2py_wrapper.f"
    if "GET_ME_FULL" not in open(wrapper).read():
        with open(wrapper, "a") as f:
            f.write(GET_ME_FULL_F)
    patch_param_card_slha(f"{sa}/Cards/param_card.dat", {**C.PARAM_CARD_PATCHES, **cfg.get("param_card_patches", {})})

    print(f"[BUILD] {process}: compiling matrix2py.so ...")
    env = dict(os.environ, SETUPTOOLS_USE_DISTUTILS="stdlib")
    log = f"{p0}/build_f2py.log"
    with open(log, "w") as lf:
        # The standalone's make_opts defaults to the system `f2py3` (a CPython-3.9 module the
        # venv cannot import) whatever mg5_configuration.txt says; force the venv's f2py.
        f2py = os.path.join(os.path.dirname(sys.executable), "f2py")
        rc = subprocess.run(["make", "matrix2py.so", f"F2PY={f2py}"], cwd=p0, env=env,
                            stdout=lf, stderr=lf).returncode
    if rc != 0 or not glob.glob(f"{p0}/matrix2py*.so"):
        sys.exit(f"[BUILD] matrix2py.so build failed for {process} (see {log})")
    print(f"[BUILD] {process}: ready.")
    return sa


def certify_loop_induced(process, n=50, seed=7, tol=1e-6):
    """A loop-induced |M_1|^2 is IR/UV finite: MadLoop's single and double poles must
    vanish relative to the finite part at every point, and the finite part must be
    positive. Runs in a subprocess (the f2py module chdir's and is a singleton)."""
    cfg = VIRT_PROCESSES[process]
    p0 = find_p0(virt_standalone_dir(process))
    code = f"""
import sys, numpy as np
sys.path.insert(0, {HERE!r}); sys.path.insert(0, {ROOT!r})
import nlo_madloop as ML, mg5_pipeline_final as mg
cfg = {cfg!r}
rng = np.random.default_rng({seed})
ev, sq = mg.sample_nbody_phase_space({n}, 1.05*sum(cfg['m_finals']) + 30.0, 1000.0,
                                     cfg['m_finals'], cfg['pdg_ids'], rng=rng, cuts=mg.FIDUCIAL_CUTS)
g = ML.load({p0!r}); perm = mg.row_to_slot_perm(cfg['pdg_ids'], cfg['mg5'])
worst, neg = 0.0, 0
for (mom, _), s in zip(ev, sq):
    r = ML.evaluate(g, mom[perm], alphas=mg.compute_alphas(s))
    if r['fin'] <= 0: neg += 1
    worst = max(worst, abs(r['e1']) / abs(r['fin']), abs(r['e2']) / abs(r['fin']))
print(f"[CERTIFY] {process}: born={{r['born']:.1e}} max |pole|/|fin| = {{worst:.2e}}  non-positive fin: {{neg}}/{n}")
print("[CERTIFY] {process}: " + ("PASS" if (worst < {tol} and neg == 0) else "FAIL"))
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env=dict(os.environ, SETUPTOOLS_USE_DISTUTILS="stdlib"))
    lines = [l for l in out.stdout.splitlines() if "[CERTIFY]" in l]
    print("  " + ("\n  ".join(lines) if lines else "(certifier crashed)\n  " + out.stderr.strip()[-800:]))
    return "PASS" in out.stdout


def certify_ew(process, n=50, seed=7, tol=1e-6):
    """An electroweak one-loop standalone: at every point the double pole must be the universal QED one
    (ew_double_pole) and the point stable. Runs in a subprocess (the f2py module chdir's and is a singleton)."""
    cfg = VIRT_PROCESSES[process]
    p0 = find_p0(virt_standalone_dir(process))
    pred = ew_double_pole(cfg["pdg_ids"], [mg.BEAM_MASS.get(abs(int(p)), 0.0) for p in cfg["pdg_ids"][:2]] + list(cfg["m_finals"]))
    code = f"""
import sys, numpy as np
sys.path.insert(0, {HERE!r}); sys.path.insert(0, {ROOT!r})
import nlo_madloop as ML, mg5_pipeline_final as mg
cfg = {cfg!r}
rng = np.random.default_rng({seed})
ev, sq = mg.sample_nbody_phase_space({n}, 1.05*sum(cfg['m_finals']) + 30.0, 1000.0,
                                     cfg['m_finals'], cfg['pdg_ids'], rng=rng, cuts=mg.FIDUCIAL_CUTS)
g = ML.load({p0!r}); perm = mg.row_to_slot_perm(cfg['pdg_ids'], cfg['mg5'])
worst, bad = 0.0, 0
for (mom, _), s in zip(ev, sq):
    r = ML.evaluate(g, mom[perm])
    if r['rc'] // 100 == 4 or not r['born']: bad += 1; continue
    worst = max(worst, abs(r['e2'] / r['born'] / ({ALPHA_EW!r} / (2 * np.pi)) - {pred!r}) / abs({pred!r}))
print(f"[CERTIFY] {process}: QED double pole {pred:.4f}, worst relative deviation {{worst:.2e}}, unstable {{bad}}/{n}")
print("[CERTIFY] {process}: " + ("PASS" if (worst < {tol} and bad == 0) else "FAIL"))
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env=dict(os.environ, SETUPTOOLS_USE_DISTUTILS="stdlib"))
    lines = [l for l in out.stdout.splitlines() if "[CERTIFY]" in l]
    print("  " + ("\n  ".join(lines) if lines else "(certifier crashed)\n  " + out.stderr.strip()[-800:]))
    return "PASS" in out.stdout


WIDTH_BACKUP = ".width_backup"


ML_PARAMS_MASSIVE_BEAM = {"#ImprovePSPoint": "-1", "#MLStabThres": "1.000000d-05"}


def massive_beam_params(sa, pdg, beam_mass=None):
    """A standalone with a massive beam (a b at mg.BEAM_MASS) runs with ImprovePSPoint = -1. MadLoop's default (2)
    re-projects every point onto exact on-shell kinematics; its V.H. method refuses massive beams and the PSMC fallback
    rescales beam 1's 3-momentum by x^2 and the rest by x, which breaks pz conservation whenever x != 1 (any W: our
    m_W = 80.419 against the card's derived 80.4190024) and stops MadLoop on "pz is not conserved (flag:CT692)". Our
    points are on shell and conserve momentum to 1e-15 already, so the projection is not needed. Without the projection
    MadLoop's double-precision stability test lets through points it would have cleaned (v3_bg_bhz: one point of 100 with
    c2 = -2.994 against -3, rc 216, FA-ccin2p3-3680de8c), so the threshold for its quadruple-precision rescue goes from
    1e-3 to 1e-5. Idempotent; no-op for massless beams."""
    bm = mg.BEAM_MASS if beam_mass is None else beam_mass
    if not any(bm.get(abs(int(p)), 0.0) > 0 for p in pdg[:2]):
        return
    cards = {os.path.realpath(os.path.join(sa, *p, "MadLoopParams.dat"))
             for p in (("Cards",), ("SubProcesses", "MadLoop5_resources"))}
    for card in sorted(c for c in cards if os.path.isfile(c)):
        L = open(card).read().split("\n")
        L0 = list(L)
        for i, l in enumerate(L[:-1]):
            if l.strip() in ML_PARAMS_MASSIVE_BEAM:
                L[i + 1] = ML_PARAMS_MASSIVE_BEAM[l.strip()]
        if L != L0:
            open(card, "w").write("\n".join(L))


def restore_stale_card(param_card):
    """A run killed inside _zero_top_width (SIGKILL, node failure) leaves the card at
    zero top width and its backup beside it; put the original back before anything
    reads the card. Idempotent, no-op without a backup."""
    bak = param_card + WIDTH_BACKUP
    if os.path.exists(bak):
        open(param_card, "w").write(open(bak).read())
        os.remove(bak)
        print(f"[CARD] restored {param_card} from a stale width backup")


def _zero_top_width(param_card):
    """Context: DECAY 6 -> 0 in the standalone's param card, restored on exit.

    MadLoop keeps the card width in the tree-like top propagators of the loop
    diagrams (helas/coef_construction carry MDL_WT) while the loop integrals
    cannot, so with an internal top propagator (tt+X, tb+X) the poles miss the
    universal prediction at O(Gamma_t/m_t) in the soft-boson region (1e-2 on the
    massive single pole of ee->tta, 1e-3..1e-2 on the double pole of uu->ttg).
    The pole structure is what the check certifies, so it runs at zero width;
    the data are generated with the card width, MadGraph's own convention
    without the complex-mass scheme (see docs/results.tex).

    The original is written to <card>.width_backup first and restored from it in
    `finally`, on SIGTERM (the build job's `timeout` sends one) and, by
    restore_stale_card, at the next entry of any reader after a hard kill."""
    import signal

    @contextlib.contextmanager
    def ctx():
        restore_stale_card(param_card)
        text = open(param_card).read()
        bak = param_card + WIDTH_BACKUP
        open(bak, "w").write(text)
        # The zeroed line is written from column 1. MadGraph's Fortran reader (lha_read.f) takes a width only from a
        # line whose first five characters are DECAY; patch_param_card_slha used to write " DECAY 6 ..." with a
        # leading blank, which MadLoop skips (compiled default width 1.4915 whatever the card says): zeroing that line
        # in place left the check at the physical width (catalog_v4's b g > b w+ w-, b b~ > ta+ vt w-, b b~ > h w+ w-:
        # double pole off by 4.2e-3 to 4.6e-3 with the indented zero, 7e-7 to 5e-5 with it in column 1)
        patched, n_sub = re.subn(r"^\s*(DECAY\s+6\s+)[0-9.eE+-]+", r"\g<1>0.000000e+00", text, flags=re.M)
        if n_sub != 1:
            raise RuntimeError(f"_zero_top_width: {n_sub} 'DECAY 6' lines in {param_card}, expected 1")
        prev = signal.getsignal(signal.SIGTERM)

        def on_term(signum, frame):
            raise SystemExit(128 + signum)      # unwinds through `finally`
        signal.signal(signal.SIGTERM, on_term)
        try:
            open(param_card, "w").write(patched)
            yield
        finally:
            open(param_card, "w").write(text)
            if os.path.exists(bak):
                os.remove(bak)
            signal.signal(signal.SIGTERM, prev)
    return ctx()


class PoleGuardError(RuntimeError):
    """The module's MadLoop points fail the per-event pole guard: deterministic at a
    given seed, so callers must not retry (exit status 3 from the CLI)."""


def pole_certify(process, n=100, seed=7):
    """Run the universal pole check on the process's standalone (separate
    Python process: the f2py module chdir's and is a singleton)."""
    cfg = VIRT_PROCESSES[process]
    if cfg.get("loopind"):
        return certify_loop_induced(process, seed=seed)
    if cfg.get("ew"):
        return certify_ew(process, seed=seed)
    sa = virt_standalone_dir(process)
    p0 = find_p0(sa)
    # Rows in the stored convention plus the same row->slot permutation the generator
    # applies (mom[swap]): the checker then certifies exactly what MadLoop sees.
    pdg = list(cfg["pdg_ids"])
    perm = mg.row_to_slot_perm(pdg, cfg["mg5"])
    # the beams on the masses generation gives them (mg5_pipeline_final.BEAM_MASS: a b beam at 4.7 GeV, 31954d7)
    masses = [beam_masses(cfg).get(abs(int(p)), 0.0) for p in pdg[:2]] + list(cfg["m_finals"])
    cmd = [sys.executable, f"{HERE}/nlo_pole_check.py", "--so-dir", p0,
           "--proc-order", *map(str, pdg), "--m", *map(str, masses),
           "--perm", *map(str, perm), "--n", str(n), "--seed", str(seed)]
    massive_beam_params(sa, pdg, beam_masses(cfg))
    print(f"[CERTIFY] {process}: pole check (top width zeroed for the check) ...")
    with _zero_top_width(os.path.join(sa, "Cards", "param_card.dat")):
        res = subprocess.run(cmd, capture_output=True, text=True,
                             env=dict(os.environ, SETUPTOOLS_USE_DISTUTILS="stdlib"))
    out = res.stdout
    tail = [l for l in out.splitlines() if any(k in l for k in
            ("DOUBLE", "SINGLE", "predicted", "MadLoop", "PASS", "FAIL", "not predicted", "conserved",
             "points:", "worst:", "exceptional"))]
    print("  " + ("\n  ".join(tail) if tail else "(no checker output)"))
    if "PASS" not in out or res.returncode not in (0, 2):     # a FAIL or a crash: the checker's stderr is the reason
        print("  [stderr] " + res.stderr.strip()[-1500:].replace("\n", "\n  [stderr] "))
    # An explicit PASS is required: a checker that crashed (empty stdout) used to count as
    # a pass, which certified eight modules the venv could not even import.
    passed = ("PASS" in out) and ("FAIL" not in out)
    print(f"[CERTIFY] {process}: {'PASS' if passed else 'FAIL'}")
    return passed


def scheme_shift_mass(cfg):
    """The mass m of the mass-scheme shift C_F(3 ln(s/m^2) + 5) that virt_evaluator adds to c0: 0 for every entry.
    Every one-loop pool stores MadLoop's own finite part, no shift on any leg (D111, extended to every pool); pools
    generated before this stored the shift by stored_shift_mass's rule and are corrected from their Born sidecars."""
    return 0.0


def stored_shift_mass(cfg):
    """The m of the shift C_F(3 ln(s/m^2) + 5) that pools of this entry generated before the D111 fix carry (their
    stored target is (c0 + shift) * Born): 0 for catalog_v3 (_v3), loop-induced, electroweak and no_shift entries,
    otherwise the first massive final of any kind (a W, Z, H or tau too). Read only to correct those pools."""
    # no_shift: MadLoop's own finite part (D111), kit_benchmark's one-loop top pairs, in the KIT target's convention
    if cfg.get("_v3") or cfg.get("loopind") or cfg.get("ew") or cfg.get("no_shift"):
        return 0.0
    return next((m for m in cfg["m_finals"] if m and m > 0), 0.0)


def virt_evaluator(process, mass_shift=True, alphas_mz=0.118, alphas_prefactor=False, stored_shift=False):
    """The one-loop point evaluator generate_virt_dataset stores its target with, shared with born_of_pool so a pool's
    events are re-evaluated by the same code. Loads the process's MadLoop module (chdir into its P0 directory).
    Returns (evaluate_point, balanced, last, info): evaluate_point(mom_rows, sqrts) -> (stored value, usable) for one
    event in the stored row order; balanced(mom) the massive-beam four-momentum balance applied before evaluation;
    last the dict evaluate_point fills with MadLoop's Born |M0|^2 (at the alpha_s it was called with; 0 for a
    loop-induced entry, no Born), c0 (nan where MadLoop gives none) and the mass-scheme shift of the point it just
    evaluated; info the settings the summary line prints."""
    import nlo_madloop as ML
    cfg = VIRT_PROCESSES[process]
    pdg = cfg["pdg_ids"]
    m_finals = cfg["m_finals"]

    bm = beam_masses(cfg)
    # heavy final quarks (for the mass-scheme shift): unique nonzero masses
    heavy_m = next((m for m in m_finals if m and m > 0), 0.0)
    # catalog_v3 (_v3): no shift; the pools store MadLoop's own finite part (the user, 2026-10-24: "Just do whatever is
    # correct and simpler"). The line above takes the first massive final of any kind (a W, Z, H or tau too); it
    # shaped catalog_v2's one-loop pools.
    v3 = bool(cfg.get("_v3"))
    # 0: no shift on any entry (D111); stored_shift: the rule of pools generated before the fix, to re-evaluate them
    m_shift = stored_shift_mass(cfg) if stored_shift else scheme_shift_mass(cfg)

    sa = virt_standalone_dir(process)
    restore_stale_card(os.path.join(sa, "Cards", "param_card.dat"))
    massive_beam_params(sa, pdg, bm)
    p0 = find_p0(sa)
    get_me_full = ML.load(p0)   # chdir into p0
    swap = mg.row_to_slot_perm(pdg, cfg["mg5"])   # stored rows -> MadGraph slots

    loopind = bool(cfg.get("loopind"))
    ew = bool(cfg.get("ew"))
    a_ew = ALPHA_EW / (2.0 * np.pi)

    # the double-pole guard's relative tolerance: 1e-3, or an entry's c2_rel_tol where a physical width moves the
    # pole (v3_bg_bwpwm: an internal top on shell, 4.4e-3 with the top width, 1e-5 with it zeroed; pole_width_diag.py)
    c2_tol = float(cfg.get("c2_rel_tol", 1e-3))

    last = {}

    def evaluate_point(mom, sq):
        """(value, usable). MadLoop's return code hundreds digit 4 marks an
        exceptional point (stability rescue failed): its number is garbage, so
        the event is redrawn rather than stored."""
        # MadLoop's raw poles and return code, for label_events; every path that returns before a QCD-virtual call
        # leaves them at nan / -1
        last.update(c1=float("nan"), c2=float("nan"), rc=-1)
        if loopind:
            # |M_1|^2 directly, at the running coupling like a tree (exact in alpha_s);
            # no born, no stripping, no mass-scheme shift.
            r = ML.evaluate(get_me_full, mom[swap], alphas=mg.compute_alphas(sq, alphas_mz=alphas_mz))
            last.update(born=0.0, c0=float("nan"), shift=0.0)
            # a non-positive |M_1|^2 is a MadLoop failure, not a value
            return r["fin"], (r["rc"] // 100 != 4) and (r["fin"] > 0.0)
        if ew:
            # alpha-stripped electroweak finite part at mu^2 = s; a point whose double pole is not the universal QED
            # one, or that MadLoop flags unstable, is redrawn
            r = ML.evaluate(get_me_full, mom[swap])
            last.update(born=r["born"], c0=float("nan"), shift=0.0)
            if r["rc"] // 100 == 4 or not r["born"] or \
                    abs(r["e2"] / r["born"] / a_ew - c2_pred) > 1e-3 * max(abs(c2_pred), 1.0):
                return 0.0, False
            return r["fin"] / a_ew, True
        # Evaluate MadLoop at the per-event RUNNING α_s(√s) (scale μ=√s) when the
        # physical weighting is wanted, so a born that itself carries α_s (e.g. the
        # 2→3 ee→qqg LO) runs correctly with the energy; the normalized loop
        # coefficient c0 is α_s-independent so it is unaffected. Legacy default
        # (no prefactor) keeps the fixed reference α_s, so existing data is identical.
        asrun = mg.compute_alphas(sq, alphas_mz=alphas_mz) if alphas_prefactor else alphas_mz
        r = ML.evaluate(get_me_full, mom[swap], alphas=asrun)
        born, c0, s = r["born"], r.get("c0"), r["s"]
        last.update(born=born, c0=float("nan") if c0 is None else c0, shift=0.0, rc=int(r["rc"]),
                    c1=r.get("c1", float("nan")), c2=r.get("c2", float("nan")))
        if c0 is None or r["rc"] // 100 == 4:
            return 0.0, False
        # Per-event pole guard: the double pole is universal (-sum C_i over the massless
        # coloured legs), so a point whose 1/eps^2 coefficient is off is a MadLoop failure
        # whatever the return code says (u s > u s returned wrong poles on ~30% of the
        # points flagged stable). Costs nothing: the coefficient comes with every call.
        if abs(r["c2"] - c2_pred) > c2_tol * max(abs(c2_pred), 1.0):
            return 0.0, False
        shift = C.heavy_quark_scheme_shift(s, m_shift) if mass_shift else 0.0
        last["shift"] = shift
        virt_e4 = (c0 + shift) * born           # α_s-stripped finite coefficient
        if alphas_prefactor:
            # restore the loop's physical α_s weighting (born already ran above)
            return virt_e4 * (asrun / (2.0 * np.pi)), True
        return virt_e4, True                    # absolute, no α_s (legacy default)

    c2_pred = (ew_double_pole if ew else PC.double_pole)(pdg, [bm.get(abs(int(p)), 0.0) for p in pdg[:2]] + list(m_finals))   # the set of legs only
    # massive beams (b, catalog_v3): MadLoop runs without its PS-point improvement there (ImprovePSPoint -1,
    # massive_beam_params) and STOPs on an energy imbalance above ~1e-10 GeV (CT692, v3_bbx_aa_nlo, 2026-10-24); the
    # sampler's events carry up to 2e-9. The last final is set to the beams minus the other finals, which conserves
    # four-momentum to the last bit and moves that leg's m^2 by at most ~1e-11 relative.
    balance = bool(cfg.get("_v3")) and any(bm.get(abs(int(p)), 0.0) > 0 for p in pdg[:2])

    def balanced(mom):
        if balance:
            mom = np.array(mom, dtype=float, copy=True)
            mom[-1] = mom[0] + mom[1] - mom[2:-1].sum(0)
        return mom

    info = {"v3": v3, "heavy_m": heavy_m, "m_shift": m_shift, "ew": ew, "loopind": loopind}
    return evaluate_point, balanced, last, info


@contextlib.contextmanager
def tree_label(tree):
    """label(events, sqrts) -> |M|^2 of the tree entry `tree` from its compiled C++ standalone (datagen.ensure_backend
    builds it), alpha_s running at sqrt(s) as the tree catalog labels its pools: what a one-loop mixture is steered on."""
    if not tree:
        raise ValueError("a one-loop mixture pool needs steer_tree (its Born's tree entry, born_tree)")
    tcfg = mg.PROCESSES[tree]
    sa = f"{mg.WORK_DIR}/{mg.standalone_name(tree)}_standalone"
    backend, _, driver_bin, _ = mg.detect_compiled_backend(sa)
    if backend != "cpp" or driver_bin is None:
        raise RuntimeError(f"{tree}: no compiled C++ standalone in {sa} (datagen.ensure_backend builds it)")
    perm = mg.row_to_slot_perm(tcfg["pdg_ids"], tcfg["mg5_generate"])
    amz = float(tcfg.get("alphas_mz", 0.118))
    with mg.CppDriverPipe(driver_bin, sa) as pipe:
        yield lambda ev, sq: pipe.compute(ev, perm=perm, alphas=mg.compute_alphas(np.asarray(sq, float), alphas_mz=amz))


def generate_virt_dataset(process, sqrts_min, sqrts_max, n_events, out_file,
                          seed=42, mass_shift=True, alphas_mz=0.118,
                          alphas_prefactor=False, sqrts_measure=None, sampling=None, steer_tree=None):
    """Sample phase space, evaluate the virtual, apply the heavy-quark mass
    shift, and write a 21-col virt dataset (momenta in [e-,e+,finals] order).

    By default the stored target is virt_e4 = (c0+shift)*born — the α_s-STRIPPED
    finite coefficient (α_s/2π divided out), so it is α_s-independent. With
    ``alphas_prefactor=True`` the physical α_s weighting is restored per event,
    target = virt_e4 * α_s(√s; alphas_mz)/(2π), using the running coupling at the
    reference ``alphas_mz`` — exactly like the LO path. This makes the NLO target
    DEPEND on the strong coupling, so a per-dataset α_s(M_Z) scan is meaningful.
    (c0 is α_s-independent by construction, so the α_s handed to MadLoop cancels;
    only this explicit prefactor carries the dependence.)"""
    cfg = VIRT_PROCESSES[process]
    pdg = cfg["pdg_ids"]
    m_finals = cfg["m_finals"]
    nfinal = len(m_finals)
    npart = nfinal + 2

    rng = np.random.default_rng(seed)
    # Same fiducial cuts as the LO path so phase-space coverage is consistent across
    # the perturbative-order axis (and matches the fiducial_cuts recorded in recipe_id).
    # catalog_v4: the entry's own cuts, sqrt(s) measure and beam masses (absent: the global ones, uniform, BEAM_MASS)
    cuts = (cfg.get("fiducial_cuts") or mg.FIDUCIAL_CUTS) if mg.FIDUCIAL_CUTS_ENABLED else None
    # a recipe entry's own measure (sqrts_measure: log_beta on a named entry) wins over the one-loop table's
    measure, bm = sqrts_measure or cfg.get("sqrts_measure", "uniform"), beam_masses(cfg)
    evaluate_point, balanced, last, info = virt_evaluator(process, mass_shift, alphas_mz, alphas_prefactor)
    mixture = bool(sampling and sampling.get("mode") == "mixture")
    if mixture:
        # sampling.virt_mixture (plan loop_transfer_uudd step 29): the catalog's mixture (bulk + a share flat in log of
        # the Born, splitter + adaptive sqrt(s)), its candidates labelled by the C++ standalone of the entry's Born tree
        # (steer_tree: the events the tree catalog's mixture draws for this Born); MadLoop runs only on kept events.
        # The mixture is drawn with a surplus of floor(0.02 n) + 1 events in random order: an unusable MadLoop point is
        # replaced by the next mixture event, so a replacement has the mixture's distribution; running out of the
        # surplus means more than 2% unusable, which the pole guard below refuses anyway.
        n_draw = n_events + int(0.02 * n_events) + 1
        t_mix = time.perf_counter()
        with tree_label(steer_tree) as label:
            events, sqrts, me_t = mg.build_mixture_dataset(n_draw, sqrts_min, sqrts_max, m_finals, pdg, rng, cuts,
                                                           sampling, label, measure, cfg.get("beam_masses"))
        print(f"  [VIRT_MIX] {process}: {n_draw} mixture events steered on {steer_tree} "
              f"(non-positive tree labels {int(np.sum(~(np.asarray(me_t) > 0)))}), sampling wall "
              f"{time.perf_counter() - t_mix:.1f} s", flush=True)
    else:
        events, sqrts = mg.sample_nbody_phase_space(
            n_events, sqrts_min, sqrts_max, m_finals, pdg, rng=rng, cuts=cuts, sqrts_measure=measure,
            beam_mass=cfg.get("beam_masses"))
    v3, heavy_m, ew = info["v3"], info["heavy_m"], info["ew"]
    mom_store = np.empty((n_events, npart * 4))
    amp = np.empty(n_events)
    born_store = np.empty(n_events)

    bad = 0
    nxt = n_events   # mixture: the next unused surplus event
    t0 = time.perf_counter()
    for i in range(n_events):
        mom, sq = balanced(events[i][0]), float(sqrts[i])
        value, usable = evaluate_point(mom, sq)
        tries = 0
        while not usable and tries < 20:
            bad += 1; tries += 1
            if mixture:
                # the next event of the same mixture draw (see above)
                if nxt >= n_draw:
                    raise PoleGuardError(f"{process}: {bad} unusable MadLoop points exhaust the mixture's surplus "
                                         f"of {n_draw - n_events} (more than 2% of {n_events})")
                mom, sq = balanced(events[nxt][0]), float(sqrts[nxt]); nxt += 1
            else:
                # redraw the event from the same sampler (same cuts, same rng stream)
                ev1, sq1 = mg.sample_nbody_phase_space(1, sqrts_min, sqrts_max, m_finals, pdg,
                                                       rng=rng, cuts=cuts, sqrts_measure=measure,
                                                       beam_mass=cfg.get("beam_masses"))
                mom, sq = balanced(ev1[0][0]), float(sq1[0])
            value, usable = evaluate_point(mom, sq)
        if not usable:
            raise PoleGuardError(f"{process}: 20 consecutive unusable MadLoop points at event {i}")
        if i >= 1000 and bad > 0.02 * (i + 1):
            raise PoleGuardError(f"{process}: {bad} of the first {i+1} MadLoop points redrawn "
                                 f"(exceptional or wrong double pole): the module is not trustworthy")
        amp[i] = value
        born_store[i] = last["born"]
        mom_store[i] = mom.flatten()            # store [e-,e+,finals] order
        if (i + 1) % 50_000 == 0:
            print(f"  [AMP] {i+1:,}/{n_events:,}", flush=True)
    if mixture:
        print(f"  [VIRT_MIX] {process}: MadLoop calls per kept event {(n_events + bad) / n_events:.4f} "
              f"({n_events + bad} for {n_events}), unusable {bad}", flush=True)

    if bad > 0.02 * n_events:
        raise PoleGuardError(f"{process}: {bad} of {n_events} MadLoop points redrawn (exceptional or wrong "
                             f"double pole): the module is not trustworthy, certify it again")
    pdg_block = np.tile(np.array(pdg, float), (n_events, 1))
    arr = np.concatenate([mom_store, pdg_block, amp[:, None]], axis=1)
    os.makedirs(os.path.dirname(out_file) or ".", exist_ok=True)
    np.save(out_file, arr)
    # the Born |M0|^2 MadLoop returned with each stored event, row-aligned, beside the pool (born_path); the pool file
    # and its recipe_id are unchanged by it
    np.save(born_path(out_file), born_store)
    print(f"[DATA] {process}: saved {arr.shape} -> {out_file}  "
          f"virt_e4 in [{amp.min():.3e},{amp.max():.3e}]  redrawn(exceptional/wrong pole)={bad}  "
          f"MadLoop s/event={(time.perf_counter() - t0) / n_events:.4g}  "
          f"mass_shift={'on(m=%.1f)' % info['m_shift'] if (mass_shift and info['m_shift'] and not ew) else 'off'}")
    return out_file


def born_path(pool_file):
    """The Born sidecar of a one-loop pool: <pool>.born.npy, one float per row, MadLoop's Born |M0|^2 at the alpha_s the
    pool's virtual was evaluated with (0 for a loop-induced pool, which has none)."""
    return pool_file[:-len(".npy")] + ".born.npy" if pool_file.endswith(".npy") else pool_file + ".born.npy"


def born_of_pool(process, pool_file, n_events=None, seed=0, out=None, alphas_mz=0.118, alphas_prefactor=False,
                 mass_shift=True, stored_shift=False):
    """Re-evaluate an existing one-loop pool's events with the evaluator that generated it (virt_evaluator) and return
    per event MadLoop's Born, c0 and the mass-scheme shift, with the stored target recomputed from them, so the
    Born-relative target log|c0 + shift| (par:v4_loop_born) is available on pools generated before the Born was kept.
    The events: all rows, or n_events of them drawn without replacement (seed), in row order. The check: the recomputed
    target against the stored column, relative difference per event (MadLoop is deterministic on the same momenta; a
    point its stability rescue treats differently shows here). Writes an npz (out) with idx, born, c0, shift, value,
    stored, rc_ok; with every row evaluated, also the row-aligned sidecar born_path(pool_file). The pool is not
    modified. alphas_mz / alphas_prefactor / mass_shift as the pool was generated (datagen passes the first two only
    with a prefactor; the default is the stripped virtual at 0.118 with no shift; stored_shift: a pool generated
    before the D111 fix, re-evaluated with the shift it stores, stored_shift_mass)."""
    cfg = VIRT_PROCESSES[process]
    npart = len(cfg["pdg_ids"])
    d = np.load(pool_file, mmap_mode="r")
    n = d.shape[0]
    idx = np.arange(n) if (n_events is None or n_events >= n) else \
        np.sort(np.random.default_rng(seed).choice(n, n_events, replace=False))
    pool_file = os.path.abspath(pool_file)
    evaluate_point, balanced, last, info = virt_evaluator(process, mass_shift, alphas_mz, alphas_prefactor,
                                                          stored_shift)
    rec = {k: np.empty(len(idx)) for k in ("born", "c0", "shift", "value", "stored")}
    ok = np.zeros(len(idx), bool)
    t0 = time.perf_counter()
    for j, i in enumerate(idx):
        row = np.asarray(d[i], dtype=np.float64)
        mom = row[:npart * 4].reshape(npart, 4)
        q = mom[0] + mom[1]
        sq = float(np.sqrt(q[0] ** 2 - (q[1:] ** 2).sum()))
        value, ok[j] = evaluate_point(balanced(mom), sq)
        rec["value"][j], rec["stored"][j] = value, row[-1]
        for k in ("born", "c0", "shift"):
            rec[k][j] = last[k]
    rel = np.abs(rec["value"] - rec["stored"]) / np.maximum(np.abs(rec["stored"]), 1e-300)
    summary = {"process": process, "pool": os.path.basename(pool_file), "n_rows": int(n), "n_evaluated": int(len(idx)),
               "n_unusable": int((~ok).sum()), "max_rel": float(rel[ok].max()) if ok.any() else None,
               "median_rel": float(np.median(rel[ok])) if ok.any() else None,
               "n_rel_above_1e-6": int((rel[ok] > 1e-6).sum()),
               "sec_per_event": (time.perf_counter() - t0) / max(len(idx), 1), **{k: v for k, v in info.items()}}
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
        np.savez(out, idx=idx, rc_ok=ok, **rec)
    if len(idx) == n and ok.all() and summary["n_rel_above_1e-6"] == 0:
        np.save(born_path(pool_file), rec["born"])
        summary["sidecar"] = born_path(pool_file)
        # the pool the sidecar belongs to (data.target_over_born asserts it): a train pool in the purgeable cache can be
        # regenerated while its sidecar survives, and V of one event would then be divided by the Born of another
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from keyed_aug import pool_identity
        with open(born_path(pool_file) + ".json", "w") as fh:
            json.dump({"pool_identity": pool_identity(pool_file), "n_rows": int(n)}, fh)
    return summary


def label_events(process, mom_file, out, mass_shift=True, alphas_mz=0.118, alphas_prefactor=False):
    """One-loop labels of given events (MadEvent's Born events of a held-out one-loop class, mg5_pipeline_final's lhe
    label rule 'virt'): each row of mom_file (n x npart*4, the entry's stored row order) evaluated by virt_evaluator,
    the evaluator the catalog's own one-loop pools are generated with, at the same settings datagen.gen_virt_chunk
    passes (the stripped virtual at alpha_s(M_Z) 0.118 unless alphas_prefactor). Writes an npz (out): value (the stored
    target, signed), c0_ml / c1 / c2 / rc (MadLoop's raw c0, poles and return code, kept also where ok is False; nan /
    -1 where no QCD-virtual call was made), ok (False: a MadLoop-unusable point, an exceptional return code or a wrong double pole, which the
    catalog's generator redraws), born (MadLoop's Born |M0|^2), alphas (each event's alpha_s as the catalog's pools
    record it, tools/write_own_alphas.py: the constant alpha_s(M_Z) for a stripped virtual, whose Born MadLoop evaluates
    there; the running alpha_s(sqrt(s_hat)) for a loop-induced entry or with alphas_prefactor). An electroweak one-loop
    entry is refused (no rule for its alpha_s)."""
    cfg = VIRT_PROCESSES[process]
    if cfg.get("ew"):
        raise ValueError(f"{process}: label_events has no alpha_s rule for an electroweak one-loop entry")
    npart = len(cfg["pdg_ids"])
    rows = np.load(mom_file)
    assert rows.ndim == 2 and rows.shape[1] == npart * 4, (rows.shape, npart)
    out = os.path.abspath(out)
    evaluate_point, balanced, last, info = virt_evaluator(process, mass_shift, alphas_mz, alphas_prefactor)
    n = len(rows)
    rec = {k: np.empty(n) for k in ("value", "born", "sqrts", "c0_ml", "c1", "c2", "rc")}
    ok = np.zeros(n, bool)
    for i in range(n):
        mom = rows[i].reshape(npart, 4)
        q = mom[0] + mom[1]
        sq = float(np.sqrt(max(q[0] ** 2 - (q[1:] ** 2).sum(), 0.0)))
        rec["value"][i], ok[i] = evaluate_point(balanced(mom), sq)
        rec["born"][i], rec["sqrts"][i] = last["born"], sq
        # MadLoop's own c0 / poles / return code whatever the guard decided (a fake evaluator may not set them)
        for k, src in (("c0_ml", "c0"), ("c1", "c1"), ("c2", "c2")):
            rec[k][i] = last.get(src, float("nan"))
        rec["rc"][i] = last.get("rc", -1)
    running = bool(info["loopind"] or alphas_prefactor)
    alphas = mg.compute_alphas(rec["sqrts"], alphas_mz=alphas_mz) if running else np.full(n, float(alphas_mz))
    np.savez(out, ok=ok, alphas=np.asarray(alphas, dtype=np.float64), **rec)
    print(f"LABEL_EVENTS {process} n={n} unusable={int((~ok).sum())} -> {out}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("process", choices=list(VIRT_PROCESSES))
    ap.add_argument("--build", action="store_true", help="build the standalone")
    ap.add_argument("--force-build", action="store_true")
    ap.add_argument("--certify", action="store_true", help="run the pole check")
    ap.add_argument("--generate", action="store_true", help="generate a dataset")
    ap.add_argument("--sqrts-min", type=float, default=None)
    ap.add_argument("--sqrts-max", type=float, default=1000.0)
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=42,
                    help="RNG seed (per-chunk seed when driven by the prebuild)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-mass-shift", action="store_true")
    ap.add_argument("--stored-shift", action="store_true",
                    help="--born-of a pool generated before the D111 fix: re-evaluate with the shift it stores")
    ap.add_argument("--alphas-mz", type=float, default=0.118,
                    help="reference α_s(M_Z) for the per-event running (scan knob)")
    ap.add_argument("--sampling-json", default=None,
                    help="the entry's sampling policy (mg.sampling_policy) when it is the mixture (sampling.virt_mixture)")
    ap.add_argument("--steer-tree", default=None,
                    help="with --sampling-json: the tree entry (born_tree) whose C++ standalone labels the candidates")
    ap.add_argument("--sqrts-measure", default=None,
                    help="the recipe entry's sqrt(s) measure (default: the one-loop table entry's)")
    ap.add_argument("--alphas-prefactor", action="store_true",
                    help="store the physical α_s-weighted virtual (target depends "
                         "on α_s); default off keeps the legacy α_s-stripped virt_e4")
    ap.add_argument("--born-of", default=None, metavar="POOL",
                    help="re-evaluate an existing pool's events and write their Born (born_of_pool); --n events "
                         "drawn from it with --seed (all rows when --n is at least its size), npz to --out")
    ap.add_argument("--label-events", default=None, metavar="MOM_NPY",
                    help="one-loop labels of the events in MOM_NPY (rows of npart*4 momenta), npz to --out "
                         "(label_events)")
    args = ap.parse_args()

    if args.label_events:
        label_events(args.process, args.label_events, args.out, mass_shift=not args.no_mass_shift,
                     alphas_mz=args.alphas_mz, alphas_prefactor=args.alphas_prefactor)
        return
    if args.born_of:
        s = born_of_pool(args.process, args.born_of, n_events=args.n, seed=args.seed, out=args.out,
                         alphas_mz=args.alphas_mz, alphas_prefactor=args.alphas_prefactor,
                         mass_shift=not args.no_mass_shift, stored_shift=args.stored_shift)
        print("BORN_OF_POOL " + json.dumps(s), flush=True)
        return
    if args.build or args.force_build:
        build_virt_standalone(args.process, force=args.force_build)
    if args.certify:
        if not pole_certify(args.process):
            sys.exit(2)                      # a FAIL verdict is an error to callers
        # the marker datagen.ensure_virt_backend reuses a built module on: written only on a PASS
        sa = virt_standalone_dir(args.process)
        if os.path.isdir(sa):
            open(os.path.join(sa, ".certified"), "w").write(VIRT_PROCESSES[args.process]["mg5"].strip() + "\n")
    if args.generate:
        cfg = VIRT_PROCESSES[args.process]
        smin = args.sqrts_min
        if smin is None:
            smin = 1.05 * sum(cfg["m_finals"]) if sum(cfg["m_finals"]) > 0 else 50.0
        out = args.out or f"{mg.OUTPUT_DIR}/{args.process}_nlo_virt_e4_{smin:.0f}-{args.sqrts_max:.0f}GeV.npy"
        try:
            generate_virt_dataset(args.process, smin, args.sqrts_max, args.n, out,
                                  seed=args.seed, mass_shift=not args.no_mass_shift,
                                  alphas_mz=args.alphas_mz,
                                  alphas_prefactor=args.alphas_prefactor,
                                  sqrts_measure=args.sqrts_measure,
                                  sampling=json.loads(args.sampling_json) if args.sampling_json else None,
                                  steer_tree=args.steer_tree)
        except PoleGuardError as e:
            print(f"[POLE GUARD] {e}", file=sys.stderr)
            sys.exit(3)                      # deterministic: do not retry


if __name__ == "__main__":
    main()
