"""fg_preproc: the exact interference test of F_g. Per event, MadGraph's own helicity amplitudes of each tree diagram A_d
(standalone Fortran output, matrix.f patched to also sum over helicities)

    C = sum_hel |sum_d A_d|^2      (coherent: what |M|^2 is, up to the colour and spin-average constants)
    I = sum_hel sum_d |A_d|^2      (incoherent: no interference between diagrams)

so ln(|M|^2 / F_g) = ln(C / I) + ln(I / X) + const, X being F_g's diagram sum (tools/target_fg.py log_X): ln(C/I) is the
interference, ln(I/X) what F_g's coupling x denominator products miss of each diagram's own square (numerators,
polarisations). Single colour flow only (q q~ -> electroweak bosons): C / I is then free of colour factors.

    python analysis/fg_preproc/interference.py fetch [--procs a,b] [--n N]   CPU job on CC (call again once ended)
    python analysis/fg_preproc/interference.py fetch --read --n 0 --procs a,b  the same on the pair's zero-shot pools,
                                              every row -> data/interf_read_<proc>.json (matched by pool row in
                                              pair_why.py interf_data); a decorated probe (<base>__E20, __c30: the
                                              base's process on another energy window or cut) is built from its base
    python analysis/fg_preproc/interference.py ngraphs   a login read on CC: each build's NGRAPHS (matrix.f) and gauge
                                              (proc_card) -> data/interf_ngraphs.json, set against F_g's n_diag
    python analysis/fg_preproc/interference.py selftest
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(HERE, "data")

# inserted after IMPLICIT NONE of FUNCTION MATRIX, and before its first "MATRIX = 0" (fixed-form Fortran)
DECL = "      REAL*8 FGINC, FGCOH\n      COMMON/FGI/FGINC,FGCOH\n      INTEGER FGK\n"
ACC = ("      DO FGK=1,NGRAPHS\n        FGINC = FGINC + DBLE(AMP(FGK)*DCONJG(AMP(FGK)))\n      ENDDO\n"
       "      DO FGK=1,NCOLOR\n        FGCOH = FGCOH + DBLE(JAMP(FGK)*DCONJG(JAMP(FGK)))\n      ENDDO\n")
DRIVER = """      PROGRAM FGDRV
      IMPLICIT NONE
      INCLUDE 'nexternal.inc'
      REAL*8 P(0:3,NEXTERNAL), ANS
      REAL*8 FGINC, FGCOH
      COMMON/FGI/FGINC,FGCOH
      INTEGER I,K,IOS
      CALL SETPARA('../../Cards/param_card.dat')
      OPEN(10,FILE='moms.txt')
      OPEN(11,FILE='out.txt')
 10   READ(10,*,IOSTAT=IOS) ((P(K,I),K=0,3),I=1,NEXTERNAL)
      IF (IOS.NE.0) GOTO 20
      FGINC=0D0
      FGCOH=0D0
      CALL SMATRIX(P,ANS)
      WRITE(11,'(3E25.16)') ANS, FGCOH, FGINC
      GOTO 10
 20   CLOSE(11)
      END
"""


def patch_matrix(src):
    """matrix.f with the C and I sums added to FUNCTION MATRIX; refused unless each anchor is found once."""
    lines = src.splitlines(keepends=True)
    f = next(i for i, l in enumerate(lines) if "FUNCTION MATRIX" in l.upper() and "SMATRIX" not in l.upper())
    imp = next(i for i in range(f, len(lines)) if lines[i].strip().upper() == "IMPLICIT NONE")
    zero = next(i for i in range(imp, len(lines)) if lines[i].replace(" ", "").upper().startswith("MATRIX=0"))
    assert "NCOLOR" in "".join(lines[f:zero]).upper() and "NGRAPHS" in "".join(lines[f:zero]).upper()
    return "".join(lines[:imp + 1] + [DECL] + lines[imp + 1:zero] + [ACC] + lines[zero:])


REMOTE = r'''
import glob, json, os, shutil, subprocess, sys
import numpy as np
sys.path.insert(0, "tools"); sys.path.insert(0, "analysis/fg_preproc")
import target_fg as tf
import mg5_pipeline_final as mg
from analysis.common.readers import find_pool, split_pool
from data_mmap import load_alphas
from interference import patch_matrix, DRIVER

N = int(sys.argv[2])
POOLS = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}   # name -> pool file name (the zero-shot read's)
base = os.path.join(os.environ["SCRATCH"], "fg_interf")
os.makedirs(base, exist_ok=True)

def one(name):
    b = name.split("__")[0]   # a decorated probe: its base's process, card and diagrams (only the window or cut differ)
    pc = mg.PROCESSES[b]
    d = os.path.join(base, name)
    if not glob.glob(f"{d}/SubProcesses/P*/matrix.f"):
        model = [] if "lhe" in pc else [f"import model {pc.get('model', 'sm')}"]   # a catalog_v4 entry's own model
        cmd = "\n".join(model + list(pc["mg5_generate"])) + f"\noutput standalone {d}\n"
        r = subprocess.run([mg.MG5_BIN], input=cmd, text=True, capture_output=True)
        assert glob.glob(f"{d}/SubProcesses/P*/matrix.f"), r.stdout[-1500:]
    if "lhe" in pc:
        shutil.copy2(os.path.join(pc["lhe"]["cards_dir"], pc["lhe"]["param_card"]), f"{d}/Cards/param_card.dat")
    else:   # the generator's card: the model's default with the entry's patches (lnANS against lnM2 checks it)
        mg.patch_param_card_slha(f"{d}/Cards/param_card.dat", pc.get("param_card_patches") or {})
    (sub,) = glob.glob(f"{d}/SubProcesses/P*/")
    mf = os.path.join(sub, "matrix.f")
    src = open(mf).read()
    if "FGINC" not in src:
        open(mf, "w").write(patch_matrix(src))
    open(os.path.join(sub, "check_sa.f"), "w").write(DRIVER)
    r = subprocess.run(["make", "check"], cwd=sub, text=True, capture_output=True)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    pool = os.path.join(os.environ["DATA_DIR"], POOLS[name]) if name in POOLS else find_pool(name, role="test")
    mom, pid, amp = split_pool(np.load(pool), len(pc["pdg_ids"]))
    keep = np.arange(len(amp)) if N <= 0 else np.random.default_rng(0).permutation(len(amp))[:N]   # N <= 0: every row, in pool order
    mom, amp = mom[keep], amp[keep]
    a = np.asarray(load_alphas(pool), dtype=np.float64)[keep]
    np.savetxt(os.path.join(sub, "moms.txt"), mom.reshape(len(mom), -1), fmt="%.17e")
    r = subprocess.run(["./check"], cwd=sub, text=True, capture_output=True)
    out = np.loadtxt(os.path.join(sub, "out.txt")).reshape(-1, 3)
    assert len(out) == len(amp), (len(out), len(amp), r.stdout[-500:], r.stderr[-500:])
    lf = tf.log_factors(b, mom, a)
    proc = tf.load_process(b, registry_pdgs=tuple(int(x) for x in pc["pdg_ids"]))
    lX = tf.log_X(mom, a, proc)
    tot = mom[:, 0] + mom[:, 1]
    ncol = open(mf).read().upper().count("JAMP(1) =") + 0
    return {"n_diag": len(proc["diagrams"]), "dir": d, "pool": pool,
            "ncolor_line": [l.strip() for l in open(mf) if "PARAMETER (NCOLOR" in l.upper().replace("  ", " ")][:1],
            "lnM2": np.log(amp).tolist(), "lnANS": np.log(out[:, 0]).tolist(), "lnC": np.log(out[:, 1]).tolist(),
            "lnI": np.log(out[:, 2]).tolist(), "lnX": lX.tolist(), "lnFg": lf["F_g"].tolist(),
            "lnFR": lf["F_R"].tolist(), "sqrt_shat": np.sqrt(tf._mdot(tot, tot)).tolist()}

res = {}
for name in sys.argv[1].split(","):
    try:
        res[name] = one(name)
    except Exception as e:
        import traceback
        res[name] = {"error": traceback.format_exc()[-1500:]}
print("FGINT " + json.dumps(res))
'''


def fetch(a):
    sys.path.insert(0, ROOT)
    from analysis.common.readers import site_python
    os.makedirs(DATA, exist_ok=True)
    pools, pre = {}, "interf_"
    if a.read:   # the zero-shot read's own pools (data/per_event.json), every row, so its events are matched by pool row
        pe = json.load(open(os.path.join(DATA, "per_event.json")))["probes"]
        pools = {k.split("/")[1]: os.path.basename(v["pool"]) for k, v in pe.items() if k.split("/")[1] in a.procs.split(",")}
        pre = "interf_read_"
    os.environ.setdefault("SITE_PYTHON_ITEM", "fg_preproc")
    res = site_python(REMOTE, [a.procs, str(a.n), "'" + json.dumps(pools) + "'"], "FGINT", job=True, timeout=3600,
                      job_timeout=5400)
    for k, v in res.items():
        if "error" in v:
            print(k, "ERROR", v["error"]); continue
        json.dump(v, open(os.path.join(DATA, f"{pre}{k}.json"), "w"))
        r = {x: np.array(v[x]) for x in ("lnM2", "lnANS", "lnC", "lnI", "lnX", "lnFg")}
        Tg = r["lnM2"] - r["lnFg"]
        lCI, lIX = r["lnC"] - r["lnI"], r["lnI"] - r["lnX"]
        print(k, v["n_diag"], v["ncolor_line"], "max|ln ANS - ln M2|", round(float(np.abs(r["lnANS"] - r["lnM2"]).max()), 6),
              "var T_g", round(float(Tg.var()), 4), "var ln C/I", round(float(lCI.var()), 4),
              "var ln I/X", round(float(lIX.var()), 4), "med ln C/I", round(float(np.median(lCI)), 3))


FIG = [("dc_ddx_zh", r"$d\bar d\to ZH$"), ("dc_ddx_zz", r"$d\bar d\to ZZ$"), ("dc_ddx_zzh", r"$d\bar d\to ZZH$"),
       ("dc_ddx_zzz", r"$d\bar d\to ZZZ$"), ("dc_uux_zzz", r"$u\bar u\to ZZZ$"),
       ("dc_ddx_wpwmz", r"$d\bar d\to W^+W^-Z$")]   # by diagram count: 1, 2, 4, 9, 9, 16
FIG_ANTI = [FIG[3], FIG[5]]   # the held-out ZZZ and its trained relative with the strongest cancellation


def fig(a):
    """Per process (panels): against the interference part x = ln(C/I) - med ln(C/I), per event T_g - med T_g and
    (T_g - ln(C/I)) - its median: the second lies on y = -x where the interference is cancelled by what F_g leaves
    out, the first stays flat where T_g does not follow the interference."""
    import subprocess
    recs = []
    for g, (p, _) in enumerate(FIG_ANTI):
        d = {k: np.array(v) for k, v in json.load(open(os.path.join(DATA, f"interf_{p}.json"))).items()
             if isinstance(v, list) and len(v) > 5}
        tg, ci = d["lnM2"] - d["lnFg"], d["lnC"] - d["lnI"]
        x = ci - np.median(ci)
        for arm, y in (("T_g", tg - np.median(tg)), ("rest", (tg - ci) - np.median(tg - ci))):
            recs += [{"panel": g, "arm": arm, "x": round(float(u), 4), "y": round(float(v), 4)} for u, v in zip(x, y)]
        lo, hi = float(x.min()), float(x.max())
        recs += [{"panel": g, "arm": "diag", "x": lo, "y": -lo}, {"panel": g, "arm": "diag", "x": hi, "y": -hi}]
    for p, _ in FIG:
        d = {k: np.array(v) for k, v in json.load(open(os.path.join(DATA, f"interf_{p}.json"))).items()
             if isinstance(v, list) and len(v) > 5}
        tg, ci = d["lnM2"] - d["lnFg"], d["lnC"] - d["lnI"]
        print(p, "sd T_g %.2f  sd ln C/I %.2f  sd rest %.2f  corr %.2f  corr(T_g, ln C/I) %.2f  med T_g %.2f  med ln C/I %.2f" % (
            tg.std(), ci.std(), (tg - ci).std(), np.corrcoef(ci, tg - ci)[0, 1] if ci.std() else 0,
            np.corrcoef(ci, tg)[0, 1] if ci.std() else 0, np.median(tg), np.median(ci)))
    spec = {"kind": "panels", "out": os.path.join(HERE, "figs", "tg_interference_anti"), "records": recs,
            "panels": [{"label": lab} for _, lab in FIG_ANTI],
            "arms": {"rest": {"label": r"$T=T_g-\ln(C/I)$", "color": "C4", "marker": "o", "line": "", "ms": 1.5},
                     "T_g": {"label": r"$T=T_g$", "color": "C1", "marker": "o", "line": "", "ms": 1.5},
                     "diag": {"label": r"$y=-x$", "color": "grey", "marker": None, "line": "--"}},
            "xlabel": r"$\ln(C/I)-\mathrm{med}\,\ln(C/I)$", "ylabel": r"$T-\mathrm{med}\,T$",
            "legend": "lower left"}
    os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
    sp = os.path.join(HERE, "figs", "tg_interference_anti.spec.json")
    json.dump(spec, open(sp, "w"))
    subprocess.run([sys.executable, os.path.join(ROOT, "tools/plot.py"), sp], check=True)


def ngraphs(a):
    """MadGraph's diagram count and gauge per build: the C and I sums run over F_g's diagram set only if the counts agree"""
    import subprocess
    cmd = ('cd $SCRATCH/fg_interf && for d in */; do echo "NG ${d%/} $(grep -h "PARAMETER (NGRAPHS=" $d/SubProcesses/P*/matrix.f'
           ' | head -1 | tr -dc 0-9) $(grep -h "^set gauge" $d/Cards/proc_card_mg5.dat | head -1 | cut -d" " -f3)"; done')
    r = subprocess.run(["site", "run", "ccin2p3", "FA", "--", cmd], capture_output=True, text=True, timeout=120)
    out = {l.split()[1]: {"ngraphs": int(l.split()[2]), "gauge": l.split()[3] if len(l.split()) > 3 else None}
           for l in r.stdout.splitlines() if l.startswith("NG ") and len(l.split()) > 2}
    assert out, r.stdout[-800:] + r.stderr[-800:]
    json.dump(out, open(os.path.join(DATA, "interf_ngraphs.json"), "w"), indent=0)
    print(len(out), "builds", sorted({v["gauge"] for v in out.values()}, key=str))


def selftest():
    src = ("      REAL*8 FUNCTION MATRIX(P,NHEL,IC)\n      IMPLICIT NONE\n      INTEGER NGRAPHS\n"
           "      PARAMETER (NGRAPHS=2)\n      INTEGER NCOLOR\n      PARAMETER (NCOLOR=1)\n"
           "      JAMP(1) = -AMP(1)-AMP(2)\n      MATRIX = 0.D0\n      END\n")
    out = patch_matrix(src)
    assert out.index("COMMON/FGI/") < out.index("INTEGER NGRAPHS") and out.index("FGINC = FGINC") < out.index("MATRIX = 0.D0")
    assert out.count("COMMON/FGI/") == 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "fig", "ngraphs", "selftest"])
    ap.add_argument("--procs", default="dc_ddx_zzz,dc_uux_zzz,dc_ddx_zz,dc_ddx_zh,dc_ddx_zzh,dc_ddx_wpwmz")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--read", action="store_true", help="on the zero-shot read's pools (per_event.json), every row "
                    "(use with --n 0) -> data/interf_read_<proc>.json")
    a = ap.parse_args()
    {"fetch": fetch, "fig": fig, "ngraphs": ngraphs, "selftest": lambda a: selftest()}[a.cmd](a)
