#!/usr/bin/env python3
"""Bakar's slide-11 end-user test of a KIT surrogate with MadGraph (kit_benchmark, D571, D575):

  "We run importance-sampled integration and two-stage unweighting with MadGraph. Tree level: cross-section bias
   sigma_hat/sigma - 1, when the surrogate is used without correction; second-stage efficiency eps2 = <r>/r_max, with
   r = |M|^2/|M_hat|^2, on events distributed as |M_hat|^2 [...] eps2 is reported with its r_max quantile."

    python tools/kit_mc_madgraph.py gen <ee_uug|ee_uugg> --dir D --n N [--seed S] [--cores C] [--surrogate RUN]
    python tools/kit_mc_madgraph.py predict <ee_uug|ee_uugg> --dir D <run_dir>
    python tools/kit_mc_madgraph.py metrics --dir D --out <json> [--boot B]
    python tools/kit_mc_madgraph.py figure <json> --out <stem>          (local)

gen: MadEvent (MG5_aMC, model sm, the KIT file's settings: sqrt s 1 TeV, fixed alpha_s 0.118 at mu_R = M_Z where the
card's alpha_s(M_Z) = 0.118 is the value used, 1/alpha 132.507) integrates e+ e- -> u u~ g (g) by its importance-sampled
multi-channel VEGAS and unweights: N events distributed as the exact |M|^2 inside the benchmark's bulk, "s_ij/s > 0.01
for every singular pair" (every pair holding a gluon; set in MadEvent's dummy_cuts, every run-card cut off). The exact
|M|^2 of each event comes from the same process's standalone and must reproduce KIT's stored me2 on its bulk_test events.
metrics (events x_i distributed as |M|^2, u_i = |M_hat|^2/|M|^2 at x_i, r_i = 1/u_i):
  bias  sigma_hat/sigma - 1 = mean(u) - 1 (sigma_hat = int |M_hat|^2 = sigma E_|M|^2[u]), its 16-84% bootstrap band and
        the statistical error std(u)/sqrt N
  eps2  on events distributed as |M_hat|^2 = these events weighted by u: <r> = sum(u r)/sum(u) = 1/mean(u), r_max = max r,
        eps2 = <r>/r_max; with r_max at the u-weighted q-quantile of r (q = 0.99, 0.999, 0.9999) and the share of sigma in
        events above that cap (the bias that cap leaves; events weighted by u r = 1, i.e. the exact measure)
Without --surrogate this differs from slide 11: MadEvent's grid and first unweighting are driven by the exact |M|^2, and
the |M_hat|^2-distributed sample is that sample reweighted by u.
gen --surrogate RUN (slide 11 as written): MadEvent integrates and unweights |M_hat|^2. Each P dir's matrix-element call
(DSIG's SMATRIX and the vectorised SMATRIX_MULTI, vector_size VEC) is followed by KITSURR, which multiplies MadEvent's
value by u = |M_hat|^2/|M|^2 from a `serve` process (one per madevent process, over two FIFOs): the integrand becomes
alpha_c |M_hat|^2, alpha_c MadEvent's own multi-channel weights (a partition of unity, so the integral is int |M_hat|^2
exactly), and the grid, sigma_hat and the unweighted events are those of |M_hat|^2. |M_hat|^2: the run rebuilt once as
tools/kit_predict.predict does (float64, 1 CPU thread, each event in its own frame), each batch re-read through the
experiment's own init_data; |M|^2 by the process's standalone. Events -> <proc>_surr.h5 (exact |M|^2 per event as above).
metrics on a --surrogate file (events y_i distributed as |M_hat|^2, r_i = |M|^2/|M_hat|^2 by `predict`):
  bias  sigma_hat/sigma - 1 with sigma_hat MadEvent's integral of |M_hat|^2 and sigma the exact run's (<proc>.h5), MC error
        from the two runs' quoted errors
  eps2  <r>/r_max, r_max the maximum and the q-quantiles of r, with the share of sigma above each cap
        (E[max(r - r_q, 0)]/E[r])
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tools import kit_hardps as kh  # noqa: E402

PROC = {"ee_uug": "e+ e- > u u~ g", "ee_uugg": "e+ e- > u u~ g g"}
QS = (0.99, 0.999, 0.9999)
CUT = """      logical FUNCTION dummy_cuts(P)
C     kit_mc_madgraph: the KIT bulk, s_ij/s > {y} for every pair of finals holding a gluon (legs {g} on)
      IMPLICIT NONE
      include 'genps.inc'
      include 'nexternal.inc'
      REAL*8 P(0:3,nexternal)
      INTEGER I, J
      REAL*8 S, M2
      dummy_cuts=.true.
      S=(P(0,1)+P(0,2))**2-(P(1,1)+P(1,2))**2-(P(2,1)+P(2,2))**2-(P(3,1)+P(3,2))**2
      DO I=NINCOMING+1,NEXTERNAL-1
        DO J=MAX(I+1,{g}),NEXTERNAL
          M2=(P(0,I)+P(0,J))**2-(P(1,I)+P(1,J))**2
     &      -(P(2,I)+P(2,J))**2-(P(3,I)+P(3,J))**2
          IF (M2.LT.{y}*S) THEN
            dummy_cuts=.false.
            RETURN
          ENDIF
        ENDDO
      ENDDO
      RETURN
      END
"""
RUN = {"lpp1": 0, "lpp2": 0, "ebeam1": 500.0, "ebeam2": 500.0, "fixed_ren_scale": "True", "fixed_fac_scale": "True",
       "scale": 91.188, "dsqrt_q2fact1": 91.188, "dsqrt_q2fact2": 91.188, "ptj": 0.0, "etaj": -1.0, "drjj": 0.0,
       "mmjj": 0.0, "ptheavy": 0.0, "use_syst": "False", "cut_decays": "False"}


VEC = int(os.environ.get("KIT_MC_VEC", 1024))   # MadEvent's vector_size: events per surrogate call
KITSURR = """      SUBROUTINE KITSURR(P, OUT, N)
C     kit_mc_madgraph --surrogate: OUT(i) *= |M_hat|^2/|M|^2 at P(:,:,i), from the serve process ($KIT_SURR_CMD) over
C     two FIFOs: sent M, NEXTERNAL (int32) and P of the M events with OUT /= 0, read M ratios (float64)
      IMPLICIT NONE
      INCLUDE 'nexternal.inc'
      INTEGER N, I, M, PID, GETPID
      DOUBLE PRECISION P(0:3,NEXTERNAL,N), OUT(N)
      DOUBLE PRECISION Q(0:3,NEXTERNAL,N), U(N)
      INTEGER IDX(N)
      LOGICAL INIT
      CHARACTER*1024 CMD
      CHARACTER*64 FI, FO
      DATA INIT/.FALSE./
      SAVE INIT
      IF (.NOT.INIT) THEN
        CALL GET_ENVIRONMENT_VARIABLE('KIT_SURR_CMD', CMD)
        IF (LEN_TRIM(CMD).EQ.0) STOP 'KITSURR: KIT_SURR_CMD unset'
        PID = GETPID()
        WRITE(FI,'(A,I0,A)') 'kitsurr_', PID, '.in'
        WRITE(FO,'(A,I0,A)') 'kitsurr_', PID, '.out'
        CALL EXECUTE_COMMAND_LINE('rm -f '//TRIM(FI)//' '//TRIM(FO)
     &    //' && mkfifo '//TRIM(FI)//' '//TRIM(FO))
        CALL EXECUTE_COMMAND_LINE(TRIM(CMD)//' '//TRIM(FI)//' '
     &    //TRIM(FO), WAIT=.FALSE.)
        OPEN(91, FILE=FI, ACCESS='STREAM', FORM='UNFORMATTED',
     &    ACTION='WRITE')
        OPEN(92, FILE=FO, ACCESS='STREAM', FORM='UNFORMATTED',
     &    ACTION='READ')
        INIT = .TRUE.
      ENDIF
      M = 0
      DO I = 1, N
        IF (OUT(I).NE.0D0) THEN
          M = M + 1
          IDX(M) = I
          Q(:,:,M) = P(:,:,I)
        ENDIF
      ENDDO
      IF (M.EQ.0) RETURN
      WRITE(91) M, NEXTERNAL
      WRITE(91) Q(:,:,1:M)
      FLUSH(91)
      READ(92) U(1:M)
      DO I = 1, M
        OUT(IDX(I)) = OUT(IDX(I))*U(I)
      ENDDO
      END

      SUBROUTINE KITSURR1(P, ANS)
C     the scalar call (DSIG's SMATRIX): one event
      IMPLICIT NONE
      DOUBLE PRECISION P(*), ANS, A(1)
      A(1) = ANS
      CALL KITSURR(P, A, 1)
      ANS = A(1)
      END
"""


def h5(d, proc, surrogate=False):
    return os.path.join(d, f"{proc}{'_surr' if surrogate else ''}.h5")


def patch_surrogate(ev):
    """Every P dir of the MadEvent output `ev`: KITSURR after each SMATRIX call of auto_dsig<k>.f (module docstring)."""
    import glob
    import re
    pdirs = sorted(glob.glob(os.path.join(ev, "SubProcesses", "P*")))
    assert pdirs, f"no P dir in {ev}"
    for pd in pdirs:
        fs = sorted(glob.glob(os.path.join(pd, "auto_dsig[0-9]*.f")))
        assert fs, f"no auto_dsig<k>.f in {pd}"
        for f in fs:
            src = open(f).read()
            src, n1 = re.subn(r"(\n +CALL SMATRIX\d+\(P1,RHEL, RCOL,CHANNEL,1, DSIGUU, SELECTED_HEL\(1\),\n +\$ +SELECTED_COL\(1\)\))",
                              r"\1\n      CALL KITSURR1(P1, DSIGUU)", src)
            src, n2 = re.subn(r"(\n!\$OMP END PARALLEL\n)", r"\1      CALL KITSURR(P_MULTI, OUT, VECSIZE_USED)\n", src)
            assert n1 == 1 and n2 == 1, f"{f}: SMATRIX calls found scalar {n1}, vector {n2} (one each expected)"
            open(f, "w").write(src)
        open(os.path.join(pd, "auto_dsig_kitsurr.f"), "w").write(KITSURR)   # linked by the makefile's auto_dsig*.f
    return pdirs


def cut_pass(mom, g0, y=0.01):
    """The coded dummy_cuts in numpy: (N,) True where s_ij/s >= y for every final pair (i, j>=g0), mom (N, n, 4)."""
    m2 = lambda p: p[..., 0] ** 2 - (p[..., 1:] ** 2).sum(-1)
    s, n = m2(mom[:, 0] + mom[:, 1]), mom.shape[1]
    return np.all([m2(mom[:, i] + mom[:, j]) >= y * s for i in range(2, n - 1) for j in range(max(i + 1, g0), n)],
                  axis=0)


def lhe_weights(path):
    """XWGTUP of every event of an LHE file (the line after each <event>)."""
    import gzip
    w, nxt = [], False
    with gzip.open(path, "rt") as f:
        for line in f:
            if nxt:
                w.append(float(line.split()[2])); nxt = False
            nxt = nxt or line.lstrip().startswith("<event")
    return np.asarray(w)


def sigma_err_log(log):
    """(sigma, error) in pb of MadEvent's last 'Cross-section : X +- Y pb' line of a generate_events log."""
    import re
    txt = open(log, errors="replace").read()
    m = re.findall(r"Cross-section :\s*([-+0-9.eE]+) \+- ([-+0-9.eE]+) pb", txt)
    if not m:   # MadEvent's own reason (e.g. 'Survey return zero cross section') instead of a bare assert
        why = [l.strip() for l in txt.splitlines() if re.search(r"zero cross section|Zero result|No points passed|Error", l)]
        sys.exit(f"{log}: MadEvent gave no cross section: {' | '.join(why[:4]) or 'no reason in the log'}")
    return float(m[-1][0]), float(m[-1][1])


def standalone_exact(drv, sa, pdgs, gen, alpha_s):
    """(pipe, f): f(momenta (N, n, 4), KIT order) -> exact |M|^2 by the process's standalone; pipe to close."""
    import mg5_pipeline_final as mg
    perm_kit = kh.beam_perm(pdgs)
    slot = mg.row_to_slot_perm([pdgs[i] for i in perm_kit], [f"generate {gen}"])
    pipe = mg.CppDriverPipe(drv, sa).__enter__()
    return pipe, lambda m: np.asarray(pipe.compute([(x[perm_kit], None) for x in m], perm=slot, alphas=alpha_s))


def check_vs_kit_predict(pred, run, proc, d, n=1000):
    """assert the Predictor `pred` gives kit_predict.predict's log10|M_hat|^2 on the first n KIT bulk_test events"""
    import h5py
    from tools.kit_predict import predict
    os.makedirs(d, exist_ok=True)
    with h5py.File(kh.h5_path(proc), "r") as K:
        mom = K["bulk_test/bulk/momenta"][:n]
        srv = pred.log10(mom)
        tmp = os.path.join(d, f"chk_{proc}.h5")
        with h5py.File(tmp, "w") as o:
            o.attrs["metadata"] = K.attrs["metadata"]
            o["bulk_test/bulk/momenta"] = mom
    _, pth = predict(run, ["bulk_test"], os.path.join(d, f"chk_{proc}"), h5=tmp)
    with h5py.File(pth, "r") as P:
        dl = float(np.max(np.abs(srv - P["bulk_test/bulk/log10_me2"][:])))
        one = max(abs(pred.log10(mom[i:i + 1])[0] - P["bulk_test/bulk/log10_me2"][i]) for i in range(20))
    print(f"CHECK server log10|M_hat|^2 vs kit_predict on {n} bulk_test events: max |delta| = {dl:.2e}; "
          f"one event per call (MadEvent's scalar DSIG), 20 events: {one:.2e}", flush=True)
    assert dl < 1e-9 and one < 1e-9, "the server's surrogate is not kit_predict's"


def cmd_gen(a):
    import h5py
    import mg5_pipeline_final as mg
    meta = kh.metadata(a.proc)
    assert meta["sqrts"] == 1000.0 and meta["alpha_s"] == 0.118 and meta["alpha_inv"] == 132.507, meta
    assert "s_ij/s > 0.01 for every singular pair" in meta["bulk"], meta["bulk"]
    gen = PROC[a.proc]
    pdgs = [p["pdg"] for p in meta["particles"]]
    # MadGraph's leg order is the generate line's: the KIT file's order, which KITSURR's momenta are read in
    assert pdgs == [mg.MG5_PDG[t] for t in gen.replace(">", "").split()], (pdgs, gen)
    d = os.path.abspath(a.dir)
    tag = f"{a.proc}_surr" if a.surrogate else a.proc
    # KIT_MC_WORK_IN_DIR=1: work under <dir> on the shared disk (a CC htc node with no local tmp disk, --tmp=0)
    work = os.path.join(d if os.environ.get("KIT_MC_WORK_IN_DIR") else (os.environ.get("TMPDIR") or d), f"mg_{tag}")
    ev, sa = os.path.join(work, "ev"), os.path.join(work, "sa")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    # a new sample makes the dir's predictions stale (another y_cut or seed): they are cheap to remake, so they go
    for q in ("pred_surr",) if a.surrogate else ("pred", "pred_surr"):
        shutil.rmtree(os.path.join(d, q), ignore_errors=True)
    os.makedirs(d, exist_ok=True)
    log = os.path.join(d, f"{tag}_mg5.log")
    mg._mg5_script(f"import model sm\ngenerate {gen}\noutput {ev}\noutput standalone_cpp {sa}\nquit\n", log)
    n = len(pdgs)
    g = pdgs.index(21) + 1                          # first gluon leg (MadGraph order = the generate line's)
    with h5py.File(kh.h5_path(a.proc), "r") as K:   # the coded cut is KIT's bulk: every bulk_test event passes it
        bt = K["bulk_test/bulk/momenta"][:]
        assert cut_pass(bt, g - 1).all(), f"{(~cut_pass(bt, g - 1)).sum()} KIT bulk_test events fail the coded cut"
    f = os.path.join(ev, "SubProcesses", "dummy_fct.f")
    src = open(f).read()
    import re
    m = re.search(r"^ +logical +FUNCTION +dummy_cuts\(P\).*?^ +end *$", src, flags=re.I | re.S | re.M)
    # --ycut below the bulk's 0.01 (step 27, Bakar's technical cut y_cut = 1e-3, 1e-4): events reach outside the bulk
    open(f, "w").write(src[:m.start()] + CUT.format(y=f"{a.ycut:.6e}".replace("e", "D"), g=g).rstrip("\n") + src[m.end():])
    shutil.copy2(f"{ev}/Cards/param_card.dat", f"{sa}/Cards/param_card.dat")
    mg.compile_backends(sa, n)
    backend, _, drv, _ = mg.detect_compiled_backend(sa)
    assert backend == "cpp" and drv, f"no C++ driver in {sa}"
    pipe, exact = standalone_exact(drv, sa, pdgs, gen, meta["alpha_s"])
    with h5py.File(kh.h5_path(a.proc), "r") as K:
        b = K["bulk_test/bulk"]
        chk = exact(b["momenta"][:1000])
        rel = float(np.max(np.abs(chk / b["me2"][:1000] - 1)))
        print(f"CHECK exact |M|^2 vs KIT bulk_test me2 (1000 events): max |ours/KIT - 1| = {rel:.2e}", flush=True)
        assert rel < 1e-6, "the standalone does not reproduce KIT's me2"
        if a.surrogate:   # the server's in-memory |M_hat|^2 is kit_predict.predict's, event by event
            check_vs_kit_predict(Predictor(a.surrogate, a.proc), a.surrogate, a.proc, d)
    run_card = {**RUN, "nevents": a.n, "iseed": a.seed}
    env = dict(os.environ)
    if a.surrogate:
        patch_surrogate(ev)
    # KIT_MC_VEC on an exact run: MadEvent's vector_size alone; KIT_MC_VEC=0: MadEvent's default card (vector_size
    # appended on CC gave events at sqrt s 1.1035 GeV in the exact integrand too, 2026-11-27)
    if VEC and (a.surrogate or "KIT_MC_VEC" in os.environ):
        with open(f"{ev}/Cards/run_card.dat", "a") as rc:   # hidden parameters: absent from the card until set
            rc.write(f" {VEC} = vector_size ! kit_mc_madgraph: events per surrogate call\n 1 = nb_warp\n")
    if a.surrogate:
        env["KIT_SURR_CMD"] = (f"{sys.executable} {os.path.abspath(__file__)} serve {a.proc} "
                               f"{os.path.abspath(a.surrogate)} {sa} --stats {os.path.join(d, tag + '_serve.jsonl')}")
        env["OMP_NUM_THREADS"] = "1"     # SMATRIX_MULTI's OpenMP loop: one thread per madevent process
        env["KIT_THREADS"] = "1"         # the surrogate at 1 thread, as the package's predictor
    mg.patch_card(f"{ev}/Cards/run_card.dat", run_card)
    mg._set_me5_config(f"{ev}/Cards/me5_configuration.txt", {"run_mode": 2, "nb_core": a.cores,
                                                             "automatic_html_opening": "False"})
    with open(log, "a") as lf:
        subprocess.run([f"{ev}/bin/generate_events", "run_01", "-f"], cwd=ev, stdout=lf, stderr=subprocess.STDOUT,
                       check=True, env=env)
    if VEC and (a.surrogate or "KIT_MC_VEC" in os.environ):
        vs = open(f"{ev}/Source/vector.inc").read()
        assert re.search(rf"WARP_SIZE={VEC}\)", vs), f"vector_size {VEC} not compiled in: {vs}"
    banner = sorted(__import__("glob").glob(f"{ev}/Events/run_01/*_banner.txt"))[0]
    sigma = mg._banner_xsec(banner)
    sig_log, err = sigma_err_log(log)
    mom, aqcd, _ = mg.read_lhe_pp(f"{ev}/Events/run_01/unweighted_events.lhe.gz", pdgs)
    w = lhe_weights(f"{ev}/Events/run_01/unweighted_events.lhe.gz")
    assert len(w) == len(mom) and np.allclose(w, w[0], rtol=1e-6), f"LHE weights not equal: {w.min()}..{w.max()}"
    assert cut_pass(mom, g - 1, a.ycut).all(), "a MadEvent event fails the coded cut"
    assert np.allclose(aqcd, meta["alpha_s"], rtol=1e-6), f"MadEvent alpha_s {aqcd.min()}..{aqcd.max()}"
    if os.environ.get("KIT_MC_KEEP"):   # diagnosis: the LHE beside the sample
        shutil.copy2(f"{ev}/Events/run_01/unweighted_events.lhe.gz", os.path.join(d, f"{tag}_unweighted_events.lhe.gz"))
    # the coded cut and alpha_s are scale-free: only the energy shows events at the wrong scale (CC vec-32 runs: 1.1035 GeV)
    e_in = mom[:, 0, 0] + mom[:, 1, 0]
    assert np.allclose(e_in, meta["sqrts"], rtol=1e-9), f"MadEvent events not at sqrt s {meta['sqrts']}: {e_in.min()}..{e_in.max()}"
    me2 = exact(mom)
    pipe.__exit__(None, None, None)
    with h5py.File(kh.h5_path(a.proc), "r") as K, h5py.File(h5(d, a.proc, a.surrogate) + ".tmp", "w") as o:
        b = K["bulk_test/bulk"]
        o.attrs["metadata"] = K.attrs["metadata"]
        for k in b:
            o[f"bulk_test/bulk/{k}"] = b[k][:5]    # kit_hardps.log10_name reads the target names there
        o["mc/events/momenta"], o["mc/events/me2"], o["mc/events/log10_me2"] = mom, me2, np.log10(me2)
        o.attrs.update(sigma_pb=sigma, sigma_err_pb=err, n=len(me2), check_rel=rel, ycut=float(a.ycut),
                       generator="MadEvent " + str(mg._mg5_version()), surrogate=a.surrogate or "")
    os.replace(h5(d, a.proc, a.surrogate) + ".tmp", h5(d, a.proc, a.surrogate))
    shutil.rmtree(work, ignore_errors=True)
    print(f"GEN {tag}: {len(me2)} events, sigma {sigma} +- {err} pb -> {h5(d, a.proc, a.surrogate)}")


class Predictor:
    """log10 |M_hat|^2 of a KIT run on events in memory, as tools/kit_predict.predict computes it (rebuilt once with
    its best weights, each event in its own frame, the residual against a unit placeholder truth); each call re-reads
    only the scored batch through the experiment's init_data, with the run's frozen statistics."""

    def __init__(self, run, proc):
        import h5py
        import torch
        import yaml
        from tools.rebuild_run import rebuild
        import functools
        import experiment
        torch.set_num_threads(int(os.environ.get("KIT_THREADS", 1)))
        # a read-only lookup in the MG5 process table, 15 of the 110 ms of a one-event call (bench 2026-11-27)
        if not hasattr(experiment.catalog_cfg_for_dataset, "cache_info"):
            experiment.catalog_cfg_for_dataset = functools.lru_cache(None)(experiment.catalog_cfg_for_dataset)
        self.meta = kh.metadata(proc)
        self.pool = os.path.join(os.environ["SCRATCH"], f"kitsurr_{os.getpid()}_{os.urandom(4).hex()}.npy")
        self.n = 1
        # train and val read a fixed pool of two bulk events (with frozen statistics they set nothing but loader sizes;
        # one row would make init_dataloader's train batch int(1/2) = 0): only the scored batch is re-written and forwarded
        self.fixed = self.pool[:-4] + "_fixed.npy"
        with h5py.File(kh.h5_path(proc), "r") as f:    # one bulk event to build the run on
            self._write(f["bulk_test/bulk/momenta"][:1])
            self._write(f["bulk_test/bulk/momenta"][:2], self.fixed)
        self.exp, _ = rebuild(run, "test", self.pool, 1, event_frame=True)
        # every later init_data reads the run's frozen statistics (the warm-start path; rebuild asserted them equal to
        # the ones just refitted) and the scored batch as every role's pool: no per-call re-read and re-augmentation of
        # the 1e5-event train pool (1.07 s of the 1.18 s per call, kit_mc_madgraph bench 2026-11-27)
        shutil.copy2(os.path.join(run, "data_stats.json"), os.path.join(self.exp.cfg.run_dir, "data_stats.json"))
        self.exp.warm_start = True
        self.recipe = str(self.exp.cfg.data.processes_file)
        self.name = yaml.safe_load(open(self.recipe))["processes"][0]["name"]

    def _write(self, mom, path=None):
        path = path or self.pool
        np.save(path, kh.group_rows({"momenta": mom}, "me2", self.meta))
        np.save(path[:-4] + ".alphas.npy", np.full(len(mom), self.meta["alpha_s"]))

    def log10(self, mom):
        import torch
        import yaml
        import datagen
        mom = np.asarray(mom, dtype=np.float64)
        if len(mom) != self.n:      # the recipe's test count is the pool's size
            rec = yaml.safe_load(open(self.recipe))
            rec["processes"][0]["n_test"] = self.n = len(mom)
            yaml.safe_dump(rec, open(self.recipe, "w"))
        self._write(mom)
        real = datagen.ensure_split_set
        datagen.ensure_split_set = lambda specs, role, seed, dest_dir=None, require_cache=False: \
            {self.name: self.pool if role == "test" else self.fixed}
        try:
            self.exp.init_data()
            self.exp._init_dataloader()
        finally:
            datagen.ensure_split_set = real
        with torch.no_grad():
            pred, truth, _ = self.exp._collect_predictions(self.exp.test_loader)
        res = (np.asarray(pred, np.float64).reshape(-1) - np.asarray(truth, np.float64).reshape(-1)) \
            * float(self.exp.prepd_std[0])
        assert len(res) == len(mom), (len(res), len(mom))
        out = np.full(len(mom), np.nan)
        out[np.asarray(self.exp._role_perm["test"])[:len(res)]] = res
        assert np.isfinite(out).all(), "an event without a prediction"
        return out / np.log(10.0)


def cmd_serve(a):
    """The surrogate behind KITSURR: reads (M, n int32, M*n*4 float64) from fifo_in, writes M ratios u = |M_hat|^2/|M|^2."""
    import time
    import mg5_pipeline_final as mg
    t0 = time.time()
    pred = Predictor(a.run, a.proc)
    # the experiment's per-call INFO lines reach MadEvent's log: 2.4 kB a call, 482 MB for 2000 uug events (de4314f4)
    __import__("logging").disable(__import__("logging").INFO)
    meta = kh.metadata(a.proc)
    pdgs = [p["pdg"] for p in meta["particles"]]
    _, _, drv, _ = mg.detect_compiled_backend(a.sa)
    pipe, exact = standalone_exact(drv, a.sa, pdgs, PROC[a.proc], meta["alpha_s"])
    st = {"pid": os.getpid(), "cwd": os.getcwd(), "startup_s": time.time() - t0, "calls": 0, "events": 0,
          "surrogate_s": 0.0, "exact_s": 0.0}
    fin = open(a.fifo_in, "rb")
    fout = open(a.fifo_out, "wb")
    try:
        while True:
            h = fin.read(8)
            if len(h) < 8:
                break
            m, n = (int(x) for x in np.frombuffer(h, np.int32))
            assert n == len(pdgs), (n, pdgs)
            buf = b""
            while len(buf) < m * n * 32:
                c = fin.read(m * n * 32 - len(buf))
                assert c, "KITSURR closed mid-batch"
                buf += c
            mom = np.frombuffer(buf, np.float64).reshape(m, n, 4)
            t = time.time()
            hat = 10.0 ** pred.log10(mom)
            st["surrogate_s"] += time.time() - t
            t = time.time()
            ex = exact(mom)
            st["exact_s"] += time.time() - t
            u = hat / ex
            assert np.isfinite(u).all() and (u > 0).all(), "a non-finite or non-positive |M_hat|^2/|M|^2"
            fout.write(np.ascontiguousarray(u, np.float64).tobytes())
            fout.flush()
            st["calls"] += 1
            st["events"] += m
    finally:
        pipe.__exit__(None, None, None)
        for f in (a.fifo_in, a.fifo_out, pred.pool, pred.pool[:-4] + ".alphas.npy", pred.fixed,
                  pred.fixed[:-4] + ".alphas.npy"):
            try:
                os.remove(f)
            except OSError:
                pass
        if a.stats:
            with open(a.stats, "a") as f:
                f.write(json.dumps({**st, "wall_s": time.time() - t0}) + "\n")


def cmd_bench(a):
    """The serve step's per-call cost: Predictor.log10 on --calls batches of --batch KIT bulk_test events, profiled."""
    import cProfile
    import pstats
    import time
    import h5py
    with h5py.File(kh.h5_path(a.proc), "r") as f:
        mom = f["bulk_test/bulk/momenta"][:a.batch * a.calls]
    pred = Predictor(a.run, a.proc)
    ref = pred.log10(mom[:a.batch])      # the first call outside the timing (the pool's size changes once)
    prof = cProfile.Profile()
    t = time.time()
    prof.enable()
    for i in range(a.calls):
        out = pred.log10(mom[i * a.batch:(i + 1) * a.batch])
    prof.disable()
    dt = (time.time() - t) / a.calls
    print(f"BENCH {a.proc}: {dt * 1e3:.1f} ms per call of {a.batch} events = {dt / a.batch * 1e3:.2f} ms per event")
    print(f"BENCH repeat of call 0 vs first read: max |delta log10| = {np.max(np.abs(pred.log10(mom[:a.batch]) - ref)):.2e}")
    check_vs_kit_predict(pred, a.run, a.proc, os.path.join(os.environ["SCRATCH"], f"kitbench_{os.getpid()}"))
    pstats.Stats(prof).sort_stats("cumulative").print_stats(35)


def cmd_combine(a):
    """--surrogate part runs (gen --seed k, each in its own dir) as one sample in --dir: their events pooled, sigma_hat
    the inverse-variance mean of theirs (MadEvent's scalar calls at one event cost ~50 ms: a 1e5-event run is split)"""
    import glob
    import h5py
    a.parts = sorted(q for d in a.parts for q in (glob.glob(d) if glob.has_magic(d) else [d]))   # [..] and ? patterns too
    assert a.expect is None or len(a.parts) == a.expect, f"{len(a.parts)} parts, expected {a.expect}"
    fs = [h5py.File(h5(d, a.proc, True), "r") for d in a.parts]
    assert len({str(f.attrs["surrogate"]) for f in fs}) == 1, "parts of different surrogates"
    s = np.array([float(f.attrs["sigma_pb"]) for f in fs])
    e = np.array([float(f.attrs["sigma_err_pb"]) for f in fs])
    w = 1.0 / e ** 2
    sig, err = float((w * s).sum() / w.sum()), float(w.sum() ** -0.5)
    chi2 = float((w * (s - sig) ** 2).sum() / max(len(s) - 1, 1))
    from scipy.stats import chi2 as chi2d
    pval = float(chi2d.sf(chi2 * max(len(s) - 1, 1), max(len(s) - 1, 1)))
    out = h5(os.path.abspath(a.dir), a.proc, True)
    with h5py.File(out + ".tmp", "w") as o:
        for k, v in fs[0].attrs.items():
            o.attrs[k] = v
        fs[0].copy("bulk_test", o)
        for k in fs[0]["mc/events"]:
            o[f"mc/events/{k}"] = np.concatenate([f[f"mc/events/{k}"][:] for f in fs])
        n = len(o["mc/events/me2"])
        o.attrs.update(sigma_pb=sig, sigma_err_pb=err, n=n, parts=len(fs), part_chi2_dof=chi2, part_chi2_p=pval,
                       part_dirs=json.dumps([os.path.abspath(d) for d in a.parts]),
                       check_rel=max(float(f.attrs["check_rel"]) for f in fs))
    for f in fs:
        f.close()
    os.replace(out + ".tmp", out)
    print(f"COMBINED {len(fs)} parts: {n} events, sigma_hat {sig:.6g} +- {err:.3g} pb, chi2/dof of the parts {chi2:.2f} "
          f"(p {pval:.2g}) -> {out}")
    # the 3-standard-error rule of the design's wiring check, as a p-value: 2.7e-3
    assert pval > 2.7e-3, "the parts' sigma_hat disagree beyond their errors"


def cmd_predict(a):
    from tools.kit_predict import predict
    out = os.path.join(os.path.abspath(a.dir), "pred_surr" if a.surr else "pred", os.path.basename(a.run.rstrip("/")))
    _, path = predict(a.run, ["mc"], out, h5=h5(os.path.abspath(a.dir), a.proc, a.surr))
    print(f"PREDICTED {a.run} -> {path}")


def wquantile(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return float(x[o][min(np.searchsorted(c, q), len(x) - 1)])


YB = 0.01   # the KIT bulk's bound on every singular pair: a pair below it is outside what protocol A trained on
CLASSES = ("bulk", "single collinear", "single soft", "soft + collinear", "double collinear", "double soft",
           "triple collinear", "other")


def limit_class(mom, yb=YB):
    """(N,) class of each e+e- -> u u~ g g event (KIT order e+ e- u u~ g g) by its unresolved pairs, s_ij/s < yb, among
    the singular pairs (those holding a gluon; u u~ is never singular). A parton is soft when two of its pairs are
    unresolved while the pair of its two partners is resolved (u u~ counts as resolved): s_ij, s_ik -> 0 with s_jk finite
    happens only as i goes soft. A quark and both gluons with all three pairs unresolved are triple collinear. Every
    other unresolved pair is a collinear pair; double collinear means two disjoint ones ((u g4, u~ g5) or (u g5, u~ g4)).
    Bakar's classes (email 2026-12-04, lines 24-26): soft gluon plus collinear pair, two collinear pairs, triple
    collinear, against single limits; his own definition is not in the email, so this is a reconstruction. A soft quark
    (subleading) and any other mix go to "other"."""
    m2 = lambda p: p[..., 0] ** 2 - (p[..., 1:] ** 2).sum(-1)
    s = m2(mom[:, 0] + mom[:, 1])
    U = {(i, j): m2(mom[:, i] + mom[:, j]) / s < yb for i in range(2, 6) for j in range(i + 1, 6) if j >= 4}
    no = np.zeros(len(s), bool)
    u = lambda i, j: U.get((min(i, j), max(i, j)), no)          # u u~ (2, 3): never unresolved
    soft = {i: np.any([u(i, j) & u(i, k) & ~u(j, k) for j in range(2, 6) for k in range(j + 1, 6) if i not in (j, k)], 0)
            for i in range(2, 6)}
    tc = {q: u(q, 4) & u(q, 5) & u(4, 5) & ~soft[4] & ~soft[5] for q in (2, 3)}   # a soft gluon also closes the triangle
    coll = {p: m & ~soft[p[0]] & ~soft[p[1]] & ~tc[2] & ~tc[3] for p, m in U.items()}   # pairs left after soft and triple
    ncoll = sum(coll.values())
    disjoint = (coll[(2, 4)] & coll[(3, 5)]) | (coll[(2, 5)] & coll[(3, 4)])
    nsg, sq = soft[4].astype(int) + soft[5], soft[2] | soft[3]
    out = np.full(len(s), "other", dtype=object)
    for name, m in [("bulk", ~np.any(list(U.values()), 0)),
                    ("triple collinear", (tc[2] | tc[3]) & (nsg == 0) & ~sq & (ncoll == 0)),
                    ("single collinear", (nsg == 0) & ~sq & ~tc[2] & ~tc[3] & (ncoll == 1)),
                    ("double collinear", (nsg == 0) & ~sq & ~tc[2] & ~tc[3] & (ncoll == 2) & disjoint),
                    ("single soft", (nsg == 1) & ~sq & (ncoll == 0)),
                    ("soft + collinear", (nsg >= 1) & ~sq & (ncoll >= 1)),
                    ("double soft", (nsg == 2) & ~sq & (ncoll == 0))]:
        out[m & (out == "other")] = name
    return out


def class_metrics(me2, me2_hat, cls):
    """per class, on events distributed as me2: its share of sigma (event fraction), sigma_hat/sigma inside it
    (mean u over its events, Bakar's 'the surrogate gives 0.13 of the true value') with its statistical error"""
    u = me2_hat / me2
    return {c: {"n": int(m.sum()), "share": float(m.mean()), "ratio": float(u[m].mean()),
                "ratio_stat": float(u[m].std() / np.sqrt(m.sum())) if m.sum() > 1 else None,
                "delta": delta_hist(np.log(u[m])), "absdelta": absdelta_hist(np.log(u[m]))}
            for c in CLASSES for m in [cls == c] if m.any()}


def delta_hist(d, w=0.05):
    """histogram of Delta = ln(|M_hat|^2/|M|^2), bins of width w covering every event (none clipped)"""
    e = np.arange(np.floor(d.min() / w), np.ceil(d.max() / w) + 1) * w
    if len(e) < 2:
        e = np.array([e[0], e[0] + w])
    c, _ = np.histogram(d, e)
    assert c.sum() == len(d)
    return {"edges": [float(x) for x in e], "counts": [int(x) for x in c]}


def absdelta_hist(d, w=0.1):
    """histogram of log10|Delta| on fixed w-decade edges (multiples of w, so seeds pool bin by bin) covering every
    event; |Delta| = 0 counted apart ("zero"), never clipped (Joaquin 2026-12-07: |Delta| on a log scale, as D42)"""
    a = np.abs(d)
    l = np.log10(a[a > 0])
    k = np.arange(np.floor(l.min() / w), np.ceil(l.max() / w) + 1) if l.size else np.array([0.0])
    if len(k) < 2:
        k = np.array([k[0], k[0] + 1])
    c, _ = np.histogram(l, k * w)
    assert c.sum() == l.size
    return {"k0": int(k[0]), "w": w, "counts": [int(x) for x in c], "zero": int((a == 0).sum())}


def mc_metrics(me2, me2_hat, boot=1000, seed=0):
    """slide-11 metrics on events distributed as me2 (module docstring)"""
    u = me2_hat / me2
    r = 1 / u
    rng = np.random.default_rng(seed)
    bs = [u[rng.integers(0, len(u), len(u))].mean() - 1 for _ in range(boot)]
    mean_r = 1 / u.mean()
    out = {"n": int(len(u)), "bias": float(u.mean() - 1), "bias_band": [float(np.quantile(bs, .16)), float(np.quantile(bs, .84))],
           "bias_stat": float(u.std() / np.sqrt(len(u))), "mean_r": float(mean_r),
           "eps2": {"max": float(mean_r / r.max())}, "r_max": {"max": float(r.max())}, "sigma_above": {}}
    for q in QS:
        rq = wquantile(r, u, q)
        out["r_max"][str(q)] = rq
        out["eps2"][str(q)] = float(mean_r / rq)
        out["sigma_above"][str(q)] = float(np.mean(np.maximum(r - rq, 0) * u))   # share of sigma over the cap
    return out


def surr_metrics(me2, me2_hat, sh, eh, se, ee):
    """slide-11 metrics on events distributed as me2_hat (module docstring): bias from the two integrals, eps2 of r"""
    r = me2 / me2_hat
    out = {"n": int(len(r)), "bias": sh / se - 1, "bias_err": sh / se * float(np.hypot(eh / sh, ee / se)),
           "mean_r": float(r.mean()), "eps2": {"max": float(r.mean() / r.max())}, "r_max": {"max": float(r.max())},
           "sigma_above": {}}
    for q in QS:
        rq = float(np.quantile(r, q))
        out["r_max"][str(q)] = rq
        out["eps2"][str(q)] = float(r.mean() / rq)
        out["sigma_above"][str(q)] = float(np.mean(np.maximum(r - rq, 0)) / r.mean())
    return out


def cmd_metrics(a):
    import glob
    import h5py
    res = {}
    for p in sorted(glob.glob(os.path.join(a.dir, "pred", "*", "*", "predictions.h5")) +
                    glob.glob(os.path.join(a.dir, "pred", "*", "predictions.h5"))):
        run = [s for s in p.split(os.sep) if s.startswith("kit_")][0]
        proc = "ee_uugg" if "_uugg_" in run else "ee_uug"
        with h5py.File(h5(a.dir, proc), "r") as f, h5py.File(p, "r") as P:
            me2 = f["mc/events/me2"][:].astype(np.float64)
            hat = 10 ** P["mc/events/log10_me2"][:].astype(np.float64)
            assert len(hat) == len(me2), f"{p}: {len(hat)} predictions for {len(me2)} events (a stale prediction)"
            res[run] = {"process": proc, "sigma_pb": float(f.attrs["sigma_pb"]), "check_rel": float(f.attrs["check_rel"]),
                        "ycut": float(f.attrs.get("ycut", YB)), **mc_metrics(me2, hat, a.boot)}
            if proc == "ee_uugg":
                res[run]["classes"] = class_metrics(me2, hat, limit_class(f["mc/events/momenta"][:]))
        print("CLAIM " + json.dumps({run: res[run]}))
    for p in sorted(glob.glob(os.path.join(a.dir, "pred_surr", "*", "predictions.h5"))):
        run = os.path.basename(os.path.dirname(p))
        proc = "ee_uugg" if "_uugg_" in run else "ee_uug"
        with h5py.File(h5(a.dir, proc, True), "r") as f, h5py.File(h5(a.dir, proc), "r") as fe, h5py.File(p, "r") as P:
            assert os.path.basename(str(f.attrs["surrogate"]).rstrip("/")) == run, (f.attrs["surrogate"], run)
            me2 = f["mc/events/me2"][:].astype(np.float64)
            hat = 10 ** P["mc/events/log10_me2"][:].astype(np.float64)
            sh, eh = float(f.attrs["sigma_pb"]), float(f.attrs["sigma_err_pb"])
            sl, ee = sigma_err_log(os.path.join(a.dir, f"{proc}_mg5.log"))     # the exact run's error (the log's sigma: 4 digits)
            se = float(fe.attrs["sigma_pb"])                                     # its sigma from the banner, full precision
            assert abs(sl / se - 1) < 1e-3, (sl, se)
            res[run + "/surrogate_sample"] = {"process": proc, "sigma_hat_pb": sh, "sigma_hat_err_pb": eh, "sigma_pb": se,
                                              "sigma_err_pb": ee, **surr_metrics(me2, hat, sh, eh, se, ee)}
        print("CLAIM " + json.dumps({run + "/surrogate_sample": res[run + "/surrogate_sample"]}))
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"-> {a.out}")


def _selfcheck():
    rng = np.random.default_rng(1)
    m = rng.lognormal(0, 2, 20000)
    r = mc_metrics(m, 1.1 * m, boot=50)
    assert abs(r["bias"] - 0.1) < 1e-12 and abs(r["eps2"]["max"] - 1) < 1e-12
    q = surr_metrics(m, m / 1.1, 1.1, 0.0, 1.0, 0.0)
    assert abs(q["bias"] - 0.1) < 1e-12 and abs(q["eps2"]["max"] - 1) < 1e-12 and q["sigma_above"]["0.99"] == 0
    noisy = m * rng.lognormal(0, 0.1, len(m))
    r = mc_metrics(m, noisy, boot=50)
    assert r["eps2"]["0.99"] > r["eps2"]["max"] and 0 < r["eps2"]["max"] < 1
    # absdelta_hist: |Delta| of either sign in its 0.1-decade bin, a zero apart, every event counted, none clipped
    h = absdelta_hist(np.array([0.0, 1e-3, -1e-3, 0.05, -2.0, 30.0]))
    assert h["zero"] == 1 and sum(h["counts"]) == 5 and h["k0"] == -30 and len(h["counts"]) == 45, h
    assert h["counts"][0] == 2 and h["counts"][-1] == 1, h
    # limit_class on hand-made u u~ g g events at sqrt s 1 TeV (e+ e- u u~ g g; massless, momentum balance not needed)
    def ev(*fs):   # final momenta from (E, theta, phi)
        p = [[500, 0, 0, 500], [500, 0, 0, -500]] + [[E, E * np.sin(t) * np.cos(f), E * np.sin(t) * np.sin(f), E * np.cos(t)] for E, t, f in fs]
        return np.array(p, float)
    hard = [(330, 0.3, 0), (330, 2.4, 2.0), (200, 1.6, 4.0), (140, 2.0, 5.5)]
    cases = {"bulk": hard, "single collinear": [hard[0], hard[1], hard[2], (140, 0.31, 0.01)],
             "single soft": [hard[0], hard[1], hard[2], (1e-3, 1.0, 1.0)],
             "soft + collinear": [hard[0], hard[1], (1e-3, 1.0, 1.0), (140, 2.41, 2.0)],
             "double collinear": [hard[0], hard[1], (200, 0.31, 0.01), (140, 2.41, 2.01)],
             "triple collinear": [hard[0], hard[1], (200, 0.305, 0.0), (140, 0.31, 0.01)],
             # the reviewer's case: s_u4, s_u5 unresolved, s_45 resolved: the u goes soft, not two collinear pairs
             "other": [(300, 1.2, 0), hard[1], (60, 1.9, 0), (300, 0.9, 0)]}
    got = limit_class(np.stack([ev(*c) for c in cases.values()]))
    assert list(got) == list(cases), dict(zip(cases, got))
    print("selfcheck ok")


def cmd_figure(a):
    import plot_style as ps
    ps.use()
    d = json.load(open(a.json))
    fig, axs = ps.figure(ncols=2, nrows=2)
    (a1, a2), (a3, cell) = axs
    runs = sorted(d, key=lambda k: d[k]["process"])
    lab = {"ee_uug": r"$e^+e^-\to u\bar ug$", "ee_uugg": r"$e^+e^-\to u\bar ugg$"}
    cols = [ps.C.blue, ps.C.vermillion, ps.C.green, ps.C.orange]
    for i, k in enumerate(runs):
        e = d[k]
        a1.errorbar([i], [abs(e["bias"])], yerr=[[abs(e["bias"]) - min(abs(x) for x in e["bias_band"])],
                    [max(abs(x) for x in e["bias_band"]) - abs(e["bias"])]], fmt="o", color=cols[i], label=lab[e["process"]])
        a1.plot([i], [e["bias_stat"]], "_", color=cols[i], ms=14)
        x = [1 - float(q) for q in QS] + [1 / e["n"]]
        a2.plot(x, [e["eps2"][str(q)] for q in QS] + [e["eps2"]["max"]], "o-", color=cols[i])
    a1.plot([], [], "_", color=ps.C.grey, ms=14, label="MC error")
    a1.set_yscale("log"); a1.set_xticks(range(len(runs)), [lab[d[k]["process"]] for k in runs])
    a1.set_ylabel(r"$|\hat\sigma/\sigma-1|$"); a1.set_xlim(-0.5, len(runs) - 0.5)
    a2.set_xscale("log"); a2.set_xlabel(r"$1-q$")
    a2.set_ylabel(r"$\epsilon_2=\langle r\rangle/r_{\max}$")
    if a.tt:   # the one-loop virtual: the threshold scan's exact quadrature per sqrt s (kit_threshold_scan collect)
        t = json.load(open(a.tt))
        b, vex = np.asarray(t["beta"]), np.asarray(t["sigma_v_exact"])
        sv = t["surrogates"][a.tt_run]
        a3.plot(b, np.asarray(sv["sigma_v"]) / vex - 1, "o-", color=ps.C.green, ms=3,
                label=r"$t\bar t$ virtual: $\sigma[\hat V]/\sigma[V]-1$")
        r = np.array([x if x is not None else np.nan for x in sv["ratio"]])
        a3.plot(b, r, "s--", color=ps.C.orange, ms=3, label=r"$t\bar t$: $\hat\sigma_{\rm NLO}/\sigma_{\rm NLO}-1$")
        a3.axhline(0, color="k", lw=0.8)
        a3.set_xscale("log"); a3.set_xlabel(r"$\beta=\sqrt{1-4m_t^2/s}$"); a3.set_ylabel("relative bias")
    else:
        a3.set_axis_off()
    ps.legend_cell(cell, [a1, a2, a3], fontsize=ps.LEGEND_MIN_PT)
    print("FIGURE", ps.save(fig, a.out))


def _figure_tree(ps, d, sur, lab, cols, out):
    fig, (a1, a2) = ps.figure(ncols=2)    # three columns run off the printable width
    for i, k in enumerate(sur):
        e, ex = d[k], d[k.split("/")[0]]
        c = cols[e["process"]]
        a1.errorbar([i - 0.1], [e["bias"]], yerr=[e["bias_err"]], fmt="o", color=c, label=lab[e["process"]])
        a1.errorbar([i + 0.1], [ex["bias"]], yerr=[ex["bias_stat"]], fmt="s", mfc="none", color=c)
        x = [1 - float(q) for q in QS] + [1 / e["n"]]
        a2.plot(x, [e["eps2"][str(q)] for q in QS] + [e["eps2"]["max"]], "o-", color=c)
    a1.plot([], [], "o", color=ps.C.grey, label="MadEvent on surrogate")
    a1.plot([], [], "s", mfc="none", color=ps.C.grey, label="reweighted exact events")
    a1.axhline(0, color="k", lw=0.8)
    lo, hi = a1.get_ylim(); a1.set_ylim(min(lo, -0.1 * (hi - lo)), max(hi, 0.1 * (hi - lo)))    # zero in view
    a1.set_xticks(range(len(sur)), [lab[d[k]["process"]] for k in sur]); a1.set_xlim(-0.5, len(sur) - 0.5)
    a1.set_ylabel(r"$\hat\sigma/\sigma-1$")
    a2.set_xscale("log"); a2.set_xlabel(r"$1-q$"); a2.set_ylabel(r"$\epsilon_2=\langle r\rangle/r_{\max}$")
    ps.legend_free(a1)
    print("FIGURE", ps.save(fig, out + "_tree"))


def cmd_figure_exact(a):
    """Slide 11 as written: (tree) sigma_hat/sigma - 1 per process and eps2 against 1 - q on MadEvent's |M_hat|^2 events;
    (tt) the integrated virtual's bias per sqrt s, threshold scan and bulk window."""
    import plot_style as ps
    ps.use()
    d = {}
    for j in a.json:
        d.update(json.load(open(j)))
    lab = {"ee_uug": r"$e^+e^-\to u\bar ug$", "ee_uugg": r"$e^+e^-\to u\bar ugg$"}
    cols = {"ee_uug": ps.C.blue, "ee_uugg": ps.C.vermillion}
    sur = sorted((k for k in d if k.endswith("/surrogate_sample")), key=lambda k: d[k]["process"])
    if sur:
        _figure_tree(ps, d, sur, lab, cols, a.out)
    if a.tt_bulk:
        fig, (b1, cell) = ps.figure(ncols=2)
        for path, mk, name in ((a.tt_scan, "s", "threshold scan"), (a.tt_bulk, "o", "bulk window")):
            if not path:
                continue
            t = json.load(open(path))
            sv = t["surrogates"][a.tt_run]
            y = np.asarray(sv["sigma_v"]) / np.asarray(t["sigma_v_exact"]) - 1
            b1.plot(t["beta"], y, mk + "-", ms=3, color=ps.C.green if mk == "o" else ps.C.orange, label=name)
        b1.axhline(0, color="k", lw=0.8)
        b1.set_yscale("symlog", linthresh=1e-4)    # threshold -0.3 and bulk 1e-3 on one axis
        b1.set_xscale("log"); b1.set_xlabel(r"$\beta=\sqrt{1-4m_t^2/s}$"); b1.set_ylabel(r"$\sigma[\hat V]/\sigma[V]-1$")
        ps.legend_cell(cell, [b1], fontsize=ps.LEGEND_MIN_PT)
        print("FIGURE", ps.save(fig, a.out + "_tt"))


def cmd_summary(a):
    """the numbers of docs/results.tex from the metrics JSONs (tools/verify_claims.py reads the last JSON line), per
    process: the surrogate sample's sigma_hat/sigma - 1 and its MC error, the exact events' reweighted E_exact[u] - 1 and
    its error, and eps2 / r_max at each quantile (q99, q999, q9999, max)"""
    out = {}
    for f in a.json:
        for k, v in json.load(open(f)).items():
            if "eps2" not in v:
                continue
            q = {"0.99": "q99", "0.999": "q999", "0.9999": "q9999", "max": "max"}
            # --by-run: one entry per run and y_cut (the y_cut samples hold several runs of one process)
            name = "%s@%g" % (k.removesuffix("/surrogate_sample"), v.get("ycut", YB)) if a.by_run else v["process"]
            r = out.setdefault(name, {})["surr" if k.endswith("/surrogate_sample") else "exact"] = {
                "bias": v["bias"], "err": v.get("bias_err", v.get("bias_stat")), "n": v["n"], "sigma_pb": v["sigma_pb"],
                **{"eps2_" + q[t]: x for t, x in v["eps2"].items()}, **{"rmax_" + q[t]: x for t, x in v["r_max"].items()}}
            if a.by_run and "classes" in v:   # sigma_hat/sigma per limit class, keyed without spaces
                r["classes"] = {n.replace(" + ", "_").replace(" ", "_"): c["ratio"] for n, c in v["classes"].items()}
            if "sigma_hat_pb" in v:
                r.update(sigma_hat_pb=v["sigma_hat_pb"], sigma_hat_err_pb=v["sigma_hat_err_pb"], sigma_err_pb=v["sigma_err_pb"])
    for r in out.values():
        if "surr" in r and "exact" in r:   # the wiring check: the two estimates of the bias, in MC errors
            r["sep"] = abs(r["surr"]["bias"] - r["exact"]["bias"]) / r["surr"]["err"]
    print(json.dumps(out))


# kit_benchmark step 27: the arms of the y_cut test, legend names and styles as the protocol-B figures (kit_zoom versus)
YCUT_ARMS = [("kit_B_ee_uugg_me2_n100000_t3000_final_slimB", r"slim $R$, bulk + hard", "vermillion", "s"),
             ("kit_A_ee_uugg_me2_n100000_t1831_final_slim", r"slim $R$, bulk", "sky", "P"),
             ("kit_B_ee_uugg_me2_n100000_t3000_a2B", r"LLoCa factor, bulk + hard", "blue", "o"),
             ("kit_A_ee_uugg_me2_n100000_t1831_hpo_asym_cont", r"LLoCa factor, bulk", "orange", "D"),
             ("kit_A_ee_uugg_me2_n100000_t14400_mlpmlp_s", r"MLP, log invariants", "green", "^")]
# Bakar's numbers on the LLoCa factor model and his MLP (KIT email 2026-12-04 lines 18-26): sigma_hat/sigma - 1 at
# y_cut 1e-2, 1e-3, 1e-4, and his class ratios at the deepest cut (single limits 0.7-0.85: drawn as that range)
BAKAR_BIAS = {"surr": [-0.002, -0.26, -0.60], "mlp": [-0.001, 0.0005, 0.03]}
BAKAR_CLASS = {"soft + collinear": (0.13, 0), "double collinear": (0.48, 0), "triple collinear": (0.20, 0),
               "single collinear": (0.775, 0.075), "single soft": (0.775, 0.075)}
# the class figure's tick symbols (defined in its caption): c collinear pair, s soft gluon, as many letters as limits
CLASS_SYM = {"bulk": "bulk", "single collinear": "$c$", "single soft": "$s$", "double collinear": "$cc$",
             "soft + collinear": "$sc$", "triple collinear": "$ccc$", "double soft": "$ss$", "other": "other"}
YCUT_CLASSES = ("bulk", "single collinear", "single soft", "double collinear", "soft + collinear", "triple collinear",
                "double soft", "other")


def tail_cut(tot, gap):
    """index of the first bin kept above an isolated left tail: the right end of the first run of `gap` empty bins met
    walking left from the last populated bin (0 when there is none, no underflow)"""
    run = 0
    for b in range(int(np.flatnonzero(tot)[-1]), -1, -1):
        run = run + 1 if tot[b] == 0 else 0
        if run == gap:
            return b + gap
    return 0


def cmd_ycutspecs(a):
    """tools/plot.py specs of step 27 from the three samples' metrics (y_cut 1e-2, 1e-3, 1e-4): sigma_hat/sigma - 1
    against y_cut per arm (the MLP's three seeds as three points, Bakar's numbers beside); sigma_hat/sigma per limit
    class per arm at the deepest cut; log10|Delta| per class and arm at the deepest cut (one figure a class)"""
    J = {float(json.load(open(f))[next(iter(json.load(open(f))))]["ycut"]): json.load(open(f)) for f in a.json}
    ys = sorted(J)
    out = lambda n: os.path.join(a.out, n)
    def runs(d, key):
        return [k for k in d if k.startswith(key)]
    arms, recs = {}, []
    for i, (key, lab, c, mk) in enumerate(YCUT_ARMS):
        arms[f"a{i}"] = {"label": lab, "color": c, "marker": mk, "line": "" if "mlp" in key else "-"}
        for y in ys:
            for k in runs(J[y], key):
                e = J[y][k]
                recs.append({"arm": f"a{i}", "x": y, "y": e["bias"], "yerr": e["bias_stat"]})
    arms["k0"] = {"label": r"LLoCa factor, bulk (KIT)", "color": "orange", "marker": "D", "open": True, "line": ""}
    arms["k1"] = {"label": r"MLP (KIT)", "color": "green", "marker": "^", "open": True, "line": ""}
    for y, b, m in zip([0.01, 0.001, 0.0001], BAKAR_BIAS["surr"], BAKAR_BIAS["mlp"]):
        # Bakar's points 35% right of their y_cut, drawn on top: at 15% his MLP's +3% at 1e-4 hid under our MLP seeds
        recs += [{"arm": "k0", "x": y * 1.35, "y": b}, {"arm": "k1", "x": y * 1.35, "y": m}]
    arms["k1"]["zorder"] = 4
    # linear y: the biases run -0.6 to +0.04, a symlog band only added confusing +-10^0 ticks; x and y to the data
    S = [{"kind": "metric", "out": out("ycut_bias"), "records": recs, "arms": arms, "xscale": "log", "yscale": "linear",
          "xlabel": r"$y_{\rm cut}$", "ylabel": r"$\hat\sigma/\sigma-1$",
          "process": r"$e^+e^-\to u\bar ugg$", "process_loc": "upper right", "legend": "lower right",
          "legend_pt": "min", "hline": {"y": 0, "label": None}, "xlim": [5e-5, 2e-2], "ylim": [-1.0, 0.12], "room": True}]   # the bottom third holds the legend
    y0 = ys[0]
    cl = [c for c in YCUT_CLASSES if any(c in J[y0][k].get("classes", {}) for k in J[y0])]
    recs, arms2 = [], {}
    for i, (key, lab, c, mk) in enumerate(YCUT_ARMS):
        arms2[f"a{i}"] = dict(arms[f"a{i}"], line="")
        for k in runs(J[y0], key):
            C = J[y0][k]["classes"]
            recs += [{"arm": f"a{i}", "x": j + 0.08 * (i - 2), "y": C[n]["ratio"], "yerr": C[n]["ratio_stat"]}
                     for j, n in enumerate(cl) if n in C]
    arms2["k0"] = arms["k0"]
    recs += [{"arm": "k0", "x": j + 0.3, "y": BAKAR_CLASS[n][0], "yerr": BAKAR_CLASS[n][1]} for j, n in enumerate(cl) if n in BAKAR_CLASS]
    S.append({"kind": "metric", "out": out("ycut_classes"), "records": recs, "arms": arms2, "xscale": "linear",
              "yscale": "linear", "xticks": list(range(len(cl))), "xticklabels": [CLASS_SYM[n] for n in cl],
              "xlabel": r"unresolved pairs ($s_{ij}/s<0.01$)", "ylabel": r"$\hat\sigma/\sigma$ in the class",
              "process": r"$e^+e^-\to u\bar ugg$", "process_loc": "upper left", "legend": "lower left", "legend_pt": "min",
              "hline": {"y": 1, "label": None}, "xlim": [-0.6, len(cl) - 0.4], "ylim": [-1.0, 1.45]})
    # D898 (Joaquin 2026-12-08 'yes'): the class breakdown of KIT's bias on the model sent to them, for Joaquin to
    # forward to KIT: sigma_hat_c/sigma_c per class (KIT's numbers beside) and each class's share of
    # sigma_hat/sigma - 1, (sigma_c/sigma)(sigma_hat_c/sigma_c - 1), which sums to the bias over the classes
    sent = next(k for k, lab, _, _ in YCUT_ARMS if k.endswith("hpo_asym_cont"))
    e = J[y0][next(iter(runs(J[y0], sent)))]
    C = e["classes"]
    assert abs(sum(C[n]["share"] * (C[n]["ratio"] - 1) for n in C) - e["bias"]) < 1e-6, "class shares do not sum to the bias"
    recs = [{"arm": "m", "x": j, "y": C[n]["ratio"], "yerr": C[n]["ratio_stat"]} for j, n in enumerate(cl)]
    recs += [{"arm": "k", "x": j + 0.2, "y": BAKAR_CLASS[n][0], "yerr": BAKAR_CLASS[n][1]} for j, n in enumerate(cl) if n in BAKAR_CLASS]
    recs += [{"arm": "m", "x": j, "y": C[n]["share"] * (C[n]["ratio"] - 1), "lower": True} for j, n in enumerate(cl)]
    S.append({"kind": "metric", "out": out("ycut_breakdown_sent"), "records": recs,
              "arms": {"m": {"label": "network on our MadEvent sample", "color": "orange", "marker": "D", "line": ""},
                       "k": {"label": r"KIT's numbers ($c$, $s$: their range)", "color": "orange", "marker": "D", "open": True, "line": ""}},
              "xscale": "linear", "yscale": "linear", "xticks": list(range(len(cl))),
              "xticklabels": [CLASS_SYM[n] for n in cl], "xlabel": r"unresolved pairs ($s_{ij}/s<0.01$)",
              "ylabel": r"$\hat\sigma_c/\sigma_c$", "lower": {"ylabel": r"$(\sigma_c/\sigma)(\hat\sigma_c/\sigma_c-1)$", "ylim": [-0.19, 0.02]},
              "process": r"$e^+e^-\to u\bar ugg$", "process_loc": "upper left", "legend": "upper right",
              "hline": {"y": 1, "label": None}, "xlim": [-0.6, len(cl) - 0.4], "ylim": [0, 1.6]})
    # |Delta| per class, one figure each, in plot.py's delta kind (log10|Delta| on 0.1-decade edges, as D42 /
    # arXiv:2603.22407; Joaquin 2026-12-07: "use the absolute value of the delta and plot in a logscale")
    slug = lambda n: n.replace(" + ", "_").replace(" ", "_")
    # Joaquin 2026-12-07: "I have no idea why you keep showing me lloca, why are you not redrawing the plots I asked for"
    DROP_LLOCA = {k for k, lab, _, _ in YCUT_ARMS if lab.startswith("LLoCa")}
    GAP = 20   # empty 0.1-decade bins (2 decades, every arm summed) that cut an isolated left tail into the underflow bin
    for n in cl:
        P = {}
        for i, (key, lab, c, mk) in enumerate(YCUT_ARMS):
            if key in DROP_LLOCA:
                continue
            hs = [J[y0][k]["classes"][n]["absdelta"] for k in runs(J[y0], key) if n in J[y0][k]["classes"]]
            if hs:
                assert all(h["zero"] == 0 for h in hs), f"{n}: events with Delta = 0 (not on a log axis): {[h['zero'] for h in hs]}"
                P[i] = hs
        w = next(iter(P.values()))[0]["w"]
        lo = min(h["k0"] for hs in P.values() for h in hs); hi = max(h["k0"] + len(h["counts"]) for hs in P.values() for h in hs)
        pools = {}
        for i, hs in P.items():   # the MLP's three seeds pooled bin by bin (the plot normalises per arm)
            pools[i] = np.zeros(hi - lo, int)
            for h in hs:
                pools[i][h["k0"] - lo:h["k0"] - lo + len(h["counts"])] += h["counts"]
        # an isolated left tail (a run of GAP empty bins over every arm before it, e.g. one exact prediction at
        # |Delta| = 2e-16) goes into one underflow bin at the left edge: drawn, counted in the record, never dropped
        f = tail_cut(sum(pools.values()), GAP)
        recs = []
        for i, pl in pools.items():
            under = int(pl[:f].sum()) if f else 0
            k0 = lo + f - 1 if f else lo
            cnt = ([under] + pl[f:].tolist()) if f else pl.tolist()
            recs.append({"arm": f"a{i}", "edges": [float(10 ** (k * w)) for k in range(k0, k0 + len(cnt) + 1)], "counts": cnt,
                         "underflow": under, "underflow_below": float(10 ** ((lo + f) * w)) if f else None})
        S.append({"kind": "delta", "abs": True, "out": out(f"ycut_absdelta_{slug(n)}"), "records": recs,
                  "arms": {f"a{i}": {"label": lab, "color": c} for i, (key, lab, c, mk) in enumerate(YCUT_ARMS) if key not in DROP_LLOCA},
                  "process": r"$e^+e^-\to u\bar ugg$", "process_loc": "upper right", "legend": "upper left",
                  "legend_pt": "min"})   # y: plot.py's top at the tallest peak, then only the room the legend needs (ps.save)
    os.makedirs(a.out, exist_ok=True)
    for sp in S:
        json.dump(sp, open(sp["out"] + ".spec.json", "w"), indent=1)
        print("SPEC", sp["out"] + ".spec.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen"); g.add_argument("proc", choices=PROC); g.add_argument("--dir", required=True)
    g.add_argument("--n", type=int, default=100000); g.add_argument("--seed", type=int, default=11)
    g.add_argument("--cores", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    g.add_argument("--surrogate", help="a KIT run: MadEvent integrates and unweights its |M_hat|^2 (module docstring)")
    g.add_argument("--ycut", type=float, default=0.01, help="the cut s_ij/s > ycut on every singular pair (0.01: KIT's bulk)")
    sv = sub.add_parser("serve"); sv.add_argument("proc", choices=PROC); sv.add_argument("run"); sv.add_argument("sa")
    sv.add_argument("--stats"); sv.add_argument("fifo_in"); sv.add_argument("fifo_out")
    p = sub.add_parser("predict"); p.add_argument("proc", choices=PROC); p.add_argument("--dir", required=True)
    p.add_argument("run"); p.add_argument("--surr", action="store_true", help="the --surrogate run's events")
    m = sub.add_parser("metrics"); m.add_argument("--dir", required=True); m.add_argument("--out", required=True)
    m.add_argument("--boot", type=int, default=1000)
    fg = sub.add_parser("figure"); fg.add_argument("json"); fg.add_argument("--out", required=True); fg.add_argument("--tt", help="the threshold scan's JSON (kit_threshold_scan collect)"); fg.add_argument("--tt-run")
    fx = sub.add_parser("figure_exact"); fx.add_argument("json", nargs="*"); fx.add_argument("--out", required=True)
    fx.add_argument("--tt-scan"); fx.add_argument("--tt-bulk"); fx.add_argument("--tt-run")
    b = sub.add_parser("bench"); b.add_argument("proc", choices=PROC); b.add_argument("run")
    b.add_argument("--batch", type=int, default=32); b.add_argument("--calls", type=int, default=20)
    cb = sub.add_parser("combine"); cb.add_argument("proc", choices=PROC); cb.add_argument("--dir", required=True)
    cb.add_argument("parts", nargs="+", help="the part runs' --dir (a quoted glob is expanded)")
    cb.add_argument("--expect", type=int, help="the number of parts")
    sm = sub.add_parser("summary"); sm.add_argument("json", nargs="+"); sm.add_argument("--by-run", action="store_true")
    sub.add_parser("selfcheck")
    yc = sub.add_parser("ycutspecs"); yc.add_argument("json", nargs="+"); yc.add_argument("--out", required=True)
    a = ap.parse_args()
    {"gen": cmd_gen, "serve": cmd_serve, "predict": cmd_predict, "metrics": cmd_metrics, "figure": cmd_figure, "figure_exact": cmd_figure_exact,
     "bench": cmd_bench, "combine": cmd_combine, "summary": cmd_summary,
     "selfcheck": lambda a: _selfcheck(), "ycutspecs": cmd_ycutspecs}[a.cmd](a)


if __name__ == "__main__":
    main()
