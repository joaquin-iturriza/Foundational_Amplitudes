"""extrap_explain step 7: do the generator's code at the commit that built the W-plus-b _smix pools reproduce their labels?
Run with the old tree first on sys.path (`--code DIR`, a `git archive` of that commit) and MG5_WORK_DIR private (the
standalone is built fresh by that code): each process's first `n` _smix val events relabelled at the pool's own
per-event alpha_s (.alphas.npy), max / median relative difference against the stored labels, and the card's top-width
line as that code wrote it. CPU job (scripts/job_extrap_copy.sh smix_cause).
A pool is refused unless the commit its sidecar records has the same GEN_FILES as --commit.
    python analysis/extrap_explain/smix_cause.py --code DIR --commit C [--n 200] process ...   -> SMIX_CAUSE {json} per process
"""
import argparse, glob, json, os, subprocess, sys

import numpy as np

GEN_FILES = ("mg5_pipeline_final.py", "datagen.py", "recipes/catalog_v4_processes.yaml")
ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True); ap.add_argument("--commit", required=True); ap.add_argument("--n", type=int, default=200); ap.add_argument("procs", nargs="+")
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.code))
assert os.path.realpath(os.environ["MG5_WORK_DIR"]).startswith(os.path.realpath(os.environ["TMPDIR"])), "private MG5_WORK_DIR"
import datagen  # noqa: E402  (the old tree's)
import mg5_pipeline_final as mg  # noqa: E402
assert os.path.dirname(os.path.abspath(mg.__file__)) == os.path.abspath(a.code), mg.__file__

for p in a.procs:
    try:
        cfg = mg.PROCESSES[p]
        fs = sorted(glob.glob(os.path.join(os.environ["DATA_DIR"], f"{p}_[0-9]*GeV_val_smix_amplitudes.npy")))
        assert len(fs) == 1, fs
        built = json.load(open(fs[0] + ".recipe.json")).get("provenance", {}).get("git_commit", "")
        # the checkout's HEAD when the pool was written; the code under test must have the same generator files
        assert built and subprocess.run(["git", "diff", "--quiet", built, a.commit, "--", *GEN_FILES]).returncode == 0, \
            f"pool written at {built!r}: its generator files differ from {a.commit}'s"
        nf = int(cfg["nfinal"]) + 2
        rows = np.asarray(np.load(fs[0], mmap_mode="r")[:a.n], np.float64)
        assert rows.shape[1] == 5 * nf + 1, (rows.shape, nf)
        m, amp = rows[:, :4 * nf].reshape(-1, nf, 4), rows[:, -1]
        al = np.load(fs[0][:-len(".npy")] + ".alphas.npy")[:a.n]
        sa = datagen.ensure_backend(p)
        _, _, drv, eff = mg.detect_compiled_backend(sa)
        wt = [ln.rstrip("\n") for ln in open(os.path.join(eff, "Cards", "param_card.dat")) if "DECAY" in ln.upper() and " 6 " in ln + " "]
        with mg.CppDriverPipe(drv, eff) as pipe:
            x = np.asarray(pipe.compute([(y, None) for y in m], perm=mg.row_to_slot_perm(cfg["pdg_ids"], cfg["mg5_generate"]),
                                        alphas=al), np.float64)
        d = np.abs(x / amp - 1)
        r = {"process": p, "pool": os.path.basename(fs[0]), "built_at": built, "max": float(d.max()), "median": float(np.median(d)),
             "n_over_1e-6": int((d > 1e-6).sum()), "n": int(len(d)), "wt_card_lines": wt, "generate": cfg["mg5_generate"],
             "patches": cfg.get("param_card_patches")}
    except Exception as e:  # one line per process: a failure leaves the others'
        r = {"process": p, "error": repr(e)[:400]}
    print("SMIX_CAUSE " + json.dumps(r), flush=True)
