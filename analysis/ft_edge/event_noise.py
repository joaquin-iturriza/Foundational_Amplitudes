"""ft_edge step [19]: is the 3.6e-2 gap between scratch seed 43's stored validation MSE at k = T and its kept outputs (laststep.py)
the frame noise of lloca's collinear references? The last step's weights read REPEAT times on the validation events, keeping
every event's error, then twice with the noise from a fixed hash (tools/rebuild_run.deterministic_frame_noise). Descriptive, after the data.
Read 2026-12-23 (FA-ccin2p3-723500af, data/event_noise.jsonl): one event jumps from read to read and carries the gap. The two hashed
reads of seed 43 differ as much, so the collinear references' random draw is not its (only) source; rounding on the GPU is not tested apart.
    python3 analysis/ft_edge/event_noise.py --claims           the committed reads' numbers, one line
    on CC (GPU, job_noise.sh):  python analysis/ft_edge/event_noise.py <run_dir>   (one run a process: the hash stays patched in)
"""
import json, os, shutil, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(os.path.dirname(HERE)), os.path.join(os.path.dirname(os.path.dirname(HERE)), "tools")]
T, REPEAT = 34000, 40


def summary(R, stored, hashed, reg):
    """R (reads, events): ln r of each read; stored: the trajectory's MSE at k = T"""
    m = (R ** 2).mean(1)
    sp = np.ptp(R, axis=0)                       # each event's range over the reads
    top = np.argsort(-sp)[:5]
    quiet = np.delete(R, top[:1], axis=1)        # the same MSE without the event that moves most
    return {"mse_stored": stored, "mse_reads": m.tolist(), "stored_inside": bool(m.min() * (1 - 1e-4) <= stored <= m.max() * (1 + 1e-4)),
            "rel_range": float(np.ptp(m) / m.mean()), "rel_range_without_top_mover": float(np.ptp((quiet ** 2).mean(1)) / m.mean()),
            "n_moving": int((sp > 1e-6).sum()), "med_abs_r": np.median(np.abs(R), axis=1).tolist(),
            "movers": [{"event": int(i), "min": float(R[:, i].min()), "max": float(R[:, i].max())} for i in top],
            "mse_hashed": hashed, "frame_reg": reg}


def claims():
    out, r3 = {}, lambda x: float("%.3g" % x)
    for l in open(os.path.join(HERE, "data", "event_noise.jsonl")):
        d = json.loads(l[l.index("{"):])
        m, e, a = np.array(d["mse_reads"]), d["movers"][0], np.array(d["med_abs_r"])
        out[os.path.basename(d["run_dir"])] = {"n_reads": len(m), "stored": r3(d["mse_stored"]), "min": r3(m.min()), "max": r3(m.max()), "stored_inside": d["stored_inside"],
            "sd_pct": r3(100 * m.std(ddof=1) / m.mean()), "range_pct": r3(100 * d["rel_range"]), "range_without_top_mover_pct": r3(100 * d["rel_range_without_top_mover"]), "event": e["event"], "event_min": r3(abs(e["min"])),
            "event_max": r3(abs(e["max"])), "hashed_gap_pct": r3(100 * abs(d["mse_hashed"][0] / d["mse_hashed"][1] - 1)), "med_range_pct": r3(100 * np.ptp(a) / np.median(a))}
    print(json.dumps(out))


def main(rd):
    import rebuild_run
    import trajectory as TR
    work = os.path.join("runs", "zz_evnoise_" + os.path.basename(os.path.dirname(rd)) + "_" + os.path.basename(rd))   # sweep + trial: unique
    shutil.rmtree(work, ignore_errors=True)   # this read's own scratch, left by a killed attempt
    exp, _, _ = TR.build(rd, work)
    std = float(np.asarray(exp.prepd_std[0]).ravel()[0])
    exp.model.load_state_dict(TR.load(os.path.join(rd, "models", f"model_run0_step{T}.pt.gz"))["model"])
    exp.model.eval()
    read = lambda: (lambda z, y, *_: (z.astype(float) - y) * std)(*TR.forward(exp, exp.val_loader, TR.N_VAL, False))
    R = np.array([read() for _ in range(REPEAT)]).reshape(REPEAT, -1)
    stored = next(s for s in json.load(open(os.path.join(rd, "trajectory.json")))["steps"] if s["step"] == T)["val"]["mse"]
    rebuild_run.deterministic_frame_noise()
    hashed = [float((read() ** 2).mean()) for _ in range(2)]
    shutil.rmtree(work, ignore_errors=True)
    print("EVNOISE " + json.dumps({"run_dir": rd, **summary(R, stored, hashed, {k: v / 2 for k, v in rebuild_run.FRAME_REG.items()})}), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        R = np.full((4, 10), 1e-3); R[2, 7] = 5e-3
        s = summary(R, float((R[2] ** 2).mean()), [], {})
        assert s["movers"][0]["event"] == 7 and s["n_moving"] == 1 and s["stored_inside"] and s["rel_range_without_top_mover"] < 1e-12
        assert not summary(R, 1.0, [], {})["stored_inside"]
    elif sys.argv[1:] == ["--claims"]:
        claims()
    else:
        main(sys.argv[1])
