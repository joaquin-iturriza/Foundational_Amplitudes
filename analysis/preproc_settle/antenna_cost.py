"""Cost of the merged generalised antenna (experiment._antenna_log) per event, per colour structure (quark lines L,
gluons n, legs N), and of building the catalog's training targets with it (plan entry preproc_settle, step 12: Joaquin
asked whether the antenna's slowness matters in real use). The antenna runs once per event in init_data, before the
memmap cache is written, so its cost is paid once per cache build.

The term count is L! n! C(n+L-1, L-1) with quarks, (n-1)!/2 for n >= 3 gluons alone; the time per event does not
depend on the momenta's values, so it is timed on random timelike momenta of the right shape, in batches of BATCH events
(init_data passes a process's whole pool at once), best of REPEAT.
    .venv-cpu/bin/python analysis/preproc_settle/antenna_cost.py    -> data/antenna_cost.json
"""
import collections, itertools, json, math, os, platform, sys, time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from analysis.preproc_settle.learned_power import SETS, merged_antenna, procs   # noqa: E402

BATCH, REPEAT = 20000, 3


def structure(pdgs):
    L = sum(1 <= abs(x) <= 6 and (x > 0) == (i > 1) for i, x in enumerate(pdgs))
    n = sum(x == 21 for x in pdgs)
    return L, n, len(pdgs)


def n_terms(L, n):
    if L == 0:
        return 0 if n == 0 else max(1, math.factorial(n - 1) // 2)
    return math.factorial(L) * math.factorial(n) * math.comb(n + L - 1, L - 1)


def time_one(pdgs):
    rng = np.random.default_rng(0)
    p = rng.normal(size=(BATCH, len(pdgs), 3))
    P = np.concatenate([np.linalg.norm(p, axis=-1, keepdims=True) * 1.01, p], -1)
    merged_antenna("x", P, pdgs)   # warm-up (imports)
    best = min(_t(lambda: merged_antenna("x", P, pdgs)) for _ in range(REPEAT))
    return best / BATCH


def _t(f):
    t = time.perf_counter(); f(); return time.perf_counter() - t


def main():
    import mg5_pipeline_final as mg
    seen, rows, train = {}, collections.defaultdict(lambda: {"processes": 0, "sets": set()}), []
    for s in SETS:
        for p in procs(s):
            pc = mg.PROCESSES.get(p["name"]) or mg.PROCESSES.get(p["name"].split("__")[0])
            assert pc is not None, p["name"]
            pdgs = [int(x) for x in pc["pdg_ids"]]
            k = structure(pdgs)
            seen.setdefault(k, pdgs)
            rows[k]["processes"] += 1; rows[k]["sets"].add(s)
            if s == "train":
                train.append((k, p["n_train"] + p.get("n_val", 0) + p.get("n_test", 0)))
    t = {k: time_one(v) for k, v in seen.items()}
    out = {"cpu": platform.processor() or platform.machine(), "batch": BATCH, "repeat": REPEAT,
           "structures": [{"L": k[0], "n_g": k[1], "N": k[2], "terms": n_terms(k[0], k[1]), "us_per_event": 1e6 * t[k],
                           "processes": rows[k]["processes"], "sets": sorted(rows[k]["sets"])} for k in sorted(t)],
           "train_events": sum(e for _, e in train), "train_processes": len(train),
           "train_cpu_s": sum(e * t[k] for k, e in train)}
    json.dump(out, open(os.path.join(HERE, "data", "antenna_cost.json"), "w"), indent=1)
    for r in out["structures"]:
        print("L=%d n_g=%d N=%d terms=%3d  %7.2f us/event  %4d processes" % (r["L"], r["n_g"], r["N"], r["terms"],
                                                                            r["us_per_event"], r["processes"]))
    print("base_train trees: %d processes, %.3g events, %.0f CPU-s for the antenna" % (
        out["train_processes"], out["train_events"], out["train_cpu_s"]))


if __name__ == "__main__":
    main()
