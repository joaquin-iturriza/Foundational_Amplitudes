"""kit_twoloop_data step 20 (D896 "No searches"): g g -> t t~ fine-tunes on V2/B - U2 at each arm's V2/B search's best
lr and batch, seeds 42-44, plus the tree arm from the seed-43 tree parent: 4 D x 4 cells x 3 seeds = 48 detached
trials of sweep/trial_job.sh (drive.py's launch path), hp_idx = the seed, so each run is runs/<config>/trial_00<seed>.
Wall limit as drive.py's (1.5x the config's time + 6 min); lr and batch are read from sweeps_local/ho2_<arm>_ggtt_n<D>/summary.txt at submission (no literal in a two-loop file).

    python sweep/submit_ho2_u2fixed.py jeanzay:48 [ccin2p3:N ...] [--dry-run]   # the allotment of site pick
"""
import os
import re
import subprocess
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "analysis", "selective_rescale"))
from stage2_seeds import best_params  # noqa: E402

DS, SEEDS = [100, 316, 1000, 2000], [42, 43, 44]
# (config, the V2/B search whose best lr and batch it takes)
CELLS = [(f"ho2_{a}U2_ggtt_n{D}", f"ho2_{a}_ggtt_n{D}") for D in DS for a in ("ftT", "ftTL", "ftTLL")] + \
        [(f"ho2_ftTU2p43_ggtt_n{D}", f"ho2_ftT_ggtt_n{D}") for D in DS]


def hours_of(t):
    h, m, s = map(int, t.split(":"))
    return h + m / 60 + s / 3600


def jobs():
    for cfg, src in CELLS:
        c = yaml.safe_load(open(os.path.join(HERE, f"sweep_config_{cfg}.yaml")))
        hp = best_params(os.path.join(ROOT, "sweeps_local", src, "summary.txt"))
        assert sorted(k.split("=")[0] for k in hp) == ["training.batchsize", "training.lr"], (src, hp)
        (T,) = c["fidelity_schedule"]["t_steps"]
        for sd in SEEDS:
            yield cfg, c["cluster"]["time"], T, sd, hp + [f"seed={sd}"]   # seed after fixed_params' seed: last wins


def main():
    dry = "--dry-run" in sys.argv
    slots = [s for a in sys.argv[1:] if not a.startswith("--") for s in [a.split(":")[0]] * int(a.split(":")[1])]
    todo = list(jobs())
    assert len(slots) == len(todo), f"allotment {len(slots)} != {len(todo)} jobs"
    for site, (cfg, t, T, sd, hp) in zip(slots, todo):
        h = hours_of(t)
        args = ["site", "submit", site, "FA", "sweep/trial_job.sh", "--no-sync", "--item", "kit_twoloop_data",
                "--note", f"{cfg} seed {sd} (D896)", "--hdr=--time=%02d:%02d:00" % divmod(round((h * 1.5 + 0.1) * 60), 60), "--hdr=--cpus-per-task=4",
                f"--hdr=--job-name={cfg[:20]}_{sd}", "--est-gpu-hours", "%.2f" % h, "--disk-gb", "0.1"]
        args += ["--allow-jeanzay"] if site == "jeanzay" else ["--hdr=--mem=8G"]
        args += ["--", "--sweep-config", f"sweep/sweep_config_{cfg}.yaml", "--detached", "--trial-idx", str(sd),
                 "--hp-idx", str(sd), "--t-steps", str(T)] + [x for kv in hp for x in ("--hp", kv)]
        if dry:
            print(" ".join(args))
            continue
        out = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
        m = re.search(r"\brun\s+(\S+)", out)
        print(f"{cfg} seed {sd}: {m.group(1) if m else 'NO RUN ID: ' + out[-400:]}", flush=True)


if __name__ == "__main__":
    main()
