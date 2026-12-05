"""Run lines of loop_r's matched tests (plan loop_r steps 2 and 5) for scripts/job_seed_batch.sh: each scratch V/B
cell's best HPs (analysis/loop_transfer_uudd/data/vb_widened_bests.json, arm scrvb) rerun per arm and seed, one run
per chunk file (one job per run, so a batch finishes in one wave). The arm's overrides are the only difference;
data.diagram_skip_loop_lines=false keeps the masks the baselines' searches ran with (step 11's switch).
    python3 analysis/loop_r/matched_runs.py --step 2|5 --out analysis/loop_r/chunks
"""
import argparse, json, os
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BESTS = os.path.join(ROOT, "analysis/loop_transfer_uudd/data/vb_widened_bests.json")
SEEDS = (42, 43, 44)
STEPS = {   # step: (processes, {arm: overrides}); the V/B arm of step 2 is step 5's control too
    "2": (("uubar_ddbar_qcdborn_nlo", "uubar_ZZ_nlo", "gg_ttbar_nlo"),
          {"vb": [], "vbk": ["data.target_loop_factor=true", "data.target_loop_factor_forward=true"]}),
    "5": (("uubar_ddbar_qcdborn_nlo",), {"vbthr": ["data.loop_threshold_inputs=true"]}),
}

ap = argparse.ArgumentParser()
ap.add_argument("--step", choices=STEPS, required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
procs, arms = STEPS[a.step]
os.makedirs(a.out, exist_ok=True)
n = 0
for b in json.load(open(BESTS)):
    if b["arm"] != "scrvb" or b["target"] not in procs:
        continue
    cfg = "sweep/sweep_config_%s.yaml" % b["sweep"]
    steps = yaml.safe_load(open(os.path.join(ROOT, cfg)))["fidelity_schedule"]["t_steps"][0]
    for arm, ovr in arms.items():
        for s in SEEDS:
            name = "lr_m%s_%s_%s_d%d_s%d" % (a.step, arm, b["target"], b["k"], s)
            hp = ["training.lr=%r" % b["lr"], "training.batchsize=%s" % b["batchsize"], "seed=%d" % s,
                  "data.diagram_skip_loop_lines=false"] + ovr
            with open(os.path.join(a.out, name + ".txt"), "w") as f:
                f.write(" ".join([cfg, name, str(steps)] + hp) + "\n")
            n += 1
print(n, "run lines in", a.out)
