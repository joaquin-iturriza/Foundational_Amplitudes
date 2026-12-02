"""catalog_case step 6 (D646): Daniel's training and held-out recipes without the processes with an external b (his
pools keep their massive b, ours have none; the b processes are dropped from the comparison, his pools kept as
generated). A process has a b when b or b~ is a leg of its MadGraph generate string (recipes/catalog_daniel_processes.yaml),
the rule of existing_cross.py. Writes recipes/catalog_daniel_{train,heldout}_nob.yaml and recipes/catalog_case_probes/<axis>_nob.yaml
(our held-out axes, the pdg-5 filter of the step-3 reads) and prints the counts.
    python analysis/catalog_case/dan_nob_recipes.py
"""
import os, sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
R = os.path.join(ROOT, "recipes")
procs = yaml.safe_load(open(os.path.join(R, "catalog_daniel_processes.yaml")))["processes"]
has_b = {n: any(t in ("b", "b~") for g in p["mg5_generate"] for t in g.replace(">", " ").split()[1:])
         for n, p in procs.items()}

for role in ("train", "heldout"):
    src = os.path.join(R, f"catalog_daniel_{role}.yaml")
    entries = yaml.safe_load(open(src))["processes"]
    keep = [e for e in entries if not has_b[e["name"]]]
    out = os.path.join(R, f"catalog_daniel_{role}_nob.yaml")
    with open(out, "w") as f:
        f.write(f"# {os.path.basename(src)} without its {len(entries) - len(keep)} processes with an external b (D646): "
                f"{len(keep)} processes.\n# Written by analysis/catalog_case/dan_nob_recipes.py; do not edit by hand.\n")
        yaml.safe_dump({"processes": keep}, f, sort_keys=False, default_flow_style=None, width=200)
    print(f"{role}: {len(entries)} -> {len(keep)} processes, {sum(e['n_train'] for e in keep)} train events -> {out}")

# our held-out axes, read by both pretrainings, without the probes with an external b: the filter of
# scripts/job_catalog_v3_short.sh's dan_c_best reads (a pdg +-5 among the process's pdg_ids), one recipe per axis
import mg5_pipeline_final as mg  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "tools"))
from pool_physics import DROPPED  # noqa: E402  probes dropped by decision (ee4_epem_cgsxwm, D193), as every EE4 read

AXES = {**{A: f"catalog_v4_heldout_{A}.yaml" for A in ("H1", "H2", "H2p5", "H3", "H5", "H6", "H7E", "H7c")},
        "PP4": "catalog_v4_pp_test.yaml", "EE4": "catalog_v4_ee_test.yaml",
        "HD4": "catalog_v4_heldout_default_test.yaml", "HD5": "catalog_v4_heldout_default_H5_test.yaml"}
os.makedirs(os.path.join(R, "catalog_case_probes"), exist_ok=True)
for A, f in AXES.items():
    r = yaml.safe_load(open(os.path.join(R, f)))
    cfg = lambda p: mg.PROCESSES.get(p["name"]) or mg.PROCESSES[p["base"]]   # an unknown probe raises, never passes
    keep = [p for p in r["processes"] if not any(abs(int(x)) == 5 for x in cfg(p)["pdg_ids"])]
    drop = [p["name"] for p in keep if p["name"] in DROPPED]
    keep = [p for p in keep if p["name"] not in DROPPED]
    out = os.path.join(R, "catalog_case_probes", f"{A}_nob.yaml")
    with open(out, "w") as fo:
        fo.write(f"# {f} without its {len(r['processes']) - len(keep) - len(drop)} probes with an external b (D646)"
                 + (f" and {', '.join(drop)} (dropped by decision: pool_physics.DROPPED)" if drop else "") + f": {len(keep)}.\n"
                 "# Written by analysis/catalog_case/dan_nob_recipes.py; do not edit by hand.\n")
        yaml.safe_dump({**{k: v for k, v in r.items() if k != "processes"}, "processes": keep}, fo, sort_keys=False,
                       default_flow_style=None, width=200)
    print(f"{A}: {len(r['processes'])} -> {len(keep)} probes -> {out}")
