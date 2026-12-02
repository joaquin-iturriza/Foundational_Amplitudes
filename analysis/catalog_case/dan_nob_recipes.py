"""catalog_case step 6 (D646): Daniel's training and held-out recipes without the processes with an external b (his
pools keep their massive b, ours have none; the b processes are dropped from the comparison, his pools kept as
generated). A process has a b when b or b~ is a leg of its MadGraph generate string (recipes/catalog_daniel_processes.yaml),
the rule of existing_cross.py. Writes recipes/catalog_daniel_{train,heldout}_nob.yaml and prints the counts and events.
    python analysis/catalog_case/dan_nob_recipes.py
"""
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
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
