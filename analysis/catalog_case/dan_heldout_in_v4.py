"""Which of Daniel's 81 b-free held-out processes (recipes/catalog_daniel_heldout_nob.yaml) step 6's catalog_v4 pretraining
(recipes/catalog_v4_train.yaml) holds: (1) the same name after the prefix; (2) the same external particles (initial and
final multisets: the same process, names may order legs differently); (3) the same particles as a member of a |M|^2
equality class (analysis/catalog_v4/census_classes.json, tools/equal_processes.py) that holds a training entry.
    python analysis/catalog_case/dan_heldout_in_v4.py [--write-recipes DIR]
--write-recipes: one single-process recipe per process held out from both (his interpolation and extrapolation
groups, analysis/catalog_daniel/data/v4_heldout_overlap.json), n_train 0 (his train pools are gone, D131: the probe's
own statistics from its val pool, as axis DAN of job_catalog_v3_short.sh), plus DIR/groups.json.
"""
import json, os, sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "analysis", "catalog_daniel"))
from v4_heldout_overlap import mg_pdg  # noqa: E402

R = lambda *p: os.path.join(ROOT, *p)  # noqa: E731
procs = yaml.safe_load(open(R("recipes", "catalog_v4_processes.yaml")))["processes"]
procs.update(yaml.safe_load(open(R("recipes", "catalog_v4_loops.yaml")))["processes"])
train = {p["name"].split("__")[0] for p in yaml.safe_load(open(R("recipes", "catalog_v4_train.yaml")))["processes"]}
assert all(n in procs for n in train), "a training entry without its pdg_ids"
cls = set(train)
for m in json.load(open(R("analysis", "catalog_v4", "census_classes.json")))["classes"].values():
    if train & set(m):
        cls |= set(m)


def by_particles(names):
    d = {}
    for n in names:
        if n in procs:
            ids = procs[n]["pdg_ids"]
            d.setdefault((tuple(sorted(ids[:2])), tuple(sorted(ids[2:]))), []).append(n)
    return d


def held_in_v4():
    """(held, exact, same, eq): Daniel's b-free held-out names and the three matches below"""
    byT, byC = by_particles(train), by_particles(cls)
    meta = {"dc_" + p["folder"]: p for p in json.load(open(R("analysis", "catalog_daniel", "classes_default.json")))["processes"]}
    held = [p["name"] for p in yaml.safe_load(open(R("recipes", "catalog_daniel_heldout_nob.yaml")))["processes"]]
    exact = [n for n in held if "v4_" + n[3:] in train]
    same, eq = [], []
    for n in held:
        a, b = meta[n]["process"].split(">")
        k = (tuple(sorted(mg_pdg(t) for t in a.split())), tuple(sorted(mg_pdg(t) for t in b.split())))
        if k in byT:
            same.append((n, meta[n]["process"], byT[k]))
        elif k in byC:
            eq.append((n, meta[n]["process"], byC[k]))
    return held, exact, same, eq


if __name__ == "__main__":
    held, exact, same, eq = held_in_v4()
    print(f"{len(held)} held out; {len(exact)} same name: {exact}")
    print(f"{len(same)} same external particles as a training entry:")
    for x in same:
        print("  ", *x)
    print(f"{len(eq)} more equal by |M|^2 class to a training entry:")
    for x in eq:
        print("  ", *x)
    if "--write-recipes" in sys.argv:
        out = sys.argv[sys.argv.index("--write-recipes") + 1]
        os.makedirs(out, exist_ok=True)
        inv4 = {x[0] for x in same + eq}
        grp = json.load(open(R("analysis", "catalog_daniel", "data", "v4_heldout_overlap.json")))["processes"]
        entry = {p["name"]: p for p in yaml.safe_load(open(R("recipes", "catalog_daniel_heldout_nob.yaml")))["processes"]}
        keep = {n: grp[n]["group"] for n in held if n not in inv4}
        for n in keep:
            yaml.safe_dump({"processes": [{**entry[n], "n_train": 0}]}, open(os.path.join(out, n + ".yaml"), "w"))
        json.dump(keep, open(os.path.join(out, "groups.json"), "w"), indent=1)
        print(f"{len(keep)} recipes -> {out}:", {g: list(keep.values()).count(g) for g in set(keep.values())})
