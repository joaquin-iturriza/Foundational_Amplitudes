#!/usr/bin/env python3
"""Which held-out probes each particle embedding can read as an interpolation (catalog_case, Joaquin 2026-12-05: "It
would be nice to have a comparison for interpolation and the possible interpolations with pids and QN").

For each probe of a probe recipe and each training recipe (catalog_v4's, Daniel's b-free), one class:
  seen      the training holds a process with the same external particles (not a held-out test of that training)
  both      every external PDG id appears in the training: pIDs and quantum numbers can both read it
  qn_only   some id never appears in the training, but every quantum-number value of it does (charge, T3, B, L,
            colour charge and Casimir, spin, generation, log10 mass inside the range the training's ids span; spin,
            colour and generation are one-hot in the model, so their exact value must occur): only quantum numbers can
            read it (a pID model refuses an unknown id, particle_ids.ParticleTokenizer.encode)
  outside   some quantum-number value of an unseen id never occurs in the training: an extrapolation for both
Particles from mg5_pipeline_final.PROCESSES[name]["pdg_ids"], quantum numbers from particle_ids.PARTICLE_PROPERTIES.
The top-mass axis H3 is left out: what it changes is a mass, not a particle.

    python3 analysis/catalog_case/embed_reach.py     # writes data/embed_reach.json, prints the counts
"""
import json
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
import mg5_pipeline_final as mg  # noqa: E402
from particle_ids import PARTICLE_FEATURE_NAMES, PARTICLE_PROPERTIES  # noqa: E402

TRAIN = {"ours": "recipes/catalog_v4_train.yaml", "Daniel's": "recipes/catalog_daniel_train_nob.yaml"}
AXES = ["H1", "H2", "H2p5", "H5", "H6", "H7E", "H7c", "PP4", "EE4", "HD4", "HD5"]
PROBES = {**{a: f"recipes/catalog_case_probes/{a}_nob.yaml" for a in AXES},
          "Daniel's held-out": "recipes/catalog_daniel_heldout_nob.yaml",
          **{f[:-5]: f"recipes/{f}" for f in sorted(os.listdir(os.path.join(ROOT, "recipes")))
             if f.startswith("nonsm_probe_")}}
EXACT = {"spin", "color_charge", "generation"}   # one-hot in the model (spin/colour/generation_onehot on)


def pdgs(name):
    return [int(x) for x in (mg.PROCESSES.get(name) or mg.PROCESSES[name.split("__")[0]])["pdg_ids"]]


def key(p):
    return tuple(sorted(p[:2])), tuple(sorted(p[2:]))


def names(path):
    return [p["name"] for p in yaml.safe_load(open(os.path.join(ROOT, path)))["processes"]]


def classify(p, keys, ids, lo, hi, vals):
    if key(p) in keys:
        return "seen"
    new = [i for i in set(p) if i not in ids]
    if not new:
        return "both"
    for i in new:
        q = PARTICLE_PROPERTIES[i]
        for f, v in zip(PARTICLE_FEATURE_NAMES, q):
            j = PARTICLE_FEATURE_NAMES.index(f)
            if (f in EXACT and not any(abs(v - w) < 1e-6 for w in vals[j])) or not lo[j] - 1e-6 <= v <= hi[j] + 1e-6:
                return "outside"
    return "qn_only"


def main():
    out = {}
    for tr, path in TRAIN.items():
        ps_ = [pdgs(n) for n in names(path)]
        keys = {key(p) for p in ps_}
        ids = {i for p in ps_ for i in p}
        m = np.array([PARTICLE_PROPERTIES[i] for i in ids])
        lo, hi = m.min(0), m.max(0)
        vals = [set(m[:, j].round(6)) for j in range(m.shape[1])]
        out[tr] = {"train_ids": sorted(ids), "sets": {}}
        for s, pp in PROBES.items():
            if not os.path.exists(os.path.join(ROOT, pp)):
                continue
            cls = {n: classify(pdgs(n), keys, ids, lo, hi, vals) for n in names(pp)}
            out[tr]["sets"][s] = cls
            c = {k: sum(v == k for v in cls.values()) for k in ("seen", "both", "qn_only", "outside")}
            print(f"{tr:9s} {s:28s} {c}")
    json.dump(out, open(os.path.join(HERE, "data", "embed_reach.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
