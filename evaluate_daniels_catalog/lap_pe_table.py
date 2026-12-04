#!/usr/bin/env python3
"""The Laplacian positional encodings of every diagram of the catalog (diagrams.tar.gz), computed on this machine, as
evaluate_daniels_catalog/model/lap_pe.json {lap_pe_key(adjacency): (n, k) list}. Run where the model was trained (a
CC-IN2P3 or lxplus GPU node: both reproduce the stored read, MSE 0.2791): a degenerate eigenspace's basis depends on
the machine's LAPACK kernel, and evaluate.py loads this table so a read anywhere uses the trained basis.
    python evaluate_daniels_catalog/lap_pe_table.py [--out <path>] [--k 8]
--sidecars DIR adds the graphs of DIR/*.diagrams.json (catalog_v4's data/diagrams) whose PE is machine-dependent: a
degenerate eigenspace among their PE columns or a sign-fix tie (the others agree to float noise, 2e-8); --check REF first recomputes every graph of REF and
reports whether this machine reproduces it; with --sidecars the graphs not in REF go to --out (.npz: keys, n, pe);
--compare A.npz B.npz lists the graphs two machines' tables disagree on.
    python evaluate_daniels_catalog/lap_pe_table.py --sidecars data/diagrams --check evaluate_daniels_catalog/model/lap_pe.json --out t.npz
"""
import argparse, glob, json, os, platform, sys, tarfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from models.diagram_encoder_llm4lhc import (graph_from_sidecar_diagram, lap_pe_key, laplacian_pe,  # noqa: E402
                                            load_lap_pe_table, particle_label_vocab)

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(HERE, "model", "lap_pe.json"))
ap.add_argument("--k", type=int, default=8, help="model.diagram_encoder_llm4lhc.laplacian_pe_dim")
ap.add_argument("--sidecars", default=None, help="a directory of <process>.diagrams.json: its degenerate graphs added")
ap.add_argument("--check", default=None, help="a stored table: refuse unless this machine reproduces it to 1e-5")
ap.add_argument("--compare", nargs=2, default=None, help="two .npz node tables: graphs whose PE differs (per --report process with --sidecars)")
ap.add_argument("--report", nargs="*", default=[], help="processes whose degenerate graph counts are printed")
ap.add_argument("--only", nargs="*", default=None, help="with --sidecars: read only these processes' sidecars")
ap.add_argument("--all", action="store_true", help="with --sidecars: every graph, not only the machine-dependent ones (a strict eval read refuses any graph outside its tables)")
a = ap.parse_args()


def adjacency(sub, d, vocab):
    nt, edges = graph_from_sidecar_diagram(d, sub.get("external"), vocab)
    A = np.zeros((len(nt), len(nt)), dtype=bool)
    for i, j, _ in edges:                        # as load_llm4lhc_diagram_set builds adj
        A[i, j] = A[j, i] = True
    return A


def degenerate(A, k):
    """the PE is machine-dependent: an eigenvalue repeated among the PE columns or across their cut (gaps < 1e-4; on
    catalog diagrams they are 0 or >= 0.057), or a column whose sign fix ties (its two largest |entries| equal)"""
    deg = A.sum(1)
    dinv = np.where(deg > 0, 1 / np.sqrt(np.maximum(deg, 1)), 0)
    ev, V = np.linalg.eigh(np.eye(len(A)) - dinv[:, None] * A * dinv[None, :])
    if np.any(np.diff(ev[1:k + 2]) < 1e-4):
        return True
    top = -np.sort(-np.abs(V[:, 1:k + 1]), axis=0)
    return bool(len(A) > 1 and np.any(top[0] - top[1] < 1e-5))


cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?") \
    if os.path.exists("/proc/cpuinfo") else "?"
print(f"LAP_PE_HOST {platform.node()} {cpu} numpy {np.__version__}", flush=True)
vocab, table, n_diag, n_degen = particle_label_vocab(), {}, 0, 0
if a.check:
    ref = json.load(open(a.check))
    bad = []
    for key, v in ref.items():
        n, bits = key.split(":", 1)
        n = int(n)
        A = np.unpackbits(np.frombuffer(bytes.fromhex(bits), np.uint8))[:n * n].reshape(n, n).astype(bool)
        assert lap_pe_key(A) == key
        d = float(np.max(np.abs(laplacian_pe(A, a.k) - np.asarray(v, np.float32)))) if n else 0.0
        if d > 1e-5:
            bad.append((key[:24], d))
    print(f"LAP_PE_CHECK {a.check}: {len(ref)} graphs, {len(bad)} not reproduced on this machine {bad[:5]}", flush=True)
    table = {k: v for k, v in ref.items()}
if a.compare:
    # two node tables (npz) against each other: graphs whose PE differs, overall and per --report process
    T = [load_lap_pe_table(f) for f in a.compare]
    diff = {k for k in T[0].keys() & T[1].keys() if np.max(np.abs(T[0][k] - T[1][k])) > 1e-5}
    print(f"LAP_PE_COMPARE {a.compare[0]} vs {a.compare[1]}: {len(T[0])} / {len(T[1])} graphs, "
          f"{len(T[0].keys() & T[1].keys())} common, {len(diff)} differ > 1e-5", flush=True)
    for name in a.report:
        f = os.path.join(a.sidecars, name + ".diagrams.json")
        keys = [lap_pe_key(adjacency(sub, d, vocab)) for sub in json.load(open(f))["subprocesses"] for d in sub["diagrams"]]
        u = set(keys)   # distinct graphs: coverage of each table (a graph in neither is computed live by the node)
        print("LAP_PE_COMPARE_PROBE " + json.dumps({"process": name, "graphs": len(keys), "distinct": len(u),
                                                    "differ": sum(k in diff for k in keys),
                                                    "distinct_in_a": len(u & T[0].keys()),
                                                    "distinct_in_b": len(u & T[1].keys())}), flush=True)
    sys.exit(0)
if a.sidecars:
    new, per, skipped = {}, {}, []
    for f in sorted(glob.glob(os.path.join(a.sidecars, "*.diagrams.json"))):
        name = os.path.basename(f)[:-len(".diagrams.json")]
        if a.only is not None and name not in a.only:
            continue
        n_g = n_d = n_x = 0
        try:
            As = [adjacency(sub, d, vocab) for sub in json.load(open(f))["subprocesses"] for d in sub["diagrams"]]
        except KeyError as e:   # a particle outside the encoder's vocabulary (BSM, e.g. PDG 37): no parent reads it
            skipped.append((name, str(e)[:80]))
            continue
        for A in As:
            n_g += 1
            if not a.all and not degenerate(A, a.k):
                continue
            n_d += 1
            key = lap_pe_key(A)
            if a.all or key not in table:   # --all: every graph, whatever --check's reference holds
                n_x += 1
                if key not in new:
                    new[key] = laplacian_pe(A, a.k)
        per[name] = (n_g, n_d, n_x)
    for name in a.report:
        g, d, x = per.get(name, (None, None, None))
        print("LAP_PE_PROBE " + json.dumps({"process": name, "graphs": g, "machine_dependent": d, "not_in_ref": x}))
    print(f"LAP_PE_SIDECARS {a.sidecars}: {len(per)} processes, {sum(p[0] for p in per.values())} diagrams, "
          f"{sum(p[1] > 0 for p in per.values())} processes with a machine-dependent graph, {len(new)} distinct such "
          f"graphs not in the table -> {a.out}; {len(skipped)} sidecars skipped (particle outside the vocabulary) "
          f"{skipped[:3]}", flush=True)
    assert a.out.endswith(".npz"), "--sidecars writes the new graphs as .npz (tens of thousands: no JSON)"
    keys = sorted(new)
    np.savez_compressed(a.out, keys=np.array(keys), n=np.array([len(new[k]) for k in keys]),
                        pe=np.concatenate([new[k] for k in keys]) if keys else np.zeros((0, a.k), np.float32))
    sys.exit(0)
else:
    with tarfile.open(os.path.join(HERE, "diagrams.tar.gz")) as t:
        for m in t:
            if not m.name.endswith(".diagrams.json"):
                continue
            for sub in json.load(t.extractfile(m))["subprocesses"]:
                for d in sub["diagrams"]:
                    A = adjacency(sub, d, vocab)
                    n_diag += 1
                    key = lap_pe_key(A)
                    if key not in table:
                        table[key] = laplacian_pe(A, a.k).tolist()
                        n_degen += degenerate(A, a.k)
    print(f"LAP_PE_TABLE {n_diag} diagrams, {len(table)} distinct graphs, {n_degen} with a degenerate eigenspace among "
          f"their PE columns -> {a.out}")
json.dump(table, open(a.out, "w"))
