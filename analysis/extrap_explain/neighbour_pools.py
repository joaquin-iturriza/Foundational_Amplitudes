"""extrap_explain, the copy test's inputs: for each pair (H a held-out process, N a process with the same external
masses), N's |M|^2 at H's validation events, written as N's validation pool in a data dir of its own
($SCRATCH/zz_extrap_explain/data_<N>_at_<H>/, N's train and test pools linked beside it), so tools/zero_shot_parent.py
run with DATA_DIR there reads the network with N's labels on H's momenta and scores it against N's truth there.
Legs: beams to beams by the sign of the PDG id (fermion to fermion; gluons in order), finals by equal PDG id. Each
event keeps H's alpha_s (the pool's .alphas.npy; same final state, so the same scale rule). Checks, before anything is
written: H's and N's own labels reproduced by the labeller on their own first 200 events (max relative difference
below 1e-6), else the pair is refused. CPU job on CC-IN2P3 (the backends are compiled there).
    python analysis/extrap_explain/neighbour_pools.py [pair ...]   (default: every pair of PAIRS) -> NEIGHBOUR_POOLS {json}
"""
import glob, json, os, shutil, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "analysis"))
import datagen  # noqa: E402
import mg5_pipeline_final as mg  # noqa: E402
from common.readers import find_pool, split_pool  # noqa: E402

# (held out H, neighbour N): Daniel's split (N trained, H held out, same final state, s-channel gluon vs gg initial
# state); catalog_v4 (W pair: H held out (H1), N trained; the top pair: both held out (H3), the network-level relabel only)
PAIRS = [("dc_gg_ttxh", "dc_uux_ttxh"), ("dc_gg_ttxz", "dc_uux_ttxz"), ("dc_gg_ttxa", "dc_uux_ttxa"),
         ("dc_gg_gttx", "dc_uux_gttx"),
         ("v4_gg_httx", "v4_ddx_httx"), ("v4_uux_wpwm", "v4_ddx_wpwm"), ("v4_uux_wpwm", "v4_epem_wpwm")]
# the reverse direction (step 4): u u~ -> t t~ H held out, g g -> t t~ H trained (arm DlessIn_swaptth only)
SWAP = [("dc_uux_ttxh", "dc_gg_ttxh")]
PAIRS += SWAP
OUT = os.path.join(os.environ.get("SCRATCH", "."), "zz_extrap_explain")
TOL = 1e-6


def label(process, m, alphas):
    """|M|^2 of `process` at momenta m (rows in its pdg_ids order), each event at its alpha_s."""
    if mg.is_lhe_pp(process):
        # its standalone may have been pruned (D209, pool_physics prune-standalones): rebuilt here, no MadEvent dir
        os.makedirs(os.path.join(OUT, "mg"), exist_ok=True)
        mg.lhe_prepare(process, os.path.join(OUT, "mg"), os.path.join(OUT, "mg", process + ".log"), madevent=False)
        return mg.label_lhe_pp(process, m, alphas)
    cfg = mg.PROCESSES[process]
    sa = datagen.ensure_backend(process)
    _, _, drv, eff = mg.detect_compiled_backend(sa)
    with mg.CppDriverPipe(drv, eff) as pipe:
        return np.asarray(pipe.compute([(x, None) for x in m], perm=mg.row_to_slot_perm(cfg["pdg_ids"], cfg["mg5_generate"]),
                                       alphas=alphas), dtype=np.float64)


def leg_map(pdg_h, pdg_n):
    """rows of H in N's row order: beams by PDG sign (order kept on a tie), finals by equal PDG id."""
    bh, bn = list(pdg_h[:2]), list(pdg_n[:2])
    sb = lambda b: [i for i in (0, 1) if np.sign(b[i]) > 0] + [i for i in (0, 1) if np.sign(b[i]) <= 0]
    beams = [0, 0]
    for i, j in zip(sb(bn), sb(bh)):
        beams[i] = j
    fin, used = [], set()
    for p in pdg_n[2:]:
        j = next(k for k in range(2, len(pdg_h)) if pdg_h[k] == p and k not in used)
        used.add(j); fin.append(j)
    return beams + fin


def pool_of(name, role):
    cfg = mg.PROCESSES[name]
    f = find_pool(name, role=role)
    assert f, f"{name}: no {role} pool in {os.environ['DATA_DIR']}"
    n = int(cfg["nfinal"]) + 2
    m, pdg, amp = split_pool(np.load(f), n)
    al = f[:-len(".npy")] + ".alphas.npy"
    return f, m, pdg[0], amp, pool_alphas(f, m, cfg), al if os.path.exists(al) else None


def pool_alphas(f, m, cfg):
    """a pool's per-event alpha_s: its .alphas.npy sidecar, else the running rule at sqrt(s_hat) the pools use"""
    al = f[:-len(".npy")] + ".alphas.npy"
    alphas = np.load(al)[:len(m)] if os.path.exists(al) else mg.compute_alphas(np.sqrt(np.clip(
        (m[:, 0, 0] + m[:, 1, 0]) ** 2 - ((m[:, 0, 1:] + m[:, 1, 1:]) ** 2).sum(1), 1e-300, None)),
        alphas_mz=float(cfg.get("alphas_mz", 0.118)))
    return np.asarray(alphas, np.float64)


def build(h, n):
    fh, mh, pdg_h, amp_h, al_h, _ = pool_of(h, "val")
    fn, mn, pdg_n, amp_n, al_n, _ = pool_of(n, "val")
    rec = {"H": h, "N": n, "H_pool": fh, "N_pool": fn, "n_events": int(len(mh)), "alphas_sidecar": bool(
        os.path.exists(fh[:-4] + ".alphas.npy"))}
    for k, (p, m, a, amp) in {"H": (h, mh, al_h, amp_h), "N": (n, mn, al_n, amp_n)}.items():
        x = label(p, m[:200], a[:200])
        rec[f"selfcheck_{k}"] = float(np.max(np.abs(x / amp[:200] - 1)))
    if max(rec["selfcheck_H"], rec["selfcheck_N"]) > TOL:
        rec["refused"] = "labeller does not reproduce a pool's own labels"
        return rec
    perm = leg_map(pdg_h, pdg_n)
    m_at = mh[:, perm]
    amp_at = label(n, m_at, al_h)
    assert np.all(np.isfinite(amp_at) & (amp_at > 0)), f"{n} at {h}: non-finite or non-positive labels"
    d = os.path.join(OUT, f"data_{n}_at_{h}")
    os.makedirs(d, exist_ok=True)
    for f in glob.glob(os.path.join(os.environ["DATA_DIR"], f"{n}_[0-9]*GeV_*")):   # N's pools and sidecars, linked
        dst = os.path.join(d, os.path.basename(f))
        if not os.path.lexists(dst) and os.path.basename(f) != os.path.basename(fn) and not f.startswith(fn[:-4] + "."):
            os.symlink(f, dst)
    nn = len(pdg_n)
    rows = np.concatenate([m_at.reshape(len(m_at), 4 * nn), np.tile(np.asarray(pdg_n, np.float64), (len(m_at), 1)),
                           amp_at[:, None]], 1)
    np.save(os.path.join(d, os.path.basename(fn)), rows)
    np.save(os.path.join(d, os.path.basename(fn)[:-4] + ".alphas.npy"), al_h)
    for f in glob.glob(fn[:-4] + ".*"):           # N's val sidecars other than alpha_s (recipe, physics), copied
        if not f.endswith(".alphas.npy") and not f.endswith(".npy"):
            shutil.copy(f, os.path.join(d, os.path.basename(f)))
    for f in glob.glob(fn + ".*"):
        shutil.copy(f, os.path.join(d, os.path.basename(f)))
    rec.update({"data_dir": d, "legs": perm, "log_ratio_N_over_H": [float(np.mean(np.log(amp_at / amp_h))),
                                                                     float(np.std(np.log(amp_at / amp_h)))]})
    return rec


def build_legs(probe, parent, extra=None):
    """step 3: the parent P's exact |M|^2 at the probe's val events mapped onto P's phase space (the Catani-Seymour
    initial-initial map, the beam-recoil map on b beams, the softest particle of the extra flavour removed:
    tools/factorised_2to4.py's), written as P's val pool in data_<P>_at_<probe> like build(), row for row (row i is the
    probe's row i), each event at the probe's alpha_s. A probe with an event the map cannot place or the labeller
    cannot label is refused, never cut."""
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from factorised_2to4 import beam_recoil_map, ii_map, to_parent_order
    fh, mh, ids4, amp_h, al_h, _ = pool_of(probe, "val")
    fn, mn, ids3, amp_n, al_n, _ = pool_of(parent, "val")
    ids4, ids3 = [int(i) for i in ids4], [int(i) for i in ids3]
    if extra is None:                               # Daniel's 2->4 probe: its parent's legs plus a gluon or photon last
        extra = ids4[-1]
        assert ids4[:-1] == ids3 and extra in (21, 22), (probe, ids4, ids3)
    else:                                           # catalog_v4 (step 5): the parent's legs plus one `extra`, anywhere
        fin = list(ids4[2:]); fin.remove(extra)
        assert ids4[:2] == ids3[:2] and sorted(fin) == sorted(ids3[2:]), (probe, ids4, ids3, extra)
    rec = {"probe": probe, "parent": parent, "n_events": int(len(mh))}
    chk = label(parent, mn[:200], al_n[:200])
    rec["selfcheck_P"] = float(np.max(np.abs(chk / amp_n[:200] - 1)))
    if rec["selfcheck_P"] > TOL:
        rec["refused"] = "labeller does not reproduce the parent's own labels"
        return rec
    P = mh.astype(np.float64)
    cand = [j for j in range(2, len(ids4)) if ids4[j] == extra]
    k_slot = np.asarray(cand)[np.sqrt(P[:, cand, 1] ** 2 + P[:, cand, 2] ** 2).argmin(1)]
    Pm, _, _ = (beam_recoil_map if any(abs(q) == 5 for q in ids4[:2]) else ii_map)(P, k_slot)
    Pm = np.stack([to_parent_order(Pm[i:i + 1], [ids4[j] for j in range(len(ids4)) if j != int(k_slot[i])], ids3)[0]
                   for i in range(len(Pm))])
    fin = np.all(np.isfinite(Pm.reshape(len(Pm), -1)), 1)
    if not fin.all():
        rec["refused"] = f"{int((~fin).sum())} events the map cannot place"
        return rec
    amp = label(parent, Pm, al_h)
    if not np.all(np.isfinite(amp) & (amp > 0)):
        rec["refused"] = f"{int((~(np.isfinite(amp) & (amp > 0))).sum())} non-finite or non-positive parent labels"
        return rec
    d = os.path.join(OUT, f"data_{parent}_at_{probe}")
    os.makedirs(d, exist_ok=True)
    for f in glob.glob(os.path.join(os.environ["DATA_DIR"], f"{parent}_[0-9]*GeV_*")):
        dst = os.path.join(d, os.path.basename(f))
        if not os.path.lexists(dst) and os.path.basename(f) != os.path.basename(fn) and not f.startswith(fn[:-4] + "."):
            os.symlink(f, dst)
    nn = len(ids3)
    rows = np.concatenate([Pm.reshape(len(Pm), 4 * nn), np.tile(np.asarray(ids3, np.float64), (len(Pm), 1)), amp[:, None]], 1)
    np.save(os.path.join(d, os.path.basename(fn)), rows)
    np.save(os.path.join(d, os.path.basename(fn)[:-4] + ".alphas.npy"), al_h)
    for f in glob.glob(fn[:-4] + ".*") + glob.glob(fn + ".*"):
        if not f.endswith(".alphas.npy") and f != fn:
            shutil.copy(f, os.path.join(d, os.path.basename(f)))
    rec.update({"data_dir": d, "log_ratio_P_over_probe": [float(np.mean(np.log(amp / amp_h))), float(np.std(np.log(amp / amp_h)))]})
    return rec


# catalog_v4's card values, and the alternatives that could have labelled a pool: the pre-migration sidecar top width,
# the sm UFO's own widths (what an indented DECAY line left in force before 7b00eb210; fa-catalog-reference), MT 173
V4_CARD = {"MT": 172.5, "ymt": 172.5, "WT": 1.4915, "WZ": 2.441404, "WW": 2.0476, "WH": 6.382339e-3}
VARIANTS = {"v4": {}, "WT1.480327": {"WT": 1.480327}, "WT1.508336": {"WT": 1.508336}, "WZ2.4952": {"WZ": 2.4952},
            "WW2.085": {"WW": 2.085}, "ufo_widths": {"WT": 1.508336, "WZ": 2.4952, "WW": 2.085}, "MT173": {"MT": 173.0, "ymt": 173.0},
            # step 7: the card as the code before 7b00eb210 wrote it (the patched DECAY line indented), and a zero top width
            "WT0": {"WT": 0.0}, "indent1.480327": {"WT": 1.480327, "_indent": True}, "indent1.4915": {"WT": 1.4915, "_indent": True}}


def width_check(process, variants=tuple(VARIANTS), n=200, role="val"):
    """step 6: max and median relative difference between each of the process's pools of `role` (_smix, _smixq, ...)
    and the labeller run with the standalone's card at catalog_v4's values (V4_CARD) changed by each variant. The card is
    patched, so the standalone must be a private build: MG5_WORK_DIR under the job's TMPDIR (the driver reads the card
    by its absolute path, so a copied standalone would still read the shared card)."""
    assert os.environ.get("TMPDIR") and os.path.realpath(mg.WORK_DIR).startswith(os.path.realpath(os.environ["TMPDIR"])), \
        f"width_check patches the card: MG5_WORK_DIR must be private (under TMPDIR), got {mg.WORK_DIR}"
    assert not mg.is_lhe_pp(process), f"{process}: an lhe_pp process, not labelled by a standalone card"
    cfg = mg.PROCESSES[process]
    sa = datagen.ensure_backend(process)
    _, _, drv, eff = mg.detect_compiled_backend(sa)
    card = os.path.join(eff, "Cards", "param_card.dat")
    nf = int(cfg["nfinal"]) + 2
    d = datagen.dest_for_role(role)                 # train pools live in the train cache, val and test in DATA_DIR
    fs = sorted(glob.glob(os.path.join(d, f"{process}_[0-9]*GeV_{role}_*amplitudes.npy")))
    assert fs, f"{process}: no {role} pool in {d}"
    base = {**V4_CARD, **(cfg.get("param_card_patches") or {})}
    out = {"process": process, "role": role, "base": base, "pools": {}}
    for f in fs:
        m, _, amp = split_pool(np.load(f, mmap_mode="r")[:n], nf)
        alphas = pool_alphas(f, m, cfg)
        r = {}
        for v in variants:
            pv = {k: x for k, x in {**base, **VARIANTS[v]}.items() if k != "_indent"}
            miss = mg.patch_param_card_slha(card, pv)
            assert not miss, f"{process}: card has no {miss}"
            if VARIANTS[v].get("_indent"):
                txt = open(card).read().splitlines(True)
                txt = [(" " + ln) if ln.upper().startswith("DECAY") and ln.split()[1] == "6" else ln for ln in txt]
                open(card, "w").writelines(txt)
            out.setdefault("wt_lines", {})[v] = [ln.rstrip() for ln in open(card) if "DECAY" in ln.upper() and ln.split()[1:2] == ["6"]]
            with mg.CppDriverPipe(drv, eff) as pipe:
                x = np.asarray(pipe.compute([(y, None) for y in m], perm=mg.row_to_slot_perm(
                    cfg["pdg_ids"], cfg["mg5_generate"]), alphas=alphas), np.float64)
            d = np.abs(x / amp - 1)
            r[v] = [float(d.max()), float(np.median(d)), int((d > 1e-6).sum())]
        out["pools"][os.path.basename(f)] = r
    return out


# step 11b (2): the trained processes with the drawn target's final state (recipes/catalog_v4_train.yaml); the other
# three drawn targets have none (e-e+ -> nu_e nubar_e H H; t t~ H at m_t = 172.5 GeV)
DS_PAIRS = {"dc_ssx_zhh": ["v4_bbx_hhz"], "v4_ddx_hhwpwm": ["v4_uux_hhwpwm", "v4_bbx_hhwpwm", "v4_epem_hhwpwm"]}


def dsigma(targets):
    """per drawn target H and neighbour N: N's |M|^2 at H's dsigma events (step 2's read of them: its pool rows), the
    events weighted |M_N|^2/|M_H|^2 (both from this labeller, each event at its alpha_s), histogrammed on step 2's edges
    (data/storyline4b.json) as N@H, with the truth and both on the even/odd halves of the events (the half-to-half
    spread). Checks, refusing the pair: the labeller reproduces H's pool labels on 200 of its dsigma events and N's own
    on 200 of N's val events (max relative difference TOL); the truth histograms equal step 2's."""
    import glob as _g
    import siteconf
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import storyline4b as S
    A = S.A
    o = json.load(open(os.path.join(ROOT, "analysis", "extrap_explain", "data", "storyline4b.json")))
    rec = {r["probe"]: r for r in o["hists"] if r.get("sqrts") is None}
    out = {}
    for t in targets:
        try:
            n_ = S.DSIGMA.get(t, t)
            base = "zz_s4b_dsigma_" if t in S.DSIGMA else "zz_catcase_read_runs_"
            f = [x for x in _g.glob(os.path.join(siteconf.SCRATCH, base + A.RUNS["qn"], "**", n_ + ".npz"), recursive=True)
                 if ".prev_" not in x]
            if len(f) != 1:
                raise IndexError(f"{len(f)} step 2 reads of {n_}")
            zd = np.load(f[0])
            pool, prow = str(zd["pool"]), np.asarray(zd["pool_row"])
            src = np.load(pool, mmap_mode="r")
            rows = np.asarray(src[np.sort(prow)])[np.argsort(np.argsort(prow))]
            mom, pdg, amp = split_pool(rows, (rows.shape[1] - 1) // 5)
            al_f = pool[:-len(".npy")] + ".alphas.npy"
            al = np.asarray(np.load(al_f, mmap_mode="r")[prow], np.float64) if os.path.exists(al_f) else \
                pool_alphas(pool, mom, mg.PROCESSES.get(t, {}))
            r = {"read": f[0], "pool": pool, "n_events": int(len(mom)), "alphas_sidecar": os.path.exists(al_f)}
            for nm in [t] + ([n_] if n_ != t else []):   # H's labeller: the target's name, else the pool's
                x = label(nm, mom[:200], al[:200])
                r.setdefault("selfcheck_H", {})[nm] = float(np.max(np.abs(x / amp[:200] - 1)))
                if r["selfcheck_H"][nm] <= TOL:
                    r["H_labeller"] = nm
                    break
            if "H_labeller" not in r:
                raise ValueError(f"labeller does not reproduce {pool}'s labels: {r['selfcheck_H']}")
            mh = label(r["H_labeller"], mom, al)
            s2 = rec[t]
            fin = pdg[0, 2:]
            P = mom[:, 0] + mom[:, 1]
            obs = {"shat": np.sqrt(np.maximum(P[:, 0] ** 2 - (P[:, 1:] ** 2).sum(1), 0)), **S.observables(mom, fin, S.family(t))}
            half = np.arange(len(mom)) % 2 == 0
            r["N"] = {}
            for nb in DS_PAIRS[t]:
                _, mn, pdg_n, amp_n, al_n, _ = pool_of(nb, "val")
                sc = float(np.max(np.abs(label(nb, mn[:200], al_n[:200]) / amp_n[:200] - 1)))
                if sc > TOL:
                    r["N"][nb] = {"error": f"labeller does not reproduce {nb}'s val labels: {sc}"}
                    continue
                perm = leg_map(pdg[0], pdg_n)
                w = label(nb, mom[:, perm], al) / mh
                if not np.all(np.isfinite(w) & (w > 0)):
                    r["N"][nb] = {"error": "non-finite or non-positive weights"}
                    continue
                hn = {"selfcheck_N": sc, "legs": perm, "log_w": [float(np.mean(np.log(w))), float(np.std(np.log(w)))]}
                for x, v in obs.items():
                    e = np.asarray(s2[x][0]["edges"])
                    v = S.edge_snap(v, e)
                    tr = np.histogram(v, e)[0]
                    if not np.array_equal(tr, s2[x][0]["truth"]):
                        raise ValueError(f"{x}: truth histogram is not step 2's")
                    hn[x] = {"truth": tr.tolist(), "truth_A": np.histogram(v[half], e)[0].tolist(),
                             "truth_B": np.histogram(v[~half], e)[0].tolist(), "N": np.histogram(v, e, weights=w)[0].tolist(),
                             "N_A": np.histogram(v[half], e, weights=w[half])[0].tolist(),
                             "N_B": np.histogram(v[~half], e, weights=w[~half])[0].tolist()}
                r["N"][nb] = hn
        except Exception as e:   # listed by name, never dropped
            r = {"error": f"{type(e).__name__}: {e}"}
        out[t] = r
    return out


if __name__ == "__main__":
    if sys.argv[1:2] == ["dsigma"]:   # step 11b (2): dsigma [target ...] -> NEIGHBOUR_DSIGMA {json}
        print("NEIGHBOUR_DSIGMA " + json.dumps(dsigma(sys.argv[2:] or list(DS_PAIRS))))
        sys.exit(0)
    if sys.argv[1:2] == ["width_check"]:   # step 6: width_check [--role R] [--variants a,b] process ...
        import argparse
        ap = argparse.ArgumentParser(); ap.add_argument("--role", default="val"); ap.add_argument("--variants", default=",".join(VARIANTS))
        ap.add_argument("procs", nargs="+"); a = ap.parse_args(sys.argv[2:])
        import yaml   # recipe-only entries (the heavy-top layer __mt*) are known to mg only once registered
        mg.register_recipe_processes(yaml.safe_load(open(os.path.join(ROOT, "recipes", "catalog_v4_default25_train.yaml")))["processes"])
        for p in a.procs:   # one line per process: a failure on one leaves the others' lines
            try:
                print("WIDTH_CHECK " + json.dumps(width_check(p, a.variants.split(","), role=a.role)), flush=True)
            except Exception as e:
                print("WIDTH_CHECK " + json.dumps({"process": p, "error": repr(e)[:300]}), flush=True)
        sys.exit(0)
    if sys.argv[1:2] == ["legs"]:     # step 3: every 2->4 probe of recipes/catalog_2to4_heldout_orders.yaml
        import yaml
        ps = [e["name"] for e in yaml.safe_load(open(os.path.join(ROOT, "recipes", "catalog_2to4_heldout_orders.yaml")))["processes"]]
        print("LEGS_POOLS " + json.dumps([build_legs(p, mg.PROCESSES[p]["parent"]) for p in ps if not sys.argv[2:] or p in sys.argv[2:]]))
        sys.exit(0)
    if sys.argv[1:2] == ["legs_v4"]:   # step 5: the catalog_v4 H2 / H2p5 probes named (copy_collect's legs_v4e chunks)
        from copy_collect import legs_v4_probes
        print("LEGS_POOLS " + json.dumps([build_legs(p, q, x) for p, q, x in legs_v4_probes() if p in sys.argv[2:]]))
        sys.exit(0)
    merge = sys.argv[2] if sys.argv[1:2] == ["--merge"] else None   # --merge <neighbour_pools.json> pair ...: add to a stage's list
    want = sys.argv[3:] if merge else sys.argv[1:]
    out = [build(h, n) for h, n in PAIRS if not want or f"{n}_at_{h}" in want]
    print("NEIGHBOUR_POOLS " + json.dumps(out))
    if merge:
        new = {(e["H"], e["N"]) for e in out}
        old = [e for e in json.load(open(merge)) if (e["H"], e["N"]) not in new] if os.path.exists(merge) else []
        json.dump(old + out, open(merge, "w"))
        print(f"merged {len(out)} into {merge} ({len(old) + len(out)} pairs)")
