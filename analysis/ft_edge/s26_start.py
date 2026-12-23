"""ft_edge step 26 B and C (step26_design.txt), a GPU job on kept checkpoints; nothing is trained further and kept.
A, pool:     ln r of kept checkpoints on every event of the 50000-event training pool, in its row order.
B, start:    on the validation events as given, without the run's random frames (so not step 21's stored CKA): per run and kept step, the live weights' projection on the parent's over Muon's matrices, the part of a start the weight
             decay alone leaves, d(k) = prod_{i<k} (1 - lr_i wd) with the run's stored lr, each block's linear CKA with the parent's on
             the first N_CKA validation events, and the cosine between the weights of two runs.
C, momentum: from a kept step, N_C optimizer steps on the run's own batches, as the schedule has them or with every update multiplied by 0;
             per step the clipped gradient's norm over all parameters and over Muon's matrices, and the norm of Muon's momentum buffers.
    python analysis/ft_edge/s26_start.py {pool | start | momentum} <out dir> <run dir>...      (start: a fine-tune first, its step 0 is the parent)
One file per run in <out dir>; a run whose pool or momentum file is there is skipped.
"""
import glob, json, os, shutil, sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import trajectory as TR

STEPS_B = (0, 120, 784, 1144, 1664, 2428, 3540, 10972, 23320, 34000)   # source: the design, as all below
MODES_C, N_C = ((23320, "schedule"), (34000, "schedule"), (23320, "still")), 100
TOL_TRAIN = 0.05   # 40 reads of one network's val median span 1.3% (data/event_noise.jsonl); the pool's events are read in other random frames than in training
STEPS_POOL, KEEP = (4, 3540, 23320, 34000), (3540, 34000)
norm = lambda ts: float(torch.sqrt(sum((t.double() ** 2).sum() for t in ts)))


def name_of(rd):
    rd = rd.rstrip("/")
    return os.path.basename(os.path.dirname(rd)) + "_" + os.path.basename(rd)


def muon(exp):
    """(names, parameters) of the matrices Muon trains, and its weight decay"""
    gs = [g for g in exp.optimizer.param_groups if g["use_muon"]]
    ids = {id(p) for g in gs for p in g["params"]}
    np_ = [(n, p) for n, p in exp.model.named_parameters() if id(p) in ids]
    assert np_ and len(np_) == len(ids) and len({g["weight_decay"] for g in gs}) == 1
    return [n for n, _ in np_], [p for _, p in np_], float(gs[0]["weight_decay"])


def ckpt(rd, k):
    p = sorted(glob.glob(os.path.join(rd, "models", f"model_run*_step{k}.pt*")))
    return TR.load(p[0]) if p else None


def decay(rd, k, wd):
    z = np.load(os.path.join(rd, "train_steps.npz"))
    m = (z["step"] < k) & np.isfinite(z["grad_norm"])   # a skipped step takes no update
    return float(np.exp(np.log1p(-z["lr"][m].astype(float) * wd).sum()))


def start(rd, exp, ref):
    """ref: the parent, read as the first fine-tune's step 0 (validation events, block outputs, Muon's matrices), and the final weights of
    the runs read so far for the cosine between two runs"""
    names, _, wd = muon(exp)
    flat = lambda sd: torch.cat([sd[n].detach().double().cpu().reshape(-1) for n in names])
    w0, rec, ft = flat(exp.model.state_dict()), {"weight_decay": wd, "steps": [], "cos_with": {}}, bool((exp.cfg.get("fine_tune", None) or {}).get("pretrained_path"))
    for k in STEPS_B:
        if k:
            c = ckpt(rd, k)
            if c is None:
                rec["steps"].append({"step": k, "missing": True}); continue
            live = c.get("model_live", c["model"])
            exp.model.load_state_dict(c["model"])   # what every error reads; the projections take the live weights
        else:
            live = exp.model.state_dict()
        w = flat(live)
        _, y, _, F = TR.forward(exp, exp.val_loader, TR.N_CKA, True)
        P = torch.cat([b[0] for b in exp.val_loader])[:4 * TR.N_CKA, :4].double().cpu(); P /= P.norm()   # a fine-tune's momenta carry its parent's scale
        F, y = {b: F[b] for b in sorted(F) if b.startswith("b")}, y * float(np.ravel(exp.prepd_std[0])[0])   # ln(V/B) up to the run's own mean
        if ref is None:
            assert ft, "the first run must be a fine-tune: its step 0 is the parent"
            ref = {"y": y, "P": P, "F": F, "w": w, "names": names, "kept": {}}
        assert names == ref["names"] and np.ptp(y - ref["y"]) < 1e-3, (rd, "not the reference's matrices or validation events in order")
        assert float((P - ref["P"]).abs().max()) < 1e-6 * float(ref["P"].abs().max()), (rd, "its validation momenta are not the reference's: another frame")
        if not k and ft:
            assert min(TR.cka(F[b], ref["F"][b]) for b in F) > 0.999, (rd, "the same weights read another CKA than 1")
            assert float((w - ref["w"]).norm() / ref["w"].norm()) < 1e-6, (rd, "its start is not the parent")
        dot = lambda a, b: float(a @ b)
        rec["steps"].append({"step": k, "p_parent": dot(w, ref["w"]) / dot(ref["w"], ref["w"]), "p_own": dot(w, w0) / dot(w0, w0), "norm_rel": (dot(w, w) / dot(w0, w0)) ** 0.5,
                             "d": decay(rd, k, wd) if k else 1.0, "cka_parent": {b: TR.cka(F[b], ref["F"][b]) for b in F}})
        if k in KEEP:
            rec["cos_with"][str(k)] = {n: dot(w, v) / (dot(w, w) * dot(v, v)) ** 0.5 for (n, q), v in ref["kept"].items() if q == k}
            ref["kept"][name_of(rd), k] = w
        print("START " + json.dumps({"run": rd, **rec["steps"][-1]}), flush=True)
    return rec, ref


def pool_order(particles, ptr, tree, tol=2e-5):
    """the pool row of each event, by the top's velocity and cos theta_t in the centre of mass, from the event's invariants (no rotation,
    boost or scale of the event changes them)"""
    n = len(ptr) - 1
    p = particles[:, :4].double().cpu().numpy().reshape(n, 4, 4)
    dot = lambda a, b: a[:, 0] * b[:, 0] - (a[:, 1:] * b[:, 1:]).sum(1)
    s = 2 * dot(p[:, 0], p[:, 1])                       # massless beams
    beta = np.sqrt(1 - 4 * dot(p[:, 2], p[:, 2]) / s)   # leg 2 the top, leg 0 the beam along +z
    d, i = tree.query(np.c_[beta, (1 - 4 * dot(p[:, 0], p[:, 2]) / s) / beta])
    assert d.max() < tol, f"an event {d.max():.2g} from every pool event"
    return i


def pool_read(rd, work, out):
    """ln r on every event of the training pool, in the pool's row order, at the kept STEPS_POOL -> <out>/<run>_pool.npz (steps, lnr)"""
    from scipy.spatial import cKDTree
    import s26_edge as E
    pool = E.pool_file()
    st = json.load(open(os.path.join(rd, "data_stats.json")))
    mean, std = (float(np.ravel(st[k])[0]) for k in ("prepd_mean", "prepd_std"))   # the run's own: the whole-pool build refits S's
    exp, _, _ = TR.build(os.path.abspath(rd), work, whole_pool=True)
    stored = {x["step"]: x["train"]["med_r"] for x in json.load(open(os.path.join(rd, "trajectory.json")))["steps"] if "train" in x}
    add = exp.cfg.data.get("train_rows_add", None)   # a filled run's own events
    rows = E.filled(int(exp.cfg.seed), np.array(json.load(open(add)))) if add else E.draw(int(exp.cfg.seed))
    tree, ks, R = cKDTree(np.c_[pool["beta"], pool["c"]]), [], []
    for k in STEPS_POOL:
        c = ckpt(rd, k)
        if c is None:
            print(f"POOL_MISSING {rd} {k}", flush=True); continue
        exp.model.load_state_dict(c["model"])
        r, seen, y_off = np.full(E.N_POOL, np.nan), 0, 0.0
        with torch.no_grad():
            for particles, y, tokens, order_labels, ptr, process_ids in exp.train_eval_loader:
                i = pool_order(particles, ptr, tree)
                z = exp.model(particles.to(exp.device), tokens.to(exp.device), mean=exp.mom_mean[0], std=exp.mom_std[0], ptr=ptr.to(exp.device),
                              order_labels=order_labels.to(exp.device), process_ids=process_ids.to(exp.device))[:, 0].double().cpu().numpy()
                r[i] = z * std + mean - pool["l"][i]
                ly = y[:, 0].double().numpy() * float(np.ravel(exp.prepd_std[0])[0]) + float(np.ravel(exp.prepd_mean[0])[0])
                y_off = max(y_off, float(np.abs(ly - pool["l"][i]).max())); seen += len(i)
        assert seen == E.N_POOL and np.isfinite(r).all() and y_off < 1e-5, (rd, k, seen, int(np.isnan(r).sum()), y_off)
        ks.append(k); R.append(r.astype(np.float32))
        tr = float(np.median(np.abs(r[rows])))
        assert abs(tr / stored[k] - 1) < TOL_TRAIN, (rd, k, tr, stored[k], "not the run's stored train median")
        print("POOL " + json.dumps({"run": rd, "step": k, "med_draw": tr, "med_stored": stored[k], "med_all": float(np.median(np.abs(r))), "target_off": y_off}), flush=True)
    f = os.path.join(out, name_of(rd) + "_pool.npz")
    with open(f + ".tmp", "wb") as g:
        np.savez_compressed(g, steps=np.array(ks), lnr=np.stack(R))
    os.replace(f + ".tmp", f)


def momentum(rd, exp):
    _, ps, _ = muon(exp)
    rec = {"clip": float(exp.cfg.training.clip_grad_norm), "momentum": float(exp.optimizer.param_groups[0]["momentum"]), "reads": []}
    opt = exp.optimizer
    for k, mode in MODES_C:
        c = ckpt(rd, k)
        if c is None:
            rec["reads"].append({"step": k, "mode": mode, "missing": True}); continue
        TR.restore(exp, c)
        w0 = [p.detach().clone() for p in exp.model.parameters()]
        opt.muon_lr_mult = opt.adamw_lr_mult = 0.0 if mode == "still" else 1.0
        buf = lambda: norm([opt.state[p]["momentum_buffer"] for p in ps])
        b, s, t, it = [buf()], [], [], iter(exp._cycle(exp.train_loader))
        exp.model.train()
        for i in range(N_C):
            exp._step(next(it), k + i)
            s.append(norm([p.grad for p in ps])); t.append(norm([p.grad for p in exp.model.parameters() if p.grad is not None])); b.append(buf())
        opt.muon_lr_mult = opt.adamw_lr_mult = 1.0
        moved = max(float((p.detach() - q).abs().max()) for p, q in zip(exp.model.parameters(), w0))
        assert (moved == 0.0) == (mode == "still"), (rd, k, mode, moved)
        rec["reads"].append({"step": k, "mode": mode, "buffer": b, "grad_muon": s, "grad_all": t, "raw_grad_norm": exp.train_grad_norm[-N_C:]})
        print("MOMENTUM " + json.dumps({"run": rd, "step": k, "mode": mode, "buffer": [b[0], b[-1]], "grad_muon": s[-1], "grad_all": t[-1]}), flush=True)
    return rec


def main(what, out, *runs):
    os.makedirs(out, exist_ok=True)
    ref, bad = None, 0
    for rd in runs:
        f = os.path.join(out, name_of(rd) + ("_pool.npz" if what == "pool" else f"_{what}.json"))
        if os.path.exists(f) and what != "start":   # start is read whole again: its runs are compared with one another
            print("S26_SKIP " + f, flush=True); continue
        work = os.path.join(out, "zz_probe_" + name_of(rd))
        shutil.rmtree(work, ignore_errors=True)
        try:
            if what == "pool":
                pool_read(rd, work, out); continue
            exp, cfg, _ = TR.build(os.path.abspath(rd), work, val_as_given=what == "start")
            TR.probe_init(exp, cfg)
            assert exp._muon_warmup == exp._adamw_warmup == 0, "a fine-tune warmup resets the update multipliers"
            if what == "start":
                rec, ref = start(rd, exp, ref)
            else:
                rec = momentum(rd, exp)
        except Exception as ex:   # listed, the others go on; without the parent's features nothing can be read
            print(f"S26_FAIL {rd}: {type(ex).__name__}: {ex}", flush=True); bad += 1
            if what == "start" and ref is None:
                raise
            continue
        finally:
            shutil.rmtree(work, ignore_errors=True)
        TR.dump({"run_dir": rd, **rec}, f)
        del exp; torch.cuda.empty_cache()
    print(f"S26_DONE {what} {len(runs) - bad} of {len(runs)}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
