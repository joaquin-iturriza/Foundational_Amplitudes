"""ft_edge step 26 B and C (step26_design.txt), a GPU job on kept checkpoints; nothing is trained further and kept.
B, start:    per run and kept step, the live weights' projection on the starting weights over Muon's matrices,
             p(k) = <w_k, w_0> / <w_0, w_0>, and the part the weight decay alone leaves, d(k) = prod_{i<k} (1 - lr_i wd)
             with the run's stored lr (train_steps.npz); each block's pooled output on the first N_CKA validation events
             (trajectory.forward), and its linear CKA with the parent's (step 0 of the first fine-tune given).
C, momentum: from a kept step, --n optimizer steps on the run's own batches, once as the schedule has them and once with every
             update multiplied by 0; per step the clipped gradient's norm over all parameters and over Muon's matrices, and
             the norm of Muon's momentum buffers.
    python analysis/ft_edge/s26_start.py start <out dir> <fine-tune run dir> <run dir>...
    python analysis/ft_edge/s26_start.py momentum <out dir> <run dir>...
One json per run in <out dir>; a run with its json there is skipped.
"""
import copy, glob, json, os, shutil, sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import trajectory as TR

STEPS_B, STEPS_C, N_C = (0, 120, 784, 3540, 10972, 23320, 34000), (23320, 34000), 100   # source: the design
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
    names, _, wd = muon(exp)
    w0 = {n: v.detach().clone().double().cpu() for n, v in exp.model.state_dict().items() if n in names}
    s00, rec, feats = sum(float((v ** 2).sum()) for v in w0.values()), {"weight_decay": wd, "steps": []}, None
    for k in STEPS_B:
        if k:
            c = ckpt(rd, k)
            if c is None:
                rec["steps"].append({"step": k, "missing": True}); continue
            live = c.get("model_live", c["model"])
            exp.model.load_state_dict(c["model"])   # what every error reads; the projection takes the live weights
        else:
            live = exp.model.state_dict()
        wk = {n: live[n].double().cpu() for n in names}
        z, y, _, F = TR.forward(exp, exp.val_loader, TR.N_CKA, True)
        F = {b: F[b] for b in sorted(F) if b.startswith("b")}
        if ref is None:
            ref = {"y": y * float(np.ravel(exp.prepd_std[0])[0]), "F": F}   # the parent: the first fine-tune's step 0
        dy = y * float(np.ravel(exp.prepd_std[0])[0]) - ref["y"]   # ln(V/B) up to the run's own mean
        assert np.ptp(dy) < 1e-3, (rd, "not the reference's validation events in order", float(np.ptp(dy)))
        sk = sum(float((v ** 2).sum()) for v in wk.values())
        dot = sum(float((wk[n] * w0[n]).sum()) for n in names)
        rec["steps"].append({"step": k, "p": dot / s00, "cos": dot / (s00 * sk) ** 0.5, "norm_rel": (sk / s00) ** 0.5,
                             "d": decay(rd, k, wd) if k else 1.0, "cka_parent": {b: TR.cka(F[b], ref["F"][b]) for b in F}})
        print("START " + json.dumps({"run": rd, **rec["steps"][-1]}), flush=True)
    return rec, ref


def momentum(rd, exp):
    _, ps, _ = muon(exp)
    rec = {"clip": float(exp.cfg.training.clip_grad_norm), "momentum": float(exp.optimizer.param_groups[0]["momentum"]), "reads": []}
    opt = exp.optimizer
    for k in STEPS_C:
        c = ckpt(rd, k)
        if c is None:
            rec["reads"].append({"step": k, "missing": True}); continue
        for mode in ("schedule", "still"):
            TR.restore(exp, copy.deepcopy(c))   # load_state_dict keeps the given tensors where device and dtype agree: the steps would change c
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
        f = os.path.join(out, f"{name_of(rd)}_{what}.json")
        if os.path.exists(f) and not (what == "start" and ref is None):   # the first fine-tune is read again: it holds the parent's features
            print("S26_SKIP " + f, flush=True); continue
        work = os.path.join(out, "zz_probe_" + name_of(rd))
        shutil.rmtree(work, ignore_errors=True)
        try:
            exp, cfg, _ = TR.build(os.path.abspath(rd), work)
            assert ref is not None or what != "start" or (cfg.get("fine_tune", None) or {}).get("pretrained_path"), "the first run must be a fine-tune: its step 0 is the parent"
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
