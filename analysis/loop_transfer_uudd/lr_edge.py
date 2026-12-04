"""Where each drive.py search's best trial (lowest val_loss) sits in its lr window (log position 0..1; EDGE = outer 10%),
the spread of val_loss over its trials, and the seed spread of its best trial's lowest validation loss (seeds 42-44:
the search result and its _reruns43/_reruns44, from data/train_curves_cells.json, train_curves.py fetch): python analysis/loop_transfer_uudd/lr_edge.py <sweep_name> ..."""
import json, math, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from sweep.dyhpo_sampler import DyHPOSampler  # noqa: E402

CURVES = json.load(open(os.path.join(ROOT, "analysis", "loop_transfer_uudd", "data", "train_curves_cells.json")))
edge = 0
for n in sys.argv[1:]:
    d = os.path.join(ROOT, "sweeps_local", n)
    s = DyHPOSampler.load(d + "/dyhpo_state.pkl", d + "/dyhpo_surrogate", force_cpu=True)
    lr = next(e for e in s.hp_space if e["name"] == "training.lr")
    tr = [t for t in json.load(open(d + "/driver_state.json"))["trials"].values() if t.get("val_loss") is not None]
    b = min(tr, key=lambda t: t["val_loss"])
    pos = math.log(b["hp"]["training.lr"] / lr["low"]) / math.log(lr["high"] / lr["low"])
    e = pos < 0.1 or pos > 0.9
    edge += e
    v = sorted(t["val_loss"] for t in tr)
    trial = f"trial_{int(b['hp_idx']):04d}"
    fs = [f for f in CURVES if f.startswith(f"sweeps/{n}/results/hp{int(b['hp_idx']):04d}_t")][:1] + \
         [f"runs/{n}/{trial}{x}/result.json" for x in ("_reruns43", "_reruns44")]
    sv = [min(CURVES[f]["val_curve"]) for f in fs if f in CURVES]
    spread = f" seeds n={len(sv)} spread {max(sv) - min(sv):.3f}" if len(sv) > 1 else " seeds n<2"
    print(f"{n} window [{lr['low']:.4g},{lr['high']:.4g}] n={len(tr)} best lr {b['hp']['training.lr']:.3g} pos {pos:.2f}"
          f"{' EDGE' if e else ''} val_loss best {v[0]:.3f} median {v[len(v) // 2]:.3f} worst {v[-1]:.3f}{spread}")
print(f"EDGE {edge} of {len(sys.argv) - 1}")
