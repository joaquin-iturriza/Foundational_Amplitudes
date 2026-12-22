"""The pairs a submitter sends (step 40, design rev 3 R1): each run's control and the keys its arm declares as different,
as `site submit --env CFG_CONTROL=.. --env CFG_DECLARED=..` (read by tools/cfg_check.py at the run's start), and a record
sweeps_local/cfg_pairs_<item>.json that `tools/cfg_check.py --item <item>` reads against the sites' saved configs.
Used by analysis/loop_transfer_uudd/submit_edge.py, submit_pt.py and sweep/submit_fixed_batch.py.
A declared key ending in _ names every key with that prefix. A fixed_params pin is never declared (a changed default hides there)."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEARCHED = ("training.lr", "training.batchsize")   # declared when the pair's two hps differ (the arm's own searched values)
# a fine-tune and its scratch control differ in the fine-tune path itself and in what the path takes from the parent
FT_PATH = ["fine_tune", "data.input_stats_", "data.target_stats_from", "data.offshell_stats"]
EDGE_CONTROL = {"S": "F", "F": "S", "SP": "S", "NatS": "F", "FatS": "F", "SatF": "S", "Sinp": "S", "SPT": "S", "Sb2": "S"}
EDGE_DECLARED = {"S": FT_PATH, "F": FT_PATH, "SP": ["data.target_stats_from"], "SPT": ["data.target_stats_from"],
                 "Sinp": ["data.input_stats_", "data.offshell_stats"], "Sb2": [], "SatF": [],
                 "NatS": ["fine_tune.layer_decay", "fine_tune.shrink_perturb"], "FatS": ["fine_tune.layer_decay"]}
# submit_pt.py: PT/noLD/CC against the F control trial_<k>_rerunfbs<s> (Jean Zay), Scc against its Jean Zay S control
PT_DECLARED = {"PT": ["fine_tune.pretrained_path"], "noLD": ["fine_tune.layer_decay"], "CC": [], "Scc": []}


def declared_for(hp, ctl_hp, own):
    return list(own) + [k for k in SEARCHED if hp.get(k) != ctl_hp.get(k) and k not in own]


def edge(j, all_jobs, idx_add=0):
    """(control run dir, control site or None, declared) of a submit_edge job j. The B2 arms' S control is the Jean
    Zay F-rerun of the S search's kept trial (submit_fixed_batch.py, trial_<k>_rerunfbs<seed>)."""
    c = EDGE_CONTROL[j["arm"]]
    if j["arm"] in ("Sinp", "SPT", "Sb2"):
        src = next(x["source"] for x in all_jobs if x["k"] == j["k"] and x["arm"] == "S")
        return f"{src}_rerunfbs{j['seed']}", "jeanzay", EDGE_DECLARED[j["arm"]]   # the S run dirs are Jean Zay's
    o = next(x for x in all_jobs if x["k"] == j["k"] and x["arm"] == c and x["seed"] == j["seed"])
    return (f"runs/{o['sweep']}/trial_{o['idx'] + idx_add:04d}", None,
            declared_for(j["hp"], o["hp"], EDGE_DECLARED[j["arm"]]))


def pt(arm, trial, seed, ca):
    """(control run dir, control site, declared) of a submit_pt run: the F control (its kept trial, rerun at B2) or, for Scc,
    the Jean Zay S control run dir itself."""
    ctl = f"{trial}_rerun{ca}bs{seed}" if arm == "Scc" else f"{trial}_rerunfbs{seed}"
    return ctl, "jeanzay", PT_DECLARED[arm]


def fixed_batch(arm, trial, p, s):
    """submit_fixed_batch.py: F (kept trial at the fixed batch) against K (the same trial as run); K and M name none"""
    if arm != "F":
        return None, None, []
    return f"{trial}_rerunkb{p}s{s}", None, ["training.batchsize"]


def env_args(control, declared):
    """`site submit` args naming the control and the declared keys (none for an empty value)"""
    return [x for k, v in (("CFG_CONTROL", control or ""), ("CFG_DECLARED", ",".join(declared))) if v for x in ("--env", f"{k}={v}")]


def add_env(cmd, control, declared):
    """cmd with the env args before its first `--` (the job's own arguments)"""
    i = cmd.index("--")
    item = next((a.split("=", 1)[-1] if a.startswith("--item=") else cmd[j + 1] for j, a in enumerate(cmd[:i]) if a == "--item" or a.startswith("--item=")), "")   # CFG_ITEM: how the run knows its item (cfg_check.CALIBRATED_ITEMS)
    return cmd[:i] + env_args(control, declared) + (["--env", f"CFG_ITEM={item}"] if control and item else []) + cmd[i:]


def record(item, run, site, control, control_site, declared, root=ROOT):
    """one pair into sweeps_local/cfg_pairs_<item>.json (a run's record is replaced); only called for a sent submission"""
    p = os.path.join(root, "sweeps_local", f"cfg_pairs_{item}.json")
    old = [x for x in (json.load(open(p)) if os.path.exists(p) else []) if (x["run"], x["site"]) != (run, site)]
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(old + [dict(run=run, site=site, control=control, control_site=control_site or site, declared=declared)],
              open(p, "w"), indent=1)
