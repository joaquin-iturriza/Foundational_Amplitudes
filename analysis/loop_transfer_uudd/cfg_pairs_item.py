"""The pairs of loop_transfer_uudd's already-submitted runs (data/edge_runs.json: submit_edge.py; data/pt_runs.json:
submit_pt.py), as tools/cfg_check.py --item reads them (sweeps_local/cfg_pairs_loop_transfer_uudd.json), from the arm tables of
sweep/cfg_pairs.py: each run against every recorded run of its control arm at the same size and seed (every attempt, either
site), and the F runs and the kept ftLvbpropsrch trials against their parent only (their own fine_tune.pretrained_path).
    python analysis/loop_transfer_uudd/cfg_pairs_item.py"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(R, "sweep"))
sys.path.insert(0, HERE)
import cfg_pairs  # noqa: E402
import submit_edge as E  # noqa: E402


def main():
    rec = json.load(open(f"{HERE}/data/edge_runs.json"))
    out = []
    for r in rec:
        if r["arm"] in ("Sinp", "SPT", "Sb2"):   # the B2 arms' S controls (Jean Zay F-reruns of the S kept trial)
            ctl, csite, dec = cfg_pairs.edge(r, E.jobs())
            out.append(dict(run=r["run_dir"], site=r["site"], control=ctl, control_site=csite, declared=dec))
            continue
        c = cfg_pairs.EDGE_CONTROL[r["arm"]]
        for o in rec:
            if (o["k"], o["arm"], o["seed"]) == (r["k"], c, r["seed"]):
                dec = cfg_pairs.declared_for(r["hp"], o["hp"], cfg_pairs.EDGE_DECLARED[r["arm"]])
                out.append(dict(run=r["run_dir"], site=r["site"], control=o["run_dir"], control_site=o["site"], declared=dec))
    for r in json.load(open(f"{HERE}/data/pt_runs.json")):
        ctl, csite, dec = cfg_pairs.pt(r["arm"], r["trial"], r["seed"], "")
        if r["arm"] == "Scc":
            ctl = r["trial"]   # the record's trial is the Jean Zay S control run dir itself
        out.append(dict(run=r["run_dir"], site=r["site"], control=ctl, control_site=csite, declared=dec))
    for r in rec:   # step 35's fine-tunes against L22 only (no control: the parent check)
        if r["arm"] == "F":
            out.append(dict(run=r["run_dir"], site=r["site"], control=None, declared=[]))
    for k in E.KS:
        out.append(dict(run=E.pick("ftLvbpropsrch", k)[0], site="jeanzay", control=None, declared=[]))   # the kept search trials
    p = f"{R}/sweeps_local/cfg_pairs_loop_transfer_uudd.json"
    json.dump(out, open(p, "w"), indent=1)
    print(len(out), "pairs ->", p)


if __name__ == "__main__":
    main()
