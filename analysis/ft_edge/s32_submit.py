"""Submit step 32's fixed-setting runs (step32_design.txt) on CC through job_traj.sh; recorded in data/step32_runs.json. All on one-loop b b~ -> Z Z.
  A   S and LP at each candidate of the extended lr search that passed the gate (data/s32_gate.json, written by s32_read.py gate)
  B   S, SP and LP at t t~'s batch and lr
  C   LPh, fine-tuned from the parent without the tree-level processes, at step 31's pick
    python3 analysis/ft_edge/s32_submit.py --part A|B|C [--dry] [--only REGEX] [--idx-add N]
    python3 analysis/ft_edge/s32_submit.py --part A|B --extra-seeds ARM [ARM ...] [--dry]     seeds 47-50 of the arms named; A: S* and LP*, each at a candidate, the pick or t t~'s settings
"""
import argparse, json, os

from s31_submit import R, T, TT, ft, pick, submit

DATA = os.path.join(R, "analysis", "ft_edge", "data")
OUT, GATE = f"{DATA}/step32_runs.json", f"{DATA}/s32_gate.json"
CK = sorted({round(T ** (i / 24)) for i in range(25)} | {6500, 7000, 7500, 8000, 8250})   # source: the design; 25 log-spaced points as in steps 2 to 31
SEEDS, SEEDS_MORE = (43, 44, 45, 46), (47, 48, 49, 50)   # source: the design


def rows(part, extra=()):
    """(sweep, arm, hp overrides, first trial index, seeds); with extra, the named arms at seeds 47-50"""
    scr, sp, lp = (f"ftedge_s31_{c}_bbx_zz_nlo" for c in ("scr", "sp", "ft"))
    tt = [(scr, "S_ttset", TT, 13500), (sp, "SP_ttset", TT, 13500), (lp, "LP_ttset", ft(TT), 13500)]
    if part == "B":
        out = tt
    elif part == "C":
        out = [("ftedge_s32_fth_bbx_zz_nlo", "LPh", ft(pick()[0]), 13500)]
    else:
        out = []
        cand = json.load(open(GATE))["candidates"]
        assert extra or not any(c["extend_the_side"] for c in cand), "a candidate sits at a side's outer end: extend the search there first (the design), then `s32_read.py gate` again"
        for c in cand:
            if c["passes"]:   # named and numbered by its own trial, never by its place in the gate's list, which an extension of the search changes
                i0, h = 13540 + 20 * (c["idx"] - 8), f"hp{c['hp_idx']}"
                hp = {k: c["hp"][k] for k in ("training.batchsize", "training.lr")}
                out += [(scr, f"S_{h}", hp, i0), (lp, f"LP_{h}", ft(hp), i0)]
        if extra:   # the arms the design's S* and LP* can be besides a candidate
            hp = pick()[0]
            out += [(scr, "S_pick", hp, 13520), (lp, "LP_pick", ft(hp), 13520), *tt]
    if extra:
        names = [r[1] for r in out]
        assert set(extra) <= set(names) and len(set(extra)) == len(extra), f"--extra-seeds takes arms of {names}"
        assert sorted(a.split("_")[0] for a in extra) == (["LP", "S"] if part == "A" else ["LP", "SP"]), "the design: S* and LP* for A, SP and LP for B"
        out = [r for r in out if r[1] in extra]
    return [(*r, SEEDS_MORE if extra else SEEDS) for r in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("A", "B", "C"))
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--idx-add", type=int, default=0, choices=(0, 4), help="4: a rerun under new trial indices")
    ap.add_argument("--extra-seeds", nargs="+", default=[], metavar="ARM", help="trial indices from +8")
    a = ap.parse_args()
    assert not a.extra_seeds or a.part != "C", "no extra seeds in part C"
    submit(rows(a.part, a.extra_seeds), a.part, 32, OUT, CK, "00:30:00", a.idx_add + (8 if a.extra_seeds else 0), a.only, a.dry, "0.25")


if __name__ == "__main__":
    main()
