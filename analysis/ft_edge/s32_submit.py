"""Submit step 32's fixed-setting runs (step32_design.txt) on CC through job_traj.sh; recorded in data/step32_runs.json.
  A   S and LP on one-loop b b~ -> Z Z at each candidate of the low-lr search that passed the gate (data/s32_gate.json, written by s32_read.py gate)
  B   SP and LP on one-loop b b~ -> Z Z at t t~'s batch and lr
  C   LPh, fine-tuned from the parent without the tree-level processes: b b~ -> Z Z at step 31's pick, t t~ at step 7's settings
    python3 analysis/ft_edge/s32_submit.py --part A|B|C [--dry] [--only REGEX] [--idx-add N] [--extra-seeds]
"""
import argparse, json, os

from s31_submit import R, T, TT, ft, pick, submit

DATA = os.path.join(R, "analysis", "ft_edge", "data")
OUT, GATE = f"{DATA}/step32_runs.json", f"{DATA}/s32_gate.json"
CK = sorted({round(T ** (i / 24)) for i in range(25)} | {6500, 7000, 7500, 8000, 8250})   # source: the design; 25 log-spaced points as in steps 2 to 31
SEEDS, SEEDS_TT, SEEDS_MORE = (43, 44, 45, 46), (42, 43, 44), (47, 48, 49, 50)   # source: the design


def jobs(part):
    """(sweep, arm, hp overrides, first trial index, seeds)"""
    if part == "B":
        return [("ftedge_s31_sp_bbx_zz_nlo", "SP_ttset", TT, 13500, SEEDS), ("ftedge_s31_ft_bbx_zz_nlo", "LP_ttset", ft(TT), 13510, SEEDS)]
    if part == "C":
        return [("ftedge_s32_fth_bbx_zz_nlo", "LPh_zz", ft(pick()[0]), 13520, SEEDS), ("ftedge_s32_fth_ee_ttbar_nlo", "LPh_tt", ft(TT), 13530, SEEDS_TT)]
    out = []
    for i, c in enumerate(x for x in json.load(open(GATE))["candidates"] if x["passes"]):
        hp = {k: c["hp"][k] for k in ("training.batchsize", "training.lr")}
        out += [("ftedge_s31_scr_bbx_zz_nlo", f"S_low{i}", hp, 13540 + 40 * i, SEEDS), ("ftedge_s31_ft_bbx_zz_nlo", f"LP_low{i}", ft(hp), 13560 + 40 * i, SEEDS)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("A", "B", "C"))
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--idx-add", type=int, default=0, choices=(0, 4), help="4: a rerun under new trial indices")
    ap.add_argument("--extra-seeds", action="store_true", help="part A at seeds 47-50 (the design: no lead established), trial indices from +8")
    a = ap.parse_args()
    assert not a.extra_seeds or a.part == "A", "the extra seeds are part A's"
    rows = [(*r[:4], SEEDS_MORE) if a.extra_seeds else r for r in jobs(a.part)]
    submit(rows, a.part, 32, OUT, CK, "00:55:00", a.idx_add + 8 * a.extra_seeds, a.only, a.dry)


if __name__ == "__main__":
    main()
