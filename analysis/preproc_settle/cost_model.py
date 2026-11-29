"""GPU cost and finish time of the preprocessing test (plan entry preproc_settle), full design against the smaller one.

Each row: setting, stage, arms, runs per arm, hours per run, the run the hours come from. Hours per run are the
registry's running-to-finished time of a named earlier run of the same setup (V100, batch 16384, ~/.local/share/
ccorch/runs.db); rows marked "est" have no run of their own and say their assumption. All are re-read from the
smokes or first jobs at critical_batch's finalized batch (D623) before the --time limits and the wall target are set.

Finish time: stages run in order (searches: 3 sequential trial rounds, the template's 3 start-up trials then two
batches; then the fresh-seed retrains; then the fine-tunes); a stage takes max(rounds x its longest run, its GPU-h /
width), width = the GPUs `site pick FA` offers at once.

Usage: python3 analysis/preproc_settle/cost_model.py [--width 37]
"""
import argparse

# hours per run, with the run they come from
T = {
    "kit_uug": (1.29, "FA-ccin2p3-ac4868da, -c8ac36f0 (kit_protoA_scratch, e+e- -> u ubar g, 1e5, 8000 steps)"),
    "kit_uugg": (1.51, "est: kit_uug + 0.22 h per added leg (the Z+ng per-gluon step, 1.43/1.65/1.88/2.07 h)"),
    "kit_ft": (1.65, "FA-ccin2p3-e7dca162 (KIT A_ft from a parent, 8000 steps)"),
    "cat": (2.67, "FA-ccin2p3-804a65bc (catalog_v4 1x width-8 cell, 4264 steps)"),
    "zng_p1": (1.43, "FA-ccin2p3-394f20ac (zng A zg, 12500 steps)"),
    "zng_p2": (1.65, "FA-ccin2p3-b4ebd88e (zng A zgg)"),
    "zng_p3": (1.88, "FA-ccin2p3-ba9df01f (zng A zggg; the n<=3 parent taken at its largest n)"),
    "zng_ft": (1.87, "FA-ccin2p3-82eb9944 / -966a6561 / -2d4d3709 (zng A_ft zgg 1.66, zggg 1.89, zgggg 2.07 h, mean; "
                     "5e5 events, an upper bound for D_ft 1e3, 1e4)"),
    "zng_ft4": (2.07, "FA-ccin2p3-2d4d3709 (zng A_ft zgggg)"),
    "tt_tree": (1.07, "est: kit_uug - 0.22 h for one leg fewer (e+e- -> t tbar tree parent)"),
    "loop_ft": (1.45, "FA-ccin2p3-95be8db2 1.31 h, -88b9334a 1.58 h (thrloop_ft, one-loop fine-tunes, mean)"),
    "h5_ft": (1.45, "est: as loop_ft (catalog H5 one-loop fine-tune)"),
}

# the working-point design's own rows (design review 2026-11-28): Z+ng parents under Suprio's protocol (Adam 1e-3, batch
# 1024, plateau, early stopping, <= 2e5 steps), the best Z+ng setup and the one passing the curve test at n = 3, 4
# (analysis/zng_uq/data/zng_curves.json); fine-tunes at D_ft <= 1e4 for ~50 epochs (D563)
T.update({
    "sp_p1": (3.61, "FA-ccin2p3-b988a809 (suprio_protocol A zg, 195,000 steps)"),
    "sp_p2": (4.08, "FA-ccin2p3-cd7c6513 (suprio_protocol A zgg, 198,000 steps)"),
    "sp_p3": (4.90, "est: FA-ccin2p3-2d84ce6c's step rate (suprio_protocol A zggg, 3.42 h for ~140,000 steps) at the full "
                    "2e5 steps (the joint n<=3 parent assumed to run to the limit)"),
    "ft_small": (0.25, "est: 1e4-event Z+4g fine-tune trials of tp_zng_d1e4_muon_b2048_zgggg ran 1953 steps in 0.03-0.20 h "
                       "(registry, H100-V100; sweep/sweep_config_tp_zng_d1e4_muon_b2048_ep50_zgggg.yaml); 50 epochs of "
                       "<= 1e4 events is <= 490 steps at batch 1024, plus the sigma stage"),
})
DISK_GB = (0.1, "du -sm on CC 2026-11-28: runs/kit/kit_A_uq_zggg_..._suprio_protocol 100 MB, kit_A_ft_uq_zgggg_..._suprio_protocol "
                "97 MB, kit_A_ee_uug_..._t1831_* 56-67 MB")
# per setting: (MB kept per run once its per-event predictions are scored and deleted, MB with them, files per run),
# du -sm on CC 2026-11-29 without preds_*.npz, predictions.h5, sigma_ln.npy: Z+ng runs/kit/kit_A_uq_zggg(g)_..._suprio_protocol
# 42/100 MB, 37 files; KIT runs/kit/kit_A_ee_uug_..._t1831_hpo_{emis_matched,asym_cont} 37/69 MB, 39 files; catalog
# runs/catalog_v4_short/v4_het_control 43/128 MB, 36 files, plus its zero-shot predictions $SCRATCH/zz_v4_short_v4_het_control
# 727 MB, 2326 files, on $SCRATCH (Jean Zay: fsn1, no inode limit in reach; scored by analysis/preproc_settle/score.py zs,
# then deleted): 27 parents hold 19.6 GB there until scored
RUN_MB = {"zng": (42, 100, 37), "kit": (37, 69, 39), "cat": (43, 128, 36)}
# where each setting runs (the disk each site has, read 2026-11-29: CC /sps/lpnhe 15 GB free; lxplus EOS quota 21.6 GB
# logical free, the Zenodo Z+ng files present; Jean Zay fswork 4.5 TB but 32,139 inodes free of 500,000, fsn1 scratch
# 400 TB / 150M inodes, the Z+ng files present, catalog_v4 and the KIT files to copy; the catalog cell's new memmap cache
# 20.7 GB (FA-ccin2p3-804a65bc's default25 cache 522bb4e8..., the cell with q qbar g held out has another key) fits only there)
SITE_OF = {"KIT u": ("ccin2p3", "kit"), "KIT data": ("ccin2p3", "kit"), "t tbar": ("ccin2p3", "kit"),
           "catalog": ("jeanzay", "cat"), "KIT fine-tuned": ("jeanzay", "kit"), "Z+ng": ("lxplus", "zng"),
           "L-GATr": ("lxplus", "zng")}

S, SEEDS = 8, 3  # trials per search (D633, D241), fresh seeds 43-45

# (setting, stage, n_arms, runs per arm, time key); stage in search | seeds | ft
FULL = [
    # KIT: A0 A1 A2 A3 A4 L1 L3 (A5a, A5b identical to A1 on one fixed-energy process, A6 identical to A4)
    ("KIT u ubar g from scratch", "search", 7, S, "kit_uug"),
    ("KIT u ubar g from scratch", "seeds", 7, SEEDS, "kit_uug"),
    ("KIT u ubar g g from scratch", "search", 7, S, "kit_uugg"),
    ("KIT u ubar g g from scratch", "seeds", 7, SEEDS, "kit_uugg"),
    ("KIT data ladder 1e4, 1e6 (both processes)", "seeds", 7, 2 * 2 * SEEDS, "kit_uugg"),
    # catalog cell, q qbar g held out: A0 A1 A2 A3 A4 A5a A5b A6 L1 L3
    ("catalog cell (H2, H2.5 zero-shot)", "search", 10, S, "cat"),
    ("catalog cell (H2, H2.5 zero-shot)", "seeds", 10, SEEDS, "cat"),
    ("KIT fine-tuned from catalog parents (2 processes, 1e5)", "ft", 10, 2 * SEEDS, "kit_ft"),
    ("catalog H5 one-loop fine-tune (2 D_ft), + A5c", "ft", 11, 2 * SEEDS, "h5_ft"),
    # loops, e+e- -> t tbar: parents A0 A1 A2 A3 A4 L1 L3; fine-tunes those + A5c, A6
    ("t tbar tree parent", "search", 7, S, "tt_tree"),
    ("t tbar tree parent", "seeds", 7, SEEDS, "tt_tree"),
    ("t tbar one-loop fine-tune (2 D_ft)", "ft", 9, 2 * SEEDS, "loop_ft"),
    # Z+ng: A0 A1 A2 A3 A4 A5a A6 L1 L3 (A5b identical: no s-channel resonance)
    ("Z+ng n<=3 parent", "search", 9, S, "zng_p3"),
    ("Z+ng n<=3 parent", "seeds", 9, SEEDS, "zng_p3"),
    ("Z+ng chain parents n<=1", "seeds", 9, SEEDS, "zng_p1"),
    ("Z+ng chain parents n<=2", "seeds", 9, SEEDS, "zng_p2"),
    ("Z+ng fine-tunes n<=k -> k+1, k=1,2,3 (2 D_ft)", "ft", 9, 3 * 2 * SEEDS, "zng_ft"),
    ("L-GATr-slim Z+ng n<=3 parent, A0 and winner", "search", 2, S, "zng_p3"),
    ("L-GATr-slim Z+ng n<=3 parent, A0 and winner", "seeds", 2, SEEDS, "zng_p3"),
    ("L-GATr-slim Z+ng -> n=4 fine-tune (2 D_ft)", "ft", 2, 2 * SEEDS, "zng_ft4"),
]

# working-point design (2026-11-28, the main session's narrowing of Joaquin's cost question): every arm and setting of
# FULL, each at its setting's existing working-point HPs, 3 seeds (the CLAUDE.md feature rule: first at the baseline's
# best HPs), no search up front; L-GATr-slim has no Z+ng working point, so one 8-trial search at A0 is kept; an arm
# that loses at the working point gets its own 8-trial search plus 3 seeds (WP_COND)
_SUB = {"zng_p1": "sp_p1", "zng_p2": "sp_p2", "zng_p3": "sp_p3", "zng_ft": "ft_small", "zng_ft4": "ft_small",
        "loop_ft": "ft_small", "h5_ft": "ft_small"}
WP = [(n, st, a, per, _SUB.get(k, k)) for n, st, a, per, k in FULL if st != "search"] + \
    [("L-GATr-slim Z+ng n<=3 parent, A0 search", "search", 1, S, "sp_p3")]
# Suprio's R, evaluated literally on the one massless q qbar line his formula is written on (his text,
# backups/suprio_target/joaquin_2026-11-28.txt; design passed 2026-11-28T23:30): q qbar -> Z + n g and e+e- -> q qbar + n g,
# so A2 runs on Z+ng and KIT from scratch; the catalog cell (classes without such a line), the KIT fine-tunes from its
# parents and t tbar (massive quarks, no gluon) wait on Joaquin's answer to preproc_settle's open question: WP_NOW drops A2 there
_A2_HELD = ("catalog", "t tbar", "KIT fine-tuned")
WP_NOW = [(n, st, a - 1, per, k) if n.startswith(_A2_HELD) else (n, st, a, per, k) for n, st, a, per, k in WP]
WP_CELLS = {"kit_uugg": 2 * 7, "cat": 10, "tt_tree": 7, "sp_p3": 9 + 1}  # arm x setting cells, KIT per process

# smaller: arms A0 A1 A3 A4 A6 L1 (+ A2 when Suprio's code arrives), each at its setting's existing working-point HPs
# (the CLAUDE.md feature rule: first at the baseline's best HPs); a search only for an arm that loses there (COND)
SMALL = [
    ("KIT u ubar g from scratch", "seeds", 5, SEEDS, "kit_uug"),  # A0 A1 A3 A4 L1 (A6 = A4 here)
    ("KIT u ubar g g from scratch", "seeds", 5, SEEDS, "kit_uugg"),
    ("KIT data ladder 1e4, 1e6 (u ubar g only)", "seeds", 5, 2 * SEEDS, "kit_uug"),
    ("catalog cell (H2, H2.5 zero-shot)", "seeds", 6, SEEDS, "cat"),
    ("KIT fine-tuned from catalog parents (2 processes, 1e5)", "ft", 6, 2 * SEEDS, "kit_ft"),
    ("catalog H5 one-loop fine-tune (D_ft 1e4)", "ft", 6, SEEDS, "h5_ft"),
    ("t tbar tree parent", "seeds", 5, SEEDS, "tt_tree"),  # A0 A1 A3 A4 L1; A6 = A4 + Born at the fine-tune
    ("t tbar one-loop fine-tune (D_ft 1e4)", "ft", 6, SEEDS, "loop_ft"),
    ("Z+ng n<=3 parent", "seeds", 6, SEEDS, "zng_p3"),
    ("Z+ng n<=3 -> 4 fine-tune (D_ft 1e4)", "ft", 6, SEEDS, "zng_ft4"),
    ("Z+ng chain parents n<=1, n<=2 (A1, A3 only)", "seeds", 2, SEEDS, "zng_p2"),
    ("Z+ng chain fine-tunes k=1,2 (A1, A3, D_ft 1e4)", "ft", 2, 2 * SEEDS, "zng_ft"),
    ("L-GATr-slim Z+ng n<=3 parent, A0 and winner", "seeds", 2, SEEDS, "zng_p3"),
    ("L-GATr-slim Z+ng -> n=4 fine-tune (D_ft 1e4)", "ft", 2, SEEDS, "zng_ft4"),
]
# a conditional search: 8 trials of one arm on one setting, at that setting's longest parent time
COND = {"KIT (per process)": "kit_uugg", "catalog cell": "cat", "t tbar tree": "tt_tree", "Z+ng n<=3": "zng_p3"}
N_CELLS = 5 + 5 + 6 + 5 + 6  # arm x setting cells that could need their own search (KIT counted per process)


# one-seed design (D645: "The three seeds are for the final results, not for these tests"; D647: "reuse references that
# we already have if possible, keep runs as short as possible"): every arm and setting of WP_NOW, one seed, each at its
# setting's working-point horizon (the shortest that exists and the only one whose curves are read: KIT 1831 steps,
# kit_curves_hpo_arms.json / kit_curves_hpo_uugg.json / kit_curves_emis_matched.json; Z+ng Suprio's protocol <= 2e5
# steps with early stopping, zng_curves.json, the 12,500-step runs failing 7 of 8), existing runs reused where they are
# the cell (REUSED), the from-scratch control of every fine-tune at the same D_ft priced, L-GATr-slim at Suprio's protocol
# (a fixed recipe, not searched HPs) with its 8-trial search only if it fails the curve test
T.update({
    "kit_wp": (0.45, "FA-ccin2p3-3f44d631 0.45 h, -dfec7e79 0.46 h (step 38 hpo_emis_matched u ubar g / u ubar g g, 1e5, "
                     "1831 steps, KIT scoring included)"),
    "kit_ft_wp": (0.50, "est: kit_hpo_uug(g)_ft_heldoutqqg trials 0.29-0.55 h (1831-step KIT fine-tunes from a catalog parent, "
                        "registry)"),
    "tt_wp": (0.45, "est: as kit_wp (same 1831 steps and HPs; e+e- -> t tbar has one particle fewer than u ubar g)"),
    "loop_ft8500": (0.14, "FA-ccin2p3-6bb1ca05 0.14 h, -e7e95e15 0.12 h (fairnlo ladder, one-loop e+e- -> t tbar at D = 1e4, "
                          "8500 steps, the existing loop fine-tune protocol)"),
    "slim_p3": (7.35, "est: sp_p3 x 1.5 (L-GATr-slim ~1.5x LLoCa's FLOPs per step, docs/results.tex sec:arch, Table tab:arch)"),
    "slim_ft": (0.375, "est: ft_small x 1.5"),
})
REUSED = {
    "KIT u ubar g from scratch": ["A0 runs/kit_hpo_uug_plain/trial_1918 (own searched best, curve test passes)",
                                  "A1 runs/kit/kit_A_ee_uug_me2_n100000_t1831_hpo_emis_matched (FA-ccin2p3-3f44d631)",
                                  "A3 runs/kit/kit_A_ee_uug_me2_n100000_t1831_hpo_asym_cont"],
    "KIT u ubar g g from scratch": ["A0 runs/kit_hpo_uugg_plain/trial_0798 (own searched best, curve test passes)",
                                    "A1 runs/kit/kit_A_ee_uugg_me2_n100000_t1831_hpo_emis_matched (FA-ccin2p3-dfec7e79)",
                                    "A3 runs/kit/kit_A_ee_uugg_me2_n100000_t1831_hpo_asym_cont"],
    "Z+ng chain parent n<=1": ["A1 runs/kit/kit_A_uq_zg_me2_n500000_t200000_suprio_protocol (FA-ccin2p3-b988a809)"],
}
ONE = [
    ("KIT u ubar g from scratch (A0 A1 A2 A3 A4 L1 L3; 3 reused)", "seeds", 4, 1, "kit_wp"),
    ("KIT u ubar g g from scratch (3 reused)", "seeds", 4, 1, "kit_wp"),
    ("KIT data ladder 1e4, 1e6 (both processes, 7 arms)", "seeds", 7, 2 * 2, "kit_wp"),
    ("catalog cell, q qbar g held out (A0 A1 A3 A4 A5a A5b A6 L1 L3)", "seeds", 9, 1, "cat"),
    ("KIT fine-tuned from the catalog parents (2 processes, 1e5)", "ft", 9, 2, "kit_ft_wp"),
    ("catalog H5 one-loop fine-tunes (9 arms + A5c, D_ft 1e3, 1e4)", "ft", 10, 2, "ft_small"),
    ("catalog H5 from scratch at the same D_ft", "ft", 10, 2, "ft_small"),
    ("t tbar tree parent (A0 A1 A3 A4 L1 L3)", "seeds", 6, 1, "tt_wp"),
    ("t tbar one-loop fine-tunes (6 + A5c, A6; D_ft 1e3, 1e4)", "ft", 8, 2, "loop_ft8500"),
    ("t tbar one-loop from scratch at the same D_ft", "ft", 8, 2, "loop_ft8500"),
    ("Z+ng n<=3 parent (A0 A1 A2 A3 A4 A5a A6 L1 L3)", "seeds", 9, 1, "sp_p3"),
    ("Z+ng chain parent n<=2", "seeds", 9, 1, "sp_p2"),
    ("Z+ng chain parent n<=1 (A1 reused)", "seeds", 8, 1, "sp_p1"),
    ("Z+ng fine-tunes n<=k -> k+1, k=1,2,3 (D_ft 1e3, 1e4)", "ft", 9, 3 * 2, "ft_small"),
    ("Z+ng n=2,3,4 from scratch at the same D_ft", "ft", 9, 3 * 2, "ft_small"),
    ("L-GATr-slim Z+ng n<=3 parent, A0 and the winner", "seeds", 2, 1, "slim_p3"),
    ("L-GATr-slim n=4 fine-tunes and from scratch (D_ft 1e3, 1e4)", "ft", 2, 2 * 2, "slim_ft"),
]
# the signed one-loop revision (finding 2026-11-29T07:15: after D111, 324 of CC's 419 catalog_v4 one-loop pools hold
# c0 Born <= 0): every catalog run (the cell trains on 92 one-loop pools) and every H5 run takes training.sign_head
# (sign + magnitude, the only signed target model.input_asym_factor takes, D572); the catalog spread twins
# (FA-ccin2p3-87ea24d0/-321a3de2) trained on the shifted pools, so the H2/H2.5/H5 bars come from a new seed-44 twin
# of the catalog control A1 and its H5 fine-tunes; the KIT t tbar one-loop file (collaborators', positive, not rewritten)
SIGNED = ONE + [
    ("catalog control A1 seed-44 twin (the H2, H2.5, H5 bars on the signed pools)", "seeds", 1, 1, "cat"),
    ("its H5 one-loop fine-tunes (D_ft 1e3, 1e4)", "ft", 1, 2, "ft_small"),
]
ONE_COND = {"KIT (one process)": "kit_wp", "catalog cell": "cat", "t tbar tree": "tt_wp", "Z+ng n<=3": "sp_p3",
            "Z+ng n<=1": "sp_p1", "Z+ng n<=2": "sp_p2", "L-GATr-slim A0": "slim_p3"}

ROUNDS = {"search": 3, "seeds": 1, "ft": 1}


def table(rows, width):
    tot, by, stage = 0.0, {}, {}
    for name, st, arms, per, key in rows:
        n = arms * per
        h = n * T[key][0]
        tot += h
        by[name] = by.get(name, 0.0) + h
        s = stage.setdefault(st, [0, 0.0, 0.0])
        s[0] += n
        s[1] += h
        s[2] = max(s[2], T[key][0])
    wall = sum(max(ROUNDS[k] * v[2], v[1] / width) for k, v in stage.items())
    return tot, by, stage, wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=37, help="GPUs at once (site pick FA)")
    a = ap.parse_args()
    for label, rows in (("FULL design (2026-11-28T20:06)", FULL), ("WORKING-POINT design", WP),
                        ("WORKING-POINT, A2 on Z+ng and KIT", WP_NOW), ("SMALLER design", SMALL),
                        ("ONE-SEED design (D645, D647)", ONE), ("SIGNED one-loop revision", SIGNED)):
        tot, by, stage, wall = table(rows, a.width)
        print(f"== {label}: {sum(v[0] for v in stage.values())} runs, {tot:.0f} GPU-h, "
              f"~{wall:.0f} h of wall at {a.width} GPUs")
        for k, v in by.items():
            print(f"   {v:7.0f}  {k}")
    cond = [S * T[k][0] for k in COND.values()]
    lo, hi = min(cond), max(cond)
    print(f"== SMALLER, conditional searches: {lo:.0f}-{hi:.0f} GPU-h per arm-setting cell that loses at the "
          f"working point; all {N_CELLS} cells at most {N_CELLS * hi:.0f} GPU-h")
    per = {k: (S + SEEDS) * T[k][0] for k in WP_CELLS}
    print(f"== WORKING-POINT, conditional searches: {min(per.values()):.0f}-{max(per.values()):.0f} GPU-h per losing "
          f"cell (8 trials + 3 seeds); all {sum(WP_CELLS.values())} cells at most "
          f"{sum(n * per[k] for k, n in WP_CELLS.items()):.0f} GPU-h")
    tot, by, stage, wall = table(WP_NOW, a.width)
    n = sum(v[0] for v in stage.values())
    print(f"== WORKING-POINT disk: {n} runs x {DISK_GB[0]} GB = {n * DISK_GB[0]:.0f} GB kept, "
          f"{a.width * DISK_GB[0]:.1f} GB in flight ({DISK_GB[1]})")
    lay = {}
    for name, st, arms, per, key in WP_NOW:
        site, kind = next(v for k, v in SITE_OF.items() if name.startswith(k))
        kept, full, files = RUN_MB[kind if key == "cat" or kind != "cat" else "kit"]   # H5 fine-tunes: a plain run
        L = lay.setdefault(site, [0, 0.0, 0, 0.0])
        L[0] += arms * per; L[1] += arms * per * kept / 1e3; L[2] += arms * per * files; L[3] += arms * per * T[key][0]
    print("== WORKING-POINT layout (A2 on Z+ng and KIT): site, runs, GB kept, files, GPU-h")
    for site, (n, gb, files, gh) in lay.items():
        print(f"   {site:8s} {n:4d} runs  {gb:5.1f} GB kept  {files:6d} files  {gh:4.0f} GPU-h")
    print("== ONE-SEED, conditional 8-trial search per losing cell (the best trial is the cell's run): " +
          ", ".join(f"{k} {S * T[v][0]:.0f}" for k, v in ONE_COND.items()) + " GPU-h")
    print("== ONE-SEED, reused runs (no new GPU)")
    for k, v in REUSED.items():
        print(f"   {k}: " + "; ".join(v))
    print("== hours per run and their source")
    for k, (h, src) in T.items():
        print(f"   {k:9s} {h:.2f} h  {src}")


if __name__ == "__main__":
    main()
