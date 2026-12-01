"""The median |ln(|M|^2_pred/|M|^2_true)| (D613/D614/D636) of the dedicated optimizer and scheduler pairs on their PP4
and EE4 reads, from the per-probe predictions their own zero-shot reads saved on CC (tools/zero_shot_parent.py
--save-dir), scored by analysis/preproc_settle/score.py zs (per probe, median over a class's probes, median over
classes) -> analysis/preproc_settle/data/score_zs_hp_defaults_pairs.json, read by summary_figs.pairs.
    python analysis/hp_defaults/score_pairs.py   (a CPU job on CC: the first call submits, the same call reads)
"""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "analysis", "preproc_settle")]
import score
import yaml

S = yaml.safe_load(open(os.path.join(ROOT, "sites", "sites.yaml")))["ccin2p3"]["scratch"] + "/"   # CC's $SCRATCH
ARMS = {   # arm: its run's prediction folder (the run's own PRED of scripts/job_catalog_v3_short.sh)
    "Muon_68224": S + "zz_v4_long_best_cov_v4_long_hpo8_cc_68224_trial_1262",     # FA-ccin2p3-1a46f3e0
    "AdamW_68224": S + "zz_v4_long_v4_het_default25_w8_x16_hp1262_adamw",        # FA-ccin2p3-f08e90e8
    "WSD": S + "zz_v4_short_v4_het_default25_wsd",                               # FA-ccin2p3-388dcd45
    "cosine": S + "zz_v4_short_v4_het_default25",                                # FA-ccin2p3-9538e607
}

if __name__ == "__main__":
    score.AXES = ("PP4", "EE4")
    score.zs("hp_defaults_pairs", [f"{k}={v}" for k, v in ARMS.items()])
