#!/bin/bash
#SBATCH --job-name=dsparent
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --gres=gpu:1
# pretrain_data_saving: a parent of the stage-2 fine-tunes (D393): every pool of
# recipes/catalog_v4_datasaving_parent_<which>.yaml on its first 1e4 train events, 5 epochs at the parent's batch
# 16384, cosine at HPO rule 2's lr centre 1e-2 (T/3000)^-0.55 (see lr=<value> below):
#   heldout  1411 pools (recipes/gen_datasaving_parent.py, D400): the r4 parents' 1133 plus catalog_v4's 278
#            physical-mass top classes (the e+e- > t t~ family and e+e- > u u~'s class out; the LO fine-tunes' parent):
#            T = ceil(5 x 1411e4 / 16384) = 4307, lr 1e-2 (T/3000)^-0.55 = 8.196e-3
#   treesin  1413 pools, the held-out recipe plus e+e- > u u~ and t t~ LO (the one-loop fine-tunes' parent: "the one
#            loops with the tree levels in the pretraining"): T = 4313, lr 8.190e-3
#   heldoutthr  1414 pools, the held-out recipe plus kit_benchmark's three threshold top pairs (v4_{gg,ddx,bbx}_ttx__thr,
#            beta log-uniform on [1e-5, 0.6], D405/D406): r5's T = 4307 and lr 8.196e-3 kept, so only the pools differ
#   heldoutbbzz  1132 pools, the r4 held-out recipe (1133 pools, no physical-mass tops) minus the f f~ > Z Z class: the
#            parent of b b~ > Z Z LO's fine-tunes (D413, D417); r4's T = 3458 and lr 9.248e-3 kept, so only the pools differ
#   finale  zng_uq_benchmark (D487): the ladder + star-arm pretraining's 28 processes (recipes/transfer_finale.yaml, the
#            finale's pools, every train event: no subsample) retrained in the current setup; the finale's 64000 steps,
#            validation on the whole val pools as the old finale (data.eval_subsample=10000; 1262 caps it at 200);
#            lr 3.78e-3 = trial 1262's 3.649e-3 at its 68224 steps moved along its law 7.82114e-3 (T/17056)^-0.55;
#            WSD (cooldown 1/8, D423) and the D392 input flags set here. Its limit is not this header's 3 h: submit with
#            --hdr=--time=<the smoke's measured s/step x 64000 x 1.3 + 1 h>
#            The soft rescale acts only below x0 = 0.009, neutrinos exempt (D561, selective_rescale): every finale pool's
#            momenta below 0.009 are u d~ > e nu g neutrinos (analysis/selective_rescale/data/support_minima.json), and the
#            Z+4g train pool its fine-tunes train on starts at 0.00923, so training is that of no rescale and the rescale acts
#            only on softer, untrained momenta; runs before 2026-11-25 had it everywhere.
# D506: every case adds the W (24) to trial 1262's internal_mass_pdgs [23,6,25].
# Base config:
# trial 1262 of cov_v4_long_hpo8_cc_68224 (model, HPs, HETEROSC + sigma stage); in memory (data.memmap=false: the
# 1e4-per-pool train split is ~1.41e7 events, 10 GB host memory at 1.13e7 in r4, and no memmap cache exists for this recipe).
#   heldoutthrloop  heldoutthr plus kit_benchmark 11c's four one-loop top-pair pools (g g, d d~ > t t~ [virt=QCD], beta
#            log-uniform on [1e-5, 0.6] and sqrt(s) log-uniform to 50 TeV): r5's T and lr kept, so only the pools differ
#     site submit <site|auto> FA scripts/job_datasaving_parent.sh -- <heldout|heldoutbbzz|heldoutthr|heldoutthrloop|treesin> [key=value ...] [tag=<name>]
# The input flags of D392 (kit_benchmark's arms with a gain) go as arguments with ++ (trial 1262's config predates
# the keys, so a plain override fails "not in struct"), e.g. ++model.input_soft_eps=1e-8
# ++model.input_pair_logs=6 (6 = the recipe's largest multiplicity, catalog_v4 goes to 2->4, wrappers.py asserts it
# at 6; beams first in every pool; the two LO targets add 4-particle pools). Run dir
# runs/data_saving/dsave_parent_<which>[_<tag>]. lr=<value> replaces the default lr, HPO rule 2's centre 1e-2 (T/3000)^-0.55
# (at the law 7.82114e-3 (T/17056)^-0.55, 1.88e-2, both r3 parents diverged near step 900-1000, 2026-11-11). iters=<n>
# replaces T (a smoke run, D395). recipe=<path under the checkout> replaces the case's recipe (finetune_mechanism's
# dilution parent: recipes/transfer_finale_gluon.yaml). flags=off sets the finale's two input settings off (input_soft_eps 0, input_pair_logs 0).
# (the finale case sets 7: its parent is fine-tuned on q qbar -> Z+4g, 2->5; pairs past an event's multiplicity are zero)
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
WHICH="$1"; shift
SUB=10000; FIX=()
case "$WHICH" in finale) T=64000; LR=3.78e-3; SUB=null
    FIX=(training.scheduler=WSD ++training.wsd_cooldown_frac=0.125 ++model.input_soft_eps=1e-8 ++model.input_soft_x0=0.009 ++model.input_soft_skip_neutrinos=true ++model.input_pair_logs=7 data.eval_subsample=10000) ;; heldoutbbzz) T=3458; LR=9.248e-3 ;; heldout|heldoutthr|heldoutthrloop) T=4307; LR=8.196e-3 ;; treesin) T=4313; LR=8.190e-3 ;; *) echo "finale, heldout, heldoutbbzz, heldoutthr, heldoutthrloop or treesin"; exit 2 ;; esac
PARENT="runs/catalog_v4_long/best_cov_v4_long_hpo8_cc_68224_trial_1262"
RECIPE="$PROJECT_DIR/recipes/catalog_v4_datasaving_parent_${WHICH}.yaml"
[ "$WHICH" = finale ] && RECIPE="$PROJECT_DIR/recipes/transfer_finale.yaml"
TAG=; ARGS=(); for x in "$@"; do case "$x" in tag=*) TAG="_${x#tag=}";; lr=*) LR="${x#lr=}";; flags=off) FIX=("${FIX[@]/#++model.input_soft_eps=*/++model.input_soft_eps=0.0}"); FIX=("${FIX[@]/#++model.input_pair_logs=*/++model.input_pair_logs=0}");; iters=*) T="${x#iters=}";; base=defaults) DEF=1;; recipe=*) RECIPE="$PROJECT_DIR/${x#recipe=}";; *) ARGS+=("$x");; esac; done
# flags=off and recipe= change the parent: refuse to write them into the default (costly) run dir
case " $* " in *" flags=off "*|*" recipe="*) [ -n "$TAG" ] || { echo "flags=off and recipe= need tag=<name>"; exit 2; };; esac
CFGP="$PROJECT_DIR/$PARENT"; CFGN=config; PDGS=('data.internal_mass_pdgs=[23,6,25,24]')
if [ -n "$DEF" ]; then
    # base=defaults (kit_benchmark step 28, D786's final setup): config/ composed at run time instead of trial 1262's
    # config; only the case's pools, steps, lr and validation size are set, none of its WSD or input flags
    [ -n "$TAG" ] || { echo "base=defaults needs tag=<name>"; exit 2; }
    CFGP="$PROJECT_DIR/config"; CFGN=amplitudes; PDGS=(data.source=recipes)   # config/ reads data/ unless told
    KEEP=(); for x in "${FIX[@]}"; do [[ "$x" == data.eval_subsample=* ]] && KEEP+=("$x"); done; FIX=("${KEEP[@]}")
fi
[ -e "$RECIPE" ] && [ -e "$CFGP/$CFGN.yaml" ] || { echo "no $RECIPE or $CFGP/$CFGN.yaml"; exit 2; }
OUT="$PROJECT_DIR/runs/data_saving/dsave_parent_${WHICH}${TAG}"
# WSD: also save the pre-cooldown model (with its optimizer state) at T x (1 - wsd_cooldown_frac), for snapshot restarts
if [[ " ${FIX[*]} ${ARGS[*]} " == *" training.scheduler=WSD "* ]]; then
    FRAC=0.125; for x in "${FIX[@]}" "${ARGS[@]}"; do case "$x" in *training.wsd_cooldown_frac=*) FRAC="${x##*=}";; esac; done
    SNAP=$(python -c "from misc import wsd_cooldown_start as w; print(w($T, $FRAC))") || exit 2
    ARGS+=("++training.save_model_at_steps=[$SNAP]")   # ++: trial 1262's config predates the key
fi
echo "DATASAVING_PARENT recipe=$RECIPE base=$CFGP args: ${ARGS[*]}"
python run.py --config-path "$CFGP" --config-name "$CFGN" run_dir="$OUT" run_name=null \
    data.processes_file="$RECIPE" data.train_subsample="$SUB" data.memmap=false fine_tune.pretrained_path=null \
    warm_start_idx=null training.iterations="$T" training.lr="$LR" training.is_dyhpo_run=false \
    "${PDGS[@]}" "${FIX[@]}" "${ARGS[@]}"
RC=$?
echo "DATASAVING_PARENT_DONE rc=$RC $OUT"
[ "$RC" -eq 0 ] && echo "RUN_DONE $OUT"
exit $RC
