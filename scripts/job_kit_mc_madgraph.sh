#!/bin/bash
#SBATCH --job-name=kit_mcmg
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
# kit_benchmark: Bakar's slide-11 MC test with MadGraph (tools/kit_mc_madgraph.py), CPU only: MadEvent events of one
# process at the KIT settings, their exact |M|^2 (checked against KIT's), the surrogate on them, the metrics.
#     site submit <site> FA scripts/job_kit_mc_madgraph.sh --item kit_benchmark -- <ee_uug|ee_uugg> <dir> <N> <run_dir> [<run_dir> ...]   # env KIT_MC_YCUT
#     ... -- mlp <dir> [<dir> ...]   # Bakar's reference MLP, seeds 0-2, on each dir's sample, then each dir's metrics
#     ... -- tt <run_dir>        # the one-loop virtual: the threshold scan's integrated-correction bias (kit_threshold_scan)
#     ... -- tt_bulk <run_dir>   # the same over KIT's whole tt bulk window 353-1739 GeV (kit_threshold_scan --window bulk)
#     ... -- surr <ee_uug|ee_uugg> <dir> <N> <run_dir>   # slide 11 as written: MadEvent on the surrogate's |M_hat|^2
#     ... -- pred <proc> <out name> <dir>[,<dir> ...] <run_dir> [...]   # more runs on samples already made, then each dir's metrics
#     ... -- surr_part <proc> <parts_dir> <N> <run_dir> <seed>  --hdr=--array=0-K   # split over seeds (--env KIT_MC_VEC=0)
#     ... -- surr_combine <proc> <dir> <run_dir> --expect K+1 '<parts_dir>/<proc>_s*'   # pooled, then predict, metrics
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
export KIT_THREADS=1     # every surrogate read at 1 thread: the package's predictor and the served MadEvent integrand
if [ "$1" = tt ]; then
    D=runs/kit/threshold_scan
    python tools/kit_threshold_scan.py predict --dir "$D" "$2" && \
    python tools/kit_threshold_scan.py collect --dir "$D" --out "$D/kit_threshold_scan_mcmg.json" && echo "RUN_DONE"; exit
fi
if [ "$1" = tt_bulk ]; then
    D=runs/kit/tt_bulk_window
    python tools/kit_threshold_scan.py build --window bulk --dir "$D" && \
    python tools/kit_threshold_scan.py predict --dir "$D" "$2" && \
    python tools/kit_threshold_scan.py collect --dir "$D" --out "$D/kit_tt_bulk_window.json" && echo "RUN_DONE"; exit
fi
if [ "$1" = pred ]; then
    P="$2"; NAME="$3"; DS="${4//,/ }"; shift 4
    for RUN in "$@"; do [ -f "$RUN/config.yaml" ] || { echo "MISSING $RUN/config.yaml: the run is not on this site"; exit 2; }; done
    for D in $DS; do
        for RUN in "$@"; do python tools/kit_mc_madgraph.py predict "$P" --dir "$D" "$RUN" || exit 1; done
        python tools/kit_mc_madgraph.py metrics --dir "$D" --out "$D/$NAME.json" || exit 1
    done
    echo "RUN_DONE"; exit
fi
if [ "$1" = surr_part ]; then     # one seed's share of a split surrogate run (one-event calls at the default card)
    # a job array (--hdr=--array=0-K): part i has seed <seed> + i and its own dir <dir>/<proc>_s<seed>
    S=$(( $6 + ${SLURM_ARRAY_TASK_ID:-0} ))
    python tools/kit_mc_madgraph.py gen "$2" --dir "$3/$2_s$S" --n "$4" --surrogate "$5" --seed "$S" && echo "RUN_DONE"; exit
fi
if [ "$1" = surr_combine ]; then  # the parts as one sample in <dir> (the exact run's), then slide 11's readout
    P="$2"; D="$3"; RUN="$4"; shift 4
    python tools/kit_mc_madgraph.py combine "$P" --dir "$D" "$@" && \
    python tools/kit_mc_madgraph.py predict "$P" --dir "$D" "$RUN" --surr && \
    python tools/kit_mc_madgraph.py predict "$P" --dir "$D" "$RUN" && \
    python tools/kit_mc_madgraph.py metrics --dir "$D" --out "$D/kit_mc_madgraph_${P}_surr.json" && echo "RUN_DONE"; exit
fi
if [ "$1" = surr ]; then
    P="$2"; D="$3"; N="$4"; RUN="$5"
    python tools/kit_mc_madgraph.py gen "$P" --dir "$D" --n "$N" --surrogate "$RUN" && \
    python tools/kit_mc_madgraph.py predict "$P" --dir "$D" "$RUN" --surr && \
    python tools/kit_mc_madgraph.py predict "$P" --dir "$D" "$RUN" && \
    python tools/kit_mc_madgraph.py metrics --dir "$D" --out "$D/kit_mc_madgraph_${P}_surr.json" && echo "RUN_DONE"; exit
fi
if [ "$1" = mlp ]; then           # step 27: Bakar's reference MLP (log invariants, seeds 0-2) trained once, predicted on
    shift                          # every given sample dir's events, then each dir's metrics (every model in it)
    set -o pipefail                # a python failure after its MLP_MC lines (evaluate) stops the job
    for S in 0 1 2; do
        python tools/kit_mlp_ladder.py ee_uugg me2 --arm mlp --seed "$S" --runs runs/kit/mc_ycut_mlp \
            --also-h5 $(for D in "$@"; do echo "$D/ee_uugg.h5"; done) | grep -E "MLP_(DONE|MC)" || exit 1
    done
    for D in "$@"; do python tools/kit_mc_madgraph.py metrics --dir "$D" --out "$D/kit_mc_madgraph_ee_uugg.json" || exit 1; done
    echo "RUN_DONE"; exit
fi
# KIT_MC_YCUT (default 0.01, the bulk): the cut on every singular pair; every run after <N> is predicted (step 27)
P="$1"; D="$2"; N="$3"; shift 3
# every model is readable before the sample is made (2026-12-07: a run dir moved off CC, no config.yaml, failed after gen)
for RUN in "$@"; do [ -f "$RUN/config.yaml" ] || { echo "MISSING $RUN/config.yaml: the run is not on this site"; exit 2; }; done
python tools/kit_mc_madgraph.py gen "$P" --dir "$D" --n "$N" --ycut "${KIT_MC_YCUT:-0.01}" && \
for RUN in "$@"; do python tools/kit_mc_madgraph.py predict "$P" --dir "$D" "$RUN" || exit 1; done && \
python tools/kit_mc_madgraph.py metrics --dir "$D" --out "$D/kit_mc_madgraph_${P}.json" && echo "RUN_DONE"
