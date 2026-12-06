#!/bin/bash
#SBATCH --job-name=mmap_prebuild
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=mmap_prebuild_%j.out
#SBATCH --error=mmap_prebuild_%j.out
#
# Builds the shared memmap cache (data_mmap.py, format 3) of a run's pools on CPU, so the GPU jobs only open it
# (a GPU run without its cache refuses). Arguments: the run's own Hydra overrides, as its job passes them to run.py;
# a cache built for larger caps serves every run with smaller ones, and no seed or statistic enters it, so one
# prebuild serves every seed and arm on the same recipe. Idempotent: a cache already built is left as it is.
# Sizing: the build reads every pool in chunks of data_mmap.BUILD_CHUNK events (about 0.5 GB of host memory at
# 10 particles), so 16G (the site's template, or --hdr=--mem=16G; never in the header: Jean Zay refuses --mem) covers it with the experiment's own setup; the wall time is not yet measured on format 3
# (format 2's build, which also permuted every array, took about 20 min for the 23 GB whole-set cache, dirlock.py):
# set --hdr=--time= at submission from the cache's size, and record the first build's time.
#   sbatch scripts/job_mmap_prebuild.sh data.processes_file=recipes/catalog_v4_train.yaml data.train_subsample=100000 ...
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
# --config-path <a finished run's dir> brings that run's run_dir and warm_start_idx: without the two nulls the prebuild
# "warm-starts" the run and rewrites its config.yaml (2026-11-06: FA-ccin2p3-5e02275b wrote memmap_prebuild=true and
# num_workers=0 into v4_het_default25_w16_grow_k533/config.yaml, and every trial of the growth sweep built on it only
# opened the cache and exited). With them it always gets a fresh runs/zz_mmap_prebuild/prebuild_<job> dir; on HTCondor
# there is no SLURM_JOB_ID and the PID repeats (2026-11-23: FA-lxplus-c2768355 and -a549a64e both hit prebuild_83).
# site submit passes no job arguments: the overrides may come as PREBUILD_ARGS (site submit --env), split on spaces
# with globbing off (an override like data.internal_mass_pdgs=[23,6,25,24] is a glob pattern)
if [ $# -eq 0 ] && [ -n "${PREBUILD_ARGS:-}" ]; then set -f; set -- $PREBUILD_ARGS; set +f; fi
PYTHONPATH=. python run.py "$@" ++data.memmap=true ++data.memmap_prebuild=true ++warm_start_idx=null ++run_dir=null \
    exp_name=zz_mmap_prebuild run_name="prebuild_${SLURM_JOB_ID:-$(date +%s)_$RANDOM}" training.num_workers=0; rc=$?
[ "$rc" = 0 ] && echo "RUN_DONE"   # the end marker the supervisor reads (site projects.toml end_markers)
exit $rc
