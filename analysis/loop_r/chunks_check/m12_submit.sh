#!/bin/bash
# loop_r step 12 batch submission (design passed 2026-12-05, revision 1). usage: m12_submit.sh <site_kit> <site_f64>
# EXTRA: extra site submit flags (e.g. "--no-sync --allow-stale" when the site checkout cannot be synced)
SK=$1; SF=$2; HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); cd "$(git -C "$HERE" rev-parse --show-toplevel)"; source "$HERE/sync_once.sh"; sync_once $SK $SF
B="training.lr=0.0461 data.target_over_born=true data.diagram_skip_loop_lines=false"
K="data.target_loop_factor=true"
sub() { site submit $SK FA scripts/job_kit.sh $EXTRA --item loop_r --est-gpu-hours 0.25 --disk-gb 0.05 --hdr=--time=01:00:00 --env KIT_PARENT=defaults --env KIT_SELECT=config --note "loop_r step 12 $1" -- "${@:2}"; }
for a in vb vbk; do ex=; [ $a = vbk ] && ex=$K
  for s in 43 44; do sub "S0 $a s$s" kit_ee_tt__virt_finite 100000 1831 A $B $ex training.allow_tf32=false tag=final_slim_$a seed=$s; done
  for s in 42 43 44; do
    sub "S1 $a s$s" kit_ee_tt__virt_finite 100000 1831 A $B $ex training.dtype=float32 training.allow_tf32=false tag=m12f32_$a seed=$s
    sub "S1b $a s$s" kit_ee_tt__virt_finite 100000 1831 A $B $ex training.dtype=float32 training.allow_tf32=false training.batchsize=1638 tag=m12f32b_$a seed=$s
    sub "S2 $a s$s" kit_ee_tt__virt_finite 10000 1831 A $B $ex training.dtype=float32 training.allow_tf32=false training.batchsize=1638 tag=m12f32_$a seed=$s
    sub "S3 $a s$s" kit_ee_tt__virt_finite 10000 1831 A $B $ex training.dtype=float32 training.allow_tf32=false training.batchsize=1638 training.sign_head=true data.coupling_scalars=true data.internal_mass_scalars=true data.offshell_per_event=true tag=m12f32in_$a seed=$s
  done
done
for f in analysis/loop_r/chunks/lr_m2d_*.txt; do
  site submit $SF FA scripts/job_seed_batch.sh $EXTRA --item loop_r --est-gpu-hours 0.7 --disk-gb 0.01 --hdr=--time=02:00:00 --note "loop_r step 12 float64 $(basename $f .txt)" -- $f
done
