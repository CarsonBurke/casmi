#!/bin/bash
# Posterior LB judge (data/tmp/v12/judge.sh recipe, main venv) on A3 / P6full / P6rf vs W1bag.
# Usage: judge.sh OUT [extra --lb entries, e.g. P6full=0.408]
set -euo pipefail
cd /home/marvin/Documents/repositories/casmi
export POLARS_MAX_THREADS=8 CUDA_VISIBLE_DEVICES=
OUT=$1; shift
D=data/tmp/lb_diag_20261108
uv run python -m casmi.studies.lb_calibration --rr data/eval_v2/studies/query_rr.parquet \
  --extra data/eval_v2/studies/e7_clr.parquet data/eval_v2/studies/v2base_clr.parquet data/tmp/v10_eval/query_rr_npv.parquet \
    data/tmp/v10_redteam/probe_rr.parquet $D/judge_arms.parquet \
  --lb prior=0.119 np_prior=0.169 np_last=0.01 e7=0.325 v2base=0.318 k_np22=0.346 e7fix_k=0.351 joint_x2_hn=0.38 \
    v3_frag_s2=0.466 v3_jepa_s2=0.45 s2_readout=0.458 npv_s2=0.442 pnov=0.074 g_bag8=0.484 "$@" \
  --predict W1bag A3 P6full P6rf --reference W1bag --boot 2000 --json $OUT.json > $OUT.log
