#!/usr/bin/env bash
# W1's Stage 2 refit with e180 in the training pools (fix 1, docs/history/lb-forensics-2026-11-09.md).
# Same inputs, shortlist (W1's guided Stage-1 OOF table), folds, hard negatives and rounds as W1's production fit
# (data/tmp/v10_g/fit.sh); only the training pools, the NP clearing share, the env prior and the factorization change.
# The fit's peak memory (scripts/peakmem.py) is appended to $O/peakmem.jsonl.
# One invocation fits all five folds (about 80 s per two folds on 20 threads) and writes the OOF table.
#   s2.sh ARM NON_NP_SHARE ENV(0|1) FACTORIZE(0|1) [POOL=W ...]   (training pools; default np=1 pub=1 e180=1)
# With FACTORIZE=1, SHARED="feature ..." enters those features in both blocks and SHAPE=both|spectral|none places the
# query-shape features (casmi.rank --factor-shared / --factor-shape).
set -euo pipefail
ARM=$1 NNS=$2 ENV=$3 FAC=$4; shift 4
POOLS=("$@"); [ ${#POOLS[@]} -gt 0 ] || POOLS=(np=1 pub=1 e180=1)
M=/home/marvin/Documents/repositories/casmi; E=$M/data/eval_v2g; S=$E/scores; O=$M/data/tmp/e180fix_20261109
SCORES=("$S/inv_v3_frag.parquet" "$M/data/eval_v2/scores/library_k.parquet" "$S/analogs_k.parquet"
        "$S/fwd_v2_pk.parquet" "$S/fwd_v2_readout.parquet")
[ "$ENV" = 1 ] && SCORES+=("$S/envprior.parquet")
EXTRA=()
[ "$FAC" = 1 ] && EXTRA+=(--factorize --factor-shape "${SHAPE:-both}")
[ "$FAC" = 1 ] && [ -n "${SHARED:-}" ] && EXTRA+=(--factor-shared $SHARED)
cd "$M"
export POLARS_MAX_THREADS=20 CUDA_VISIBLE_DEVICES=
exec "$M/.venv/bin/python" "$M/scripts/peakmem.py" --record "$O/peakmem.jsonl" --label "s2_$ARM" --timeline "$O/logs/$ARM.mem" -- "$M/.venv/bin/python" -m casmi.rank --pool "$E/pool.parquet" --train-pools "${POOLS[@]}" --non-np-share "$NNS" \
  --hard-neg 500 --hard-by joint_mean --rerank "$E/ranked_v3_frag_hn_nosid.parquet" --scores "${SCORES[@]}" \
  --out "$O/ranked_$ARM.parquet" --model-out "$O/models/ranker_$ARM" --no-report "${EXTRA[@]}"
