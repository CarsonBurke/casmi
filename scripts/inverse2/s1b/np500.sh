#!/usr/bin/env bash
# The lead's spectrum-information gate (omnirow 43770992): an inverse checkpoint over omnirow's np500 pools, right
# spectra and the permuted control, exactly as data/tmp/verifier_20261122/score_inv.sh scored f844f216 (casmi.inverse.score,
# the same rows, queries and store), into its own directory. That directory links every other np500 file, so omnirow's
# `verifier_info.py read --dir` reads it unchanged. Runs inside a snapshot (cwd), whose src is on PYTHONPATH.
# usage: np500.sh NAME CKPT        (GPU; f844f216's two passes took 306 s, 5.4 GiB anon)
set -euo pipefail
R=/home/marvin/Documents/repositories/casmi
S=$R/data/tmp/verifier_20261122/np500
D=$R/data/tmp/inverse2_20261121/s1b/np500/$1
mkdir -p $D
for f in $S/*; do b=$(basename $f); case $b in inverse*.parquet|info*) ;; *) [ -e $D/$b ] || ln -s $f $D/$b;; esac; done
for v in "" _perm; do
  [ -f $D/inverse$v.parquet ] && continue
  python -m casmi.inverse.score --ckpt $2 --candidates $D/rows.parquet --queries $D/queries$v.parquet \
    --spectra $R/data/bench/np-series/input-v1/input/spectra_store --out $D/inverse$v.parquet --threaded-prefetch
done
