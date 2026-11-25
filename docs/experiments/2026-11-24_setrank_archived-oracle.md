---
date: 2026-11-24
line: setrank
arm: archived-oracle
status: completed
topics: neural-ranker, dev-panels, metric-key, eval-protocol
result: "top-64 expected MRR@25 fusion / reader oracle / structural oracle: np500 .6366/.7803/.8342 (n=500), H1 .2351/.4693/.6023 (n=154), clean-z .7142/.7871/.7961 (n=688), W1 boardw .4285/.6229/.7138 (n=2,750); np500 fixed structural fusion .6445 and lossless q fusion .6458; archival diagnostic"
code: scripts/setrank/audit.py
scratch: data/tmp/setrank_20261124/
---

## 2026-11-24 · Frozen reader and set arbitration

For each query, take the best observed RR@25 over frozen reader scores and one
equal-support normalized fusion. Measure this ceiling over the original panels
and after label-blind top-64 nomination, with expected ties and one slot per
`casmi.chem.metric_key`. Compare to an expanded oracle that can also choose
nearest neighbor, mean Tanimoto, exact scaffold share, top-five consensus
similarity, or a fixed +.25 standardized consensus on the same candidates.
No scores are fitted, and missed queries count as zero.

- np500 uses the 303,162 same-formula rows from the guarded simdata replay.
  It tests `z(kin2) + .5*z(s1p_xe)` and a fixed +.5 standardized lossless PMI.
  Archived forward-v2 appears as an exposed reference only. The matched simdata
  forward readers use a guarded split.
- H1 uses the keyed v7-fix shortlist and all 154 queries. Its five-reader
  control uses the served writer PMI. Lossless q/PMI joins on acquisition
  identity and physical drawing and is only available on the Astra subset.
- Clean-z uses the 688 frozen K1 queries, with same-formula truth-injected
  buckets. The F0 archive includes five warm-up draws of four adjacent
  molecules. It provides conditional diagnostic headroom. The guarded
  simdata clean-z output has truth-only fidelity reads.
- Noprov W1 uses the archived 1,371,319-row shortlist and 2,750-query roster.
  The raw and +2q GBDT are controls. The legacy spectral exports inherit
  reader exposure and the shortlist inherits stage-1 selection. Lossless
  has a conditional-q export for this roster, without a matched PMI export.

Predictions. Reader choice adds at least .08 MRR@25 over the fixed fusion on
np500 and .10 on H1 before truncation. Top-64 retains at least .93 of np500
truths and .65 of H1 truths. Structural-only choices add .01–.05 to the
top-64 reader oracle. Clean-z's archived F and PMI differ enough to leave
at least .04 conditional oracle headroom. W1 gains differ between member
and nonmember queries.

Compute. 0 GPU-s. The minimum is one projection of each bound score archive,
one group reduction per arm and up to about 14M unique shortlisted pairs
(32 packed words per Tanimoto). The structural cache sees at most 261,888
slots and receives distinct drawings only. Minimum transient anonymous memory
is about 300 MiB for the largest projected working tables, with the stored
fingerprints memory-mapped. Expect about 0.10–0.30 CPU-h including cache
misses and up to 3.5 GiB peak anon, under cpujob with four CPUs and 6 GiB cap.

Prior reads. The 2026-11-21 set ranker memorized its dev training lists.
The 2026-11-24 scorer anatomy measured .6366 on np500 and blocker-level
complementarity; here the oracle has to select one complete candidate ranking.
The 2026-11-24 H1 report measured .2245 on the unweighted reader sum with
raw ik14 on the original shortlist. The 2026-11-24 simdata forward read
marks archival np500 forward as exposed. The 2026-11-23 writer lossless
read measured multiple panel-specific populations, including a wider clean-z
pool than the frozen 688. These are diagnostic archives, with mixed checkpoint
and proposal exposure.

### 2026-11-24 · Replay correction registered before the second read

The first job, 24890, found expected RR above .77 from query-wise reader
arbitration on np500. W1's joined legacy q-prior had zero finite matches,
so the initial five-channel definition read four channels. Its +2q also
used a different q export and six drawing labels disagreed with the frozen
truth key. The correction uses the row-bound native c2 q and partial PMI
from `readout/cands_base.parquet`, keeps the prior-free four-reader sum,
evaluates partial PMI separately, and relabels W1 by exact key. It adds
obscurity-weighted boardw, +.5 conditional lossless q on np500, and full
clean-z scope using the bucket's unique catalogue representatives with
sparse exact keys for possible collisions.

Prediction. These changes move the W1 spectral sum under .005, and the exact
+2q replay changes its apparent gain by up to .02. The clean-z full reader
oracle remains at least .04 above the better fixed reader. Lossless q at
+.5 does not add .02 to the np500 fusion.

Minimum work is another sequential score projection and reduction plus the
same pair comparisons. Most cache entries are warm. Expect below 0.06 CPU-h,
0 GPU-s and at most 3 GiB anon, under cpujob with four CPUs and 5 GiB cap.

### 2026-11-24 · Read

Expected-tie, metric-key MRR@25. The same top-64 candidates feed every
top-64 score in a row. Recall is relative to the original query denominator.

| Panel | n | Full fusion | Full reader oracle | Top-64 recall | Top-64 fusion | Top-64 reader oracle | Top-64 with structure oracle |
|---|---:|---:|---:|---:|---:|---:|---:|
| np500 | 500 | .6366 | .7710 | .9600 | .6366 | .7803 | .8342 |
| H1 | 154 | .2351 | .4364 | .7987 | .2351 | .4693 | .6023 |
| clean-z | 688 | .7142 | .7882 | .9201 | .7142 | .7871 | .7961 |
| clean-z z_np | 171 | .5348 | .6326 | .9006 | .5348 | .6313 | .6482 |
| clean-z z_other | 517 | .7736 | .8397 | .9265 | .7736 | .8387 | .8451 |
| W1 boardw | 2,750 | .4285 | .6231 | .8465 | .4285 | .6229 | .7138 |
| W1 np nonmember | 97 | .4913 | .6873 | .9072 | .4913 | .6781 | .7467 |
| W1 pub nonmember | 603 | .3920 | .5133 | .6750 | .3920 | .5223 | .5552 |

Same-formula nomination on the correct formula is a conditional analysis
over all original queries. On H1 it gives .8117 exact-key recall, .2473
fusion, .4746 reader oracle and .6140 with structure. On W1, corresponding
boardw values are .8532, .4607, .6284 and .7216. The wrong-formula and
absent rows are zeros in these summaries.

- np500 fixed +.5 lossless PMI gives .6345 on the full list. Fixed +.5
  lossless q gives .6458 at top 64. Adding .25 standardized top-five
  structural consensus to the original fusion gives .6445. These
  fixed contrasts leave most oracle headroom unclaimed.
- H1 has 50,499 finite lossless-score drawing matches across 105 of 154
  acquisitions. These partial scores are reported outside the oracle.
  The .2351 full control uses current keyed expected ties and missing
  channel handling. The earlier .2245 used raw ik14.
- Mean neighbor Tanimoto alone gives .3292 on H1 top 64 and .3488 when
  conditioning on the truth formula. The v7-fix shortlist already
  inherits provenance and edits seeded from incumbent ranks. Its
  clustering may therefore encode seed selection. For comparison,
  mean Tanimoto gives .1834 on np500's DB-only top 64.
- Exact W1 boardw is .5024 for the raw archived GBDT and .6238 after
  native +2q on the full shortlist. The partial legacy PMI has 975,739
  finite matched rows and remains outside the reader oracle. The
  incumbent q and early proposal path carry their original exposure.
- Clean-z measures discrimination after injecting the withheld truth in
  each bucket. The archived F checkpoint had warm-up reads on adjacent chemistry.
  The grouped full-bucket oracle uses the isomer representatives and
  sparse exact keys for potential collisions. No full candidate-level
  series-clean reader set was available across this panel.

The label-informed oracle measures complementary rankings on fixed
support. It cannot tell which reader to trust on a new query. The large
H1 geometry number and the small np500 fixed-consensus gain make an
independent, label-blind shortlist and a row control necessary to
attribute a learned lift to structural attention.

Accounting. Job 24890 produced the cold four-panel read. It spent
about 34 s filling missing clean-z keys and peaked at 1.7 GiB anon.
The corrected warm read in job 24917 used 81.5 CPU-s across np500,
clean-z and W1, 1.52 GiB sampled peak anon and 4.75 GiB peak cgroup
memory including mapped archive pages. Its W1 read spent 69.9 CPU-s.
The mlq receipt flagged memory-high reclaim on mapped archive pages.
Both jobs used 0 GPU-s.

Receipts. [Cold read, H1](../../data/tmp/setrank_20261124/oracle.json)
and [corrected np500, clean-z and W1](../../data/tmp/setrank_20261124/corrected-oracle.json).
