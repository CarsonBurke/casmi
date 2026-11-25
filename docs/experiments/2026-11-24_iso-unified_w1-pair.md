---
date: 2026-11-24
line: iso-unified
arm: w1-pair
status: completed
topics: shortlist, retrieval-recall, eval-protocol, speed, compute-infra
result: "Shared frozen four/five K128 evidence covers 351,632 rows and 864,784 cached instances per arm. Reach 2,107/2,119. Reflink extension writes 1.117 GB new graph bytes, zero recount."
code: scripts/iso_unified/w1_pair.py, scripts/iso_unified/pack_w1.py, scripts/iso_unified/evaluate.py
scratch: data/tmp/iso_unified_20261124/w1-pair/
---

## 2026-11-24 · Four and five readers on one counted W1 graph store

The [W1 recovery audit](2026-11-24_iso-unified_w1-recovery.md) measured 2,107 versus 2,119 identities across the archived four- and five-reader K128 slates. The [original W1 projection](2026-11-24_iso-unified_w1-packed.md) already has 864,784 counted instances and 341,525 packed graph records. Stage both W1 rosters under this fixed budget to pair comparative and independent Stage 3 on identical evidence within each slate. The slate change is a separate axis. Retain full 2,750-query denominators and projected family-OOF LightGBM from the [held-evidence protocol](2026-11-24_iso-unified_held-slate.md).

Replay archived five-reader voting with identical score files, tie handling, metric keys and physical source ordinals. Prove the four-reader roster against its existing signed files. Reflink its graph and spectrum prefix, append only missing native graph bytes, and map only new query/candidate/scan pairs through archived count lookups. Verify source and prefix spectrum equality for added draws. The shared store contains a physical row if either arm addresses it. Both held-evaluation and scorer-input packs retain their independent K128 membership, exact proposal order, truth labels kept in evaluation, and matching cache-only Morgan strata. Checks must reproduce the original 864,784 count keys and both sets of archived OOF metrics within 1e−10.

Prediction. Both 351,632-row slates stage with their original reach, and the shared store preserves every existing graph row ID. Fewer than 55,000 graph records and 2.25 GiB of new graph payload suffice. The full four-reader payload is reflinked. Geometry work consists of reading byte-identical cached spectra and graph rows and looking up already-counted edges. Stage both slates with zero chemistry and edge recount. The five-reader result remains diagnostic for the archived reader dependencies documented in the earlier audit.

Compute. The analytic minimum is one projected scan of each signed W1 evidence channel and five unique-key ranks for 1.37M rows, one archived baseline projection, Morgan cache indexing for one K128 view, one physical read and write for the novel graph suffix, and checked archive lookups for new instances. Estimate 25 CPU-s minimum, 45–105 CPU-s total with 1.8–2.8 GiB anon peak (minimum .8 GiB). Use three CPU slots, 4 GiB job cap and 240 s attempt limit to cover storage variance; zero GPU. Unlike two independent physical packs, the original 12.79 GB does not need to be rewritten.

## 2026-11-24 · CPU 25416 published both held slates

| Evidence | Four readers | Five readers | Shared physical backing |
| --- | ---: | ---: | ---: |
| Queries | 2,750 | 2,750 | 2,750 |
| Candidate rows | 351,632 | 351,632 | 378,611 |
| Distinct counted candidate–acquisition instances | 864,784 | 864,784 | 926,700 |
| Reachable truths | 2,107 | 2,119 | — |
| W1 family-OOF e-m1 +2q MRR@25 | .629341 | .631849 | — |
| W1 family-OOF e-m1-noprov +2q MRR@25 | .565785 | .566634 | — |

The shared store keeps the 341,525 original graph records and appends 26,244, for 367,769 total. It adds 26,979 physical draws and 61,916 unique count keys. It writes only 1,117,266,541 graph payload bytes beyond the reflinked prefix. Filesystem accounting reports 1.10 GiB exclusive for the complete paired product. Cache-only Morgan lookup resolved every five-reader comparison. Both original acquisition bags and complete expected-tie OOF baselines reproduced. The published four-reader score inputs equal the original staging tables value-for-value in their original order, with Parquet encoding differences in the row table. Both evidence manifests point to the same final table, and all recorded physical file identities survived the atomic publish.

The process used 44.88 CPU-s, 1.53 GiB peak anon and 3.80 GiB peak including the file cache. No GPU, molecular featurization or edge recount ran. All three live native source signatures agreed exactly with the signatures recorded by the original prefix builder. The post-publish review added fail-closed checks for that equality, for cross-query physical row identities, and for exact four-reader scorer input equality. The checks passed against the published artifact and the packing fixture.

The output root is `data/tmp/iso_unified_20261124/w1-pair/`. `pair.json` binds `shared/build.json`, both evaluation manifests and both evidence manifests. `slates/{four,five}.{json,parquet}` contain the signed nomination rosters. Run `scripts.iso_unified.score score` with each arm's `--eval-pack <root>/eval/{four,five}` and `--inputs <root>/evidence/{four,five}` and identical comparative and independent fit settings. Run `scripts.iso_unified.evaluate read` against each matching held pack and evidence file. The Stage 3 ranking and ABSENT comparison still requires the matched checkpoints.

The independent read verified the original offsets and status prefix for all graph groups and exact equality of the 864,784 original instance keys and edge counts in the shared table. CPU 25421 passed all 16 tests in `test_iso_unified_pack_w1.py` and `test_iso_unified_eval.py`, including rejection of native source changes after the original prefix build.
