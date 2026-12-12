---
date: 2026-12-11
line: v33
arm: response-checks
status: completed
result: All 6,408 held contexts and 280,310 ions reproduce from single observations, no exact graph crossing. Scan order gives perfect assignment. 212 of 261 near pairs have a fit neighbour at T ≥ .50.
topics: shortcut-leakage, metric-key, eval-protocol, forward-model, training-recipe
scratch: data/tmp/v33_response_checks_20261211
---

## 2026-12-11 · Check the development assignment problem

[36159](2026-12-11_v33_paired-ion-teacher.md) built 16,850 pairs by greedy nearest matching under named acquisition strata. [The teacher](2026-12-11_v33_ion-teacher-fit.md) used 13,646 pairs to train, then judged 3,204 including 261 near isomers. [Direction](2026-12-11_v33_ion-direction.md) reused the split. The new response experiments inherit its exposure risk. Check the fixed inputs only. No held confirmation, leaderboard or model outputs. All results concern the internal split of global training fold 1.

### Before counting

Use signed pair roster d1911516, metadata, exact drawing caches and observed measurements for these owners. Require exact ID-to-owner and molecule-store links, agreement on nominal conditions and equal formula, and disjoint aliases, formulas and component IDs. Compare cached heavy skeletons and identities directly. Separately count nonempty shared scaffolds and whole-fingerprint transfer. For each held endpoint find maximum Morgan T to training. For each held pair find the maximum of the smaller T across a single training pair under either correspondence. Report ≥.50, .65, .85 and 1. Count reused scans and near-copy signals independently of their IDs and assess pair ordering under ID, acquisition and count-based rules. Selection likely favours the first acquisition and links owner ID to scan ID. Predict no exact identity crossings, >30% of held near pairs have at least one T≥.65 endpoint and at least 20 entire near pairs have aligned training T≥.50. Predict scan ID alone can order >60% of the held pairs. Expect weaker identification from physical data without identifiers. Distinguish an exploitable ordering convention from evidence that a model used it.

Only training-side cohorts and aggregate checks. Preserve an aligned file of held chemistry masks for retrospective stratification by the separate transfer judge. Never pass masks to inference. Read no comparison scores in selecting thresholds. Use cpujob, two threads and 0 GPU. Fixture and schema floor ~1 CPU-s for imports, forecast 2–8 CPU-s and .55 GiB anonymous per run with a 2G cap. Real audit minimum ~4 CPU-s for signed narrow projections, 33,700 keyed lookups, index of acquired peaks and 174.9M 2,048-bit intersections with streamed pair reductions. Forecast 10–32 CPU-s and 1.1 GiB anonymous, ~2.8 GiB RSS, 5G cap, 67s limit including JIT. Arithmetic minimum arrays ~30 MiB for the fingerprints, lookup keys and peak summaries, plus Python and read-only stores. No new molecular parses or training.

### 2026-12-11 · Signed roster and chemical transfer

36666 and 36673 checked metadata schemas. 36685 issued [report.json](../../data/tmp/v33_response_checks_20261211/report.json) SHA 6f4858ad831d98840fe46077c1a9d256339088b13479cbab7f5894391fc9107b and held.parquet SHA 5891f7cbd9b1f9b0963bc61aba4b763d5e882d7450ab7d92aefcb7ecac9c4035. The latter has audit-only flags and neighbour similarities keyed by four integer indices in the exact order of the 3,204 held pairs. No model input or learned prediction belongs there. 21.07 process CPU-s, .62 GiB anonymous, 3.07 GiB RSS, 4.56 GiB total with mapped pages. All 33,700 molecules matched their raw and packed scan identities, metadata, structure and molecule-store rows. Every cached metric key agreed. No reused selected aliases, formulas spanning roles, component crossings or unresolved skeletons or graph identities. No training overlap on exact identity or heavy skeleton. Within 16 pairs both sides share a heavy skeleton, none share a full identity. No mismatch in collision-energy vectors, charge, adduct, instrument domain or source names. Nominal agreement cannot verify the actual device or acquisition protocol.

One non-near held pair trips the common adduct-aware spectrum copy rule. No byte-identical acquisition overlaps and no within-pair copy flags. Both owner ID and scan ID give perfect orientation across all 3,204 held pairs. Smaller molecule-store row alone identifies X 49.97% of the time, smaller precursor 49.52%, lower raw peak count 48.95%, fewer visible ions 49.86%, including half credit for ties. In the near 261, these figures are 56.32%, 49.81%, 54.98%, 51.92%. Comparing two scans is itself unavailable in independent prediction. These are shortcut diagnostics only.

### Before the independent projection replay

Check the single copy candidate against the raw pair of measurements. Quantify availability of other measured acquisition conditions for these same 33,700 owners, including where the lexicographic choice lies on the energy range. Compute how often the external co-detection target by itself reveals the correct side. This target belongs to training only. Independently reconstruct every held response feature from that observation alone. In two separate passes admit only one side's peaks at a time, replace the other scan with a zero-length placeholder, anonymize local indexing and permute owner order, candidate order and which local slot retains the measurement. Demand exact recovery of both evidence channels and context after removing those permutations. No score or model output read. Expect full parity, and >90% of held scans to be identifiable directly from the forbidden target. This tests feature dependence. Inference still needs to forbid IDs, row parity, labels and cross-observation attention.

Additional cost minimum ~4 CPU-s for signed projections, acquisition grouping and one reconstruction of 6,408 individual measurements against 12,816 graph appearances. Predict 8–28 CPU-s, ~1.1 GiB anonymous and ~3 GiB RSS, 5G cap, 63s limit including compilation and mapped page faults. Stream the selected chemistry records in bounded chunks. A packed chunk of 256 × 48 × 2 × 78 float32 values needs 7.3 MiB at minimum, beyond runtime, query arrays, headers and mapped stores. Additional fixture check forecast 4–12 CPU-s including compiled kernels, 3G cap, 39s. Two threads, 0 GPU throughout.

### 2026-12-11 · Exposure levels

All thresholds are inclusive. Either means at least one candidate has a fit neighbour at the threshold. Both allows a different neighbour in any training pair for each endpoint. Linked requires a single training pair, distinct endpoints and a consistent correspondence in either orientation. All counts are held pairs.

| Population | n | Exposure | ≥.50 | ≥.65 | ≥.85 | 1.00 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| All | 3,204 | Either | 2,622 | 667 | 20 | 2 |
| All | 3,204 | Both | 1,344 | 73 | 1 | 0 |
| All | 3,204 | Linked | 47 | 5 | 1 | 0 |
| Near | 261 | Either | 212 | 77 | 2 | 0 |
| Near | 261 | Both | 167 | 29 | 1 | 0 |
| Near | 261 | Linked | 31 | 4 | 1 | 0 |
| Near timsTOF | 239 | Either | 195 | 69 | 1 | 0 |
| Near timsTOF | 239 | Linked | 25 | 2 | 0 | 0 |

The ≥.65 near forecast missed narrowly at 29.5%. Two T=1 hits in the full cohort have distinct heavy skeletons and metric keys. Bit similarity alone cannot establish identity. Nonempty Murcko scaffold overlap occurred in at least 1,533/3,204 held pairs, 133/261 near. All held scaffolds were resolved. Four fitting owners lacked a cached scaffold. The two-sided T<.50 subset has only 49 near pairs. Whole-graph exclusion leaves substantial scope to reuse local chemistry. Any analysis restricted to those 49 has limited precision.

### 2026-12-11 · Single-observation reconstruction and selection

36712 issued [replay.json](../../data/tmp/v33_response_checks_20261211/replay.json), SHA ca092cd25de2522c225d945a0df95e47e8884b36de21a63bd7fcab6c010d14d2. The held projection reproduced every byte of x and q for 6,408 scans and 280,310 ions using a single measurement per physical input. Both graph orders and both observation positions were used independently in 1,593 / 1,629 / 1,609 / 1,577 examples. The existing pathway kernel and packed measurements were reused. A second spectrum, row parity and the target file were unnecessary for the reconstructed features.

The co-detection labels alone identify 6,396/6,408 sides, including 515/522 near. A scan with even one exclusive ion names its owner directly. This would yield 99.91% and 99.33% with half credit on unrevealed scans. Candidate slot, sorted owner and sorted scan order are additional perfect shortcuts in the source table. The reconstruction shows that none is necessary to obtain the observed features. It cannot certify that every downstream consumer avoids them. For a valid comparison pass only per-scan context and the two candidate evidence arrays to inference, keep labels and any training control predictions separate, and verify scores after independent candidate reversals and permutation of examples. The alternate scan must not enter a query's attention, normalization or retrieval.

The single acquisition flag came from a three-peak held scan and a two-peak fit scan. One peak matched, full entropy similarity .25151, fragment similarity 1.0 and precursor difference 1.0017 Da. A one-fragment coincidence can satisfy the conservative guard. Retain the flag for sensitivity and avoid claiming a verified copy. Even a complete reversal on that one pair can change full mean single-scan accuracy by at most 1/3,204. None of the near pairs is flagged.

Rebuilding the available matched acquisition strata for these same owners reproduced the chosen scan IDs for every pair. Of 3,204 held pairs, 3,040 had alternative matched conditions (median 3 total). Among 261 near pairs, 247 had alternatives (median 4 total). Of the 244 with differing collision-energy means, the chosen scan pair used the minimum in 87 and maximum in 93. Median chosen mean was 40. The clean epoch, its previous contradiction exclusions, chosen owners and greedy pairing remain fixed. This checks acquisition selection conditional on those owners. It does not establish the performance of other choices, independently reproduce the full upstream filtering, or estimate transfer to an unselected population. Repeated use of these internal development questions remains an adaptive exposure.

36712 took 4.58 process CPU-s, .56 GiB anonymous and 2.59 GiB peak RSS with 4.57 GiB total including mapped pages. 36727 passed all 14 [fixtures](../../tests/test_v33_response_checks.py). [Roster and transfer kernels](../../scripts/v33/response_checks.py), [audit runner](../../scripts/v33/response_checks_run.py), [one-sided reconstruction](../../scripts/v33/response_checks_replay.py). Run the two runners with `scripts/host/cpujob --mem 5G --threads 2 --name response-checks --time-limit 67s -- env CUDA_VISIBLE_DEVICES='' .venv/bin/python -m scripts.v33.response_checks_run` then the same wrapper for `scripts.v33.response_checks_replay` with a 63s limit. Both refuse an existing destination. To reproduce without disturbing current outputs, bind `response_checks_run.DEST` to a fresh audit directory in both invocations. The replay requires the signed held masks. Keep only the two aggregate JSON reports and aligned held flags in this record's directory.
