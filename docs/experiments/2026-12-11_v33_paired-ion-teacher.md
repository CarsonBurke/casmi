---
date: 2026-12-11
line: v33
arm: paired-ion-teacher
status: completed
result: "16,850 measured acquisition-matched pairs across 5,846 disjoint formula and skeleton groups in training fold 1. 1,460 Morgan ≥.50 including 1,303 timsTOF."
topics: forward-model, neural-ranker, training-recipe, eval-protocol
---

## 2026-12-11: paired-ion-teacher (v33)

Learn [which ions change](../ideas/paired-ion-teacher.md) with a local recorded target. [V4](2026-11-29_ideate-system_forward-reciprocal-held.md) reached .988 both-correct on broad measured timsTOF pairs but [near isomers](2026-11-22_omnirow_isomer-discriminator.md) were much harder. The [v32 loss audit](2026-12-11_v33_isomer-evidence.md) found four strictly supported pairs among 90 same-formula database losses. [General exchange](2026-12-11_v33_paired-exchange.md) operates at the spectrum level. The local teacher tests whether individual peak predictions point to the correct structure, whether the direction is reliable conditional on spectral specificity and whether reweighting those regions transfers to one-sided ranking.

### 2026-12-11 · Registered input and measurement protocol

Use the existing 1,547,387-scan clean training epoch only. Use skeleton fold 1 exclusively for scoring, reject missing skeletons and aliases shared with other owners or any nonexcluded external Forward fit. Bind foldA stage 1, cross-check every base training key and both its OOF exclusions. No confirmation read, no joint checkpoint, no leaderboard claims. Match on measured library, adduct, collision-energy vector, charge, instrument domain and molecular formula. Exclude multiplex extensions. Select each owner at most once. Choose nearest Morgan-2 peers under deterministic greedy pairing before reading any intensities. Keep a complete census of the supported acquisition strata. No component can straddle local fitting and evaluation. Hold out whole chemical formulas and account for shared skeletons. Expect more than 500 pairs with measurable collision energy and at least 30 with Tanimoto ≥ .5. Count first, use a coverage bound if unsupported.

CPU selection via scripts.v33.ion_pairs under cpujob. Minimum one narrow streaming read of the scan index and structures, shared OOF skeleton index, one lookup of each selected fingerprint and one pass over attainable same-formula neighborhoods, about 3 CPU-s and 300 MiB active data plus mappings and imports. Predict 9–35 CPU-s (~.01 CPU-h), 1.5–3 GiB resident, 2 CPUs, 5G cap, 79s limit, 0 GPU-s. Only pair indices and checksums under data/tmp/v33_ion_pairs_20261211/. Register the cost of scoring separately after counting.

### 2026-12-11 · Support and measurement scope

Job 36159 at script digest a5eab277 extracted 60,507 fold-1 owners. Requiring resolved skeletons, exclusive aliases and the external fit embargo left 54,346. There were 324,220 eligible nonmultiplex scans with recorded conditions. 36,448 owners shared an eligible measurement stratum with a different structure. All 36,448 fingerprints were cached. Global nearest-first matching yielded 16,850 disjoint pairs, 5,846 joined formula/skeleton components. Local folds contain 3,204 / 3,591 / 3,266 / 3,274 / 3,515 pairs. timsTOF 14,817 (1,303 with Tanimoto ≥.5), Orbitrap 1,946 (108), QTOF 82 (46), ITFT 5 (3). Measurements represent nominal acquisition conditions. They need not be independent replicates or positional isomers. The fold number of the local partition has no connection to the previous confirmation population. One identical-CE measurement per owner is selected before reading intensities.

[Receipt](../../data/tmp/v33_ion_pairs_20261211/pairs.json) and [pair indices](../../data/tmp/v33_ion_pairs_20261211/pairs.parquet), digest d1911516. 6.76 CPU-s, 2.77 GiB peak RSS including read-only mappings and .66 GiB anonymous. 36191 passed all three matching and quarantine tests plus three frozen-replay tests. [Separate fit](2026-12-11_v33_ion-teacher-fit.md). No ranking or treatment result from this census.
