---
date: 2026-12-11
line: board
arm: isomer-support
status: completed
result: "70,902 TRAIN fit owners, 18,957 formulas and 31,766,682 eligible non-fit identities yield 588,272 sampled alternatives. 69,848 owners have 32. No unresolved witnesses or full-fingerprint ties in this sample."
topics: inverse, eval-protocol, training-recipe, metric-key, shortcut-leakage
code: scripts/discovery/isomer_support.py
scratch: data/tmp/isomer_support_20261211/
---

## 2026-12-11: isomer-support (board)

### 2026-12-11 · Before access

Records search for 38015, 37994 and recall arms found the [full catalogue comparison](2026-12-11_discovery_refit-model-catalogue.md), [historical rank loss](2026-12-11_discovery_rank-objective-grade.md), [sampled-softmax proposal](2026-11-20_recall_arms.md), [model](2026-12-11_discovery_refit-model.md) and [projection](2026-12-11_discovery_refit-catalogue.md). The .95938 composition read used 12,750 TRAIN receivers with another named owner of the same formula. The .50233 full-catalogue read used all 18,038 TRAIN receivers. The two results change both support and population. A separate historical probe lost .141591 within formula. These motivate a teacher fitting comparison on measured alternatives. Here issue inputs only, without any training, evaluation or access to receiver keys, target outcomes, protected data or prior score arrays.

Take [37883](2026-12-11_board_panel-nested.md) fixed teacher (0,) and only its exact 424,020 physical fit pairs. Rebuild its 70,902 training keys from the already registered physical source projection and metric/graph caches restricted before materialization. Verify role and owner order against the signed structure projection. Follow refit_model_data.formula_ids lexicographic order over these owners. The [isomers store](../data.md) supplies one physical representative per indexed identity. On exact formula groups, compare every candidate sharing any fit target skeleton by metric key. Exclude all such fit positives from the draw. Reject double witnesses or contradictory keys. Exclude unresolved same-skeleton candidates conservatively and disclose counts. Keep unrepresented fitting targets in the model's positive channel. No changes to signed modules or stores.

Sample one uniform subset of up to 32 distinct remaining representatives per formula, fixed from the formula itself and shared by all queries of the composition. Preserve exact native, excluded and eligible population sizes and log(N/k) for sampled alternatives (0 at N=0). All known fitting positives must enter once in the exact portion of the denominator. The sampled sum is an estimator of a partition total under this design. Logging it does not make the resulting loss unbiased. Expect 18,957 formulas, >95% of fitting owners with an exact positive witness and >90% of owners in groups with the full 32 alternatives. No effect on discrimination is inferred.

Economics ceiling .13 CPU-h, zero GPU. Minimum a pass through the signed roles, narrow target identity and catalogue skeleton arrays, plus one hash of each required feature source (~69 GB at 37973), a gather of ≤606,624 rows and a write of ≤699 MB. First projection forecast 4–15 CPU-s, 4.5 GiB mapped RSS and .65 GiB anonymous vs ~2 CPU-s/.3 GiB floor, cpujob 2 CPUs 7G 57s. Profile a contiguous source range from the actual sample before full projection, one verified shard footprint and sparse parity, ~1–8 CPU-s / 1.5 GiB vs .5 CPU-s/.25 GiB minimum under the same admission. Full build forecast 33–104 CPU-s (.029 CPU-h), minimum ~25 CPU-s for hashes and gathers. Aim under 5 GiB RSS with mapping release and ~1 GiB anonymous, cpujob 2 CPUs 8G 189s. Verification ~1–4 CPU-s/.95 GiB, minimum .5 CPU-s/.12 GiB with mappings, cpujob 1 CPU 2G 22s. Synthetic fixtures ~1–6 CPU-s/.55 GiB vs ~.5 CPU-s/.25 GiB imports, cpujob 1 CPU 2G 26s. Keep only compact authenticated TRAIN metadata and sampled 9,216-bit support.

### 2026-12-11 · Before projection profile

38038 prepared the fitting support in 5.30 CPU-s, 4.35 GiB RSS and .404 GiB anonymous. The file-inclusive scope peak of 6.65 GiB during signed source gathers warrants 8G headroom for the combined repeat and profiling pass. Use the same two CPUs and 57s time limit. Materialize the TRAIN-only layout once on the repeat and retain it as part of the final release. Before any bits, fix the sample digest `a6490664ae7421e94913829a0f0bf076eb098be37e4c0cea5a5c931d0e6c1fe0` and forbidden representative digest `27dcf8c94088c3e9fd6535615a0c1c82164e2234705a0ee704da18fee32a861e`. Profile a DB-coordinate interval of the actual sample for bounded shard checks and explicit dense scatter parity. The full projection must authenticate all encountered inverse columns and the complete Morgan source.

18,957 formulas resolve to 31,835,794 representatives. The physical fit route produced 69,719 potential matches, 69,112 confirmed targets and zero unresolved. The exact labels came from the physical producer restricted at source to the 424,020 fitting pairs. No receiver key pack or answer release was opened. All 70,902 owners remain in the positive channel. 588,272 distinct alternatives, 17,935 full formula samples covering 69,848 owners. 23 groups cover 23 owners with no negatives. Largest positive count 176.

### 2026-12-11 · Before full issuance

38039 reproduced the fitting keys, exclusions and sampled addresses, staging a 6,564,712-byte layout with SHA-256 `f6f11e80d2b8f773f076365f0a65b26055f32e3596cd1825df629728bb900b95`. Profiled 16,925 actual sample rows on adjacent inverse shards including 461,441,466 source bytes of signature checks and exact dense bit parity for the additional three channels. 4,745,764 active bits including Morgan, .735 CPU-s for this interval. Combined pass 6.07 CPU-s, 4.31 GiB mapped RSS, .365 GiB anonymous and 5.92 GiB including file cache. Use the same pinned catalogue projection with sorted sparse addresses, avoid speculative read-ahead on random large source maps, and release source maps before writing the sample in formula order. Verify the complete emitted stream. Same 8G/2CPU/189s budget, with 678 MB for the sparse projection plus the source pages.

### 2026-12-11 · Published support before a label-free collision check

38043 issued the [training pack](../../data/tmp/isomer_support_20261211/receipt.json), 684,255,709 bytes. SHA-256 of receipt `051f5810cd5e4b4c9ac1ff97534977357de1b8cbe3e67307376103fc319a1fb1`, packed bits `6787d981d5a25a5cc421550bceafd5560f9e1186852329e3bdf75c0c2e4a8e07`. Source hashes checked for 45,633,209,236 bytes of inverse shards plus full Morgan and catalogue ancestry. 44.11 CPU-s, 3.42 GiB RSS, .840 GiB anonymous, 7.60 GiB file-inclusive memory. 38047 loaded and verified all bit bytes, positive owner order and exact lexicographic formula grouping against the signed teacher complement in 1.21 CPU-s and 1.13 GiB RSS. Total 31,766,682 eligible non-fit representatives and log corrections in [0,7.21962].

Records search on isomer support and fingerprint collisions found [member structures](2026-12-11_discovery_member-structures.md), [V35 collisions](2026-12-11_v35_collision-grade.md) and the [fitting declaration](2026-12-11_discovery_isomer-fit.md). Before inspecting any feature equality, count exact within-formula representation collisions on only the approved 70,902 fit structure rows and sampled alternatives, first 2,048 bits then all 9,216. Expect fewer ties with all channels. Separately count owners of groups with >32 fitting positives, where a single training chunk cannot contain all exact fitting competitors. No visibility into actual batches, labels, model predictions, outcomes or receiver features. Use packed-byte sets per group, never the Cartesian product. Estimate 2–5 CPU-s vs ~1.3 CPU-s minimum, 1.3 GiB RSS including maps. cpujob 1 CPU 2G 24s. No retained output.

### 2026-12-11 · Fitting feature coverage and consumption

38050 compared exact bytes only within the fitting formula groups. Morgan radius-two bits had one excess fitting duplicate, ten fitting owners matching a sampled alternative and 161 excess alternative duplicates. The complete 9,216-bit rows had zero for all three counts. This establishes feature distinguishability on this particular training sample only. It does not test evidence quality, generalization or exhaustive catalogue distinguishability. 2.10 CPU-s, 1.15 GiB RSS. 38053 passed all 23 [synthetic fixtures](../../tests/test_discovery_isomer_support.py), including complete enumeration of small exclusion masks, adjacent holes, explicit reference sampling, duplicate identity, participant substitution, unrepresented cases, wrong correction and altered payloads. .693 CPU-s, .285 GiB RSS. Total 59.48 CPU-s (.0165 CPU-h) and zero GPU.

[Producer](../../scripts/discovery/isomer_support_issue.py) builds only the role `Plan().fit_rows((0,))`. It selects before materializing targets. Known fitting identities are excluded at the representative address through the exact formula, skeleton and metric lookup. The group sample uses PCG64 initialized from SHA-256 of the fixed protocol tag and little-endian formula vector. Draw eligible ranks uniformly without replacement, then translate them around the exact excluded indices. [Consumer](../../scripts/discovery/isomer_support.py) verifies the manifest, ordered layout and full bit hash on a read-only mapping. Its loader SHA-256 is `11d9e5054c5e2f41164ad501dde86977f9e3d942895ec384d7f5927749ebd2d4`.

```python
from scripts.discovery import isomer_support

support = isomer_support.load()
g = support.group[fit_owner_position]
alternatives = support.bits[support.off[g]:support.off[g + 1]]
correction = support.log_weight[g]
```

The 1,152 bytes per row encode MSB-first presence in Morgan2, Morgan3, atom-pair and torsion channels. Use the fitting owner order and formula IDs from [refit_model_data](../../scripts/discovery/refit_model_data.py). Check both against `support.owners` and `support.group`. The recipe includes every fit owner, even when that owner's identity has no native witness. Per formula `native` is the original representative count. `population` is the eligible non-fit count N. The number sampled k is the offset difference. Add log(N/k) only to the sampled negative logits and mask padding. Without a sample there is no such term.

The [model declaration](2026-12-11_discovery_isomer-fit.md) keeps the old in-batch fitting positives. The corrected sample estimates the eligible non-fit total. The 301 compositions covering 16,049 owners with more than 32 fitting positives require multiple chunks and may omit some same-formula fitting competitors in a given batch. No sampling correction is applied to those omitted fitting positives. The denominator is consequently conditional on the in-batch menu. The fixed sample is shared across owners and epochs. No catalogue-wide loss or leaderboard shift is inferred.
