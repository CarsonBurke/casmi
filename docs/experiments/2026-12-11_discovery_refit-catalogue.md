---
date: 2026-12-11
line: discovery
arm: refit-catalogue
status: completed
result: "20,785,817 actual identity representatives support 88,171,434 comparisons. 17,592 of 18,038 TRAIN receivers have a verified metric witness, 446 miss, zero unresolved. No truth injection."
topics: inverse, retrieval-recall, eval-protocol, metric-key, speed
code: scripts/discovery/refit_catalogue.py, tests/test_discovery_refit_catalogue.py
scratch: data/tmp/discovery_refit_catalogue_20261211/
---

## 2026-12-11 · Actual same-formula catalogue alternatives on authorized TRAIN

[37947](2026-12-11_discovery_refit-model.md) ranks the fold 0 owners against a guaranteed answer bank. Quantify a harder matched-structure test for the independent frozen producer using the entire isomer catalogue within the supplied true formula. [37922](2026-12-11_discovery_refit-structure.md) fixed the four feature channels and their exact TRAIN alignment. [Data registry](../data.md) identifies the 90,821,723 accepted isomer rows, their 90,446,124 identity representatives and the 91,048,415-row inverse feature export. [Catalogue build](2026-11-23_maint_kaggle-offline-catalogue.md) established parity with earlier inverse features. The catalogue lookup uses formula only. Fit rows, receiver labels, rankings, source priors and Tanimoto distances cannot determine inclusion. Do not append a truth, discard a miss, scan old evaluation sets, read protected data, run the GPU or grade any model.

### Before support inventory

Count the distinct physical groups, rows, identity representatives and consumer workload on all 18,038 approved TRAIN receiver formulas using the signed fixed 37883 route, refit_structure receipt and pinned isomer store. Predict >95% owner formula availability, >8M unique physical rows and >40M query-candidate pairs, with a heavy tail. Verify metric-key coverage options separately. Standard InChIKey14 is not the metric key. Comparisons must either derive the correct representative address or abstain with declared scope. Preserve all owners in the receiver denominator. Use the formula grid and existing caches only. No new chemistry or training.

Inventory via cpujob 1 CPU / 2 GiB / 24s. Floor .6 CPU-s and .2 GiB for immutable target reads and formula axes, estimate 1–4 CPU-s (.0011 CPU-h) .7 GiB RSS. Fixture budgets 1 CPU / 2 GiB / 27s each, floor .4 CPU-s .16 GiB, forecast .8–4 CPU-s (.0011 CPU-h). Cap during this initial scope .075 CPU-h. Profile real indexed extraction before publishing. No change to signed models or shared docs.

### 2026-12-11 · Inventory and next reads

37965 found all 18,038 authorized TRAIN fold 0 owners with catalogue formula hits. There are 8,352 distinct formulas and 20,849,183 physical rows. Their fixed isomer representatives give 20,785,817 deduplicated candidates and 88,171,434 comparisons. Candidate count per owner has median 2,948, p90 12,386, maximum 43,743. The largest one-formula matrix has 575,552 cells. 0.856 CPU-s, .562 GiB RSS. Use all groups, including every miss. The isomer store covers the 90,821,723 accepted graph catalogue only, excluding 226,692 DB rows (211,696 above 96 atoms, 14,961 unparsable, 31 charged and 4 isotope cases). The task supplies the query formula. This is a conditional candidate stress test.

Freeze each group as its native preceding group_rep rows. Bind group vectors and real ordinals, include all representatives and never append alternatives. Use the registered isomer database build a8aca4d0, separately pinned fp.npy and db_to_row.npy exports and inverse catalogue manifest d52f708b. A compact receiver ledger should identify the target's own representative without assigning an incorrect standard key to the decoys. Compute candidate support completely before comparing to any target. For answer accounting only, identify all representative skeletons matching any target in this formula by the compatible certificate digest. A differing skeleton excludes a match. Within this narrow set use only exact metric keys already available through isomers/key or MetricKeys.held. A standard ik14 cannot substitute for a missing canonical key. Report all unknown outcomes and require full certainty for a point estimate. Test collisions of two metric witnesses, missing canonical keys, incorrect skeleton, absent answer and supply order.

Profile the actual same-formula gather on three non-overlapping windows including sparse and crowded formulas with digest checks and a packed 1,152-byte buffer per candidate. Profile source bytes, CPU, RSS and rows per second against the full 20,785,817 representatives. Estimate 2–15 CPU-s (.0042 CPU-h) and 1.3 GiB RSS, floor 1 CPU-s/.30 GiB. cpujob 2 CPUs 4G 55s. A separate representative-address and support coverage check reads 20.8M isomer skeletons, narrow exact keys, the identity and DB-row maps and nothing outside the approved formulas except integrity hashing. Estimated 4–20 CPU-s (.0056 CPU-h) / 2.5 GiB RSS, floor 1.8 CPU-s / .35 GiB. cpujob 2 CPUs 5G 58s. The lead approved a ~24 GB temporary measurement artifact, retired after the final reader. Initial total CPU budget remains within .2 CPU-h.

### 2026-12-11 · Profile and full build decision

37970 projected 3 × 32,768 accepted identity representatives. All 98,304 packed R3, atom-pair and torsion bit rows agreed with independent dense scattering. All addresses round-trip through the pinned inverse DB row map. The three windows had 6,716,942, 8,640,807 and 11,090,503 total active bits including Morgan r2. With 1,248,112,230 bytes of authenticated shard reads the respective windows cost .343/.287/.409 CPU-s and .55/.56/.74 wall seconds. Whole profile 2.01 CPU-s, .51 GiB RSS.

37971 found 17,732 candidate representatives sharing a skeleton in a target formula. All were resolved by exact metric keys, 322 from the isomer table, the rest from the existing chemistry key cache. 17,592 TRAIN owners have an exact hit and 446 have none. All 11 direct database-prefix target addresses agree. Zero ambiguous targets. 2.55 CPU-s, 3.24 GiB RSS and .27 GiB anonymous. The supplied formula and skeleton constrain the narrow search for the answer's address after the independent fixed catalogue has been set. They never thin the candidate list.

Proceed on the entire grid. Bind immutable layout, addresses and feature bytes separately from answer addresses. No metric labels or source priors attached to the score-side array. During projection verify every encountered source fp_idx and fp_off shard against d52f708b, the full Morgan table against 6aed7150 and the DB inverse against d8165bbd. No fp_val needed for binary support. Validate all nonempty increasing sparse records and each chosen identity's own representative address. Verify the raw signed 23,945,261,184-byte projection by sequential SHA-256 at publication. During scoring authenticate its file identity, size and metadata against the signed verification result, never moving the bank or changing permissions. The CPU build's lower bound includes reading and hashing up to 45.71 GB of wide CSR sources, 23.25 GB Morgan, 23.95 GB emitted bytes twice, and scattering ~5 billion active indices. With measured hash speeds estimate ~77 CPU-s floor plus random access and writeback. Forecast 90–240 CPU-s (.067 CPU-h), .45 GiB anonymous and up to 3.5 GiB mapped RSS. Provision 1 CPU / 6 GiB / 440s with CPU-only admission for irregular cold-shard variance. Real consumer opening and signed ledger comparison via cpujob 1 CPU / 2 GiB / 25s, 1–5 CPU-s (.0014 CPU-h) and .6 GiB vs .5 CPU-s / .2 GiB import and index minimum.

### 2026-12-11 · Full issuance

37973 issued the entire 8,352-formula projection from the real indexed representative order. [Builder](../../scripts/discovery/refit_catalogue_build.py) SHA-256 c4258eb170d25ac2b26818de387e8c98a8cce500dd5c5e88576f5779ff0d61bd. The build verified 45,633,209,236 source bytes in accessed inverse CSR shards in addition to the whole Morgan table, exact formula vectors, all selected inverse row relationships and all candidate representative addresses. Every 9,216-bit word row came from the same physical DB drawing in both fingerprint sources. The [scoring release](../../data/tmp/discovery_refit_catalogue_20261211/receipt.json) SHA-256 is 7ba25b150e2454d89ab73dd2e59dd47599ba664841ff5b32e6f7bdb547cda902, with raw feature bytes SHA-256 baa0e657da7d049d72c8d7f47cac48f73efc02afdf79f50965ed84a343e70873. Total 73.59 CPU-s, 93 wall seconds, .24 GiB sampled anonymous, 3.20 GiB process RSS and 5.70 GiB including mapped pages. Effective throughput exceeded the assumed profile minimum, where source hashing and explicit dense parity were measured together.

The [independent answer receipt](../../data/tmp/discovery_refit_catalogue_20261211/answers.json) SHA-256 is cf03152a364fac889385868ccc0f493c0b887d0c09270ec03909b8f99b3c30c8. Each possible match needed the same skeleton and an exact metric key, also requiring agreement where the same key came from both caches. No preselection used those matches. There are 17,592 represented target keys (97.53%), 446 misses and zero unresolved or conflicting target addresses. One representative per native isomer identity is a fixed drawing choice. Its peers may encode differently despite sharing the metric key.

37976 passed nine synthetic checks in 1.55 pytest seconds including complete formula membership, miss handling, unresolved and duplicate metric witnesses, sparse order, aliased payload and answer-free loading. 37978 exercised [the bound loader](../../scripts/discovery/refit_catalogue.py), SHA-256 f96816eac965443b37078b539a6173e562078739d560380d90e7ae9102eced90. Every owner, actual formula vector, physical group count and answer range matched. 1.03 CPU-s, .40 GiB RSS. The raw bank is read-only. The CPU publisher hashed all bytes twice. The scoring loader checks the exact immutable file identity at open, including inode, device, size, timestamps and write bits. It can also verify the entire digest explicitly. The score route needs only the layout, features and projection receipt. The separate [model evaluation](2026-12-11_discovery_refit-model-catalogue.md) owns all predictions and grades.

### 2026-12-11 · Final target consistency diagnostic

A catalogue answer represents the right metric identity but may have different fingerprint targets from the DRAWN training literal. Before removing the transient feature bank, compare these two sets of structure bits for every represented receiver, conditional on exact key availability only. Estimate >1% of represented targets differ, with median Tanimoto 1. Report the four channels separately and combined, how many cases have another drawing under the same indexed identity, and exact-address equality. No scores, no new support, no reranking, selection, label-based negatives or outcomes outside approved TRAIN fold 0. Verify 11 direct matches bit-for-bit. Budget 1 CPU 3 GiB 38s through cpujob, estimated 1.5–7 CPU-s (.002 CPU-h), .75 GiB process RSS and .35 GiB anonymous against .6 CPU-s, .25 GiB for the signed inputs. The issued files and scoring code remain unchanged.

37991 compared every accepted representative with the same metric identity's TRAIN drawing. All 11 exact physical positions matched bit-for-bit. Of 17,592 represented keys, 1,272 (7.23%) changed at least one bit across all channels. Only 90 have another row under the registered isomer identity and 59 of those changed. All population medians were 1.0. [Diagnostic](../../scripts/discovery/refit_catalogue_parity.py) cost 1.64 CPU-s, .83 GiB RSS, .29 GiB anonymous. No scoring access.

| Presence channel | Changed targets | Median Tanimoto when changed | Below .80 | Below .65 |
|---|---:|---:|---:|---:|
| Morgan r2 | 948 | .674 | 914 | 334 |
| Morgan r3 | 949 | .598 | 948 | 731 |
| Atom pairs | 373 | .785 | 221 | 76 |
| Torsions | 705 | .913 | 179 | 124 |
| All together | 1,272 | .837 | 439 | 120 |

The combined change count exceeds both Morgan counts. Distinguish changes of the actual as-drawn identity from fingerprint variation at equal as-drawn identity using the signed graph addresses and the existing DigestStore. Project every changed wide row through the registered exact-literal fp_cache as an independent source check. Predict at least 900 changes in as-drawn graph and zero disagreements with the physical wide feature source. No new chemistry. Budget 1 CPU / 4 GiB / 42s, 2–9 CPU-s (.0025 CPU-h), 2.5 GiB RSS versus .9 CPU-s / .25 GiB anonymous minimum. No scoring or grade reads.

37998 found 949 changed as-drawn identity digests. All 949 have different Morgan r3 bits. Of those, 567 change both Morgan families, 1 changes only r3 and torsions, 8 change both Morgan families and torsions, and 373 change all four. Among the 16,643 equal as-drawn graphs, 16,320 match every bit. A surprising 323 change only torsions. Rebuilding the binary rows from the exact-literal wide feature cache matched every one of the 1,272 changed catalogue representatives. No representation change arose from the physical inverse catalogue lookup. Process 2.80 CPU-s / 1.25 GiB RSS, .34 GiB anonymous.

### Before the atom-order test

The [cached RDKit reader](../../src/casmi/structure/pickled.py#L433) explains a specific mechanism. A closed three-ring torsion path starts at the smallest atom index and repeats that atom as both endpoints. An equivalent graph can have another atom first. A records search on torsion order and 3-ring yielded no measured same-identity effect. Expect at least 95% of the 323 changed torsion-only rows to contain a three-membered ring, compared with less than 20% of the unchanged equal-graph rows. Check with the registered drawn graph ring features and synthetic RDKit atom renumbering only. No per-row real chemistry. Cost cpujob 1 CPU / 3 GiB / 38s, forecast 1.5–6 CPU-s (.0017 CPU-h) and .9 GiB RSS against .7 CPU-s and .30 GiB minimum. All signed inputs and issued files stay frozen.

38002 confirmed a three-membered ring in both drawings for all 323 same-graph torsion changes. Among the unchanged equal-graph cases 1,263/16,320 (7.74%) have one. Across 1,586 equal-graph pairs with such a ring, 20.37% have different presence bits. This incidence is specific to the as-drawn pairs on this approved receiver set. 1.31 CPU-s, .865 GiB peak RSS, .258 GiB sampled anonymous.

The synthetic graph `CC1CO1` exhibits the mechanism with RDKit 2026.03.3. Calling `casmi.inverse.fingerprint.fingerprint_mol` on the parsed fixture and on `Chem.RenumberAtoms(mol, list(range(mol.GetNumAtoms()))[::-1])` changes exactly indices 6395 (one to zero) and 6451 (zero to one) in the inverse count vector. Both lie in the final 1,024 torsion channels. The same check changes no counts for `C1CC1`, `CC1CCC1` and `CCO`. Thus the shared representation can depend on arbitrary atom numbering even without stereo or a different tautomer. The closure rule repeats the smallest-numbered ring atom at both ends, so permuting that choice can change its atom invariants. Its occurrence does not measure a score cost. A future comparison could mask the torsion family in both training and retrieval, or replace the closed-ring contribution by one canonicalized across the three choices. The current paired comparison preserves the existing feature law.

Reader and cleanup convention. The sidecar proves the candidate grid independently of the answer ledger. The raw 23.95 GB matrix is a temporary expansion of existing stores. Reproducing the full experiment uses `python -m scripts.discovery.refit_catalogue_build publish` at a fresh root, verifies the content SHA above and issues fresh file-identity pins for that copy before use. Do not replace the existing ledger or reinterpret a digest from one inode as authenticating another.

### 2026-12-11 · Additional consumers

The [first consumer](2026-12-11_discovery_refit-model-catalogue.md) finished the matched comparison. Keep the identical signed temporary projection, order, witnesses and ledger in place for the requested comparison against the previous inverse and the associated isomer controls. No change to the original inputs. The [separate torsion correction](2026-12-11_discovery_refit-torsion.md) projects immutable v2 inputs in memory only.

### 2026-12-11 · Before retiring the temporary feature matrix

After 38138 the lead released the last reader. Objective and isomer evaluation confirmed completion separately. A catalogue search identifies [37973](#2026-12-11--full-issuance) and the [subsequent matched comparison](2026-12-11_discovery_isomer-grade.md). The new 38138 run has no matching local record yet. Both physical reader checks and the queue show no consumer. Verify the exact signed support, the answer ledger and the entire matrix by sequential SHA-256, recheck filesystem identity, links, live readers and the four compact files, then unlink only this experiment's ephemeral `bits.u8` if every check passes. Any mismatch aborts retirement. Expect 23,945,261,184 bytes in the projection and 770,804 bytes in four retained artifacts. A single streamed 23.95 GB hash is the analytic minimum for a fresh content check. Estimated 12–28 CPU-s (.0078 CPU-h) at measured source hashing speed, .3 GiB peak RSS for authenticated imports and one reusable 4 MiB buffer, versus about 9 CPU-s and .13 GiB minimum on this host. One cpujob CPU, 2 GiB cap, 66s for read throughput variance. Zero GPU. No corpus rebuilds or upstream writes.

### 2026-12-11 · Retirement complete

38141 checked both receipts, the signed assignment and answer axes, 17,592 observed addresses in 18,038 entries, and streamed all 23,945,261,184 bytes. SHA-256 `baa0e657da7d049d72c8d7f47cac48f73efc02afdf79f50965ed84a343e70873` matched 37973. The process used 11.49 CPU-s with .246 GiB peak RSS and .109 GiB sampled anonymous. The queue had zero active leases and no catalogue requests. Both reader checks were empty immediately before deletion. Revalidated the signed device, inode, sizes, modification and change times, read-only mode, non-symlink regular file, single link and compact file hashes. Unlinked only `data/tmp/discovery_refit_catalogue_20261211/bits.u8`, then verified all four compact hashes again. Upstream stores and all consumer products remain unchanged.

Retained 770,804 bytes in that directory. `layout.npz` is 618,602 bytes (order and support), `receipt.json` 7,299, `answers.i64le` 144,304 and `answers.json` 599. The layout SHA-256 is `2071847ed6d5b855c07acd818ee7ab7323e1887109a7ecbe648f36f7f124d1f1` and the address ledger SHA-256 is `fc1273e7fa0bafbd516f5d74de62826f7cfb75b884b9bca00fc8957fe37b3cfa`. The two original receipt hashes are recorded under full issuance. The full-bank loader now correctly refuses the retired release.

To reproduce the grid and feature bytes with the exact [37973 builder](../../scripts/discovery/refit_catalogue_build.py) and the same approved TRAIN source generations, use an unused sibling directory. This is a reproduction command only. No rebuild was needed for retirement.

```bash
scripts/host/cpujob --mem 6G --threads 1 --name refit-catalogue-replay --time-limit 440s -- \
  env CUDA_VISIBLE_DEVICES='' POLARS_MAX_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -c '
from pathlib import Path
from casmi import usage
from scripts.discovery import refit_catalogue_build as builder
assert builder.sha(Path(builder.__file__)) == "c4258eb170d25ac2b26818de387e8c98a8cce500dd5c5e88576f5779ff0d61bd"
builder.ROOT = Path("data/tmp/discovery_refit_catalogue_replay_20261211")
with usage.Scope() as scope:
    builder.publish()
print(usage.process(), scope.report())'
```

Compare the emitted feature digest, assignment arrays and ledger digest with the original release. A fresh inode changes the signed receipt and its dependent pins. Consume it through an explicitly bound new release, keeping the historical receipts intact.
