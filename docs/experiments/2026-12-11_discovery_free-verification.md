---
date: 2026-12-11
line: discovery
arm: free-verification
status: completed
result: All 40,418 winners across 3,380 response lists match raw draw, score, budget and warmed key. No evidenced order omission. 712 lists have no unresolved predecessor.
topics: writer, generation, eval-protocol
---

## 2026-12-11 · Does every response trace to a real draw in the claimed order?

The [paired release](2026-12-11_discovery_free-writer.md) shares token, formula and key work between two independently sampled conditions and their half-budgets. [Earlier replay](2026-11-28_np-denovo_prefix-decode.md) established byte parity for a different writer. [Writer complement](2026-12-11_discovery_writer-complement.md) used a single larger budget. No previous free-verification record was found.

### Before reading the lock

Use the pinned issuer 88657f04, resolver e2995205 and resolution 21bffec3. Bind both decoder receipts, both proposal receipts, the 54727b31 input projection, and every file used. No answers, grades, identity cohorts or individual exports. Independently order the raw completed finite draws by descending score then ascending absolute draw. Compare all 845 × 2 × 2 rows, including empty responses. Each claimed winner must have the exact score bits, route, local ordinal, allowed budget, opaque owner and warmed literal metric key. Check unique ranks and keys, formula compatibility, mass, and the first occurrence at which every evidenced key could win.

Reconstruct the whole relevant prefix up to K16 and K8 or exhaustion using only the exact-input metric key store and the signed literal-to-formula witnesses across the four streams. No new chemistry. This checks the literal key and consistency of the published formula and drawing. It cannot recompute the actual formula or canonical drawing. A key alone does not identify protonation. A missing key alone does not establish invalidity. Report confirmed violations separately from unresolved earlier distinct key candidates with no formula witness or an absent cache row. Also report a conditional bound if every reached eligible key was committed, consistency with the resolver's aggregate counters, and the number of rows with no such uncertainty. A tied earlier qualifying draw counts as an omission. Never count an unevidenced draw as a proven rejection. Expect all submitted rows to be traceable, zero demonstrated order or admission errors, and some unresolved predecessors due to discarded invalidity records.

CPUjob only, two CPUs, 3 GiB cap, 0 GPU-s. Synthetic tests before the live check, expect 3–10 CPU-s and .55 GiB anonymous, minimum 1 CPU-s and .2 GiB for imports and small in-memory arrays. One live check after lock authorization, expect 5–28 CPU-s (.008 CPU-h), .9–1.6 GiB anonymous, watchdog 52s. Floor is one digest pass and one read over 432,640 attempted trajectories, decoding only eligible unique token sequences and a single indexed literal projection. Estimate 2 CPU-s, .35 GiB resident including imports, two compact score tapes, variable token arrays and key results. Return aggregate counters and content hashes only. No changes to reader, issuer or model.

### 2026-12-11 · Independent literal and rank verification

Job 37687 passed 14 [fixture checks](../../tests/test_discovery_free_verification.py) in .26 pytest seconds, including stable tied first occurrence, changed winner bytes, omitted empty-owner response, crossed arm evidence, local-budget boundaries, repeated spellings and warm uncertainty. Job 37690 ran the [independent verifier](../../scripts/discovery/free_verification.py) from main with two CPUs, 3G, a 52s watchdog, and zero GPU. Its source digest was `44ccf9c2973227f4c14be0cf61611a2e5568420cd7b5be7b6d01b136f903f71b`. The input lock was `21bffec33ea0d78295dc5bbba14d3dc0afca25ebac8cde42c10d812aeb150a5a`. The exact read-only key projection hashed to `78cec227e7381b4318c35facf28dc5b11f0340486e97d1f4d72aabbd3dd79c96`. Scope 2.548 CPU-s, .339 GiB anonymous, 1.664 GiB process peak RSS including file mappings, 2.65 GiB cgroup peak with page cache. The 1.308 GiB mapped files at the anonymous peak account for the difference. No owner-level output was written.

| Condition | Eligible draws | Inspected | Adjacent score ties | Matched winners | Empty | Unresolved absent-key rows | Unresolved warm rows | Uncontested rows |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native 256 | 215,473 | 67,263 | 39,948 | 13,473 | 0 | 683 | 508 | 101 |
| Free 256 | 215,524 | 60,629 | 36,032 | 13,471 | 0 | 682 | 395 | 121 |
| Native 128 | 107,742 | 29,179 | 16,904 | 6,738 | 0 | 501 | 363 | 233 |
| Free 128 | 107,763 | 26,204 | 15,040 | 6,736 | 2 | 512 | 284 | 257 |

Each condition includes all 845 owners. Inspected counts overlap between half and full budgets. Score ties include identical token sequences. They do not establish how many distinct proposals tied. All 40,418 winners have exact completion, raw score bits, ordinal, literal key, signed formula compatibility and consistent owner/rank. No known qualifying literal was skipped. The checker could exclude all unknown earlier challenges for 16,885 individual winning positions and 712 complete lists. The two uncertainty columns overlap. If one additionally assumes missing keys could not qualify, 1,830 lists have no unresolved warm challenge.

Of 306,869 distinct finite-completed literals, 37,045 had warmed rows, exactly the 22,861 prior plus 14,184 new. Within relevant prefixes there were 41,130 distinct possible readings and 33,097 required after accounting for proven duplicate or empty keys. Those 33,097 comprise 20,991 signed winning spellings, 10,031 absent keys and 2,075 other warmed spellings without signed formulas. The resolver logged 38,131 descriptions, leaving at most 2,999 unexamined distinct prefix spellings conditional on no overfetch. The aggregate cannot locate which descriptions correspond to parse failures or formula mismatches. Exact no-skip verification for the remaining lists would require a pre-filter disposition record per spelling, including invalidity, composition and cache-negative status, bound at issuance.
