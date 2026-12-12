---
date: 2026-12-12
line: discovery
arm: cross-sid
status: running
result: unknown
topics: eval-protocol, retrieval-recall, e180
code: scripts/discovery/cross_sid.py, scripts/discovery/cross_sid_build.py, tests/test_cross_sid.py
scratch: data/tmp/discovery_cross_sid_20261212/
---

## 2026-12-12: Authenticate the drawing axis of a crossed offer comparison

Searches 41400, 42023, v13 replay and catalogue SID found [the atom reader](2026-12-12_discovery_atom-grounded.md), [opponent controls](2026-12-12_discovery_opponent-transfer.md), [signed W1 literal nominations](2026-12-12_discovery_retrieval-free.md) and no prior literal E180 physical mapping. Different nominations change both apparent difficulty and how scoring is tested. Estimate whether both offer sets can be evaluated with the same physical feature store without silently translating stereochemistry, representation or nomination policy.

Join all literal W1 ship_raw slots on the 845 exposed receivers in retrieval_v13.axes order and prospective native E180 tims S1g offers in replay row order, using unchanged SMILES bytes over all 90,821,723 physical rows. No target keys. Preserve per-owner original slots, report member & ~written. Take only unique literal matches, group via original formula CSR, mark representative prefix and observed_search exclusions separately. Alternate diagnostic is a unique admissible match to the original IK14, with no claim of metric identity or drawing equivalence. Predict >90% literal exact among members and >85% usable after representative restriction. Report unmatched, ambiguous, unmasked and alternative counts, plus affected owner counts. Keep panels separate because replay and W1 are released separately.

CPUjob per panel three CPUs 4 GiB 76s .004–.014 CPU-h 2.2 GiB RSS 1.45 GiB anonymous. Minimum one streamed hash and full literal check of 6.68 GB authenticated native arrays, ~4 CPU-s at 1.65 GB/s SHA, plus candidate and source reads, import ~4 CPU-s. Single bounded index per requested column, streamed by contiguous blocks. No catalogue parses or stored full copy. Profile first block. CPU fixtures 1 CPU 2 GiB 35s .001–.004 CPU-h 1.2 GiB RSS vs .6 imports and JIT.

### 2026-12-12 · Historical literal coverage

42122 two fixture tests passed in 4.37 s, .53 GiB anonymous. [42123](../../data/tmp/discovery_cross_sid_20261212/w1.json) 797a298d2f4e7f9566a65106ae53831c697255b164d7e57f1810002572c6cd9a, W1 builder digest be0edb51be1b9dba548efa0e5c6cda7c0d353b2e556f08b6235e8f5cb20fe9b8. 37.64 CPU-s 2.00 GiB RSS .89 anonymous. First 1,048,576 rows per channel .68 s IK14 and 1.08 s SMILES incl JIT and input dictionary. Whole IK14 scan 10.67 s, SMILES 23.92 s in parallel. Full signed 845-owner vector and 421,417 literal rows from 820 owners. W1 archive row order is the unchanged physical axis. Per-owner stable occurrence index is a separate integer. 162,954 member & ~written positions on 820 owners, 162,939 byte-exact on 818 owners. Fifteen missing literals on five owners, no ambiguous drawings. Of the exact hits 1,590 are outside representative prefixes, 15 additional exclusions, leaving 161,334 eligible on 818 owners. No additional admissible raw IK14 matches on missed member rows. Across all roles including written structures, 409 positions on 157 owners with no allowed literal have an admissible IK14. These are controls only. No performance read.

Static review and [42115](2026-12-12_discovery_cross-v13.md) identify 730 of 738 eligible tims owners with converted queries. Update the still unissued prospective branch to authenticate supported query ID pairs and accept missing owners as zero-offer abstentions on the full 1,438 raw axis. W1 branches and literal comparisons remain the same. Output slot addresses retain the native per-owner ordinal.

### 2026-12-12 · Prospective and exclusion projection

42164 revised guided validation and three CPU fixtures passed, 5.72 pytest seconds .50 GiB anon. Search cross-v13-exclusion located the [direct-copy sensitivity](2026-12-12_discovery_cross-v13-exclusion.md) required by [42168](2026-12-12_discovery_cross-v13-library.md). Apply the same physical mapping and representative/exclusion rule independently to the two signed prospective 730-query exposures. Check the pilot parent and comparison against their own sealed release, sorted original qid and slot, scoring order, flags, absence of written offers, no duplicated addresses. For the second panel reuse authenticated first joins by exact literal and separately by IK14. Only new strings enter the respective dictionary scan. Predict >90% reuse of masked rows. 4 GiB 3 CPUs 76s .004–.014 CPU-h per role as above vs 42123 37.64 CPU-s, 2 GiB RSS .89 anon and 3.8 GiB cache-inclusive. Extra regression fixture 2 GiB 35s 1 CPU .001–.004 CPU-h.
