---
date: 2026-12-12
line: discovery
arm: cross-sid
status: completed
result: "Admissible exact member drawings W1 161,334 of 162,954 (42123), prospective 202,997 of 205,024 (42288), exclusion 202,374 of 204,288 (42325). Zero ambiguous. No leaderboard read."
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

### 2026-12-12 · Prospective literal coverage

42222 four tests passed, 6.22 pytest seconds .50 GiB anonymous. [42288](../../data/tmp/discovery_cross_sid_20261212/prospective.json) bc3c09ae162252b80bced1b48781f6921f31e42238debfc29fd007e487740364 bound to [42285](2026-12-12_discovery_cross-v13.md) seal fac572e7896ed08dd14103ec157d86c5c9cf2321c5f9a6523079d3abbffd34e8, 27.72 process CPU-s 2.02 GiB RSS .87 anonymous. First blocks .80/1.23 s, total scans 7.38/18.11 s. Tested native axis 730 × 500 original slots, zero offers for eight unreadable pilot owners. 205,024 members, 204,893 exact, 202,997 eligible on all 730. 131 missing drawings on 90 owners, 1,896 nonrepresentatives, zero additional exclusions and zero ambiguous. No additional admissible IK14 addresses on members. Across the other 159,976 slots, six original IK14s on five owners have admissible controls. No ranking or target data. The physical coverage concerns structurally eligible offers, before route and scoring constraints.

### 2026-12-12 · Exclusion coverage

[42325](../../data/tmp/discovery_cross_sid_20261212/exclusion.json) c8079369bec446298afaf2e050e77ce88a6c366973a1f864ebb676297eff7543 bound to [42322](2026-12-12_discovery_cross-v13-exclusion.md) e733691c1ab1ef61a6aa11477c2150aa9542053370f4fd2627c1ae7d4e434449. 14.20 process CPU-s, 2.08 GiB RSS .92 anonymous. Reused first-panel literal matches and confirmed absences on 302,572 of 365,000 rows (82.90%, below predicted 90%) and 302,636 raw-key matches and absences. New dictionaries 62,306 SMILES and 62,250 IK14s, scans 8.56 and 3.11 s. 204,288 members, 204,163 exact, 202,374 eligible on all 730 supported queries. Missing 125 on 85 owners. 1,789 nonrepresentatives. No ambiguous literals or extra original IK14s among members. Exactly 184,119 allowed member (owner,SID) pairs shared with the original replay. Sorting either signed panel independently or dropping absent owners would destroy the intended paired comparison. Digests live in cross_sid_pins.py, available via cross_sid.PINS. Scope limited to nomination and representation. Comparing identification still requires identical scoring and denominator rules.
