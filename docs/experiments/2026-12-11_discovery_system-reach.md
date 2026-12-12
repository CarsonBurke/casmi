---
date: 2026-12-11
line: discovery
arm: system-reach
status: completed
result: "All 4,225 previously scored assembly positions on 61 Direct misses have valid canonical keys. Zero answers at any depth (0/8 retained, 0/24 pruned, 0/29 unproposed). Final 25 truncation explains no lost reach here."
topics: eval-protocol, metric-key, retrieval-recall, writer
code: scripts/discovery/system_reach.py
---

## 2026-12-11 · Partial identification of the frozen 845-owner proposal ceiling

[37485](2026-12-11_discovery_system-grade.md) observed 27 of 845 answers in the [frozen 37450 top 25](2026-12-11_discovery_system-assembly.md), all in the 784 Direct hits. The 61 Direct misses include eight answers still on the 34,615 retained slots and 53 outside those slots. Within the latter, 24 survive in the [429,665-key proposed union](2026-12-11_discovery_wide-rank.md) and 29 are missing from that union altogether. Can graph consolidation or ordering alone possibly explain any of the 53? This is a retrospective accounting of the same exposed development owners, with no confirmation, tuning or policy selection.

Before the audit, pin 37485 aggregates a735770f, policy dee0fa4d, 37450 assembly 68b5762e, 37443 full scored rankings 75028e07 and 36634 development membership 55503c8d. Use UID and the opaque lookup on only the 845 signed development questions. Verify the retained and full slot digests, the 845-owner signature, the issued ballots' axes and 37485's disjoint counts. Do not replay any policy or model. Read only published top-25 keys, available exact-spelling cache entries, existing structure digests and stored CSR row offsets. No new key, chemical feature, certificate, sketch, RDKit call, prediction, external source or protected owner. Never present a row-level answer. The two empty proposals keep their denominator. No owner exclusion after the readout.

### 2026-12-11 · Predictions and admissible bounds

* Compare drawing certificates only when the exact reference spelling already has a stored compatible identifier. Count references covered by the released spelling-to-graph mapping and matching owner plus digest, and separately by existing DigestStore identity. [36962](2026-12-11_v34_slate-drawings.md) describes graph-distinct aliases of one canonical key. Its graph labels and the heavy-only v34 skeletons cannot be equated to the 37178 certificate. In either direction a drawing match or difference cannot, by itself, decide metric identity.
* Key reach lower bound counts a literal spell with signed target key or a registered exact-spelling key matching the owner. The unconditional upper adds every still unresolved owner with a spelling that has no key on file. A stored empty key is a resolved failure. Do not extend a match to a different spelling of the same graph.
* For a separate conditional upper bound use the project skeleton invariant in [structure.skeleton](../../src/casmi/structure/skeleton.py). Where stored and nonzero, a different common-definition heavy-atom skeleton excludes equality under this invariant. For other cases, stored atom and bond count inequalities can exclude equality under ordinary heavy connectivity conservation. Skip size screening for any missing/invalid record, explicit hydrogen atom, component dot, charge, unusual elemental spelling, uncertain reference key, or possible metal disconnection. Count exclusions separately, preserve every unknown and ensure no known metric hit would be screened out. These conditional numbers rely on the repository identity convention and no InChI hash collision, so keep the strict outer bound visible. Count-only agreement can never add a hit.
* Expect no newly certified answer on the 53 from cached keys. Predict fewer than 5% of references have a compatible prior 37178 drawing certificate and the screened tail among those 53 remains unresolved for at least ten owners. Report candidate count and number of distinct unresolved spellings left for a future exact judgement. No such keying here.

### 2026-12-11 · Resources before reading outcomes

CPU only via cpujob, two CPUs and 4G cap, total limit .02 CPU-h (72 CPU-s). Small synthetic fixture budget 22s, expected 2–5 CPU-s and .6 GiB RSS including imports, floor .6 CPU-s and .2 GiB. Single authenticated pass 39s budget, expected 4–18 CPU-s, ~1.8 GiB RSS and .9 GiB anonymous, floor the ~23 MB projected membership tape, issued ledgers, ~60k dictionary lookups per store and runtime imports, ~2 CPU-s and .4 GiB working set. Group equal spellings before lookups. One owner-by-certificate join against exactly the submitted positions and one group reduction. Emit aggregates only to this record. No retained derivative data. The independent 2.5× index experiment uses synthetic rows, no role in determining this result.

### 2026-12-11 · Scope refinements before the read

The bound is on the exact 60,183 **post-consolidation winning spellings**. The discarded spellings among the original 81,675 role positions have no claim from this experiment. The atom-order caveat in MetricKeys applies there too. Label rows come from per_query.parquet restricted to the signed 845 UIDs and truth_key, never truth_ik14. The independent [37510](../../scripts/discovery/graph_index_cost.py) synthetic litmus verified a hash prefilter plus full owner × certificate join. Use its first_ranks where a compatible reference exists. Separate registered drawing identity and 37178 spelling-certificate coverage. Use only the common DigestStore skeleton entries with no fallback route for structural exclusion. Emit weighted reach credit at the registered aggregate weights alongside owner counts for the two Direct miss populations. That credit assumes an oracle picks a correct candidate first whenever available. A bound on reach is silent about feasible rank.

### 2026-12-11 · 37533 cache-only outcome

37532 passed 5/5 synthetic cases. 37533 with system_reach.py SHA `5ec036af70681bb5abbddd3bcc6c0a5a0ca7ac3ad0dcf634450285df0367b9e6` authenticated every prefix key and every reference spelling. No exact reference spelling had the 37178 drawing signature available from the awarded graph inventory. DigestStore identity was present for all references but no pairs were comparable. These are missing comparisons. No conclusion about graph absence follows.

| Group | Owners | Confirmed quota | Outer reach interval | Conditional interval | Unknown distinct spellings on unresolved owners | After conditional screen |
|---|---:|---:|---:|---:|---:|---:|
| All | 845 | 27 | 27–836 | 27–830 | 37,642 | 30,869 |
| Direct misses | 61 | 0 | 0–59 | 0–59 | 2,682 | 2,101 |
| Still retained | 8 | 0 | 0–8 | 0–8 | 390 | 260 |
| Outside retained | 53 | 0 | 0–51 | 0–51 | 2,292 | 1,841 |
| Pruned | 24 | 0 | 0–24 | 0–24 | 1,118 | 877 |
| Unproposed | 29 | 0 | 0–27 | 0–27 | 1,174 | 964 |

The literal and cached evidence establishes no additional answer. 2,683 unresolved positions on the 61 misses include 1,959 outside the conservative metadata guard. The size filter excludes 310 by atom counts, 271 more by bond counts. Even under that assumption, upper oracle credits remain .065678 for 61 and .058325 for 53. Scope 2.57 CPU-s and .37 GiB anonymous, process 2.83 CPU-s and 1.32 GiB RSS. The 3.80 GiB memory peak includes 3.41 GiB of read-only mapped file cache. No new keys computed.

### 2026-12-11 · Subsequent authorization for exact minimum read on the 61

After the interval read, the lead explicitly authorized a **separate exact lookup only on those 2,682 missing spellings**, using the persistent MetricKeys cache. Keep all 2,683 unknown ranked positions, including the metadata-screened cases. Check every current occupied slot on the 61 selected by the original Direct miss predicate before attaching cached or new keys. Preserve every raw rank, including duplicates and unsuccessful keys. No new models, policy tuning, reselection of winners or judge replay. Report earliest matching rank histogram before cutting the list to 25, plus the count with no proposals and no hit. Break down the eight retained, 24 pruned and 29 never proposed separately. Predict at most two total hits strictly after rank 25, including at most one among 53. Zero such hits would rule out recovery by reordering the published 60,183 positions alone on these 61 historical misses.

No prior exact 61-owner read found. Existing prefix [37450](2026-12-11_discovery_system-assembly.md) cost 21.1 ms per new spelling. The smallest exact, assumption-free read under this protocol is 2,682 enumerations without repeats, estimated 56.6 CPU-s plus 2–6 CPU-s for imports, membership checks and a persistent store append. Median case floor 4 CPU-s plus ~1 CPU-s of fixed verification. Tautomer tails can exceed the mean materially. CPUjob two CPUs, 4G cap, 68s admission limit, expected .017 CPU-h for this separately authorized read, .95 GiB RSS vs a .4 GiB runtime floor. Verify synthetic boundaries without chemistry first, 2 CPUs, 3G cap, 20s admission, .5–3 CPU-s, .4 GiB RSS vs .3 CPU-s and .15 GiB import floor. No per-owner derivative files retained.

### 2026-12-11 · 37545 exact depth result

37544 passed 2/2 synthetic tests. [37545](../../scripts/discovery/system_reach_exact.py) SHA `c03f17129c3a1e6b59f3181a3679eecbbe981ddf91f89fcfc6e58ccbcbb82d7f` resolved 2,682 distinct missing spellings covering 2,683 outstanding positions. Sorted newline-separated spelling SHA `929a8337206f055df7b1724046884070e6bdc78450e01c58008e0dbaed1210f9`. The existing MetricKeys store advanced from 57,800,901 to 57,803,583 rows. Scope 37.75 CPU-s (.0105 CPU-h, ~14.1 ms per missing spelling), .36 GiB anonymous, control process RSS .75 GiB. No separate data files.

| Signed Direct status | Owners | Original assembly positions | Missing keys | Earliest correct rank histogram | Absent |
|---|---:|---:|---:|---|---:|
| All misses | 61 | 4,225 | 0 | empty | 61 |
| Answer retained beyond top 25 | 8 | 595 | 0 | empty | 8 |
| Answer outside retained slots | 53 | 3,630 | 0 | empty | 53 |
| Of those, pruned | 24 | 1,729 | 0 | empty | 24 |
| Of those, never proposed | 29 | 1,901 | 0 | empty | 29 |

Every one of the 61 owners had at least one assembly candidate. All 4,225 spellings have valid keys. None agrees with its owner's registered answer at any rank. For this population and this exact post-consolidation list the additional weighted reach credit from arbitrary order is exactly zero. The 25-position **final** cutoff explains none of the 61 missed answers. Assembly already cuts the input streams at 25 each and chooses one winning spelling for each drawing. Earlier pruning, spelling selection, grammar coverage, the donor pool and alternate generators remain untested here. Existing Direct answers could still move up or down. No estimate of leaderboard gain follows.

Post-read integrity check, preregistered before further reads. Bind the historical MetricKeys store prefix at row 57,800,901 for the interval reader. Verify the new row block's exact count and spelling digest, and independently compare stored key bytes against the signed truth bytes using a dictionary, covering all 4,225 positions and the 27 known top-25 positives as a nonzero control. Cache-only calls, no new chemistry or prediction. Require equality with the signed prefix and with all five histograms above. CPUjob two CPUs, 4G, 28s. Estimate 2–7 CPU-s, .9 GiB RSS, .4 GiB anonymous vs ~1 CPU-s/.2 GiB runtime minimum. Prefix-only replay of the original interval under the same admission if needed for the historical closure check.

### 2026-12-11 · Byte challenge and cache generation correction

37552 authenticated the exact new 2,682-row appendix. The independent dictionary challenge recovered all 27 known positive owners and no answer on 4,225 positions belonging to the 61 misses. Process 1.20 CPU-s, .77 GiB RSS, scope .94 CPU-s and .28 GiB anonymous. 37553 tested replaying the partial read with the **pre-exact** cache prefix. All six owner intervals and every Direct-miss figure matched, but 11 additional spellings in other owners were already keyed by then. Process 2.78 CPU-s and 1.34 GiB RSS. Index metadata reveals an intervening shared append beginning row 57,799,724 at 20:29:55 MST after 37533 ended at 20:28:38 and before the authorized exact read began at 20:30:30. The pre-audit prefix is therefore 57,799,724, while the exact appendix remains [57,800,901, 57,803,583). Recheck the historical aggregate with the correct prefix, cpujob 2 CPUs/4G/28s, expected 3–5 CPU-s, 1.4 GiB RSS, floor 2 CPU-s/.4 GiB for the same read-only joins. No new key work or policy replay.

37555 reproduced every 37533 aggregate, including all spelling counts, with cache prefix 57,799,724. Process 2.78 CPU-s, 1.33 GiB RSS, scope 2.50 CPU-s and .38 GiB anonymous. The 11 intervening keys affected only owners outside the 61. No grades changed. The historical interval, exact read and check run as `python -m scripts.discovery.system_reach`, `python -m scripts.discovery.system_reach_exact` and `python -m scripts.discovery.system_reach_verify` under cpujob.
