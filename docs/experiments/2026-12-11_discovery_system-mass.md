---
date: 2026-12-11
line: discovery
arm: system-mass
status: completed
result: "Historical assembly hit 27/812 within the 10 ppm proxy and 0/33 above it. Even 33 added hits leave 60/845 vs 84/739. Exact per-scan window coverage measured only for the latter at 733/739."
topics: formula-adduct, prior-shift, dev-panels, retrieval-recall
code: scripts/discovery/system_mass.py
---

## 2026-12-11 · Can a missing precursor window explain the four-ballot transfer?

[Assembly ranking 37178](2026-12-11_discovery_assembly-rank.md) reached 84 of 739 owners. [The locked replay 37485](2026-12-11_discovery_system-grade.md) reached 27 of 845 on a different population. [The far-panel receipt](2026-12-11_discovery_far-panel.md) reports 733 of 739 with an exact neutral mass inside at least one precursor window. [Precursor rescue](2026-12-11_discovery_precursor-rescue.md) found 33 high-error historical controls. [Owner losses](2026-12-11_discovery_upstream-loss.md) measures a different mass window, with a 20 ppm / 4 mDa rule and alternative-ion routes. Keep all these definitions distinct.

Before reading the sealed aggregate tables, predict that errors above 10 ppm on the historical proxy can explain fewer than half the net missing hits even under perfect recovery, and predict most reach within that proxy. Compare mass and polarity groups descriptively. Separate the maximum effect of correcting every possible high-error case from the arithmetic if rankings among genuinely covered cases have equal hit rates in both panels. Check both reported sources and producer code for direct evidence about formula coverage, adduct failures, fragment treatment and polarity. Grades provide only marginal means for many 845 cells. Bound possible hits using each cell's total RR, each hit worth 1/25 to 1, exact overall hits and heads and known member/withheld subtotals where present. Report intervals as deterministic feasible bounds, not confidence intervals. Reproduce only from the two authenticated aggregate dictionaries supplied by scripts.discovery.system_shift. No individual records, raw files, candidate scores, fitting, policy changes or protected panels.

CPU only. One fixture file via cpujob 2G, one CPU, 19s bound. Minimum ~.35 CPU-s / .08 GiB for imports, predict .7–3 CPU-s and .2–.5 GiB RSS. One aggregate read via cpujob 2G, two CPUs, 16s bound. Minimum one hash and JSON pass plus several bounded integer loops (~.04 CPU-s / .03 GiB). Estimate .15–2 CPU-s, .15 GiB RSS. Total below .01 CPU-h. Zero GPU. Retain results only here.

### 2026-12-11 · Sealed marginal comparisons

37516 passed four [fixtures](../../tests/test_discovery_system_mass.py) in .06s pytest. The short queue sample did not capture representative test RSS. 37518 ran [system_mass](../../scripts/discovery/system_mass.py) from [the signed aggregate loader](../../scripts/discovery/system_shift.py) using 37485 a735770f and 37178 e424b96e. Process .249 CPU-s, .020 GiB peak RSS, Scope .010 GiB peak anonymous. The loader and arithmetic used less memory than forecast because no scientific runtime or raw table was needed.

The shortfall under discussion is in the number of owners with a correct key in 25 slots. [37485](2026-12-11_discovery_system-grade.md) has 27/845 (3.20%) and [37178](2026-12-11_discovery_assembly-rank.md) has 84/739 (11.37%). These are unweighted owner fractions. Neither score incorporates a between-panel adjustment. No paired interpretation.

* **Historical error proxy.** [The original slices](../../scripts/discovery/loss_atlas.py) use absolute raw_ppm ≤10. All 27 hits occurred among those 812 owners (3.33%, mean RR .017264), zero among the other 33. They are all public members per [36501](2026-12-11_discovery_precursor-rescue.md). Holding every other decision fixed, perfect recovery of all 33 raises the historical total to 60/845 (7.10%). That closes at most 47.8% of the observed rate gap. Matching 84/739 requires at least 97 hits, still 37 more. This rules out a mechanism exclusively losing owners in the high-error tail.
* **Exact window.** [Direct mass support](../../scripts/discovery/far_panel_release.py) tests the recorded neutral mass of each acquisition against the labeled mass within max(15 ppm, .005 Da). The tolerance changes branch at 333⅓ Da. 733/739 qualify. Only marginal counts were released, so between 78 and 84 of the hits can be within this set (10.64–11.46%). Within the 156 supported naturally absent owners, 21–24 hits. Among the 323 supported hidden members, 37–38. Among the 254 supported controls, 20–22.
* **Conditional arithmetic.** If hit rates among exact-window owners are equal, the historical panel can have at most 27 × 733 / 78 = 253.73 exact-window owners, hence ≤253. If all hits require that support the implied count is about 236. The exact 845 denominator is unavailable from these grades. The 812 proxy owners, [826 declared formula hits with another tolerance](2026-12-11_discovery_precursor-rescue.md) and 843 nonempty ballots each count different events. None supplies an exact substitute. Recovering all losses by a change to the physical window itself is untested.

### 2026-12-11 · Mass and polarity

For each owner subset the grade provides n and average assembly RR. For h hits including b heads the RR sum lies between b+(h−b)/25 and b+(h−b)/2. Intersect the resulting integer ranges across disjoint partition totals and known member and hidden hits and heads. These intervals retain all compatible counts and may include counts ruled out by exact discrete ranks. They measure incomplete reporting. No uncertainty about a future population is represented.

| Historical group | Owners | Assembly RR | Hits bounded | Hit fraction bounded |
| --- | ---: | ---: | ---: | ---: |
| Mass below 300 Da | 152 | .062455 | 12–21 | 7.89–13.82% |
| 300 to below 550 Da | 508 | .006940 | 5–14 | .98–2.76% |
| ≥550 Da | 185 | .005405 | 1–6 | .54–3.24% |
| Negative only | 94 | .023050 | 4–11 | 4.26–11.70% |
| Positive only | 544 | .013278 | 10–17 | 1.84–3.13% |
| Both signs | 207 | .022362 | 6–13 | 2.90–6.28% |

Even the lower bound on lightest-molecule hit fraction exceeds the upper bounds on the two higher groups. Within members, 5–10/97 vs 2–7/335 and 1–6/175. Within hidden, 7–11/55 vs 3–7/173 and 0/10. Polarity shows interaction with the historical mix. Negative-only RR is .004329 for 77 members and .107843 for 17 hidden, compared to .008805 for 401 and .025819 for 143 positive-only. These marginal differences do not separate chemistry, source, polarity and donor availability. The four reported groups for 37178 lack corresponding mass or polarity margins.

### 2026-12-11 · Which carrier mechanisms can fail

All four ballots use [centroids](../../scripts/discovery/far_proposer.py) and the ±max(15 ppm, 5 mDa) window via [measured pairs](../../scripts/discovery/parent_rank.py), [mixed proposals](../../scripts/discovery/cross_source_mixed.py) and [primitive mass joins](../../scripts/discovery/cross_source_search.py). Parsed adducts preserve charge magnitude, molecular multiplicity and formula deltas through [Adduct.neutral_mass](../../src/casmi/chem.py). Distinct scan centers are unioned. No alternate carrier or isotope search. Invalid adducts supply no center. A ballot without any parsed center cannot emit a route. Since 843/845 had occupied assembly positions, no more than two lacked all parsed centers. A nonempty ballot does not imply correct neutral assignment.

[Fragment projection](../../scripts/discovery/attachment_rank_evidence.py) uses m/z minus a signed proton and precursor m/z minus fragment m/z. The shared observation function treats an unparsed adduct as positive for this step. The [physical reader](../../scripts/discovery/assembly_rank_evidence.py) allows hydrogen shifts, with no explicit multicharge or alternative carrier translation. Thus a sodium or multiply charged acquisition can yield a valid precursor center while fragment interpretation remains incomplete. In [36958](2026-12-11_v33_precursor-support.md), additional same-polarity carrier substitutions rescued zero of 16 catalogue misses under another search policy. That is a separate bound. Neither the number of such acquisitions in this comparison nor a rank change from altered fragment handling can be recovered from these two grades.
