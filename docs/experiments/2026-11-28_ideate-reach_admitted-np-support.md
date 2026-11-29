---
date: 2026-11-28
line: ideate-reach
arm: admitted-np-support
status: completed
result: "In 193 clean V5 K48 z_np misses, two have a witnessed ≤6 edit path in the four nearest admitted Morgan donors (177 certified farther within K4), and one reaches under the one- or two-addition tailoring grammar. MassSpecGym adds 19/204 over clean V5 K48 (95% CI 5.13–14.29 pp). No tailoring hit on 416 W1 C3 OOF parent misses."
topics: c3-absent-truth, generation, np-chemistry, data-sources, retrieval-recall
scratch: data/tmp/ideate_reach_20261128
---

## 2026-11-28 · Predictions before reading outcomes

Use 204 clean z_np and the 739 historical guarded donor-disjoint W1 C3 queries. Preserve the nested
410 far-only W1 Writer cohort. The source roster is the 320,401 signed, spellable NP prior rows. Exact keys
and nonempty shared Murcko scaffolds are excluded from this roster. The six-edit donor mask applies to
the separate retrieved context, whose cohort receipt certifies distance on a finite donor prefix.

1. **Open generation.** Predict fewer than 25% of clean z_np K48 misses have a witnessed ≤6 atom/bond/label
   edit path to a top-four Morgan neighbour. Predict z_np misses still have >65% truth-structure Forward-v4 TIC
   mass support on average. Broad close-donor coverage or little residual spectral constraint would weaken the
   case for a generator composed from smaller spectral hypotheses. A Morgan shortlist supplies upper bounds on
   the whole-roster nearest distance. Use the full roster heavy-element composition screen for global lower bounds.
2. **Tailoring.** Predict fewer than 10/204 z_np truths can be added to the clean V5 K48 output by one or two
   additions of named groups from this roster. Twenty or more incremental exact paths would overturn the low
   priority for this menu. Predict a higher fraction of reachable glycosides than nitrogen heterocycles.
   Reverse disconnect and look up the resulting key in the fixed roster. Confirm the path from the admitted drawing
   to the target key at its audited formula. Count one and two additions separately.
3. **Catalogue.** Predict at least 15 of the 20 MassSpecGym incremental 10 ppm keys remain outside the clean V5
   K48 list. Fewer than 10 would weaken the standalone supplement. The signed open-catalogue receipt supplies
   pre-score structure membership. W1 masked keys already in the live index remain a simulation.
4. **Second-pass challenge.** Predict that right-spectrum versus matched-foreign formula reach still separates
   after accounting for the incumbent reserve, but that the existing exact product-ion core is present for
   fewer than 10% of z_np misses even where formula routing worked. Those results would reject a mandatory
   exact spectrum-derived anchor. Reuse signed formula-swap and product-ion archives, intersect across them
   only if keys and populations match, and report disjoint aggregates otherwise.

CPU floor: gather one packed fingerprint per admitted row (~82 MB), compare once per roster/query pair,
   evaluate at most four cached graph pairs per truth, and generate reverse products once per distinct truth drawing.
   No forward menu is required before a reverse key match. Forecast 45–230 CPU-s, floor about 25 CPU-s.
   Predict .65–1.4 GiB peak anon (floor .33 GiB including packed FP, query rows, graph working set and runtimes).
   Declare two CPU slots and 2.5 GiB through cpujob, zero GPU and no fit. The separate truth-side joins
   project only the published columns and should take <10 CPU-s.

### First attempt

Job 29805 stopped at Numba compilation because its inline popcount reduction used a generator
expression. Reuse the compiled shared bit-count helper and rerun the identical read. No outcomes
were produced. Measured peak anon was .88 GB including job startup and fingerprint gathering.

### Audit result

Job 29806 was cancelled after identifying that unrestricted keying dominated the reverse lookup.
Job 29813 intersected the signed formula and skeleton certificates before metric-keying and checked
forward product keys only on matching skeletons. It used 26.68 scoped CPU-s, .915 GB peak anon
and 2.38 GB peak including cache, with no GPU. The compact source and output proofs are in the
[audit receipt](../../data/tmp/ideate_reach_20261128/audit.json). The [reduction receipt](../../data/tmp/ideate_reach_20261128/summary.json)
binds the signed Writer, borrowed formula ranks, historical parent, Forward-v4 physics and source tapes.
Both scripts are retained beside their receipts. All source metadata used here were already available locally.

The clean V5 z_np K48 miss set contains 193 queries. Two of those have a ≤6-edit upper witness among four
nearest Morgan donors, and the minimum lower bound among those four exceeds six in 177. The full-roster
heavy-element lower bound certifies no target globally farther than six. The truth-side Forward-v4 mass
support is 78.17% TIC across 192 usable misses, above the registered 65% threshold. A forward mass match is
a feasibility read on the known truth, so no localization result follows.

One of the 193 misses has an exact named addition path, with an equivalent two-addition path, confirming
the small-tailoring prediction. Its witness has methoxy/hydroxyl/methyl chemistry and a nitrogen ring. There are zero z_np
recoveries in the glycoside group, so the directional glycoside-versus-nitrogen prediction missed. W1 has 13/739 reachable at depth one and 23/739 at depth two,
all outside its 416 Stage 2 OOF parent misses. MassSpecGym yields 19/204 unique additions over clean V5
K48, above the 15-key prediction. All ranks use one exact metric key per query. H2 stayed sealed.

Focused idea-validator checks require one test file and repository validation. Forecast under 20 CPU-s per
command, floor 3 CPU-s each for test and Git history startup, <.7 GiB peak anon. No experiment code or
serving paths change.

### Shared-cache parity prediction

The later nested-fragment test exposed that explicitly choosing the worktree source also
chose a worktree-local default cache for the first census. The first measurements use the
same chemistry functions, but a small duplicate cache was filled instead of reusing the main
cache. Replay the unchanged assay with `CASMI_CACHE_ROOT` bound to the main cache.
Predict identical per-query and operation tapes. A difference in any metric or witness
requires localizing the cache/code discrepancy before using either result. Keep both receipts.
The known floor is ~25 CPU-s for the exact packed fingerprint scan and projected comparisons.
Forecast 20–65 CPU-s and under 1.3 GiB peak anon with two CPU slots, a 2.5 GiB cap and 100s.
Zero GPU and no fits.

Shared-cache job 29853 hit its 100s attempt limit after 400 rows with .97 GB anon
and frequent file-cache reclaim. It did not produce a result. Batch the skeleton-filtered
reverse metric-key lookups, and batch each of the two forward verification stages.
Use the same graph bounds and identical stored representatives. This removes repeated
value-store lookup and lock overhead without changing the lookup keys or forward path.
Expect identical outputs, 20–70 CPU-s and .9–1.4 GiB anon. Allow 175 wall seconds and
a 4 GiB cap to avoid eager reclaim of mapped pages. The floor is ~25 CPU-s.

### Shared-cache parity result

CPU 29868 reproduces both `audit.parquet` and `paths.parquet` byte for byte with
the main shared cache. The batched work used 24.95 scoped CPU-s and .97 GB sampled
anon, with 3.80 GB including mapped pages. The first result and its evidence
survive the cache-binding correction. The duplicate 3.7 MB task-local cache
was removed after verification. All new jobs pass the main cache root explicitly.
[Parity receipt](../../data/tmp/ideate_reach_20261128/main-cache-parity/audit.json)
