---
date: 2026-11-25
line: c3-iterate
arm: shift-motif-site
status: completed
result: "Gate missed on sealed clean-z. Shift and shuffle both reached 1/204 z_np at 25, already in the historical direct union. All arms reached 0/534 z_other at 96. Exact two-channel matches covered 99/204 z_np; annotated feasible edits covered 23/204."
topics: generation, editsearch-guided, c3-absent-truth, np-chemistry, shortcut-leakage
---

## 2026-11-25 · Formula-exact motif swaps from shifted spectral analogs

The [switch-guided beam](2026-11-24_c3-search_switch-guided-beam.md) already uses atom votes from matched donor
peaks and retains 12/204 z_np truths after nomination. The [crossover experiment](2026-11-24_c3-evolve_fragment-complement-selection.md)
reaches 15/204 in two rounds using generic fragment masses. The unsigned extent of measured precursor neutral-loss
alignment is insufficient to establish an exact-formula shift or attachment site. Test a fixed single-port edit menu
on the same guarded library neighbors, with formula-derived alignment and a route-specific prediction of which
fragments shift. Full-motif fragments distinguish positions on a retained scaffold. Two motifs with the same
composition at the same site have equal fragment-shift predictions.

### Frozen comparison

Use all 204 z_np and 534 z_other query IDs from the sealed C3 clean-z stage, retaining rows that lack an Iso-RAG
sidecar. Use its signed top-four donors, the joint metric-key, independent series and copied-acquisition veto, and
physically bound query/reference rows. Require compatible singly charged monomer carriers and agreement of the
measured and exact formula mass differences to admit shift evidence. Align mutually exclusive direct and exact-delta
fragment pairs after precursor exclusion. Count generic matched neutral losses separately.

Build a shared menu of hydrogen substitutions, bridge deletions and one-bridge motif exchanges using the existing
hand templates and motifs from the admitted neighbors for that query. Index replacement motifs by exact composition
and observed host element. Bound detached motifs at twelve heavy atoms and keep at least half the donor. Build
one/two-cut mask hypotheses with CASMI's fragment enumerator. A fully retained fragment supports no shift, and a
fragment with the retained anchor and the entire replaced motif supports the exact shift. Fragments that split the
removed motif abstain. For one-H substitutions the host atom determines the predicted channel. Visibly ambiguous
assignments receive equal weight across distinct masks. Use no held-out label to choose a donor, route or score.

Compare the same unique candidates, ranked by (a) donor order and edit size alone, (b) the same prior plus balanced
fragment evidence, and (c) the same evidence with donor-fragment masks cyclically reassigned in mass order within
physical query/reference pairs. Preserve peak weights, counts and the route menu in the shuffle. Seal the ranked
lists before truth access. Report exact molecular Reach@25 and @96 over both full pools and the subset with
localizable evidence, with paired wins and losses. Add archived direct and direct-plus-incumbent union reach as a
separate ceiling diagnostic. Count admission and annotation coverage and report how often the menu ties multiple
motifs at the same site. Export a fixed lane for the existing verifier. A proposal may be a terminal prediction.
Any subsequent parent selection still uses the strict feedback veto.

### Prediction and compute

Predict 35–100 z_np queries with an exact usable aligned pair and 10–45 with a feasible route and annotated peaks in
both channels. Predict 1–6 new z_np truths beyond direct at 96 and a net 0–3 shift wins over formula-only at 25.
Advance to GPU verification if exact reach gains at least ten z_np truths beyond the archived direct-plus-incumbent
union at 96 and the shift arm rescues at least three more z_np truths than it displaces versus both controls at 25.
The single-port mechanism alone is unlikely to reach the C3 target. Use exact reach as an upper bound before
spending verifier capacity. No GPU in the structural experiment.

At most 2,952 donor assignments and 212,544 issued rows before sharing across the three arms. The work floor is
one guarded lookup per donor row, one reusable graph decomposition per unique donor, one fragment table per donor
with matched evidence and feasible sites, and one exact metric key per drawing absent from the shared store. Expect
0.06–0.30 CPU-h (working floor 0.04) and 1.3 GiB peak anonymous memory (floor 0.45 GiB) for four workers plus
physical store metadata. Request 2.5 GiB through CPU admission. Exclude GPU leases and leave the writer watcher
independent of this structural experiment.

### 2026-11-25 · CPU admission retry

Proposal job `25628` stopped at 2.47 GiB anonymous peak before producing a slate. Its forkserver children imported
PyTorch through the physical sidecar schema import even though their tasks only enumerate graph edits. Keep the
physical adapter and output sealing in the parent process, with graph-only imports in search workers. The prediction,
input sets, menu and comparison above still apply. Predict 1.4–2.0 GiB peak anon (floor 0.7 GiB with the parent
adapter) under the same 2.5 GiB declaration. No truth read occurred.

The primary localizer scores annotated protonated/deprotonated monomers. The exact alignment census still counts all
compatible signed singly charged monomers. Neutral species and precursor water losses can change the fragment's
carrier or composition, so their shifts do not assign atom masks in this arm. A deletion also abstains when the
donor fragment retains the anchor and has already cleaved off the old motif, because deletion restores a hydrogen
there. These rules were fixed before the successful proposal or any held truth read.

Retry `25631` still stopped at 2.47 GiB anonymous peak. The shared bridge and metric caches can create their own
forkserver processes, and the observed children still mapped PyTorch. Run the entire build in one process, including
missing cache entries, so the memory budget pays for one import and avoids repeated JIT worker startup. The donor
and fragment cache work remains keyed and shared. Add the fraction of admitted donors with nonconstant site scores
and count extra routes sharing an attachment-site hypothesis; the ranking and acceptance criteria stay fixed.
Expect 0.04–0.15 CPU-h on one core and 0.8 GiB peak anon (floor 0.5 GiB); admit at 1.5 GiB with an 11-minute
attempt limit allowing for the tail of exact-key runtime. Neither failed attempt emitted a slate or read held truth.

The sealed slate is ready for the late read. The read verifies the proposal and C3/archived reference receipts, then
reads the held keys and compares matching arms at 25 and 96. It measures paired rescues and losses against both
matched controls and new hits beyond the fixed historical sets. The expected floor is one pass over the slate and
archived drawings plus exact checks for unresolved historical aliases. Expect 5–35 CPU-s and 0.7 GiB peak anon
(floor 0.4 GiB); admit one core and 1.5 GiB. The result gate remains unchanged.

### 2026-11-25 · Sealed read

| Query-level coverage | z_np (204) | z_other (534) |
| --- | ---: | ---: |
| Guarded native donors | 171 | 514 |
| Generic Iso-RAG loss-only evidence | 149 | 407 |
| Same-carrier nonzero formula delta corroborated by precursor | 164 | 495 |
| At least one donor with both direct and exact-shift pairs | 99 | 266 |
| Formula-exact edit menu | 36 | 80 |
| Feasible menu and fragment masks in both channels | 23 | 38 |
| Feasible sites with different predicted evidence scores | 20 | 23 |
| Multiple motif routes at a common site | 9 | 19 |

The shift, formula and shuffle arms each issued 639 z_np and 426 z_other distinct bag/key nominations. The
median slate for issuing queries was 10 in z_np and 2 in z_other. Their maxima were 71 and 32, so Reach@96
exhausted the menu. On z_np, Reach@25 was 0/204 formula, 1/204 shift and 1/204 shuffle. The sole reached query
was shared by shift and shuffle. At 96 all three reached it, and it was already among the 11 historical direct
hits. The union with the preceding beam stayed at 12/204. All arms were 0/534 at both cutoffs on z_other.
The historical z_other direct and direct-plus-beam supports stayed at 69/534 and 78/534. Archival unions are
coverage ceilings and were never reranked. The result misses both promotion criteria. The existing held verifier
admission accepts the 1,065 unique bag/key rows, and no GPU verifier or writer run was opened for this arm.

The native generic loss count suggests a common spectral relationship. Requiring both an exact paired read and
an annotatable edit left 23 z_np queries. Even exhausting the available edit menu added no new truth. This arm
therefore locates a support bottleneck in the combination of the native top-four neighbor slate and this one-port,
query-local motif menu. The menu audit leaves the relative contributions of those constraints open. Only one
truth entered the comparison of attachment-site scores. A more permissive verifier cannot recover a drawing absent from this menu.

The serial builder `25636` requested 2,270 distinct guarded donor drawings and produced 1,063 distinct draws
and no fragment-table overflows. It used 27.3 CPU-s in the measured proposal scope and 1.09 GiB peak anon.
The sealed read `25639` used 2.2 CPU-s and 244 MiB peak anon. The proposal code remained fixed against staged
tree `a6ed1113f35249ada3f7fc881d8d3f2d69a668d5` during `25636`. The [proposal receipt](../../data/tmp/c3_shift_20261125/slate/draws.json)
binds the raw physical stores, joint guards, ranked outputs and verifier lane. The [paired read](../../data/tmp/c3_shift_20261125/read.json)
contains the full denominators, coverage subsets and historical union results.
