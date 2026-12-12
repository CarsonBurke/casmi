---
date: 2026-12-12
line: discovery
arm: masked-partners
status: completed
result: 41316 held switch accuracy .88528 vs .76721 one-layer on 26,709 matched drawings, .79342 (3,011) and .74130 (460) when central 1 or 2 shells agree. 41330 verified graph-only transfer.
topics: architecture, inverse, neural-ranker, generation
code: scripts/discovery/masked_partners_build.py, src/casmi/inverse/masked_partners.py
scratch: data/tmp/discovery_masked_partners_20261212/
---

## 2026-12-12 · Which two sites receive which two groups?

[Atom-ion](2026-12-12_discovery_atom-ion.md) internal joint .51068 vs .51312 global. Search masked atom found the [October failure](2026-10-03_legacy_plan-one-shared-inverse-forward-model.md): visible pair distances revealed masked topology. Search matched rewire and attachment prediction found [reactive site count](2026-12-12_discovery_rel-rewire.md) and [40958](2026-12-12_discovery_biosynthesis-positions.md) where strong synthetic preference failed on surviving real alternatives. Search masked bond found [whole-graph edits](2026-11-28_specworld_gen-v3-bridge-diagnostics.md). This [pretraining attempt](../ideas/atom-ion-foundation.md) transfers contextual representations to supervised training. It does not reprice completed candidate graphs by synthetic likelihood.

Use only [41207](2026-12-12_discovery_atom-context-store.md) unique graph CSR for FIT. No scores, labels or measurements. Split by drawn elemental composition, attached hydrogens and total formal charge. Hold one in 128 hash buckets for diagnostics. For each connected graph enumerate two disjoint non-ring edges a–b ... c–d whose central endpoints b,c have identical nine atom fields and edges have the same order, conjugation and ring code. Remove both bonds. The resulting three components support the alternate connected graph a–c and b–d with the same formula, atom codes and typed degree counts. This does not certify sanitization after reassignment. Exact local electronic states may depend on chemistry beyond the fields. Reject pairs if either the two anchoring sites or the detached roots have equal six-hop rooted refinement signatures on the cut graph. These ties cannot be resolved by the proposed message-passing trunk. Take one distinguishable pair per drawing when possible. Otherwise sample one non-ring edge to support auxiliary partner matching. No attempt on all-ring structures.

Train a symmetric pairing discriminator from the four isolated endpoint embeddings. If all endpoint fields alone are visible, equal b and c force a tie regardless of scoring map. Report accuracy over this condition and the stricter one- and two-hop equal-root-signature strata. Use separate in-batch opposite-end retrieval as denser context supervision, including single-cut graphs. Keep original atom fields and all uncut edges. The missing degree reveals a port but cannot label its matched partner in the switch comparison. Report acquisition-free diagnostic only. For transfer issue the 41275-compatible graph trunk without auxiliary scoring heads. Predict .62 on seen-field balanced switches, .56 on one-hop equal sites, .53 on two-hop equal sites. I expect many catalogue choices to be arbitrary. In-batch NLL should beat log of eligible count by >.5 nat. On future paired supervised fine tuning I predict a small positive within-formula effect (+.008 RR), with uncertain direction for out-of-family spectra.

Profile first 131,072 authenticated unique graph rows before full allocation. Read and hash existing immutable byte columns, no chemistry derivation. Expect ≥25% matched pairs, ≥3% matched through one hop, and ≥90% at least one bridge. CPU fixtures 7 CPU-s dominated by JIT, .7 GiB RSS and 2 GiB cap 32s. CPU profile 10 CPU-s including JIT and all signed file hashes, 1.2 GiB RSS, .75 anonymous vs one 1.19 GB hash, 30 MB active slice plus .45 GiB interpreter. 3 GiB cap 37s guard. Full CPU projection estimate 40 CPU-s/ .011 CPU-h before profile, vs at least 150M bonds, 137M atom reads and per-match root refinements, 2 GiB RSS, .8 anonymous vs .45 interpreter, bounded scratch and 46MB rows. Use ≤4 cores. Training budget, fixture predictions and stops before queue.

### 2026-12-12 · 41300 profile

131,072 FIT drawing prefix 130,492 eligible, 45,621 paired, 3,776 one-hop equal and 314 at least two-hop equal. Only 236 held switches in this prefix. 4.97 CPU-s, .95 GiB RSS, .49 anonymous. 0.354s signed input loads and 1.057s JIT, .0264s projection on four cores. Scale the projection to ~1.15s before mix changes. Full job 11 CPU-s vs ~5s projection and ~4s imports/authentication, 2 GiB RSS and .6 anonymous. Four CPUs 3 GiB 28s guard. Hash whole elemental compositions into one held bucket, each drawing selected once irrespective of menu frequency. One shuffled order over eligible switches per drawing, first resolvable one. Synthetic direction and control tests exercise chain order reversals, alternate traversal roots and symmetric cases.

### 2026-12-12 · Fixture distinction

41301 passed the orientation and composition check. The intended depth-two chain also admitted a different pair at two interior edges distinguishable in one hop. Close the interior as a cycle in that fixture, leaving the two outside bridges as the unique choice. No builder change. Same fixture budget.

### 2026-12-12 · 41302/03 signed views and model

41302 both CPU fixtures passed. 41303 [projection receipt](../../data/tmp/discovery_masked_partners_20261212/receipt.json) 13.65 CPU-s, 2.05 GiB RSS and .53 anonymous. Among 5,719,427 FIT drawings, 5,718,519 bridge-bearing, 3,586,790 paired, 391,925 one-hop equal central sites. Holdout 26,709 paired, 3,011 at least one-hop equal, 460 two-hop equal. The prefix profile underestimated paired coverage. Every row uses native unsigned-byte indices, e1,e2,a,b,d,c, 8×first anchor separation depth + tip separation depth, composition bucket. e2=255 for singles, both 255 ineligible. Clear both hidden edge endpoints and the bond before all graph computation. Retain all nine atom fields, including the missing degree clue.

Port head is a symmetric normalized indefinite product, contrasting the two pairings within a molecule. Train two-way in-batch InfoNCE on all active hidden edges plus 2× matched softplus, with an independent prediction head on detached one-layer states trained on the same matched softplus. The one-hop control shares first-layer features but cannot backpropagate into them. No simultaneous spectral objective. CPU fixtures check exact invisibility of changing hidden edge endpoints, switch antisymmetry, single-cut handling and isolation of auxiliary heads. 6 CPU-s, .8 GiB RSS at .5 interpreter minimum, 2 GiB cap 30s. Real GPU profile use 96 full B1024 updates and representative widths, one complete held read. Prior 41275 7.06ms including other spectral objectives. Expect 10 GPU-s and ~12 CPU-s including load, JIT and graph capture, 2.2 GiB RSS /1.3 anonymous vs .8 interpreter and streamed hashes. 4 GiB host 13 GiB device and 42s guard. 6×~.3M graph params ×6 FLOP ×1024×26 tokens ×96 gives ~27 TFLOP or .14s at 200 TFLOP/s before activations, optimizer and full evaluation. Profile does not emit a checkpoint.

### 2026-12-12 · 41308 and 41311 training decision

41308 three fixtures passed. [41311](../../data/tmp/discovery_masked_partners_20261212/profile.json) 98 updates including width captures. 4.60s elapsed, 7.79 CPU-s, 2.16 GiB RSS, 1.53 anonymous, 5.98 GiB device reserve. No power sample during this short attempt. One composition bucket holds 42,858 eligible drawings. After the profile only, matched accuracy .7193 vs detached one-layer .6705, first-shell equal .5912 vs .5000, second-shell equal .5261 vs .5000. Pairing NCE 6.854 vs 7.416. This supports full pretraining but remains unrelated to held ion performance. Criterion fixed before full training: minimize all matched-switch holdout logistic loss, one read after each of four cycles. Transfer only 41275-compatible atom fields, input, edge table, graph layers and graph norm. Forget both auxiliary heads. Predict >.75 balanced switch accuracy, >.62 and >.55 with one and two shells equal. Strong synthetic results need not improve retrieval. For this task no held structure or measured scan serves as a negative.

5,675,661 teaching drawings, 5,543 updates/pass. Real profile L=24/32/48/64/96 3325/2034/173/8/3 steps at 8.81/9.79/16.64/19.50/32.81 ms. Forecast 214 GPU-s / .062 CPU-h vs 4 passes × ~150M exposed atom tokens × ~1.77M dense parameters ×6 FLOP or ~32s dense floor at 200 TFLOP/s, plus attention, backward and optimizer. Even the larger width training profiles fit 5.98 GiB reserve. Allow 8 GiB device, 3 GiB host, 2 CPUs and 326s guard for neighboring training activity, predicted RSS 2.2 GiB / 1.55 anonymous vs .8 GiB imports and authenticated staging. Stop at four, no test-by-checkpoint exercise on the spectral panels. Use the same code as 41311.

### 2026-12-12 · Release policy

41316 running. [Transfer helper](../../scripts/discovery/masked_partners_release.py) checks the source recipe, selected epoch, checkpoint digest and exact trunk names and shapes before copying parameter values. Keep all optimizer references and fresh spectrum and readout weights. Tests verify rejecting a donor with extra head keys. Repeat 41308 fixture budget with transfer test (2 GiB cap, 30s, 7 CPU-s, .8 GiB RSS). Separate signed-transfer read after the fit, 2 GiB 24s 5 CPU-s / .8 GiB RSS vs import minimum 2s / .5 GiB and 7MB model reads.

### 2026-12-12 · Shared admission adjustment

41317 four CPU fixtures passed .49 GiB anonymous. 41313 sharing with 41316 measured about 7.74s for 484 batch steps vs 41275 ~3.6s, while concurrent board samples average 517–525 W and 100% kernel occupancy. Use 2.1×214s + 8s fixed margin = 457s guard for 41316 if fully overlapped, no change to the four-pass work limit. Compare actual step costs and contention after completion.

### 2026-12-12 · Orientation and composition audit

Two passes gave all .8715 and first-shell-equal .7775. Independent CPU held check of every pair before releasing the selected trunk. Compute components by joining all retained edges, require exactly three components, original hidden endpoints pointing to the actual hidden bonds, both alternatives connected with unchanged typed degrees, identical central root fields and hand-check the first-shell equivalence via direct neighbor multisets. Report diversity of held elemental compositions to qualify precision. Expected 9 CPU-s, 2.1 GiB RSS including file mappings, .7 anonymous vs .5 interpreter and bounded graph slices. 3 GiB cap 35s guard. No selection or extra spectral checks.

### 2026-12-12 · 41323 independent adjacency test

[41323](../../scripts/discovery/masked_partners_audit.py) 4.20 CPU-s, 1.00 GiB mapped peak, .45 GiB anonymous. Every one of 26,709 held switches satisfied original edge addresses, matched bond labels and central fields, exact three connected components after deletion, central components connected to both sites, and one-hop equality by direct neighbor multiset. Across these drawings there are 589 elemental compositions, largest 1,283 and inverse concentration 62.42. Assignment accuracy is per drawing. Treating all 26,709 as independent would understate uncertainty. Two later style-only changes to this audit bind the local component variable explicitly and use membership syntax for the two edge indices.

An independent review traced traversal order, disconnected ports, held composition, shell handling and transplant parameter identity. The one-layer probe uses detached first-layer states from the shared full model and its own binary head, with no partner retrieval loss on that head. This is a probe of a representation. The pretraining dictionary includes unlabeled structures from the internal 4,008 family validation menus. Such a downstream internal grade is transductive for graph identity. The 41316 pretext holdout remains split by elemental composition, independent of the downstream supervised split. No measurement quality, predicted structure coverage or final-panel judgment follows from this comparison alone.

### 2026-12-12 · 41316 pretraining and 41330 signed transfer

[Training receipt](../../data/tmp/discovery_masked_partners_20261212/fit.json) 47efecd94193b2d42b23cec948f44911cfb66732badeaccb40e1b89bad02698e. 5,675,661 teaching drawings per pass, four complete passes, 22,172 updates. 210.92s, 213.91 CPU-s, 2.07 GiB RSS, 1.52 anonymous and 5.98 GiB allocator reserve. Board power ~524 W, sampled 100% active, largely overlapping atom-naive then atom-crop. Contention therefore included in elapsed cost. No additional time needed after the guard change. 41330 verified the selected [trunk](../../data/tmp/discovery_masked_partners_20261212/trunk.pt) in a fresh AtomIon, 2.91 CPU-s, .97 GiB RSS, .54 anonymous. Exact 1,801,796 parameters, 7,216,404 checkpoint bytes and 52,981,418 total bytes retained.

| Held drawing quantity | Pass 1 | Pass 2 | Pass 3 | Pass 4 |
|---|---:|---:|---:|---:|
| Switch logistic loss | .3100 | .2773 | .2593 | .2496 |
| Full switch, n=26,709 | .85009 | .87154 | .87944 | .88528 |
| Detached first layer | .75549 | .76441 | .76665 | .76721 |
| Identical first shell, n=3,011 | .73863 | .77748 | .78479 | .79342 |
| Identical first two shells, n=460 | .64130 | .73043 | .73043 | .74130 |
| First shell equal, detached tips also equal-field, n=153 | .64052 | .75817 | .72549 | .73856 |
| Bidirectional partner NCE | 5.8077 | 5.6364 | 5.5529 | 5.5085 |

Selected pass four by the lowest switch logistic loss. Uniform in-batch NCE 7.4160. A margin within ±1e−5 receives half credit. The detached one-layer classifier ties on the equal-first-shell cases by construction. More distant chemistry is informative for this matched conditional in the catalogue. Parent context can still enter through adjacent conjugation and other uncut electronic fields. Root refinement excludes unresolved symmetries, and the mask generator does not establish that the alternate bond arrangement would survive chemical sanitization or reach a ranking menu. Spectrum transfer is a separate test. To use the initial state call [masked_partners_release.apply](../../scripts/discovery/masked_partners_release.py) on the live AtomIon with the full receipt pin before supervised training. The release contains no matching head.

### 2026-12-12 · FIT topology audit

[41382](2026-12-12_discovery_atom-bridge-store.md) independently computed lowlink bridge status from all 149,139,576 native FIT graph edges. Zero discrepancies with stored non-ring indicators. The single W1 exception is outside this pretraining dictionary.
