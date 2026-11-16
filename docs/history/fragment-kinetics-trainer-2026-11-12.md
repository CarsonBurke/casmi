# Fragment-kinetics trainer: single-trainer design (2026-11-12, e2s-build)

This is the trainer for the scorer in `fragment-kinetics-design-2026-11-11.md`. It is shaped by four
requirements from E3 (ABLATIONS "E3") and by the lead's cost standard: compare every cost with the hardware,
not with a limit. A read-only red-team review changed the first draft; its findings are folded in and marked
[R].

No GPU training starts until this design is accepted. Every number below comes from a named job. Anything
not measured is marked "estimate" or "unmeasured".

## 1. Measured starting point
### E3 (jobs 19770-19779; `data/tmp/e2s_20261109/e3/read/read.json`)
**Discriminative gain against generated rivals** (np/pub C2/C3 macro): rank - mle +.108 ± .013.
- Swap control (320 np/pub queries): +.068 with own spectra, +.030 ± .008 with a same-formula donor's spectra.
- The donor-surviving part is a candidate-only cue.
- The spectrum-dependent parts are rank - mle +.038 ± .020 and rank - base +.009 ± .023.

**The likelihood-only arm also regressed** [R]. mle - base was:
- -.041 on np/pub generated rivals;
- -.045 on the e180 macro over all rivals;
- -.051 on e180 generated rivals.

About 60 % of the rank arm's -.076 on e180 is therefore already in the likelihood-only regime: 24k molecules, learning rate .25x, EMA. It is not caused by the ranking loss alone.

**NLL.** The +.19 nats is a training-set NLL gap (.072 vs -.121 at step 9,000). The mle arm's training NLL fell while its A3 RR fell. No held-out NLL was measured.

**Coverage.** e180 truths were 18 % of training molecules (4,264 / 23,916), so e180's regression is not a coverage gap.

### Training data shape (CPU probes, 2026-11-12)
- **Formula groups.** Of 262,318 fwd-v2 training molecules with a formula slice:
  - 238,117 (91 %) share their formula with another training molecule;
  - group size per molecule: median 20, quartiles 5 / 67.
- **Same-formula training molecules per A3 query** (2,212 truth-formula queries), share with at least 1 / 4 / 8:
  - all: .84 / .62 / .46;
  - e180: .96 / .88;
  - np/pub: .76-.88 / .50-.61.
- **Reach v4 rows** (parts 0-10 sealed): 45,056 owners, 11.87M rows, 2.5 % of them database rows the generator reached.

### Cost per row against the hardware
Jobs 19783, 19785, 19788. Rows are fragcost's 8,105 rows (40 val queries × up to 256 rows, 18.4 spectra per row). The machine is an RTX 5090 with 24 cores. CPU numbers are single-core, taken while 19781 held 6 workers.

| stage | measured µs/row | hardware bound µs/row | gap and cause |
|---|---|---|---|
| Fragment enumeration (RDKit, once per structure) | 960 (1,450 under heavier load) | not established | per-call RDKit; done once per unique structure into the packed store, never in the loader |
| Store slicing (fragments, formulas, bonds, atoms) | 2.7 | ~1 (memcpy of the row's arrays, estimate) | none; this is what the loader should be |
| `item_table` (17.0 µs × 18.4 spectra) | 313 | ~14 after dedup | 22.6x repetition: candidates of one query share subformulas |
| `match_peaks` (75-110 µs × 18.4 spectra; two runs, 1.7x spread under load) | 1,380-2,020 | ~10 µs/call as a sorted merge (estimate); ~8 per row after dedup; ~0 on GPU | per-peak, per-item-column binary search; repeated per candidate. **About 100-250x in total** |
| `Collator.__call__` Python loops | 551 | ~100 (filling ~1 MB of buffer per row at ~10 GB/s, estimate) | per-spectrum Python field writes; the static buffer's pair fields |
| Collation total, 1 process | 2,450 | ~100-150 | ~20x |
| Loader at 6 workers (wall) | 476 (19783) / 514 (19785) | | under GPU's 635, so the rerun was GPU-bound (loader wait 0.17 s of 5.47 s), but with only 1.2-1.3x headroom |
| Host-to-device copy (56.5 MB per batch, 0.98 MB/row) | overlapped | 20-40 at 25-50 GB/s (PCIe unmeasured) | buffer is mostly padding (below) |
| GPU forward (compiled, bf16, CUDA graph) | 635 (29k pairs/s) | 114 at the measured 235 TFLOPS bf16 matmul, on padded FLOPs | 1,553 GFLOP per static batch; 140 batches in 5.15 s = 42 TFLOPS (18 % of peak). Padding share unmeasured, so the useful-FLOP gap is larger than 5.6x |

**Correction to my FRAGCOST report.** Yesterday's 555 rows/s loader and 1.45 ms enumeration were taken under concurrent load. The rerun is GPU-bound. Even so, the matching path is roughly 100-250x off its bound once its repetition is counted, and the GPU step runs at 18 % of matmul peak on padded work.

### Step 0: zero-training PMI check (jobs 19794, 19801; `data/tmp/e2s_20261109/pmi0/pmi_check.json`)
fwd-v2 as it is, on the 882 selection-set (val) queries: truth + top 64 slice rows + up to 32 generated rows. The
bank holds up to 8 same-formula fwd-v2 training molecules, one spectrum each per query spectrum (same adduct, nearest
collision energy). The swap read uses the first bank molecule's spectra. RR@25 with expected ties, all rivals:

| score | own | swap (donor spectra) | own - swap (n 706) | own - raw, banked queries (n 681) |
|---|---|---|---|---|
| raw u | .663 | .077 | .595 ± .016 | |
| ctr_half: u - ½ mean over {x} ∪ B | .508 | .064 | .550 ± .017 | -.052 ± .009 |
| ctr: u - mean over {x} ∪ B | .430 | .048 | .468 ± .016 | -.149 ± .013 |
| pmi: u - logsumexp over {x} ∪ B + log n | .387 | .045 | .418 ± .017 | -.204 ± .014 |

Chance for the swap read is about .04. Near-16 rivals give the same ordering (own pmi - raw -.160 on banked queries).

- My prediction was wrong. I expected pmi - raw between -.02 and +.04.
- Bank normalisation does remove the structure-only part: swap falls to chance. But the own read falls far more.
  Every amount of centring also shrinks the spectrum-dependent own - swap gain.
- At zero training no bank normaliser beats raw u. The structure-only part is small: swap .077 against chance .04.
- **Noise or signal? (job 19805, `pmi0_big`).** Setup: banks of up to 48 molecules, 25 candidates (truth, top 16, 8
  generated), so the swap read's chance level is ~.15. Own RR by bank size:

  | bank | n | raw | ctr_half | ctr | pmi |
  |---|---|---|---|---|---|
  | 4-15 | 217 | .682 | .630 | .534 | .490 |
  | 16+ | 234 | .842 | .810 | .764 | .721 |

  - A larger bank halves the loss: ctr loses .15 at 4-15 and .078 at 16+. So noise from too few spectra is
    about half of the loss.
  - The other half stays. Raw also keeps the largest own - swap gain: .523, against .432 for ctr and .392 for pmi.
  - I predicted -.06 to -.01 at 16+. That was wrong, though only just.
- **Conclusion for requirement 1, for the lead.** With fwd-v2 as it is, cancelling the per-candidate term costs
  rank at every bank size measured. The structure-only part it removes is small: swap .217 against chance ~.15
  here, .077 against ~.04 in step 0. The proposed fallback:
  - rank on raw u;
  - make the swap read a gate on every checkpoint: own - swap must not fall, and swap must not rise over base;
  - keep the explicit prior head separate (section 3).

  The other option keeps the pinning penalty in training only, at a small weight, and tests it as an arm against
  that fallback.
- **Lead decision:** rank on raw u, with source parity, the swap gate and a separate prior head (section 3).

## 2. Loader: slicing only; spectrum work on the GPU
1. **Packed store.** Holds everything that depends only on the structure, once per unique structure:
   - fragments;
   - formula table with masses, plus their sort order;
   - bonds and atoms;
   - shortest-path codes as uint8 (today they are int64, recomputed per batch).

   Spectra, epochs, rivals and groups all share it. Enumeration happens only in the store build (CPU, mlq).
   - Disk: 32 KB per row; 394 GB free, shared. The reach rows alone would need ~380 GB.
   - Budget: ≤ 60 GB of new rows (~1.9M).
   - Build time: ~9-15 min at 16 workers (estimate; 0.96-1.45 ms/row).
   - E3's 11 GB store can be deleted (mine).
   - **Generated rows from parts (lead, 2026-11-12).** e2s-reach is redesigning rows as an edit (core id, site,
     substituent id) plus atom and bond arrays built from pre-parsed parts. The store takes those arrays
     directly; no SMILES round trip. Row contract to be agreed with e2s-reach.
   - **Composed enumeration (to evaluate, not built).** Enumerate each core and each substituent once. A product's
     cut sets of size ≤ 3 are then the unions of core cuts, substituent cuts and the attachment bond, so its
     fragments compose from the parts' fragments with their open valences. Only cut sets that span the attachment
     need new work. Two things to measure: the share of product fragments that spans the attachment, and the
     composed rows' agreement with `process_smiles`. If it holds, store cost per generated row becomes a part
     reference plus the attachment-spanning fragments, not 32 KB.
1b. **Tautomers: every row is read as drawn; there is no tautomer work per row, at training or at serving.**
   Measured on 3,000 rows per source (`scripts/e2s/tautomer_check.py`, job 19799, `data/tmp/e2s_20261109/tautomer/tautomer.json`; CPU under load ~65):

   | source | drawn ≠ canonical tautomer | canonicalise, ms/row mean / p50 / p99 |
   |---|---|---|
   | training truths (E3) | .074 | 10.6 / 1.2 / 267 |
   | nearest database rows | .051 | 8.8 / 1.0 / 189 |
   | natural-product rows | .101 | 7.5 / 1.0 / 173 |
   | uniform isomers | .074 | 8.8 / 1.4 / 203 |
   | one-edit generated (E3) | .116 | 13.0 / 1.5 / 276 |
   | reach v4 generated | .027 | 12.1 / 1.8 / 198 |
   | reach v4, database compounds reached | .013 | 5.3 / 1.1 / 61 |

   - **Serving.** Canonicalising the hidden set's 4.58M rows would take ~12-13 CPU-hours at ~10 ms per row, plus
     ~3x more on Kaggle's vCPUs. Per-row canonicalisation at serving is therefore out.
   - **Tautomer-invariant input** (skeleton plus mobile-H groups), probed with RDKit's `HetAtomTautomer`
     hashes on 2,000 rows per source (`/var/tmp/e2s_build/taut_hash.py`, inline):
     - it costs 0.22-0.89 ms per row (v1/v2);
     - it agrees between the drawn and canonical forms for only 41-54 % of the rows where they differ.
     - So it is neither cheap nor invariant. A mobile-H featuriser would also have to change fragment
       enumeration, because the fragment H counts become ambiguous. Rejected.
   - **Canonical parts.** Reach already canonicalises once per seed structure: its cuts take the canonical
     tautomer, 14 ms per seed, 660k structures. That is why its rows are 97-99 % canonical. Nothing to add.
   - **Database rows canonicalised once in the store.** 90.8M rows at the measured 5-13 ms is ~130-330 CPU-hours.
     That cost is not justified by the measured effect (below). Not queued.
   - **How much the drawing moves the score** (M2: fwd-v2 on the 222 truths of 3,000 whose drawing is not canonical):
     - per-spectrum |Δ log-likelihood| p50 .11 nats, p90 .62;
     - per query, summed over spectra: p50 .80, p90 8.0, against a p50 margin of 1.95 to the best of 12 nearest
       database rivals;
     - the form flips whether the truth beats that rival for 26 % of these queries, which is ~2 % of all queries.
       The drawn form wins more often than the canonical one (.705 vs .659), so canonicalising would not have helped
       fwd-v2.
   - **Label cue.** Truths are drawn non-canonically at .074, reach rows at .013-.027. A model could learn
     "non-canonical drawing → truth" against reach rivals. The ceiling is ~5 % of truths, and it holds only
     against reach rows. It is measured, not designed out: at each checkpoint the M2 read is repeated on the same
     222 pairs (forms already in `tautomer/store`, so nothing is canonicalised again). The trained model's drawn -
     canonical gap and flip rate are compared with fwd-v2's (.11 nats per spectrum, 26 %). A growing drawn -
     canonical advantage on truths is the cue.
   - **I withdrew one approach after the lead's stop.** My first group-builder canonicalised every training row,
     enumerating tautomers per row for augmentation (job 19804, cancelled by the lead). It is gone from
     `casmi.e2s.kgroups`.
2. **Item tables and peak matching move into the GPU step.**
   - The item table is elementwise: formula mass + a constant per item column.
   - Matching is `searchsorted` of the spectrum's peaks into each group's sorted subformula masses, per column, with a fixed cap of hits per (peak, column). That keeps the shapes static for the CUDA graph.
   - This removes the 1,700-2,300 µs/row of CPU matching and table building entirely. It also deduplicates naturally, because the GPU works on the group's distinct subformulas.
   - [R] Groups of 32-64 mixed-source rows share fewer formulas than 200-row database slices (22.6x). The group-shaped redundancy is to be re-measured; it now sets GPU memory, not CPU time.
3. **Loader work then is slicing plus concatenation** into the static buffer, with `__call__`'s per-spectrum Python loop vectorised. Target: ≤ 10 µs/row on one core, under 1/20 of GPU time per row at 6 workers.
4. **GPU step.** Kept compiled, bf16 and CUDA-graphed with fused static batches.
   - Measure the useful-FLOP fill of the static shape (real pairs over slots).
   - Pack by sorted cost to raise fill.
   - Target ≥ 35 % of matmul peak on useful FLOPs, reported per run.
5. **Tests.** On single-candidate groups, the GPU matching reproduces `match_peaks`' (peak, item, Δm/z) sets exactly, and the per-candidate likelihood equals `Collator` + fwd-v2's to float tolerance.
6. **Gate before training.** Loader µs/row and GPU µs/row are measured on group-shaped batches under the load at that time, and the table above is refilled. The loader must not bind: loader wait ≤ 5 % of wall.

### Step-1 gate result (job 19825, `data/tmp/e2s_20261109/fragcost/loader_gate.json`): **failed on the loader**
The machine was heavily loaded (load average 60-65 on 24 cores), so the single-core numbers are inflated. Relative
numbers are taken within one process.

- **Equality.**
  - The old Collator path vs the new path on 10,334 spectra: max |Δ spec_ll| 1.0e-5 in fp32 and .015 in bf16.
  - The tests pass, 13 of them, including the compiled and CUDA-graphed matching (job 19809).
  - fp16 vs fp32 on the new path: max .045 nats per spectrum, all finite. bf16 vs fp32: max .49.
- **GPU.** fwd-v2 plus device matching runs at 666 µs/row on fragcost's shape (matching's own share was not
  separated in this run). On the group shape (4x the spectra per row) it is 3,188 µs/row, ~37 µs per pair as
  before. Pair-slot fill is .69-.71.
- **Loader: the target is missed by ~1,000x.**
  - One process: 12,455 µs/row on fragcost and 26,282 µs/row on the group shape, against a target of ≤ 10.
    Loader wait is 62 % of wall (fragcost) and 34 % (group).
  - An inline A/B on the same 10 batches under the same load: new 14-16k µs/row, old `Collator` 18k µs/row.
    So the new loader is only ~1.2x faster.
  - **Cause** (corrected by a field-size and per-section profile, 2026-11-12, at load ~85).
    - fragcost's batches hold ~63 rows but up to 576 molecule copies. Each (row, ≤4 spectra) unit carries its own
      copy of the molecule, as `score_items` does, and a row has up to ~40 spectra.
    - The 67 MB buffer is mostly fragment slots (25 MB), pairs (15 MB) and item rows (14 MB).
    - Time per row by section:

      | Section | µs/row |
      |---|---:|
      | fragment slots | 4,100 |
      | pairs | 4,200 |
      | item rows | 1,100 |
      | everything else | ~1,100 |

      Each section is fancy-index gathers and scatters at ~25 ns per element, under load.
  - **Fix (the lead's "share work within a query", applied to the loader too).**
    - The loader ships each distinct molecule once and each distinct spectrum once, as compact per-molecule and
      per-spectrum arrays, plus an (instance → molecule, spectrum) table.
    - Its only bulk work is contiguous slice copies.
    - The compiled step scatters the compact arrays into the padded layout and expands the instance-shaped fields
      on the device: item rows, pairs, peaks and edges.
    - Bytes shipped per row fall to about the packed record (35 KB on fragcost). The molecule encoder also runs
      once per molecule instead of once per unit.
- **Edge overflow** (new). The GPU pass dropped 288,684 edges on fragcost (~2.3k per batch over 128 batches) and 70,008
  on the group shape. The CPU Collator splits a batch whose edges do not fit. The device matcher cannot know the
  count before matching, so it drops and counts the excess. The equality sample happened not to overflow.
  Fix: size the edge capacity from measured edges per peak with headroom, and assert zero overflow per run
  (counted in-graph, read every N steps). The hit cap of 4 overflowed twice.
- **Pack.** 1,434 µs/row (gate) and 639 µs/row (kgroups profile), against ~3 µs/row of memcpy. `pack_store` is a
  per-row Python loop with per-row `pair_codes`. To be vectorised. This matters at serving too, for the new
  rows packed on Kaggle.

### Step-1 re-gate (job 19848, gate v2c, `data/tmp/e2s_20261109/fragcost/`): **passed**
This gate ran the ragged loader: distinct molecules and spectra are shipped once, expanded on the device, and placed
in token rows first-fit. Load average was 7-18 on 24 cores. The job took 190 s, with a peak RSS of 4.7 GiB.

- **Overflow.** Zero edge and zero hit overflow on every timed pass, for both sets and both shapes. This is
  asserted in the run.
- **Count pass.**
  - Widest hit window: 5.
  - Edges per peak: 2.57 on fragcost and 1.95 on the group set.
  - Edges per instance at p99: 753 and 628.
  - Edge capacity is sized from these counts.

| fragcost, bf16 | single shape | buckets (1-4 / 5-16 / 17+ spectra per row) |
|---|---:|---:|
| GPU µs/row | 471 | 310 (row-weighted) |
| Loader, one process, CPU µs/row | 4.1 | 8.8 / 13.7 / 18.0 |
| Shipped KB/row (used) | 253 (36) | 82 (row-weighted) |
| Loader wait, share of wall | 1.0 % | 1-28 % (the 1-4 bucket has only 3 batches) |

| group set, bf16 | single shape | buckets |
|---|---:|---:|
| GPU µs/row | 1,267 | ~1,300 (no row has fewer than 5 spectra) |
| Loader, one process, CPU µs/row | 15.8 | 4.7 / 20.3 |
| Shipped KB/row (used) | 227 (54) | 24 / 221 |
| Loader wait, share of wall | 1.3 % | 14 % (5-16: a single batch) / 1.2 % (17+) |

- **Fill in the single shape.** Pair slots are .98 full, but the molecule-side fields are only .12-.24 full and
  edges .37. Pairs bind first.
- **Choice: the single shape for group batches.**
  - Buckets save 34 % GPU time on fragcost's mixed rows, but nothing on group rows, which nearly all have 17 or
    more spectra.
  - The waste in shipped bytes (227 KB/row against 54 used) is about 170 MB/s at this rate. That is far below the
    PCIe limit.
- **Loader.** One DataLoader worker delivers group batches at 98 µs/row wall, against 1,267 µs/row of GPU time.
  The loader does not bind.
  - For comparison, the failed gate needed 12-26 ms/row.
  - Packing records: 158 µs/row wall and 288 µs/row CPU, vectorised. The arrays equal those of the per-row pack.
  - Later (2026-11-12), the per-chunk lexsort of formulas by (molecule, mass) was 65 % of that. A compiled
    per-molecule stable sort replaced it: 33-46 CPU µs/row warm, in store order or shuffled. The arrays are
    byte-identical to `packed_v2`.
- **Equality.**
  - Old Collator path vs the new path in fp32: max |Δ spec_ll| 2.7e-5 over 14,638 spectra.
  - In bf16 the two paths differ by up to .79. fp16 vs fp32 differs by .073, and bf16 vs fp32 by .38.
  - The old .015 bf16 agreement held because both paths laid molecules out identically. First-fit token rows
    differ from the Collator's layout, so the two bf16 errors are now independent.
  - fp32 shows the computation is the same. The bf16 noise, ~.4 nats per spectrum at worst, belongs to fwd-v2 in
    bf16. fp16 is 5x closer to fp32 and stays finite.
  - Before training, the trainer's precision should be chosen by rank agreement with fp32 on a validation slice.
- **Memory.** One non-fatal CUDA allocator OOM (a 1.2 GB request) occurred while the bucket graphs were captured.
  Capturing the bucket graphs on top of the single shape's came close to the 32 GB card. The single shape alone
  showed no such warning.

### bf16 numerics in fwd-v2's step (jobs 19858, 19861, 19868, 19876, 19877; `scripts/e2s/precision_probe.py`)
The lead read the re-gate's bf16 vs fp32 gap (.38 nats per spectrum at worst) as a numerics defect, not fwd-v2's
irreducible noise. That was right, but the cause was not the one first guessed.

- **Reductions were not the cause.** item_out, the logit cap, every scatter log-sum-exp, the likelihood's sums,
  fragment pooling, embed_sum and the residual stream already ran in fp32. LayerNorm and softmax autocast to fp32.
- **Placing the error.** The model's parts were switched to fp32 one at a time and in combinations, every 8th batch
  of both gate sets (22,084 and 16,185 spectra), against fp32 (max / p99 |Δ spec_ll|, fragcost; group):

  | variant | fragcost | group |
  |---|---|---|
  | bf16 as it was | .46 / .16 | .42 / .14 |
  | FiLM alone in fp32 | .13 / .042 | .087 / .035 |
  | condition encoder + FiLM in fp32 (**the fix**) | .12 / .042 | .074 / .033 |
  | fix + molecule encoder and fragment MLPs in fp32 | .074 / .020 | .070 / .018 |
  | linears with bf16 inputs and fp32 outputs | .12-.20 / .04 | .076-.092 / .03 |
  | fp16 autocast, before the fix | .055 / .021 | .073 / .019 |
  | fp16 autocast, with the fix | .010 / .004 | .014 / .004 |
  | all parts fp32 (harness check) | 0 | 0 |

- **Cause.** FiLM's beta and gamma are one row per spectrum, shared by every pair of the spectrum, and they feed
  h = proj · (1 + tanh γ) + β. The bf16 rounding of FiLM's *input* (the condition) shifts all of a spectrum's items
  together, and the item head's LayerNorm does not remove that shift. That is why fp32 outputs on bf16 inputs do not
  help.
- **Fix, in `ForwardModel._forward_tensor`.** The condition encoder and FiLM run in fp32 under any autocast. Every
  pair-side matmul stays bf16.
- **Cost.** Group set, compiled and graphed, warm: 1,236 → 1,240 GPU µs/row (+0.3 %). Molecule and fragment stages
  in fp32 as well: +22 %. Everything in fp32: +29 %. The step is gather- and scatter-bound, so matmul precision
  costs little.
- **Against the target** (≤ fp16's .073):
  - The fix meets it on group (.074, at the line) but not on fragcost (.12). The rest is bf16 rounding of matmul
    inputs on the molecule and fragment side.
  - The measured alternatives are fp32 molecule and fragment stages (+22 %) and fp32 throughout (0 error, +29 %).
  - Serving in fp16 on the T4 gains 5x from the same fix: .055 → .010.
- **Decision (lead).** Ship the fix alone and add no fp32 stages. The ≤ .073 target was a proxy, and the criterion
  is ranking. Rank agreement of bf16 vs fp32 is reported at every checkpoint (section 7).

### Group dataset build cost (job 19824, `data/tmp/e2s_20261109/kg_profile/profile.json`)
Real path: all 262,318 members, 2,000 random list groups of the 34,480 eligible, featurising and packing timed on
2,000 uncached records.
- **Checks.** All leak checks are 0, including a new member-identity check: no database row in a list is a member's
  own compound. A review found that database rows carry the store's InChIKey, not the metric key, so a key match
  alone missed some members' compounds. Members' database identities are now excluded by row.
- **Lists.** 54 rows per group: nearest 24 %, uniform 59 %, one-edit 9 %, reach 5 %, reach-database 1 %, natural products 2 %.
  - The mix is not the intended one. Reach parts 0-10 cover only ~15 % of list members, so uniform isomers fill
    the rest.
  - The full reach build (19781) changes this. List groups can also be drawn preferring reach owners.
- **Stages** (wall seconds, 6 workers, loaded): training spectra 25; grouping 106; scaffolds 41; member skeletons 123;
  drawing 85 (450 µs/row, a Python loop per member); select 5.
- **Records.**
  - Featurise and write: 12.8 ms/row in one process, ~4.7 ms/row steady after start-up. fragcost measured
    0.96 ms/row, so the load and these molecules cost ~5x.
  - Pack: 639 µs/row.
  - Size: 27.5 KB/row. At 20k groups that is ~1.35M records ≈ 37 GB.
- **Stores read, not re-derived** (AGENTS.md "Compute and data"; changed after this profile).
  - Records now come from the shared fwd-v2 molecule cache (`molstore.mol_cache()`). `kgroups.records` appends
    the rows it lacks there, with at most 8 processes, instead of writing a private per-build store. E3's
    `data/tmp/e2s_20261109/e3/molstore` (11 GB) was the last private one; unread since `fwdrank` was retired.
  - Members' skeletons are read from reach's `skeletons/db.npy` where the member has a store row, and computed only
    for the rest.
  - The graph stores (`e2s_graphs_drawn/taut_max96`, `molgraph_a9_b3_max128`) cannot stand in for the records,
    because fwd-v2's trunk needs MolStore fragment records. `identities` and `metric_keys_nostereo` hold no
    value kgroups computes.
  - Still re-derived: the drawn rows' SMILES. Reach's rows (v5, v6) carry (seed, site, sub, ident) but not the
    product SMILES, so kgroups couples them again (~450 µs/row). Persisting `smiles` in reach's rows would
    remove this step.
  - The packed store (`<out>/packed/`) is the build's only new persistent artefact. It is to be registered in
    `docs/data.md`.
- Extrapolated full build: tens of minutes. No step is near its hardware bound. Drawing, grouping and pack are
  Python per row, but the build runs once.

## 3. Requirement 1: rank on spectrum-dependent evidence only
**Group batches.** One training item is a formula group: 2-6 training molecules of one formula.
- [R] Members are deduplicated by canonical tautomer and Tanimoto 1.0.
- Each member contributes a query of 1-4 spectra.
- All members share one candidate list C_g of 32-64 rows: the members' truths (real molecules, rivals to each other), nearest database isomers of each member, reach v4 generator rows and uniform isomers.
- Every candidate is scored against every spectrum of the group.
- Cost: |C_g| × total group spectra, the same per spectrum as E3's per-query lists of |C_g| candidates. The bank adds no columns [R], because the bank is the group itself.

**Built by `casmi.e2s.kgroups`** (unit-tested in `tests/test_e2s_kgroups.py`). The full build has not run yet: it
waits for reach's sealed rows. The loader re-gate has passed (job 19848) and source parity is built. It reads reach's
row contract (`casmi.generate.reach`, now VERSION 6; the profile below was on v4 parts). Decision C keeps tautomer
drawings, so a db_row can repeat within a list; kgroups dedupes these by uid.
- **Members.** 262,318 trainable fwd-v2 training molecules, in balanced chunks of at most 6 per formula.
- **L/R split.** By a hash of the Bemis-Murcko scaffold, ~25 % in R.
- **Candidate lists.** `rank_groups` (default 20k) of the groups with ≥ 2 members and ≥ 1 in R get one shared
  list of ≤ 64 rows:
  - the members' truths;
  - per member, by quota: nearest database isomers .25, reach rows that are a database compound .15, other
    reach rows .35, natural-product rows .05, uniform isomers for the rest.
  - Reach rows are the member's main rows (its seeds, its world cut at its novelty `r`, `deleted` rows left out)
    and its self rows (the member as its only seed: serving's list of a truth the database holds). The one-edit
    generator's fallback is gone: v5 covers every owner.
- **Drawings.** Reach rows carry no SMILES. A generated row's SMILES is `couple` of its seed's cut core and its
  substituent, the seed read from reach's graphs/ by its stored SMILES; its identity digest equals reach's
  `ident` (tested). Database rows are the store's SMILES. Workers run in `casmi.e2s.kdraw`, which imports no
  torch.
- **Identity.**
  - Members are distinct under the metric: the corpus key is the metric key.
  - A row with a member's key is dropped. Repeats are dropped by database row, else key, else reach's identity
    digest as drawn (two tautomers of a keyless compound are two rows, as serving lists them).
  - A keyless reach row whose skeleton a member or another row of the group shares is dropped and counted, not
    keyed, so there is no per-row tautomer work.
  - Skeletons in that test are reach's digests throughout (`products.skeleton_digest`; database rows from reach's
    skeletons/db.npy). The store's RDKit skeleton hash is used only against the store's blocked set.
  - Tanimoto-1.0 deduplication [R] is dropped: such pairs are different compounds that the spectra can tell apart.
- **Masks and checks** are E3's: no A3 or held-out key, no blocked store row, database rows on a blocked skeleton
  dropped and counted, no drawn row on a blocked skeleton (reach's digest of the masks' set), no member's own
  database identity as a rival. All asserted.
- **Source parity** (below, cue removal 1) is built in: `drawn` marks every row in the generated form, in
  cands.parquet and members.parquet.

**Decision (lead, after step 0): rank on raw u.** The per-spectrum PMI, the bank and the pinning penalty
of the first draft are withdrawn.
- **Why.** At zero training, centring removed real signal (section 1, step 0: RR@25 raw .663, half-centred .508,
  centred .430, PMI .387). It lost at every bank size up to 48, and about half of the loss is bank noise.
- **The lead's reading.** In a normalised likelihood, the per-candidate term "how typical is my predicted
  spectrum" is evidence, not a nuisance. Subtracting it per spectrum class discards it, and small banks add noise
  on top. The ranking score is the raw per-query sum of per-spectrum log-likelihoods.

**Where E3's structure cue came from, and how it is removed at the data level.** In E3's discriminative loss,
"generated" only ever labels negatives. That is dangerous here specifically. The reach target is a truth that
exists only as a generated row, and a learned "looks generated" penalty would kill exactly those truths at
serving. So the cue is removed in three ways.
1. **Source parity.**
   - When the generator reaches a training truth from its seeds (truth deletion off for that slot), the truth is
     presented as that generated row. It uses the generated negatives' representation (edit plus arrays) and
     drawing path.
   - This happens at a rate matching the serving share of generated truths that we target.
   - Database rows the generator reached appear in both forms (as a database row and as the generated row).
   - **Measurement.** A probe tries to separate generated truths from generated negatives on held-out lists: the
     prior head, or a linear probe on the trunk's pooled features. Its AUC should be at chance. The AUC is
     reported at every checkpoint.
   - **As built (`kgroups`).**
     - A member of a novel owner (world cut at its `r`) whose truth the generator wrote within serving's budget
       (reach `made` < 300 rows) is listed as that drawn row (`made_smiles`). The probability p is set so that drawn truths make up serving's share of
       list truths: C3 × m / (C3 × m + C1 + C2), where m is the rate at which novel training owners are made and
       C1-C3 are the class mix. p = min(1, share × list members / reachable members); the shortfall is reported.
     - That member then has no self rows, since a truth the database lacks is no seed. Its database form is not
       in the list, and the likelihood still reads its database form.
     - A reach row that is a database compound is listed as drawn with probability 1/2, else as the database
       row, in reach's order either way. A list holds one form of it, and the store row names it in both forms,
       so the ambiguity rule never drops the drawn copy. (A review caught two early bugs that would have let a
       probe read source: database-form copies filled the quota before drawn ones, giving a drawn share of .125,
       and drawn copies of database compounds were dropped as ambiguous. Both are fixed and tested.)
2. **Swap gate.** Selection requires a donor-gain upper bound ≤ .01.
3. **A separate prior head** p(c) (truth vs list, structure only), added at serving with an explicit weight λ
   chosen on the selection set. It is reported separately and never folded into the swap-controlled gain. A
   naturalness prior may help the LB, since the truths are real molecules. It must be visible, with its weight
   chosen, not learned silently.

The step-0 swap control stays a diagnostic at every checkpoint: own vs swap RR, and the own-minus-swap margin.

**Cross-fitting against memorisation: rank first, then absorb** (lead's question 5).
The problem: a trunk that has fit a molecule's spectra by NLL explains them better than it will explain a
novel truth at serving. The PMI term does not remove this, because the advantage is spectrum-dependent, so the
swap control cannot see it either. E3's training-list top-1 was .975.

Choice: training molecules are split by scaffold into L (~75 %) and R (~25 %), in two phases.
- **Phase A** (most steps): NLL on L's spectra; ranking queries drawn only from R. The ranking head learns on
  unmemorised truths.
- **Phase B** (last ~15 % of steps): the ranking head is frozen. NLL runs on L ∪ R at the decaying learning
  rate, so the likelihood ends with 100 % of the data.

The phase-B drift of the ranking head's inputs is guarded. Selection-set own and swap RR are read at the A/B
boundary and at the end; phase B is kept only if neither falls by more than 1 SE.

Rejected alternatives:
- **Two-fold with swapped roles** needs two trunks (2x training) and leaves each with half the NLL data.
- **A spectrum-level split within molecules** keeps the structure memorised through its other spectra and
  energies. The ranking head would still train on truths the trunk knows, i.e. the train/serve shift the
  split is meant to remove.

A measurement replaces the argument. At each read, the mean truth-minus-best-rival likelihood margin is
compared on R's training queries and on the selection set (novel molecules). A gap well above the selection
set's SE means memorisation is leaking into the ranking queries.

**Masks are E3's, unchanged.** Isomer-store masks are applied, every A3 key is dropped, and generated rows on a blocked skeleton are asserted absent. Reach owners are used only if they are fwd-v2 training molecules outside E2S's held-out set.

## 4. The model: kinetics trunk, likelihood and ranking heads (requirement 2)
This is the final model of `fragment-kinetics-design-2026-11-11.md`. fwd-v2's form is only the first rung
(section 7), used to validate the objective with a known-good trunk.

**Why the kinetics form is also the cheap form.** fwd-v2 runs an MLP of width d on every (fragment,
spectrum) pair: FiLM of the fragment state by the condition, then 42 item logits. Those pairs dominate its
1,553 GFLOP batches (F ≈ 585 fragments × 18.4 spectra per row). The kinetics form puts every width-d
computation on the fragment, once per candidate. Per (fragment, spectrum) pair it computes only a few
scalars. GPU cost then scales with fragments, not fragments × spectra. That matters at serving (3.75 spectra
a query) and above all in training groups, where every candidate meets every spectrum of the group.

### Trunk (per candidate, spectrum-independent)
- **Atom graph transformer.** fwd-v2's recipe: shortest-path and bond-type attention bias, QK-norm, ReLU²,
  zero-initialised residuals. Width d, L layers; sizes in section 6.
- **Fragment encoder.** For each enumerated fragment (≤ 3 cuts), attention-pool its atoms plus embeddings of
  its cut bonds and their trunk states (fwd-v2's fragment set block). This gives a fragment state h_f.
- **Bond and cut states.** Per bond b, from its two atoms' states and bond features.

### Kinetics head: likelihood, trained by NLL only
Given candidate c and spectrum x:
- **Temperature.** T(x) = softplus of a monotone map of (collision energy, precursor m/z, adduct, mode,
  instrument class), with monotone in CE enforced by positive weights. E2 found one scalar energy scale across
  Orbitrap and timsTOF (best-match cosine .839, monotone .997, mass exponent ~.7), so energy enters only
  through T.
- **Residual instrument channel.** r(x) in R^k, k = 8: embeddings of library, domain and adduct. Each of these
  is dropped to a learned "unknown" vector with p = .2 (the parent design's dropout on every conditioning
  channel; a test library unseen in training then costs nothing new).
- **Per-fragment quantities, from h_f and its cut-bond states:**
  - barrier E_f = Σ over cuts b of e_b + Δ_f;
  - pre-exponential log A_f;
  - product-ion stability s_f;
  - item logits ι_f over (H shift, water loss, carrier) with a T-slope κ_f per item column;
  - residual loading w_f in R^k.
- **Per (fragment, spectrum, item):**
  logit = log A_f - E_f / T(x) + s_f + ι_f,item + κ_f,item / T(x) + <w_f, r(x)>.
  This is a handful of scalars; the k-dim dot product is the largest term.
- **Precursor survival.** A competing channel with its own barrier E_0, so the intact-ion share falls with T.
- **Emission.** Item logits pool by log-sum-exp over the fragments that share a formula, into rows of
  (group-distinct formula, spectrum) (section 2's GPU matching). A softmax over the spectrum's valid items
  follows, then fwd-v2's measurement model (ppm offset per domain/mode, Gaussian in m/z).
- **Per-peak noise gate.** A noise probability per observed peak from its own features and r(x). This is
  fwd-v2's "peak" gate, chosen over the per-molecule gate: fixed 80 % gate .432 vs .398.
- **Multi-energy queries.** One candidate state serves every energy; only T(x) and r(x) vary. A stepped
  spectrum is the mixture over its energies.

### Ranking head: row CE on raw u (no PMI, no pinning: section 3)
- **Per (fragment, peak) features.** The kinetics head's detached per-item log-probability at T(x), the match
  error Δm/z, the item column, the peak's noise probability (detached), and a learned projection of h_f
  (width 32).
- **Scoring.** A 2-layer MLP of width 64 gives a score per matched (fragment, peak) edge. Edges only, so cost
  scales with matches, not pairs. Per peak, log-sum-exp over its edges against a learned no-match score;
  u(c, x) is the intensity-weighted sum over peaks.
- **Structure prior head.** Separate: p(c) from the trunk's pooled state, with weight λ as in section 3.
- **Precedent.** fwd-v2's listwise readout (`fwd_readout` .381 vs summed likelihood .301 on generated rivals).

### Gradient into the trunk
- The ranking loss reaches the trunk scaled by α, starting at .3.
- The cosine between the two losses' trunk gradients is logged every 200 steps.
- α steps .3 → .1 → 0 on guard violations. At 0, the ranking head trains on a likelihood-only trunk.

### NLL guard [R: E3 had no held-out NLL]
Measured on held-out val truth spectra against both:
- (a) fwd-v2 itself;
- (b) the matched likelihood-only arm at the same step. This arm is ~5 % of the trainer's cost: E3's mle
  arm took 157 s against 3,452 s.

Tolerance: 2 × the val-NLL noise, measured before training as the spread across bootstrap halves of the val
spectra. A checkpoint over the guard is ineligible.

### Precision: train bf16, serve fp16
A T4 has no native bf16. Logits stay float32 (as in fwd-v2). The barrier term E_f / T is computed in float32,
because a small T amplifies fp16 rounding. A test compares fp16 against float32 forward passes on a real batch:
- max |Δ per-spectrum log-likelihood| ≤ 1e-2;
- identical per-query candidate order on fragcost's rows.

The test runs before each serving export.

## 5. Requirement 3: e180 must not regress; it belongs in selection
**A3 is not used for selection** [R: donors and shared slices cross any qid split].
- Selection uses E2S's training-split validation queries (`s0/gap/val`, 882 queries, 300 of them e180) plus more held-out training molecules from the same split, with several same-formula donors per query.
- A3 is read once at the end, in full.
- If pool/cls cells cannot be assigned to val queries by A3's rules, selection uses e180 and non-e180 macros. This is open: val has the e180 flag only.

**In-loop rows.** Each selection query's top 64 rivals by fwd-v2's score plus a fixed sample of 32 generated rows [R: A3 averages 158 generated rows a query]. Read own and swap every 1,000 steps. Cost to be measured on the first checkpoint and reported (estimate 1-3 GPU-min).

**Selection.** The LB-weighted mix (`casmi.studies.poe.LB_MIX`: C1 .20 / C2 .61 / C3 .19, with e180 as a pool), among checkpoints that meet all of:
- the NLL guard holds;
- pooled e180 RR minus base, minus 1 SE, is ≥ -.03 [R: a macro on half-cells failed neutral checkpoints a third of the time];
- the donor-spectra gain over base (the structure-only part) has an upper 1-SE bound ≤ .01 [R: replaces the ratio rule, which was undefined when own gains are ≤ 0].

Raw training-list rank is logged and never used.

**Base** is fwd-v2 for every arm, including fresh trunks [R].

## 6. Serving: a cascade, and model size
**The hidden set** (kaggle-ops, `data/tmp/kaggle_ops_20261112/timing_out/one_0.json`): 400 queries, ~1,500
spectra (3.75 per query). Rows per query: p50 10,439, max 33,504, total 4.58M. The fragment model cannot score
every row, so serving is a cascade: the tower and retrieval prune to top-K, and the fragment model scores K
rows per query. The target is 15-30 min in total.

**K is a design variable.** The tower's (s0) recall of the truth at K on the selection set (882 val queries,
truth-formula slices, median 1,075 rows a query):

| K | 16 | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|---|
| all | .704 | .807 | .873 | .924 | .948 | .973 | .990 |
| non-e180 (582) | .588 | .725 | .818 | .893 | .930 | .966 | .988 |
| e180 (300) | .930 | .967 | .980 | .983 | .983 | .987 | .993 |

Caveats:
- s0's checkpoint was selected on these queries.
- They are single-formula slices, whereas the hidden lists span formulas. Recall at K on the hidden-like
  multi-formula lists must be re-measured with the tower ranking across formulas.

**Cost at K, measured on T4** (kaggle-ops, ABLATIONS "fwd-v2 scorer step on T4", `data/tmp/kaggle_ops_20261112/fwdstep/`):
- fwd-v2 step, T4, fp16, compiled and CUDA-graphed, serving shape (3.76 spectra per row): **0.74-0.86 ms per row**,
  1.2-1.35k rows/s. At K = 1,024 over 400 queries that is ~5-6 min of model time per T4.
- **Two T4s give 2.0x**, but only with one process per GPU. Capturing graphs for the second GPU from a single
  process fails (`cudaErrorStreamCaptureUnsupported`). Serving runs one process per GPU, each taking half of
  the queries.
- **fp16 vs fp32:** top-1 identical, within-query Spearman ≥ .9997, per-spectrum |Δ| p99 < .008 nats. fp32 is
  2.5x slower. This confirms train bf16 / serve fp16 (section 4); the fp16 equality test is in
  `tests/test_e2s_kpack.py`.
- The 5090 is ~7.5-10x a T4, so local µs/row numbers convert to T4 at that factor.
- **CPU collation is the serving bottleneck.** It runs at ~450 rows/s per core locally; on Kaggle's 4 vCPUs that
  is about the GPU's rate. The slicing loader plus device matching (section 2) fixes this. The gate measures it
  on the final path.

**Budget.** 15-30 min total, with two T4s at K = 1,024 → 10-20 T4-minutes of model time against fwd-v2's ~5-6
per T4. **A model can therefore cost ~5-10x fwd-v2 per row** at K = 1,024, or ~20-40x at K = 256, once the
other serving stages (enumeration of new rows, tower, I/O) are paid for.

**Two levers before scaling the model:**
1. **Share work within a query.** The measured T4 step shares nothing across a query's rows. Two things depend
   on the query's spectra but not on the candidate, and are computed once per query:
   - **Spectrum encoding:** peak features and conditioning (adduct, CE, instrument, T(x) and r(x) of section
     4), once per spectrum instead of once per (row, spectrum) slot.
   - **Subformula-to-peak matching:** candidates of one formula share subformulas, a 22.6x repetition on the
     database slices (section 1). The matching runs over the query's distinct subformula masses. Each row's
     fragments index into that table: a sorted unique of formula masses per query batch, then one
     `searchsorted` per column, then a gather per row.

   With these, the per-row cost left is the per-fragment trunk work plus the per-pair scalars of the kinetics
   head (section 4). Target and measurement: the kinetics step's T4 ms per row at the serving shape, with and
   without sharing. It is measured on the 5090 (÷ 7.5-10) until kaggle-ops can time it on a T4.
2. **Recall at K of the cascade's first stage.** The table above is on single-formula slices. If recall at
   K = 256 on hidden-like multi-formula lists is within ~1 point of K = 1,024, the model gets 4x the budget per
   row (20-40x fwd-v2). This is measured on the selection set with the tower ranking across formulas, before the
   rung-3 sizing is fixed.

**Enumeration of new rows on Kaggle:** 102k rows × ~3 ms (Kaggle vCPU ~3x slower than 0.96 ms) / 4 cores ≈
77 s (estimate). It is less with composed enumeration (section 2) and with database rows precomputed in the
packed store shipped with the kernel.

**Ladder (rungs, section 7):**
1. fwd-v2's form and size (6.6M; trunk warm-started from fwd-v2), to validate the objective.
2. The kinetics heads on that trunk.
3. A larger kinetics trunk (fresh), sized by the cascade budget.

No run trains on fwd-v2's outputs.

## 7. Sequence (each step gated; predictions and GPU-second estimates written first)
0. **Zero-training check** [R]: fwd-v2 scored with per-spectrum u~ on the selection set, by bank size and
   spectrum count. Measures, before any training:
   - how much PMI alone changes rank;
   - the own vs donor split.
1. **CPU:** packed store, group dataset, GPU matching, and tests (matching equality, fp16 equality). The
   loader/GPU table is refilled on group batches (gate in section 2).
2. **GPU, ~1-1.5 h (estimate), rung 1:**
   - the fwd-v2-form trainer;
   - the matched likelihood-only arm;
   - [R] a matched row-CE + prior-head arm.
   - Each checkpoint reports the generated-truth vs generated-negative probe AUC (section 3, source parity).
   - Each checkpoint also reports the bf16 step's rank agreement with fp32 on the selection set: top-1 agreement
     and Spearman per query. The lead's decision: the condition/FiLM fix ships alone, bf16 elsewhere. The criterion
     is ranking, and the remaining p99 of .042 nats per spectrum is far below the per-query margins (p50 1.95).
     This keeps the gap measured.

   No seed replicate (AGENTS.md: the loop is deterministic). Noise is fixed at the source: paired reads on
   the same rows, several donors per query, and the selection set enlarged with more held-out training
   molecules.

   Pass on the selection set: spectrum-dependent gain over base ≥ 2 SE on generated rivals, the NLL guard,
   and the e180 rule. A3 is read last.

   **Step-2 plan as built** (`casmi.e2s.ksel`, `casmi.e2s.ktrain`, `casmi.e2s.kread`; predictions, cost and
   outcomes in `data/tmp/e2s_20261109/train_predictions.txt`, "TRAINER STEP 2"). Two arms, as the lead set them:
   (a) full = NLL + α · raw-u CE over the group's list + the separate prior head (λ cross-fitted at read time), and
   (b) mle = the same model, data, steps and schedule, likelihood only. The mle arm runs first and is the full
   arm's reference.
   - **Deviation: fresh trunk, not a warm start from fwd-v2.** fwd-v2 trained on R, so a warm start begins with R
     memorised. fwd-v2's train/val gap is ~.83 nats per spectrum against a 1.95 per-query margin, and the CE's units
     are R members. Both arms start from the same seed. The likelihood model is built before the prior head, so its
     initial weights are identical in both.
   - **Length:** 16,400 steps at 600k NLL pairs, which is fwd-v2's likelihood pairs (5,180 × 1.9M). The NLL stream
     is identical batch for batch in both arms; its digest is recorded, and the full arm checks it against mle's.
     Phase A (85 %) is L members, plus the rank stream in the full arm. Phase B is L and R, NLL only.
   - **Read sets:**
     - S1: ksel's 882 validation queries, with slice, generated and 10-ppm window rivals and up to 6 donors. A
       donor never has the truth's structure, and the swap read leaves the donor's own structure out of the rivals.
       The query set can't be enlarged cheaply: its lists are the retired s0 tower's choice. More donors are the
       cheap lever on the swap read's sampling SE.
     - S2: 1,000 held-out kgroups lists. Their members train in no arm, and their structures (by key, or by store
       row for drawn forms with no key) are dropped from every training list. No arm sees an S2 structure, even as
       a rival.
     - M: 1,000 R training members.
   - **Probes on S2:**
     - P1 is the source probe: reach_db rows, drawn form against database form.
     - P2 is the doc's probe: drawn truths against drawn negatives.
     - Both are read by the prior head's score, by u (a structure-only score from other members' spectra), by the
       noise gate, and by a group-cross-fitted linear probe on the trunk's state.
     - The noise gate's mean is also reported by row kind at each read. If P1 by the gate separates drawn from
       database rows in the full arm beyond mle's, the full arm is rerun with the gate's molecule input detached
       on the CE path (`--gate-detach`).
   - **Gates, full against mle at the same step, paired.** Base is context only: a fresh trunk weaker than fwd-v2
     must not disqualify the CE. Every gate is a paired delta over the same queries, rows or spectra, with its SE:
     - the NLL guard: the mean per-spectrum NLL excess plus 2 SE (clustered by query), within .03 nats;
     - the swap gate;
     - the e180 rule;
     - pass on generated rivals.
     α steps down (.3 → .1 → 0) while the guard's gap is over the line and back up once it is well inside.
   - **The prior** has its own AdamW and its own weight average. Both step only in steps with rank units, so in
     phase B the prior and its average are frozen. NorMuon's stacks keep their membership.
   - **Unresolved rule (pre-registered).** A delta under 2 paired SE is "unresolved". It is decided by the design
     analysis, not by the run. There is no seed replicate. Run-to-run nondeterminism is a known limit: NorMuon
     amplifies the atomics' noise about 20× on a toy (job 19941). The paired SEs measure query sampling, not
     training-run noise.
   - **Kill lines:**
     - any overflow, or any nonfinite loss or gradient;
     - loader wait over 20 % across 1,000 steps;
     - S1 NLL over base + 1 nat per spectrum after 30 % of the steps;
     - in the full arm, a donor RR gain over mle above .05 at two consecutive reads.
   - **Runs:** a run directory is opened fresh. A checkpoint at each read (live weights, optimisers, EMA and state)
     makes a run resumable, and a crash still writes its status. Before queueing, an end-to-end GPU test runs
     prepare, mle, a killed-and-resumed mle and full on a toy fixture (`tests/test_e2s_ktrain.py`). It
     runs with deterministic kernels, and the resumed run's reads must equal the uninterrupted run's bitwise.
   - **Not in step 2:** the M2 tautomer read and the pool/cls labels.
   - **Shapes and cost (make-fast, 2026-11-13; `train_predictions.txt`, "MAKE-FAST"):**
     - Combined steps take one of 3 static shapes, cut by fragment-chunk need (`bucket_caps`, an exact DP). The
       graphed step averages ~62 ms, down from 86.4 ms at one shape.
     - Reads take one of `read_shapes` (3) shapes, cut the same way. S1's own instances form a read set of their
       own, packed and bucketed independently, so the fp32 read covers only them. Read outputs stay on the device,
       with one host copy per pass.
     - Fragment states: a slot's cut feature depends only on the cut bond and which endpoint is inside, so it is
       computed once per directed bond (a directed bond is cut in ~36 slots), not per slot. frag_mlp's first layer
       is applied blockwise by what each block varies with (per slot, per directed bond, per formula row, per
       molecule) and summed per slot. The same function of the same parameters. Gathers whose backward would be
       contended atomics use `casmi.kernels.gather`: a deterministic, load-balanced fp32 segmented sum.
     - Fused kernels (`casmi.kernels`, deterministic, no float atomics, each with a CPU path):
       - fragment pooling from the bit masks (`frag_pool`), written packed as frag_mlp's first layer reads it;
       - matching with the mixture likelihood (`match_lik`), for training and reads. Its compact matcher was
         rewritten (~2.8x), with bit-identical edges;
       - for reads only, the pair head with its row log-sum-exp (`pair_lse`): FiLM, both linears, LayerNorm and
         the cap in registers, no per-pair intermediates. It relies on `expand` emitting each instance's pairs in
         formula-row order (`pair_row` nondecreasing). Training keeps the autograd path: a fused backward lost to
         cuBLAS.
     - Tiered reads: S1's bf16 read (alpha, the NLL guard, both kill lines) runs at every read. S2, memo, the probes
       and the fp32 agreement are diagnostics that gate nothing, and they run at the multiples of
       `full_read_every * read_every`, the boundary and the last step: 5 of 12 reads (`KConfig.full_reads`). The
       full arm requires the mle arm's S2 read at each of its own full reads.
     - The cut-count block of frag_mlp's first layer is a lookup (`gather`), not a one-hot GEMM. Inductor had folded
       the running sum into that GEMM as a full-size addmm bias: a ~1 GB copy plus a K=4 SIMT GEMM per large batch.
     - NorMuon's update compiles one graph per stack shape. A dynamic-shape graph's kernels are tuned at the sizes
       that first compiled it, and Inductor's on-disk cache passed a toy model's tuning to the trainer: 6.5 against
       1.5 ms per optimiser step.
     - Measured (`train_predictions.txt`, "MAKE-FAST", rounds 2-4):
       - graphed NLL step 33.0 -> 23.4 ms;
       - combined buckets 57.4 / 64.3 / 91.9 -> 40.1 / 43.3 / 56.7 ms;
       - read batches (bf16, graphed, by read shape) 19.4 / 25.4 / 32.1 -> 6.4 / 7.9 / 9.8 ms;
       - the read sample's GPU time per pass is ~4.3 s bf16 (13.7 s before) and ~8.7 s fp32 (20.3 s before).
       The read loader alone takes ~3.1 s per pass uncontended, so reads stay GPU-bound when the host is free.
     - Estimate: ~1,320 GPU-s over both arms plus compiles (~5,000 at the start of make-fast): training ~1,030,
       reads ~290.
     - The step is not at an algorithmic floor. Its profile is flat; the largest terms are the per-slot frag_mlp
       GEMMs and their epilogues, the pooling, and the backward's segmented sums.
3. **GPU, rung 2:** kinetics heads on the rung-1 trunk. Read: NLL vs rung 1, rank, cost per row.
4. **GPU, rung 3:** scale per the cascade budget. Same reads.

## 8. Open
- T4 ms per row of the kinetics step at the serving shape, with and without query-level sharing (fwd-v2: 0.74-0.86 ms/row measured).
- The cascade's first stage (open; lead, 2026-11-12). Section 6 prunes with the s0 tower, whose code is retired and
  is not to be restored: the first stage is designed against the new trainer, with recall at K on multi-formula
  hidden-like lists measured for it.
- The cascade's Kaggle serving kernel (open; the slice scorer's `kaggle/e2s` is retired). Its generation stage is
  `casmi.generate.reach.serve` (0.028-0.033 CPU-s/query with stored seeds, 2026-11-12): the dataset ships the pack
  (with `skel`, `ident`, `identity`), the stored seeds and reach's tautomer-digest store
  (`skeletons/identities_v1`, 6.4 MB), passed as `serve(..., identities=path)`.
- Useful-FLOP fill of the static batch shape.
- The group-shaped formula redundancy.
- Pool/cls labels for val queries.
- Pinning-penalty question: closed by the lead's decision (rank on raw u).
- Retired code (2026-11-12): the slice scorer and its serving stack, E3's `fwdrank` and the v4 generated rows are
  in `data/tmp/archive/e2s-slice-scorer-2026-11-12.tgz`. The reference channel (`judge.reference_features`,
  `own_spectra_features`) is recovered from `src/casmi/e2s/judge.py` there. `prior.py` (the staged pipeline's
  source prior) is in `data/tmp/archive/e2s-prior-graphmap-2026-11-12.tgz`.
