---
date: 2026-11-20
line: libmatch
arm: a-listwise-reference-reader-for-c1-and-its-controls
status: legacy
result: listwise reference reader on bench dev: reader_ref pub C1 .696, np C1 .863 (predicted .76/.95); minus GBM +.012 [-.017,+.044] (not established); fused with stage 2 class-mix +.0044 rivals, nil drop; calibrated stacked +.006 [+.002,+.010]
topics: library-matching
moved_from: ABLATIONS.md line 24940 at b2b89c7b
---
## 2026-11-20: libmatch, a listwise reference reader for C1 and its controls (agent libmatch; branch `libmatch`; code `src/casmi/libmatch/`; design `data/tmp/libmatch_20261120/DESIGN.md`; scratch `data/tmp/libmatch_20261120/`)

Status: completed (reader v1, one seed). Predictions below were written before any reader or control read.

**Question.** How much of the reference evidence does the served library feature leave unused on C1 (truth has a
reference) without costing C2 (it does not), and is a learned listwise reader better than hand calibration?

**Incumbent and why it loses (CPU diagnosis, DESIGN.md sections 1-2).** `lib_sim_max` (entropy, same polarity,
`high_res` label only, max over pairs) alone: pub C1 .614, np C1 .912 (stage 2 .768/.920, release .794/.923). Of
pub C1's 136 queries: 16 have no reference except copies of the query, 23 have only references the incumbent filters
out (non-HR label or opposite polarity), 20 lose to a rival's reference, 77 win. The 24 beaten queries (pub and np)
show provenance (the rival's reference is from the query's own collection, 10/24), adduct mismatch (6), sparse
rival references (7) and multiplicity. Red team (DESIGN.md section 7): presence and reference count explain much
of the hand rules' gain (count alone .874-.919 on np C1; truth median 10 references vs 4 for rivals in the
training lists), so every read carries presence and count controls and the reader sees a fixed number of drawn
references per candidate.

**Design.**
- Lists (`lists.py`): a query bag and its candidates' reference rows. Training (`train_v2`): one list per
  (key, collection) anchor outside bench v3 dev truths, the series guard v2 (`held_panels`), the Enveda panel and
  fresh embargoes; candidates are the formula's other keys plus other-formula keys within 12 mDa or one hydrogen
  (30% of rivals, as in bench rosters); the query collection serves references under one of three provenance
  conditions drawn uniformly (none, all, rivals only); copies and processed (subset) copies of the bag are never
  references. Eval: bench v3 dev (served mask; "rivals" = the served condition, "drop"), np-series (guard-clean;
  "drop", "rivals").
- Control (`control.py`): LightGBM lambdarank with a null row on per-candidate summaries of 4 scans x 4 drawn
  references (fine/coarse/shifted entropy, matched peaks, acquisition match), 60k training lists + C2 twins.
- Reader (`model.py`, `train.py`): alignment cells (unit scan x candidate x reference x query peak; direct with
  polarity shift and precursor-shift channels, fine and coarse tolerances), attention pooling over references
  (weighted mean), null row, axial attention over candidates x 64 query peaks (4 blocks, d 64), scan pooling;
  listwise CE over {null, candidates}; epochs of all C1 lists + equal C2 (half twins, half natural), so the null is
  the target half the time; loss weight ~ count^-1/2 of the query collection. bf16, compiled, arrays on the GPU.
- Read (`read.py`): bench `query_rr` roster all on identical rows; series panels with the catalogue roster
  (unreferenced keys tie at the null). Fused: stage 2 + w x (score - null), w cross-fitted over query halves.

**Predictions (before any read).**

| read | controls known | reader, predicted |
|---|---|---:|
| bench pub C1 (136), "rivals", standalone | lib_sim_max .614, rules .724 (red team), stage 2 .768 | .76 [.70, .82], above rules and GBM |
| bench np C1 (40), standalone | .912 / .941 | .95 [.90, .98] (cannot refute) |
| np-series C1 with >= 2 referenced keys | measured here | rules + .02 or more; reader > GBM |
| bench pub C1 fused with stage 2 | stage 2 .768 | .81 [.77, .85] |
| gate: bench C2 cells fused | stage 2 .748 / .822 / .840 | no cell below stage 2 - .003 |
| gate: np-series C2 ("rivals") null above every referenced rival | | >= 70% |
| GBM vs reader | | reader above GBM on pub C1 and np-series C1 by >= .01 |

**Price (before queueing).** Reader: ~0.4M parameters; ~0.5 PFLOP per epoch (110k lists, ~27M cells x 64 peaks);
at 5-15 TFLOP/s effective, 35-100 s per epoch, 8 epochs 5-13 GPU-min plus compile; analytic minimum ~1 GPU-min at
peak bf16. GPU peak < 6 GB (peak arrays 1.0 GB, lists 0.2 GB, activations at 16k cells ~2-3 GB), `--max-parallel-runs
2`. Host RSS ~4 GB. Control: ~0.3 CPU-h features + GBM at 4 threads; lists 1.1 CPU-min.

**Results: controls (measured 2026-11-20, before the reader trained).** `data/libmatch/control/v1/read/`. Standalone
scores give every unreferenced key the list's null score (one tie group, no tie-break); `_ref` places the null below
every referenced key (the ranking read, free of the null bias). Note "rule" here is the three hand rules on the same
4 scans x 4 drawn references as the GBM, not the red team's all-pairs .724.

| bench v3 dev, roster all | presence | count | rule | ef_max | gbm | gbm_ref | fused gbm | lib_sim_max | stage 2 | release |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pub C1 (136), rivals | .374 | .400 | .613 | .601 | .424 | .683 | .739 | .614 | .768 | .794 |
| pub C1, drop | .395 | .420 | .611 | .595 | .384 | .703 | .764 | .614 | .768 | .794 |
| np C1 (40), rivals | .448 | .714 | .871 | .878 | .450 | .865 | .890 | .912 | .920 | .923 |
| pub C2 (779), rivals | | | | | | | .758 | | .748 | .766 |
| np C2 (113), rivals | | | | | | | .836 | | .822 | .881 |
| e180 C2 (536), rivals | | | | | | | .860 | | .840 | .863 |

Fused gbm (stage 2 + a x positive + c x negative evidence, cross-fitted over halves on the class-mix objective),
class-mix weighted, pool-balanced np+pub: rivals .6421 vs stage 2 .6383 (+.004); drop .6386 (+.0003).

np-series (guard-clean; catalogue roster, unreferenced keys tie at the null), C1 lists with >= 2 referenced keys:
drop (466): presence .566, count .618, rule .816, ef_max .821, gbm .604, gbm_ref .864; rivals (499): .553 / .589 /
.797 / .801 / .587 / .863. C2 lists with a referenced rival, null above every rival: gbm 92.5% (drop, 532) and
93.6% (rivals, 671).

What these show: (1) learned calibration of the pair features ranks referenced keys better than the hand rules on the
hidden-like np-series C1 (+.05-.07) and on pub C1 (+.07-.09 over rule, gbm_ref vs rule), and presence/count alone
are far below; (2) the GBM's null is set for a 50% C1 prior and puts the null above many C1 truths (gbm .42 vs
gbm_ref .68 on pub C1), so its standalone read is a null-bias read, not a ranking read; (3) fused into stage 2 it
helps C2 (demoting referenced rivals that do not match, notably same-lab enveda-180 references under "rivals") and
costs C1 (pub C1 .739 vs .768), net +.004 on the mix under "rivals" and nil under "drop". Not shown: whether a better
ranking than stage 2's on pub C1 exists (gbm_ref .68-.70 is below stage 2 .768, which also uses structure priors).

**Served-condition panels (lead, 2026-11-20).** At serving, guard-held references are withheld, so on the held
Enveda and NP panels effective C1 = 0, and this component can act there only through C2. Populations for the numbers
above: the bench v3 dev rows are the internal eval C1/C2/C3 queries (C1 = 136 pub + 40 np). "np-series C1" keeps the
truth's own library references, which serving withholds: it is an own-key holdout C1 population (guard keys never
enter training), not the served panel. Served-condition lists (`*_rivals_served_v2`: guard spectra and keys
withheld) are all C2. Among lists with a referenced rival, the GBM puts the null above every rival in 92.1% of the
np-series (999 lists, 6.0 rivals on average) and 99.8% of the enveda-series (1,838 lists, 21.7 rivals). The rule and
entropy scorers put it on top in 0.2-6%. Whether demoting those rivals moves panel RR needs the panel incumbents'
rows (bench-owned). Not yet read.

**Reader profile (GPU, mlq 22440 and 22442; 13.6 GPU-min of the 15-min profile allowance).**
- First attempt: CUDA OOM at 466 s, peak above 20 GiB against the predicted < 6 GB, at 1.33 s/batch. Cause: the
  batches capped reference cells (unit x candidate x reference) but not axial rows (unit x candidate). With k = 1
  that let 16k rows x 64 peaks through the axial blocks, and masked-SDPA backward buffers grew with them.
- Fix: also cap rows at 2,048 per batch.
- Second run: peak 6.9 GiB, 2,486 batches/epoch, 20-65 ms/batch steady (~90 s/epoch). The first ~40 batches took
  ~250 s (compile and shape-specialisation recompiles). 1,783 batches of epoch 0 done; checkpoint at
  `data/libmatch/reader/v1/checkpoint.pt`.
- Full 8 epochs: ~12 min of compute plus compile per slice, i.e. two slices of 15 min or less, resuming from the
  checkpoint. Approved by the lead.

**Training (mlq 22451, one slice, 8.4 GPU-min; total GPU 22 min with the profiles).** One dynamic compile, shared
inductor cache, `--max-parallel-runs 2`. It resumed at epoch 0, batch 1,783 and finished 8 epochs in 504 s (43-57
s/epoch after epoch 0, 2 shape recompiles), then scored the six evaluation lists. Validation (held lists drawn from
training sources): loss .383 -> .278, C1 top-1 .764 -> .830, C2 null on top .949 -> .965. Still falling slowly at
epoch 7. `data/libmatch/reader/v1/`.

**Results: reader (measured 2026-11-20).** `data/libmatch/reader/v1/read/`. Same rows and fusion protocol as the
controls. Gated fusion: separate weights for positive and negative evidence on candidates with at most 2 vs more
references, plus the gap to the list's best referenced candidate. Fitted by coordinate ascent on one half,
applied to the other.

| bench v3 dev, roster all (internal eval) | reader | reader_ref | gbm_ref | fused reader | gated reader | fused gbm | gated gbm | stage 2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pub C1 (136), rivals | .568 | .696 | .683 | .743 | .749 | .739 | .741 | .768 |
| pub C1, drop | .608 | .728 | .703 | .765 | .760 | .764 | .766 | .768 |
| np C1 (40), rivals | .325 | .863 | .865 | .835 | .850 | .890 | .890 | .920 |
| np C1, drop | .450 | .896 | .806 | .907 | .893 | .876 | .877 | .920 |
| pub C2 (779), rivals / drop | | | | .752 / .746 | .754 / .748 | .758 / .749 | .757 / .750 | .748 |
| np C2 (113), rivals / drop | | | | .838 / .818 | .831 / .824 | .836 / .828 | .831 / .828 | .822 |
| e180 C2 (536), rivals / drop | | | | .864 / .840 | .864 / .841 | .860 / .841 | .859 / .841 | .840 |

Class-mix delta vs stage 2. Each class is the row mean over all bench strata of that class, weighted .16/.45/.39;
this differs from the pool-balanced figure above, so compare deltas only.

| condition | fused gbm | gated gbm | fused reader | gated reader |
|---|---:|---:|---:|---:|
| rivals | +.0042 | +.0037 | +.0036 | +.0044 |
| drop | -.0007 | -.0001 | -.0016 | -.0017 |

Paired bootstrap (4,000 resamples of queries), reader_ref - gbm_ref:

| population | difference [95% CI] |
|---|---|
| pub C1, rivals | +.012 [-.017, +.044] |
| pub C1, drop | +.026 [-.009, +.060] |
| np C1, drop | +.090 [+.019, +.170] |
| np C1, rivals | -.003 [-.097, +.098] |

Own-key holdout C1 (np-series, truth's own references kept, guard keys never trained), lists with >= 2 referenced
keys:

| condition | lists | reader_ref | gbm_ref | rule | reader_ref - gbm_ref [95% CI] |
|---|---:|---:|---:|---:|---|
| drop | 466 | .875 | .864 | .816 | +.012 [-.011, +.035] |
| rivals | 499 | .872 | .863 | .797 | +.008 [-.011, +.027] |

C2 null on top of every referenced rival (reader vs gbm):

| population | lists | reader | gbm |
|---|---:|---:|---:|
| np-series, drop | 532 | 84.2% | 92.5% |
| np-series, rivals | 671 | 85.1% | 93.6% |
| served np-series (all C2) | 999 | 85.8% (.16 rivals above the null on average) | 92.1% (.10) |
| served enveda-series (all C2) | 1,838 | 99.7% | 99.8% |

Against the predictions:

| prediction | outcome |
|---|---|
| pub C1 standalone .76 [.70, .82] | missed. reader_ref .696 (null-free ranking), raw reader .568 (null bias as in the GBM) |
| bench np C1 .95 [.90, .98] | refuted: .863 / .896 |
| np-series C1 >= rules + .02 | held: +.06 / +.075 |
| reader > GBM by >= .01 | point estimates +.008 to +.026, every CI includes 0 except np C1 drop (40 queries); not established |
| pub C1 fused .81 [.77, .85] | missed: .743-.765, below stage 2 .768 in every variant |
| C2 fused cells >= stage 2 - .003 | held under rivals; failed once under drop (np C2 fused reader .818 vs .822; gated .824 passes) |
| np-series C2 null on top >= 70% | held (84-86%), below the GBM's 92-94% |

Where the C1 loss sits (CPU, `data/tmp/libmatch_20261120/bottleneck.py`; bench pub C1, rivals):
- 20 of 136 queries have no truth reference left after copy and processed-copy removal. Stage 2 .636, reader
  .006. No reference reader can act there.
- On the 116 with truth references:

  | scorer | RR | vs stage 2 .791 [95% CI] |
  |---|---:|---|
  | reader_ref | .815 | +.024 [-.038, +.087] |
  | gbm_ref | .800 | |
  | fused reader | .761 | -.029 [-.052, -.009] |
  | gated reader | .768 | -.023 [-.042, -.008] |

  Fusion as specified (score minus null, weights fitted on the class mix) costs C1 even where the standalone
  ranking ties stage 2. The weights the C2 cells want push down truths whose own references match poorly.
- Of the 33 such queries the reader does not rank first, 22 have truth best fine entropy < .3 to their own
  references (median .07; best rival .53; median 8 truth references). The truth's references are measured in
  other collections and do not match the query spectrum. On np C1, the 9 misses are near-identical isomer spectra
  (truth .61 vs rival .70).
- Caveat: ef_max here is over the 4 x 4 drawn pairs, not all pairs.

What these show:
1. The listwise reader on the same alignment evidence is not reliably better than a GBM on pair summaries. Where it
   could act, the null-free ranking ties stage 2 on pub C1 (116) and trails it on np C1.
2. Gated fusion does not remove the C1 cost: +.004 on the mix under "rivals", nil to slightly negative under
   "drop", the same as the GBM.
3. The C1 misses with truth references are mostly cross-collection mismatches: the truth's own references score
   near zero against the query.

What they do not show:
- Whether a better spectrum similarity would fix those (the mismatch may be adduct/CE/instrument, not the matcher).
- Anything about served panels beyond C2 null placement: no panel RR, because the clean incumbent rows (bench,
  `data/roster/v2/scores/`) have not landed.

Plumbing check on the exposed Enveda first-128 pilot (engineering control only,
`data/tmp/libmatch_20261120/pilot_plumb.py`):
- The pilot's qid must be mapped through `incumbent-pilot-v1/query-map.parquet` (it diverges from the panel's qid
  at query 10).
- With that mapping, served-list evidence joins 2,325 of 1.72M stage-2 rows in 121 of 128 queries, and 26 of 3,200
  issued slots (11 in slots 1-5; 25 of the 26 below the null). No truth carries evidence, as required.
- Stage 2 RR reproduces (.955 vs bench's .956).
- On served panels this component can touch at most about 1% of issued slots.

**Follow-up (lead, 2026-11-20): the 22 mismatches, calibrated evidence, and the cross-collection panel. CPU only.**
No predictions were written before these reads. The stated expectation was the lead's: a calibrated LLR "removes
the C1 cost".

*(1) What the 22 mismatches are* (`data/tmp/libmatch_20261120/mismatch.py`; all query scans x all kept truth
references, `calib/v1/bench_rivals_v2_cond.parquet`):

| truth's best reference vs the query | 22 mismatches | 83 hits | 11 other misses |
|---|---:|---:|---:|
| no same-adduct reference (other polarity or adduct) | 10 | 13% | 1 |
| same adduct, other instrument family | 8 | 28% | 2 |
| same adduct and instrument | 4 | 59% | 8 |
| CE within 5 under the same adduct | 1 | 14% | 2 |
| all-pairs truth similarity < .3 | 16 | 4% | 0 |

- Six of the 22 were artefacts of the control's 4 x 4 draws. Over all pairs their truth similarity is .47-.94.
- So most mismatches are acquisition mismatches. Only 4 are same-adduct, same-instrument disagreements, which a
  better spectrum matcher could fix directly.
- The other 18 need cross-adduct, cross-polarity or cross-instrument reading. The 11 other misses are rivals that
  genuinely match (median .83).

*(3) Calibrated evidence* (`src/casmi/libmatch/calib.py`, `data/libmatch/calib/v1/`).

Method:
- LLR(s, c) = log p(s | truth, c) / p(s | not truth, c), with conditions c:
  - a same-collection reference (yes/no),
  - best acquisition match (none / adduct / adduct and instrument),
  - CE within 5,
  - reference count (1-2 / 3-8 / 9+).
- Fit: logistic regression with cell and source intercepts plus hinge(s) x condition interactions. Each cell is
  normalised so that E_F[exp LLR] = 1 over its non-truths, which needs no truths in the cell. A synthetic test
  recovers Gaussian LLRs (`tests/test_libmatch.py`).
- Out-of-fold calibration rows: np-series drop/rivals/keep plus the other half of the bench queries' rivals/drop/
  keep lists. The keep lists are the only source of truths with same-collection references. The reader scored
  them on CPU.
- Scorers: the reader (list-relative logit minus null), the GBM, and per-key similarity (all pairs plus
  same-adduct pairs).
- Two fusions:
  - Bayes: stage 2 + T x LLR, where T ~ .6 makes stage 2 a calibrated listwise likelihood.
  - Stacked: a listwise softmax over stage 2, positive LLR, negative LLR and reference presence, weights fit on the
    other half under the class mix.

Bench v3 dev, the served "rivals" condition. Deltas vs stage 2, paired bootstrap 95% intervals:

| fusion | class mix | pub C1 | np C1 | pub C2 | np C2 | e180 C2 |
|---|---|---|---|---|---|---|
| Bayes, reader | -.001 [-.007, +.005] | +.024 [-.009, +.060] | -.105 | -.020 [-.030, -.012] | -.039 | +.024 |
| Bayes, GBM | -.011 [-.017, -.006] | -.006 | -.054 | -.021 | -.045 | -.009 |
| Bayes, per-key similarity | -.019 [-.024, -.013] | +.016 | -.009 | -.031 | -.069 | -.042 |
| stacked, reader | +.006 [+.002, +.010] | -.017 [-.035, -.001] | -.078 | +.015 | +.014 | +.019 |
| stacked, GBM | +.005 [+.001, +.008] | -.028 | -.033 | +.017 | +.008 | +.015 |
| stacked, per-key similarity | +.003 [-.001, +.007] | -.038 | -.038 | +.017 | +.021 | +.011 |

Under "drop", every stacked fusion is within ±.002 of stage 2 on the mix. Bayes positive-only, under "drop", reader:
pub C1 +.044 [+.014, +.077] but pub C2 -.021.

What this shows:
- Calibrating the reference evidence does not remove the C1/C2 trade. At full Bayes weight it lifts pub C1 and
  costs C2/C3 by about as much: referenced rivals rise above unreferenced truths.
- At the weight the data choose given stage 2, C2 gains and the C1 cost returns.
- The stacked weights:

  | term | fitted weight |
  |---|---|
  | stage 2 | 1.65-1.76 (about 1/T) |
  | positive LLR | -.34 to +.37 |
  | negative LLR | .07 to .59 |
  | reference presence | -1.57 to +.59 |

  Bayes would give the LLR weight 1 against stage 2's 1.7, so the data keep about 0-35% of the evidence. The
  weights also vary between halves.
- The cause is double counting, not miscalibration:
  - Stage 2 already reads the references: the shortlist carries `lib_sim_max`, `lib_frag_max`, `lib_n` and the
    `ana_*` analogue features.
  - The per-key similarity scorer's rival LLRs are equal in C1 and C2 lists (mean -1.33 vs -1.28), so the C2 cost
    is not an artefact of the reader's list-relative score. The reader's rival LLRs do shift (-5.8 in C2 lists vs
    -4.2 in C1).
- The principled form is evidence plus a prior in which the reference evidence replaces stage 2's library features
  rather than adding to them. That needs stage 2 refit without them, which belongs to the decision layer, not here.
- The best measured gain is the stacked reader: +.006 [+.002, +.010] on the mix under "rivals". It is nil under
  "drop".

*(2) Guarded cross-collection near-isomer panel* (`src/casmi/libmatch/xpanel.py`, `data/libmatch/xpanel/v1/`).
- A query is a guard key's spectrum in one collection. Positives are the same key and adduct ([M+H]+/[M-H]-) in
  other collections; negatives are same-formula keys with Tanimoto >= .7 in other collections. Mirror copies of the
  query are removed from both sides.
- Both keys are series-guard keys, so c2 and libmatch never trained on them or their scaffolds.
- Size: 709 query keys, 1,697 distinct near-isomer key pairs, 3,533 queries, 7,863 (query, rival) pairs.
- Entropy baseline: pairwise error .172 (query-averaged .166); truth similarity median .89, rival .53.
- Caveats:
  - "Collection" is the library label, and gnps/mona aggregate many labs.
  - Copy detection removes re-deposits but not shared-source processing.
  - Intervals must be clustered by key.
- Built on CPU and not yet used; the contrastive reader waits on the rows_library probe.

