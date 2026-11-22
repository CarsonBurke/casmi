---
date: 2026-11-20
line: writer
arm: absent-truth-system-reach-ceiling-independent
status: completed
result: v3 dev C3 proposal ceiling small (union reach e180 .912, pub .862, np .979); independent placement +.043 (folds), +.006 (panel held out); slot_fill on S2o-nbL +.0098 [+.0055,+.0142]; crossover reach .279 vs direct .180
topics: writer, generation, c3-absent-truth
moved_from: ABLATIONS.md line 23768 at b2b89c7b
---
## 2026-11-20: writer, absent-truth system: reach ceiling, independent verification, placement (agent writer; brief in the lead's message; code `src/casmi/absent/`; scratch `data/tmp/writer_20261120/`)

**Archived facts that set the frame (CPU, read before any prediction).** v3 dev C3 (e180 464, pub 585, np 97):
- Served c2's 512 draws at W1's first formula emit the truth for e180 .894 / pub .667 / np .794 of C3 queries
  (eval_lists v1 `written`); at the truth formula `runs/aligned/c2/reach` gives reach@1 .478/.284/.361,
  @10 .810/.569/.722, @128 .912/.674/.794. e180 reach stays .82 at nn_lib < .6, so e180 C3 truths are not
  just near library analogues. C3 truths are outside c2's prior, synthetic and measured sets (A′ exposure audit).
- The W1 roster (NP-seed and guided edits) holds the truth for .239/.744/.979; listed or written .907/.860/.990.
- Release C3 RR .474/.425/.547; c2 q alone .544/.347/.476 (bench `all` roster).
- On listed + written rows at W1's formula (no W1 scores on writes): z(F0) + z(q) + z(A′) reads C3 .636/.468/.531
  and C2 .618/.529/.688 (release C2 .863/.766/.881). Same-evidence scorers do not separate present from absent;
  W1's catalogue-row evidence is what C2 rides on, so the decision is placement.
- The opposite regime is series-absent chemistry: the archived series-held-out writer reaches .099 on clean z
  (docs/history/denovo-decision-2026-11-19.md). Proposal matters there.

**Ceiling read (planned, CPU).** Per C3 query and proposal source, is the truth (ik14, metric key checked on hits)
reached directly within top-k, within one edit (`casmi.generate.edits.EDITS`, both directions) of a top-k seed, or
within two (N1(seed) ∩ N1(truth))? Sources: c2 writes at W1's formula (top 1..512 by sampled score), c2 at the truth
formula, W1 roster by release rank (top 10 as edit seeds), library spectral analogues (eval analogue index with eval
molecules removed, top 8 per query, `data/tmp/judge_analog_20261119/eval/donors.parquet`). Detach hits from seeds
that contain the truth are reported apart (a novel compound has no measured derivative). Stratified by nn_lib band.
np-series repeats it with the truth deleted from the catalogue (analogue index with the guard's held scans removed).

**Predictions (before running).**
- P1. One edit of c2's top-10 writes adds truths outside listed ∪ written-512: e180 +.01 to +.03, pub +.02 to +.05.
- P2. Library analogues (top 8): direct hit ~0 (eval molecules excluded); one-edit reach e180 .05-.15 (Enveda-180's
  combinatorial series differ by building blocks, not by the NP edit set), pub .15-.30, np .25-.45; two edits add
  +.05 to +.15 each.
- P3. One edit of the W1 top 10 adds +.02 to +.06 on pub beyond the roster (the guided edits already took most).
- P4. Union of every source within two edits: e180 .93-.96, pub .90-.94, np ~1.0. So on v3 C3 the ceiling from
  better proposal is small (≤ .08 of queries) next to the reached-but-misranked share (e180 ~.45, pub ~.45).
- P5. np-series, truth deleted: analogue one-edit reach .10-.25; two-edit .25-.45.

**Ceiling result (v3 dev C3, CPU).** `python -m casmi.absent.v3`. Took 3,050 CPU-s, peak 3.4 GB. Every one-edit hit
passed the metric-key check (1,217/1,217). 32% of the library hits are detaches from a derivative; the "edit1" rows
below exclude them. Each cell is the share of C3 truths reached (e180 / pub / np):

| Source | direct@1 | direct@10 | direct@512 | edit1 of top 10 (8 lib) | edit2 of top 10 |
|---|---|---|---|---|---|
| c2 writes at W1's formula | .463 / .275 / .361 | .784 / .552 / .701 | .894 / .662 / .784 | .407 / .391 / .546 | .830 / .641 / .794 |
| c2 at the truth formula (oracle) | .478 / .284 / .361 | .810 / .568 / .711 | .918 / .672 / .784 | | |
| W1 roster | .142 / .251 / .340 | .233 / .624 / .845 | .239 / .732 / .959 | .248 / .561 / .773 | .289 / .720 / .959 |
| library analogues | 0 / 0 / 0 | | | .086 / .145 / .320 | .159 / .316 / .536 |

The truth is reached by the union of every source, added cumulatively:

| Union | e180 | pub | np |
|---|---|---|---|
| now: W1 roster ∪ c2 writes (512) | .907 | .851 | .979 |
| + one edit of the c2 top 10 | .912 | .853 | .979 |
| + one edit of the W1 top 10 | .912 | .862 | .979 |
| + one edit of the library top 8 | .912 | .862 | .979 |
| + two edits of all three | .914 | .875 | .990 |
| + c2 512 at the truth formula | .942 | .889 | .990 |

- **Predictions.**
  - P1 wrong, too high: +.005 / +.002 against +.01–.03 / +.02–.05.
  - P2 held for e180 (.086) and np (.320). pub was just under its band (.145). Two edits added +.07 / +.17 / +.22,
    so pub and np went over the predicted +.05–.15.
  - P3 wrong, too high: +.009 against +.02–.06.
  - P4 under the band for e180 (.914) and pub (.875), held for np (.990).
  - The conclusion P4 was meant to support holds more strongly than predicted. Better proposal can add at most
    about .03 of v3 C3 queries. The reached-but-misranked share is the lever: release C3 RR is .474 / .425 / .547,
    against .91 / .86 / .98 reached.
- **Why the edit sources add nothing.** One edit of c2's top writes reaches 41% of e180 truths, but those truths are
  already among c2's 512 draws: the sampler covers its own one-edit neighbourhood. One edit of the W1 top 10 likewise
  repeats the guided edits W1 already applied. The truths no source reaches are far from every seed, and they
  cluster:
  - pub at nn_lib < .6: 130 queries, 34% unreached, about 44 of pub's 87 misses;
  - e180 at nn_lib < .7: about 11% unreached.
  - Formula choice explains part of it: c2 at the truth formula adds +.028 e180 and +.014 pub.
- **Consequence for the build.** Spend nothing on edit proposal for v3 C3. If proposal gets compute, it goes to
  formula breadth (c2 at the formulas ranked second and below), which is worth up to .028 on e180. The main work is
  verification and placement of rows that already exist.

[Summary](data/tmp/writer_20261120/reach_v3/summary.json) · [Rows](data/tmp/writer_20261120/reach_v3/reach.parquet)

**Placement with independent verification (planned, CPU; written while the fit ran, before any of its output).**
`python -m casmi.absent.place` (`casmi.absent.place`) uses the gate's conditional logit with two changes:
- **Catalogue channel.** It holds database members only, kept in release order.
- **Hypotheses.** Listed non-members (edit products) and admitted writes are hypotheses, scored on one scale. 647
  listed non-member truths and 381 write truths fall here, against 1,571 member truths.

There are three variants, each read under truth-formula folds and leave-one-panel-out, with no membership inputs:
- `writer_only`: kind, c2 q/sampled/rank, and W1 score/rank.
- `indep`: adds F0 and A′ gaps and ranks, c2 PMI, and query margins from the independent scores.
- `indep_noc2`: drops c2's q, sampled score, rank and PMI, so no self-preference is possible.

Predictions:
- P6. `writer_only` − release: formula folds +.005 to +.015; panel held out −.005 to +.005. It is the gate's
  `nomem` with edit products moved to the hypothesis side.
- P7. `indep` − `writer_only`: formula +.005 to +.02 over all 2,750 queries (C3 +.02 to +.05); panel held out
  +.003 to +.015. On listed and written rows, z(F0)+z(q)+z(A′) beat the release order by +.16 on e180 C3, but it
  also loses on C2, and the fit has to trade the two.
- P8. `indep_noc2` − `indep`: −.01 to 0. c2's q stays informative despite self-preference. If `indep_noc2` ≥
  `indep`, self-preference dominates c2's evidence on its own writes.
- P9. Held-out AUC for "truth not a member": `indep` .90-.94.

**Placement result (bench v3 dev, 2,750 queries; 4,294 CPU-s, peak 3.6 GB; `data/tmp/writer_20261120/place`).**
Δ RR against the release, with 95% paired query bootstraps:

| Read | all | C2 | C3 | e180 C3 | pub C3 | np C3 |
|---|---|---|---|---|---|---|
| `writer_only`, formula folds | +.015 [+.008, +.022] | −.025 | +.074 | +.027 | +.096 | +.164 |
| `indep`, formula folds | **+.043 [+.035, +.052]** | −.024 | +.141 | +.134 | +.139 | +.181 |
| `indep_noc2`, formula folds | +.029 [+.020, +.037] | −.022 | +.104 | +.083 | +.118 | +.127 |
| `writer_only`, panel held out | −.023 [−.032, −.015] | −.072 | +.043 | −.051 | +.099 | +.158 |
| `indep`, panel held out | +.006 [−.003, +.015] | −.071 | +.114 | +.085 | +.130 | +.160 |
| `indep_noc2`, panel held out | −.018 [−.028, −.009] | −.073 | +.059 | −.018 | +.109 | +.119 |

Two paired contrasts between the variants:
- Independent evidence: `indep` − `writer_only` is +.028 [+.021, +.035] with formula folds and +.030 [+.022, +.037]
  with the panel held out. On e180 C3 it is +.107 and +.136. It is C2-neutral (+.001 both ways).
- Self-preference: `indep` − `indep_noc2` is +.014 / +.024. c2's evidence still adds once independent evidence sits
  beside it.

Held-out NLL is 1.48 for `indep` against 1.69 for `writer_only` (formula folds); with the panel held out it is 1.79
against 1.95. The absent AUC is .877 / .824 (formula folds / panel held out), against `writer_only` .842 / .810.

**Hybrid (`slot_fill`, `--hybrid-only`).** The release keeps its slots: which positions hold a member and which a
hypothesis. The fitted model only reorders the hypotheses inside their slots:

| Read | all | C2 | C3 | e180 C3 | pub C3 | np C3 |
|---|---|---|---|---|---|---|
| hybrid `indep`, formula folds | +.019 [+.014, +.023] | +.001 | +.044 | +.099 | +.007 | +.003 |
| **hybrid `indep`, panel held out** | **+.0085 [+.0042, +.0127]** | +.0005 | +.020 | +.048 [+.029, +.067] | +.001 | −.001 |
| hybrid `indep_noc2`, panel held out | −.006 [−.011, −.000] | −.000 | −.013 | −.024 | −.006 | −.007 |
| hybrid `writer_only`, panel held out | −.014 [−.018, −.010] | −.001 | −.032 | −.059 | −.014 | −.009 |

- **Diagnosis.** The `indep` gain has two parts that behave differently.
  - **Within-hypothesis order.** F0 and A′ beside c2's q order the hypotheses better than the release does on e180
    (+.048 C3 with e180 held out). It costs nothing on C2 and transfers.
  - **Channel split.** Moving rank mass from members to hypotheses is +.094 C3 against −.071 C2 with the panel held
    out, net about zero. That is the gate's failure mode again: the member/hypothesis offset learned on two labs
    misplaces the third. e180 C2 falls −.098 when e180 is held out, and pub C2 falls −.063.
  - Without c2 (`indep_noc2`), the within-hypothesis order loses to the release. F0 and A′ are not enough without q;
    q's information outweighs its self-preference. On pub and np the release's order among hypotheses (W1's
    stage 2 on edit products) is already as good as any fusion here. The decomposition gives release .764 / .872
    against z(F0+A′+q) .667 / .663 on hypothesis-only lists.
- **Predictions.**
  - P6: formula folds held (+.015). Panel held out came in under the band (−.023).
  - P7: wrong, too low. It was +.028 / +.030 against +.005–.02 / +.003–.015, and C3 +.067 / +.071 against +.02–.05.
  - P8: wrong in sign. c2 adds +.014 / +.024; self-preference does not dominate.
  - P9: wrong, too high (.877 against .90–.94).
- **The release's split is at a uniform optimum** (`data/tmp/writer_20261120/shift.py`, `place/shift.json`). Every
  hypothesis row of the release, or of the hybrid, was shifted by a whole number of slots (the release is stored
  as −rank). The best shift is 0 on each panel separately. One slot either way costs .02-.06 on pub, .02-.06 on
  np and .02-.12 on e180. The 25-slot split needs no constant correction per lab. What `indep` gains in-domain
  from the split is per-query adaptivity, and that adaptivity is what fails across labs.
- **Ship candidate.** Hybrid `indep` read with the panel held out: +.0085, C2-safe. It needs F0 and A′ on every
  hypothesis row at serve time. A′ currently covers admitted writes and listed rows of the chosen formula.
- **Which independent scorer serving needs (planned, CPU; predictions before the run).** F0 is the costly input at
  serve time. It has to score every listed row (gaps and ranks are taken against the query's best row of any kind),
  and it needs drawn graphs and fragment tables built on the notebook's CPU and an fp16 port for the T4. A′ uses c2's
  own reader on rows c2 already reads. Two variants run under the same machinery and both splits: `indep_noa` (F0,
  no A′) and `indep_nof0` (A′, no F0), out `place_v2/` beside the re-read `indep` (planned as `place_ablate/`).
  - P17: hybrid `indep_nof0`, panel held out, +.003 to +.008, keeping at least half of `indep`'s +.0085.
  - P18: hybrid `indep_noa`, panel held out, +.000 to +.006. A′ is c2's architecture under a series hold-out, so it
    shares more with c2's q than F0 does, but on the chosen formula it is the sharper reader.
  - Ship rule: when `indep_nof0` keeps at least .006 with the panel held out, ship it and drop F0 from the
    notebook. Otherwise ship `indep` and price F0.
  - A feature defect, fixed before these runs. The bench stores W1's fused score `s` as NaN on writes. `s_gap`
    was taken against the release's first row, so in the 178 dev queries (6.5%) whose first row is a write, every
    listed row's `s_gap` became 0. It is now taken against the best listed row (`casmi.absent.slotfill.features`,
    shared by the fit and serving). `indep` is re-read under both splits beside the two ablations (`place_v2/`).
- **Serve-path parity (planned, GPU, ≤ 15 min).** The offline A′ and c2-prior features came from research readers
  (`challenge_cross_q_score.py`, c2tables `TokenReader`). The notebook would read them through
  `casmi.aligned.serve.likelihoods`, the reader that already gives the release its q. `serve_parity/parity.py`
  reads every dev pair the evidence has A′ (1,098,864) or a prior for through that function: A′, and c2 with
  `prior=True`. It runs once in bf16 and once in fp16 forced, the T4's precision.
  - Price: the analytic minimum is about 4.5 GPU-min (A′'s own scorer read 1.03M pairs in 41 GPU-s here; c2 reads
    twice, conditional and prior; two precisions). Predicted 8-12 GPU-min with `ListReader` overheads and compiles,
    in one slice with a 15 min limit.
  - P19: bf16 serve-path A′ against the archived A′: median |Δ| ≤ .01 nat, p99 ≤ .1. The checkpoint and drawings
    are the same; batch shapes and source version differ.
  - P20: fp16 against bf16: median |Δ| .05-.15 nat, p99 about 1 nat (D0's bf16-vs-fp32 read: median .14, p99 .99).
  - P21: slot fill with every c2-family input replaced by its fp16 serve-path value moves dev RR by at most .002.
  - **Result (jobs 22492-22493, about 594 GPU-s: A′ bf16 92 s, c2 bf16 152 s, A′ fp16 141 s, c2 fp16 209 s;
    `serve_parity/compare.json`).**
    - P19 holds. A′ bf16 against the archive: median |Δ| 0, p99 1.9e-6, max 2.77 nat (1,054,625 pairs). c2's q is
      exact against the release's (p99 0). The c2 prior against c2tables: median .00085, p99 .0045.
    - P20 holds at the p99 (A′ .94, q 1.03, prior .90) but not quite at the median: A′ .18, q .18, prior .15 against
      .05-.15. D0's .14 was bf16 against fp32. Here both sides are 16-bit, so bf16's own 8-bit-mantissa error adds
      to fp16's.
    - P21 holds. Slot fill with every input at its fp16 value: `indep` +.00045 [−.0003, +.0013] (19 queries up,
      27 down), `indep_noa` +.00037, `indep_nof0` +.00038. In bf16 the RR is identical for all three (16 rows
      move within the best 25 for `indep`). Serving coverage in bf16 (the gaps filled): `indep` +.00002.
- **A second leak, fixed before the result.** c2tables also holds the truth formula's rows in the 50 dev queries
  where it is not W1's formula. There, `pmi_missing` = 0 marked the truth's formula, a coverage serving cannot have.
  c2's prior and A′ are now kept only on rows of W1's formula and on writes (`place.evidence`, `served_formula`),
  as serving reads them. Every earlier `place_v2` output was deleted and re-run.
- **Result (`place_v2/`, all 2,750 dev queries, against the release).**

  | read | formula folds | panel held out |
  |---|---|---|
  | hybrid `indep` | +.0189 [+.0145, +.0233] | **+.0093 [+.0051, +.0133]**; C2 +.0005, C3 +.0217, e180 C3 +.0507 |
  | hybrid `indep_nof0` | +.0080 | −.0058 [−.0098, −.0021] (pub C3 −.013, e180 C3 −.018) |
  | hybrid `indep_noa` | +.0129 | −.0044 [−.0078, −.0011] |

  P17 and P18 were wrong. Each independent scorer alone loses to the release once the panel is held out. Diagnosis:
  with one independent scorer, the fit leans on c2's own q and pmi features for the hypotheses. Those are what the
  release already orders by, and that weighting fits the training labs' series, not the panel's. With F0 and A′
  together, the hypothesis order rests on the two readers that did not propose the row. By the ship rule, ship
  `indep` and price F0. The non-hybrid model still fails C2 (−.071), so slot fill stays the form.
- **Serving now matches the fit's lists (`casmi.aligned.serve.distinct_rows`).** Bench v3's issued list holds each
  metric key once, at its first row in release order (`challenge_safe_placement.release_order`). That drops about
  20 twins a query. Serving had kept them, so ranks and gaps would have counted rows the fit never saw, and a twin
  would have taken a hypothesis slot. Serving now drops them the same way, and drops them from the answers table
  too. The 13.6 ms metric key is computed only for rows that share a heavy-atom skeleton (`casmi.chem.skeleton_key`,
  0.25 ms) with another row of their query. On 306 eval-list queries (166,687 rows), all 3,947 twin groups stay
  within one skeleton group. The rows needing the full key are 23.6% of the total. Rows without a skeleton are
  exactly the 62 rows without a metric key, which the bench also drops.
- **F0 at serve time (`casmi.one.fserve`; parity planned, GPU ≤ 15 min).** No serving code read F0. The offline
  scores came from `challenge_f0_score.py`, which needs registered fragment stores, reused archive likelihoods and
  bf16 AOT graphs, none of which a notebook has. `fserve` reads each structure's record from the shared molecule
  cache (`kgroups.records`, the records omni's serve path packs, so a notebook featurises a candidate once for both,
  per the lead), in `SortedRecords` order. It reads with fread's plain path compiled per bucket, under autocast at
  the device's precision (fp16 on a T4). `serve_parity/f0.py` reads every archived (query, drawing) of the dev
  queries with qid % 6 == 0 through it: 459 queries, 308,933 rows, 738,731 instances. Prepare took 161 s on 4
  CPUs, almost every record already cached. Each query's views match the archive's `n_views`. Reads in bf16, then
  in fp16 forced.
  - Price: the analytic minimum is about 3.3 GPU-min (the offline path's 0.13 ms an instance, twice). Predicted
    8-12 GPU-min, since the plain path does not reuse acquisition encodings and compiles each bucket twice. One
    slice, limit 15 min.
  - P22: bf16 served F0 against the archive: median |Δ| ≤ .005 nat a bag, p99 ≤ .05. Same checkpoint, records and
    precision, different kernels (plain compiled against AOT wire graphs) (F's bf16-vs-fp32 envelope: median .002, p99 .017).
  - P23: fp16 against bf16: median ≤ .01, p99 ≤ .1, with no extra nulls (no overflow).
  - P24: slot fill (`weights_indep`) with fp16 served F0 in place of the archive's moves the sample's mean RR by at
    most .001.
  - **Path settled before the read: F0 reads the shared cache in place.** In between, F0 read its own `pack_store`
    copy (omni's layout), then featurised from SMILES with `build_store`, because the kernel lacks the local 538 GB
    cache. Both were dropped once kaggle fixed the kernel layout: every stage now resolves one `casmi.cache.ROOT`,
    so there is one cache. The shortlist omni scored is already in it, only the writes are featurised, and F0
    copies nothing. A pack would have re-featurised about 200k structures and added about 7.5 GB beside omni's
    cache and pack, about 22 GB in all against the 20 GB disk. `build_store` from SMILES measured 0.70 ms a
    structure on 4 workers (179k in 126 s, machine loaded). That is the cost wherever the cache lacks a structure.
    P22-P24 stand. They also require the null sets to match exactly: `f0_missing` carries −6.16.
  - **Result (job 22484, attempt 1: about 785 s in the slot; `serve_parity/f0_gpu.json`, `f0_compare.json`).**
    - P22 holds. bf16 served F0 against the archive: median |Δ| .0006 nat a bag, p99 .0135, max .083 (308,834
      rows). The null sets match exactly (no row scored on one side only); the 99 rows null on both are the 98
      structures the trunk cannot read and one more.
    - P23 holds. fp16 against bf16: median .0028, p99 .024, max .10, no extra nulls (no overflow in the read).
    - P24 sits at its edge. One sample query moves up and none down: +.0011 mean over the 459 sample queries,
      under `place_v3`'s weights in both precisions and under `place_v2`'s in bf16. Under `place_v2`'s in fp16 it is
      two queries up and none down: +.0014, past the .001. RR moves in whole places, so one query on 459 is
      .001; the prediction allowed at most one place flipped. Rows moved within the best 25: 162 (bf16) and 452
      (fp16) of the 459 queries' lists.
    - The price was 785 s against a predicted 8-12 GPU-min and an analytic 3.3 GPU-min. The batches themselves
      took 64 s (bf16) and 68 s (fp16). Compiles took 70 s (bf16, partly warm) and 278 s (fp16, cold), and the
      GPU waited on collation for 177 s and 123 s, on a loaded host.
    - The fp16 headroom pass (`margins`, kaggle's check) failed at first: the fp16 read left
      `torch.cuda.is_bf16_supported` patched to False, so bf16 autocast refused. After the fix it ran alone (22484
      attempt 2, about 21 s, 1.7 GB anon). Over 17 eager bf16 batches in all four buckets, the largest ReLU² input
      is 27.25 against fp16's 255.9 (about 9x headroom), the largest module output is 742.6
      (`trunk.blocks.1.ffn.2`, about 88x under 65,504), and no module reaches fp16's maximum. Together with P23's
      exact null sets, F0 needs no fp16 guard on a T4.
    - An earlier count said 58-63k rows moved in every query. It counted the release's unordered rows, which are
      NaN on both sides, as moved (NaN ≠ NaN). Fixed in `compare.py` and `f0.py`. The A′ decision counts above in
      this section were inflated the same way: `indep` bf16 moves 1,715 rows (16 within the best 25), fp16 438,315
      (11,244), serving coverage 75,344 (669). The RR deltas were never affected.
  - **P25 holds on the read but not on the mechanism (`place_v3/`).** The panel-held-out hybrid `indep` read is
    +.0091 [+.0050, +.0132] against v2's +.0093. C2 +.0005, C3 +.0213, e180 C3 +.0496. Formula folds +.0190.
    `indep_noa` panel held out reads −.0046, `indep_nof0` −.0058, so there is still no positive fallback.
    `pmi_missing` did not shrink toward 0: it went from +1.14 to −.99, and `a_missing` from −2.92 to −.99, the
    same value (`indep_nof0`: both −1.23). After filling, the 2,665 rows still missing A′ are, by count, the 2,665
    still missing the prior: the rows neither tokeniser can spell. The indicators are then one column, and the
    l2 fit splits a single penalty between them (−1.98 on such a row, against −1.78 before). Every other
    coefficient moved by at most .13 (`f0_missing` −6.16 → −6.03). Cost: about 13,600 CPU-s for all five
    variants (both splits) and the three fits, 31.8 min wall, 3.5 GB peak.
  - **A served query with some spectra of unknown adduct gets F0 over the rest (decided, not tested on dev).** No
    dev query has one (0 of 6,759 spectra), so the fit never saw a partial bag (review of b8c1ef2). The
    alternatives were to null F0 for such a query or to sum over the spectra F reads. Every row of a query is
    summed over the same bag, and slot fill only permutes a query's rows. So the gap and rank features still compare
    rows on equal terms, and dev already spans many bag sizes. Nulling would set `f0_missing` on every row of the
    query: a constant that cancels within it, leaving the order to the other features, in effect `indep_nof0`
    (−.0058 panel held out). So the partial sum stays. A query whose spectra are all of unknown adduct gets null F0.
  - **The prepare OOM was a polars literal, not the cache.** On the cache path the prepare was killed at 6 GB
    twice. The step-by-step replay (`serve_parity/diag_steps.py`) shows anon under 1 GB through `records` and
    `supported`. It then grows about 1.7 GB/s at the known-adduct filter: `list.eval(pl.element().is_in(known))`
    with `known` the store's 2.18M known spectrum ids, which polars evaluates once per query's list (about 8 GB at
    459 queries). The kernel would have hit this too, scaled by its query count. The filter is now a lookup in a
    per-spectrum mask over the exploded ids (`fserve.prepare`). The prepare then took 17 s at 1.2 GB anon.
  - **This host reads a fresh cache in the kernel's layout.** In place, the 538 GB shared cache is zstd-compressed
    btrfs, and this job read it as small serial page faults at IOWeight=1. Each fault decompresses a whole 128 KB
    extent to keep one page. It got about 3 MB/s: `supported` alone faulted for over 4 minutes, and the read would
    fetch about 30 KB of records a structure at that rate, stalling a GPU slot. The device was not saturated. The
    lead measured this cache at 2.9-3.0 GiB/s with 16-24 threads of coalesced 8 MB preads, and 0.38 GiB/s
    single-threaded (common.md "I/O baseline"). A read of the cache that matters should use that coalesced
    parallel gather (omni-scale's `kpack.append_store`). One measurement here is not explained by the access
    pattern alone: a single-threaded sequential `dd` (4 MB blocks) of a cold offsets file got 3 MB/s at IOWeight=1
    while other jobs were reading. So the I/O weight under contention also throttled it, by an amount not
    separated from the pattern. `serve_parity/f0.py` therefore runs a copy of the source at `f0_tree/src-writer`, the
    notebook's layout, so every stage resolves an empty cache under `f0_tree/`, as the kernel's starts. Featurising
    all 304,179 structures there took about 167 s on 4 workers (0.55 ms a structure, about 2.9 GB anon: 4 workers
    of about 780 MB and the parent). They take 10.1 GB on disk, about 33 KB a structure. A read-ahead of the rows'
    offsets was tried in between and did not help (the I/O itself was starved), so it was dropped.
- **Coverage skew in the fit's evidence (review, `serve_parity/fit_coverage.py`, `coverage.json`).** Serving reads
  c2's prior and A′ on every served-formula row and on the writes. The fit's evidence lacks them on some of those
  rows:
  - prior: 12,520 rows (11,196 hypotheses, 355 writes; 1,750 queries). c2tables `pairs` holds only key-rep
    drawings, and none of these rows' drawings is one. Offline they get `pmi_missing` = 1, coefficient +1.14 in
    `weights_indep`; serving gives them a prior.
  - A′: 4,460 rows (2,983 hypotheses, 333 writes; 285 queries), 1,629 of them in `pairs`. Cause not yet split
    (unspellable vs not read).
  - F0: 860 rows in 19 queries (`n_scored < n_views`). Serving nulls the same rows if the same instances fail; the
    F0 parity read checks this on its sixth.
  - Fix: `serve_parity/parity.py` now also reads these rows through the serve path (A′ for the A′ gaps, c2 with
    the prior for the prior gaps). Fill the fit's evidence from those reads and refit `indep`. The weights now
    record the release stage they were fitted under (`place.release_stage`, bound by eval_lists' build.json), and
    `build_assets` refuses a slot-fill release whose weight, top, draws, insert or bias differs
    (`slotfill.check_stage`).
  - P25: the refit's panel-held-out hybrid read stays within ±.003 of +.0093. About 1.5% of served-formula
    hypotheses change `pmi_missing`, and the truth rate there matches the rest (.0012 vs .0011), so it is no leak.
    The `pmi_missing` coefficient shrinks toward 0 (from +1.14 to below +.6).
  - P26: no more than 300 of the 4,460 A′ gaps get a served A′. Those rows were unspellable or unreadable offline,
    and the serve path's own spelling fails on them the same way.
  - **P26 was wrong: 1,795 of the 4,460 A′ gaps got a served A′ (`compare.json` gaps).** The 2,665 left match the
    2,694 rows A′'s tokeniser cannot spell. So the 1,795 were not unspellable. The archived scorer never read them
    (its pairs were not drawn from these rows), and I took "absent" to mean "unreadable" without splitting the two.
    Of the 12,520 prior gaps, 9,855 were filled. The bf16 read also gives a prior on 16,815 rows c2tables lacks.
    9,855 of these are the fit's gaps; the rest lie outside the fit's rows (not split further). The filled values
    are in `serve_parity/gaps.parquet` (qid, drawing_id, a, prior, from the bf16 read), which the refit
    (`place_v3`, `--gaps`) takes.

**Is v3 C3 reach memorised? (lead's question; `reach_v3/truths_novelty.parquet`, `scaffold_exposure.py`,
`fragment_exposure.py`, all CPU.)**
- **Exact.** 0 / 1,146 C3 truths are among c2's training molecules (wpack2 `train`, 262,895) or its prior/synth
  rows (8.38M), by metric key or by ik14.
- **Tanimoto** to a training molecule (`aligned/novelty.parquet` `train_nn`). The median is e180 .667, pub .735,
  np .767. e180 reach@512 is flat across it: .85 / .89 / .94 / .90 from the .5 band to the .8 band.
- **Murcko scaffold** seen in training: e180 68%, pub 77%, np 85%. Reach@512 by scaffold:
  - e180: seen .902, framework only .869, unseen .898.
  - pub: seen .737, framework only .471, unseen .328. By training count 0 / 1–2 / 3–10 / >10: .40 / .53 / .65 /
    .85.
- **BRICS fragments** (at least 3 heavy atoms) all present in some training molecule: e180 99.1%, pub 68%, np 61%.
  pub reach@512 is .738 when all fragments were seen, .358 when half or more, .579 when fewer than half.
- **Reading.** Nothing is memorised. e180's reach comes from recombining Enveda building blocks that c2 trained on:
  every e180 C3 truth is made of seen fragments, and its reach does not depend on scaffold or Tanimoto distance.
  pub's reach rides on series familiarity. The archived series-absent hold-out (novel_z: clean z .099) withholds
  half-core mates as well. So it measures the regime where fragments are not known, which v3 C3 contains almost
  none of (e180) or a minority of (pub, about 30%).

**np-series reach result (P5; `reach_np/`, 8,655 CPU-s on 2 workers, peak 4.0 GB).** These are 2,000 NP
queries with library analogues (top 8) edited. The served writer and W1 trained on these spectra, so they are not
read here.

| Regime | edit1@1 | edit1@8 | edit1@8 incl. derivatives | edit2@8 | within 2 |
|---|---|---|---|---|---|
| truth deleted (its own structure and listed scans) | .048 | .091 | .138 | .173 | .190 |
| series deleted (the guard's whole held set) | .009 | .016 | .019 | .032 | .040 |

- **By acquisition.** With the truth deleted, qtof queries reach .210 within two edits and timsTOF .054. With
  the series deleted, timsTOF is 0.
- **Predictions.** P5 was too high for the truth-deleted regime: one edit came in at .091 against .10-.25, and
  two edits at .19 against .25-.45. P5 did not cover the series-deleted regime.
- **Reading.** Editing analogues works only while the series is in the library. Once the series is withheld it
  falls to .04, which matches novel_z, where library edits reach .009 on clean z. In both independent
  series-absent reads, analogue editing is not a proposal source for new chemistry.

**Half-core exposure (lead's check; `halfcore_exposure.py`, CPU, about 40 min on 2 workers).** This uses
novel-eval's series rule: a training molecule is a series member of a truth if it carries one of the truth's
single-cut cores of at least half the truth's heavy atoms (`casmi.generate.products.cuts`). Every C3 truth has such
a core. The share of truths with at least one series member among c2's training molecules is e180 99.4% (median 31
members), np 86.6% (6) and pub 81.4% (5).

c2 reach by series-member count (0 / 1-2 / 3-10 / >10):
- e180: n 3/13/74/374; @1 .33/.23/.35/.50, @512 .67/.85/.88/.90.
- pub: n 109/123/117/236; @1 .05/.10/.27/.48, @10 .19/.36/.62/.79, @512 .32/.46/.75/.88.
- np: n 13/24/20/40; @512 .62/.63/.85/.90.

This corrects the BRICS reading. e180's flat dependence on scaffold and Tanimoto distance is series familiarity
that those axes miss: nearly every e180 C3 truth has a training series (median 31 members), and reach@1 still
doubles with member count. v3 e180 C3 is not the series-absent regime: 3 of 464 queries are. pub's series-absent
share is 19% (109 queries); there c2 reaches .32@512 and .05@1, close to novel_z clean z (.18 written). Every v3 C3
reach number above is a read on a familiar series, except pub's series-absent fifth.

**Series-absent reach (novel_z; planned, CPU; `python -m casmi.absent.novel`).** These are the 1,424 hold-out
queries (z_np, z_other, z_mate, ...). Sources:
- writer A (`runs/aligned/ab/novel-z` step 15000, trained under the hold-out): its archived 512 draws at the truth
  formula, edited up to rank 10;
- library analogues (top 8) with every held structure and twin withheld from the index.

Read on clean z (a rival exists and `db_skel` is 0) against the mates.

Predictions:
- P10. A direct@512 on clean z reproduces the archived written rate, .18. One edit of A's top 10 adds +.03 to +.08
  on clean z. Two edits add +.08 to +.15 in total. The archived witness analysis puts 37 of 100 misses within six
  edited bond entries, but the 36-edit set covers only group moves. On mates, edits add +.02 to +.05 over .68.
- P11. Library analogues on clean z: one edit .01-.04, two edits .03-.08. With every half-core sharer withheld,
  analogues are scaffold-distant.

**Series-absent result (CPU; `reach_novel/`, 3,716 CPU-s, peak 2.3 GB; then `novel_distance.py`,
`novel_fragments.py`, `novel_recombine.py`).** Clean z (z_np 171 + z_other 517 = 688 queries):

| Read | z_np | z_other | clean z |
|---|---|---|---|
| A direct@512 (archived .18) | .082 | .213 | .180 |
| A within 2 edits (top 10) | .135 | .226 | .203 |
| + library analogues within 2 edits | .146 | .226 | .206 |
| Library alone, within 2 edits | .035 | 0 | .009 |
| Truth fragments (BRICS) all seen in A's training | .491 | .854 | .76 |
| Truth fragments all present among A's 512 draws' fragments | .257 | .637 | .54 |
| ... among A's top 10 / top 64 | .111 / .152 | .323 / .483 | |
| ... among A's 512 draws plus the analogues | .275 | .647 | .555 |

- **Predictions.**
  - P10 held for the direct rate (.180 against .18) and was wrong for edits: +.026 against +.08–.15.
  - P11 was wrong, too high: library one-edit reach is .003, two-edit .009.
  - Mates (z_mate, clean): direct .675, within two edits .698, so edits add +.023, inside the band.
- **Distance.** For clean z truths that A misses, the median best Tanimoto to any of the 512 draws is .44 (z_np)
  and .47 (z_other), and .35 / .33 within the top 10. Only 16% / 12% have a draw at .7 or above. The analogues are
  further still (median .29 / .26), although 10% of z_other misses have a library structure at .85 or above that
  is not within two group edits. The edit set (group attach/detach, redox, moves) cannot bridge these distances.
- **What was withheld** (`reach_novel/fragments.parquet` lists each truth's unseen fragments). By construction
  the hold-out withholds every half-core: no training molecule carries a single-cut core of at least half a z
  truth's heavy atoms. It does not withhold BRICS fragments: 85% of clean z_other truths and 49% of clean z_np
  truths consist only of fragments in A's training (the hold-out's 1,539 training-flag structures were removed
  from the count). A's reach does not depend on that: z_other .217 with all fragments seen, .219 with half or more.
- **Diagnosis.** In the series-absent regime A knows the pieces but not their arrangement. Its own draws hold all
  of the truth's fragments for 64% of z_other queries and 26% of z_np. A proposer that reassembles the pieces of
  A's draws (re-forming BRICS bonds under the formula) has a ceiling of about .55 on clean z, three times A's
  direct .18. Edits and analogue edits cannot reach these truths. Coverage is necessary, not sufficient. The next
  read enumerates formula-matched BRICS recombinations of the draws' fragments and asks whether the truth is among
  them and how many candidates there are.

**Crossover ceiling (CPU; `novel_crossover.py`, `reach_novel/crossover.parquet`, all 1,424 queries).** The read
used single cuts (`casmi.generate.products.cuts`, the hold-out's own cut rule) rather than BRICS bonds. x1 means
the truth is one side of a single cut of one of A's draws joined at its attachment to the complementary side of a
single cut of another draw (or the same one). Both sides of every cut are taken; the other side is the whole draw
less the core. "Pairs" counts unordered formula-complementary piece pairs from all 512 draws, i.e. the candidates
before deduplication.

| Pool (clean) | n | A direct@512 | within 2 edits | x1@10 | x1@64 | x1@512 | pairs median / q90 |
|---|---|---|---|---|---|---|---|
| z_np | 171 | .082 | .135 | .070 | .129 | .164 | 15,413 / 28,594 |
| z_other | 517 | .213 | .226 | .112 | .240 | .315 | 14,149 / 26,473 |
| clean z | 688 | .180 | .203 | .102 | .212 | .278 | 14,415 / 27,803 |
| z_mate | | .675 | .698 | | | .734 | 7,339 / |

- x1@512 contains every direct hit, so crossover covers all of A's writes and adds +.098 on clean z (+.082 z_np,
  +.102 z_other). Adding two-edit reach changes it by .011.
- Single-cut crossover recovers half of the fragment-coverage ceiling (.278 of .54). The other half needs two or
  more joins, or fragments split across three or more draws.
- **Diagnosis.** The pieces A writes combine into the truth far more often than A writes it: on clean z, crossover
  reaches 1.55 times A's direct rate. The cost is candidate count: about 14,000 formula-matched joins per query,
  against 512 draws. Crossover is a proposal source only if a scorer that did not produce the joins can rank the
  truth among them and among the database's isomers. Two facts bear on that:
  - K1 (`agents/objective/k1_out.txt`): with the truth inserted among the database bucket, F reads RR .659 on clean
    z and F + .1 x A_pmi reads .742; A's structure prior reads .075.
  - The assembly attachment test (above, 2026-11-19): A teacher-forced reads RR .74 among the rejoins of the two
    true pieces, against .385 for the site prior and .431 for a learned spectrum-conditioned fragment head.
  Neither measures a truth among thousands of near-isomers built from the same draws, and that is the question.

**Crossover proposer read (planned; `casmi.absent.crossover`, `casmi.aligned.score --lists proposals`,
`casmi.one.fread`).** Clean z, 688 queries.
- Proposals: A's distinct draws, plus up to N distinct crossover products that are none of the draws, in donor
  order. A join's key is the worse of its two pieces' best draw ranks, then the better. Products are coupled by
  `casmi.generate.cuts.couple`, sanitised, formula-checked and keyed by InChIKey14.
- Withheld: A trained under novel_z (no training structure carries a half-core of a z truth or of its series).
  The proposer sees only A's draws and the query formula. F (f0 step 4737) trained under the same hold-out.
- Scored, through the hold-out read's own spectra, so on one scale with the bucket's archived scores:
  - A teacher-forced: canon, prior and pmi.
  - F: the sum over the query's spectra.
- Ranked among the database bucket (`cands_holdout` less its inserted truth; already scored by both models) plus
  the proposals. RR@25 with expected ties; a truth not proposed scores 0.
- Arms, all with the same scorer:
  - D: bucket + draws;
  - X: bucket + draws + crossover top N.
- Scorers:
  - S1 = F + .1 x A_pmi. This is K1's clean-z pick, fixed and not refitted. It is the primary scorer.
  - S2 = F alone (independent of the proposer).
  - S3 = A canon (the proposer family's own likelihood).
  S2 against S3 on the crossover truths measures self-preference: A ranks joins of its own pieces.
- Not built: a separately trained spectrum-conditioned assembler. The attachment test's learned head lifted the
  site prior by +.042 on z and +.014 on z_np given the true pieces, while A teacher-forced lifted it by +.35. In
  this design the learned spectrum-conditioned join chooser is A's teacher-forced pmi, and F is the independent
  judge. A dedicated assembler is worth training only if X shows ranking, not coverage, is the binding factor:
  crossover truths present at N but scored below 25 under S1.
- N is fixed from the build's truth-rank distribution: the smallest N that keeps 90% of crossover-reachable truths,
  chosen before any scoring.

Predictions:
- P12 (build, uncapped at 20,000):
  - Truth among draws or crossover products on clean z: .27-.28 (the ceiling, less sanitisation losses).
  - Distinct crossover products per query: median 6,000-10,000.
  - The donor-order rank of crossover-only truths: median about 2,000, 80% within 8,000.
- P13 (scored, S1, clean z):
  - D MRR@25 .08-.10.
  - X - D: +.01 to +.03.
  - RR given present for crossover-only truths .15-.30.
  - Draw truths lose at most .03 RR to the added near-isomer decoys.
  - S2 beats S3 on crossover-only truths by at least .05.
  - Kill crossover as a proposer if X - D < +.005 or its 95% CI includes 0.

Price:
- Build: about 10M couple and InChIKey calls at about 1 ms each, so about 2.8 CPU-h (minimum about 1.4 at
  0.5 ms), on 4 workers at idle weight. Peak about 1.5 GB.
- Spelling (`score cands --lists proposals`, drawing): about 1.7 CPU-h per 3M structures, as `cands_holdout`.
  Graph-store rows for F: about 0.2 CPU-h.
- GPU, with R = 688 x (about 250 distinct draws + N) rows, about 4.3M at N = 6,000:
  - A, two passes: 2.53M rows took 221 GPU-s, so about 380 GPU-s.
  - F: about 2.4 spectra per query, so about 10M instances. At the measured 9.8k/s that is about 1,050 GPU-s;
    the AOT reader's analytic minimum is about 30k/s, about 350 GPU-s.
  - Total about 24 GPU-min, minimum about 12. Slices: A in one job, F in two shards, each under 15 min.

- **Build cost, measured mid-run (the panel's 964 queries; `xover_probe/probe.py`).** `propose` costs 28 CPU-s
  a query on average over 6 seeded queries: 9-15 s below the cap, 56-62 s for the two that reach 20,000
  products. That comes to about 27,000 CPU-s (7.5 CPU-h) against the priced 2.8 CPU-h for 688 (3.9 at 964). The
  price assumed about 1 ms a product; the capped queries take about 3 ms. Memory was mispriced too: proposals are
  about 1 MB a query, held in the parent until one concatenation that copied them, so the end needed about
  4.2 GB against 1.5 predicted. The running build's cap was raised to 5 GB before it got there (its 2.5 GB would
  have OOM-killed 13 h of work at the last step). `build` now writes each query's proposals to `parts/` as it
  finishes and assembles them with a streaming sort, so memory is one query's, a stopped build resumes, and it
  logs progress.

- **P12 result (build done: 25,017 CPU-s, anon peak 2.06 GB; `xover/build.json`, `xover/p12.json`).** On clean z
  (688):
  - Reach (truth among draws or products): .279, against .27-.28. Holds: draws .180, products another .103.
  - Distinct products per query: median 5,191, against 6,000-10,000. Wrong, low. The ceiling script's ~14,000 was
    joins, not distinct sanitised products; 2.8% of queries hit the 20,000 cap.
  - Donor-order rank of crossover-only truths (71): median 335, 80% within 2,326, against about 2,000 and 8,000.
    Wrong, and in the good direction. Joins of the best-ranked draws' pieces make the truth more often than
    joins of low draws, so donor order is already a ranker. The prediction treated it as arbitrary.
  - Cells: z_np reach .170 (products .094 of it, more than its draws' .082), z_other .315, z_series .346, z_mate
    .752 (draws .696, products .068).
  - N = 2,770 by the fixed rule (90% of clean z's crossover truths), before any scoring. `cap` keeps 2,405,449
    rows: 182,102 draws and 2,223,347 products; 3,446 were dropped as already in the bucket.
  - The rows are half the 4.3M priced. GPU: A two passes about 210 GPU-s (221 s per 2.53M rows), F about 5.8M
    instances at 2.4 spectra a query: about 590 GPU-s at the measured 9.8k/s (minimum about 195 s at 30k/s).
    Total about 13.3 GPU-min, minimum about 6.7.

- **Spelling cost, measured (2026-11-21; `data/tmp/writer_20261121/spellprof/`).** The price above (1.7 CPU-h per 3M,
  from `cands_holdout`) assumed about 2 ms a structure. Crossover products cost more because of the tautomer
  canonicalisation in `canonical_drawing`. Normalising and writing SMILES cost .25 ms; the rest is
  `TautomerEnumerator.Canonicalize`. On 800 sampled proposals plus 200 truths:
  - Full enumeration: mean 40.8 ms, median 2.9, p99 527, max 1,129.
  - Cap 256: mean 15.5 ms, p99 134. Same drawing as full on 997/1000, and 200/200 truths.
  - Cap 64: mean 6.0 ms. 992/1000, but only 197/200 truths: misses fall on truths at 1.5%, against .6% of the
    other rows. That is the origin bias the cap must avoid, so the cap stays at 256.
  - The cost is the heavy-tailed peptide-like joins, those with more than 64 tautomers. A cap cannot be escalated
    (64, then 256 where truncated) more cheaply: a structure that completes under 64 costs the same under 256.
  - Price at cap 256: 2.40M distinct structures x 15.5 ms is about 37k CPU-s (10.3 CPU-h), 2.5-3 h wall on 4
    workers.
  - The first run at cap 256 (writer-xover-spell2) was stopped by the lead at 36k CPU-s, when the writer session
    was interrupted and the job had no owner. `write_candidates` wrote nothing until the end, so the work was lost.
    It now writes its spellings in parts of 50,000 structures to `parts/` as they finish, logs each part with an
    ETA, and resumes from the parts of the same structures and rules.

**Placement on out-of-fold writes (same read; the lead's redesign (d)).** The served roster's c2 writes are
in-sample: c2 trained on every training bag's scans. This panel's writes are out-of-fold, because A never trained
on a hold-out structure.
- Each query is read in two modes on the same scored rows:
  - C3: the hold-out as it is; the truth is a row only if proposed.
  - C2: the bucket's inserted truth is listed, and a proposal of its key is dropped.
- At absent share P the mixture reads P x C3 + (1 - P) x C2.
- Placement uses one evidence score for every row, catalogue or written: S1, or S2 = F, which has no
  self-preference at all. The prior term for P(absent) is one offset on proposal rows' S1, chosen per P on the
  queries of one qid parity and read on the other, both ways.

Predictions (P14):
- C2 mode, offset 0: X loses at most .02 against D (crossover decoys crowd listed truths).
- The chosen offset rises with P: proposals last (or about -16 nats or lower) at P = 0, and at least 0 at P = 1.
  Offset 0 beats proposals last from P of about .3-.5.
- At P = .5 the held mixture under X beats D by at least +.005.

**Two GPU steps (lead, ideation triage (a)4: score the recombinations with A and read reach@128/@512 against
direct .180).**
- Step 1, A only, about 6-7 GPU-min. `crossover reach` ranks each query's draws and crossover products together
  by A canon and by A pmi, and reads reach@{1,10,25,128,512} against the draws ranked alone and against A's direct
  rate.
  - Only each query's best 32 proposals per score are keyed by metric key. Below rank 32 a tautomer duplicate
    can add a place.
- Step 2, F, about 12-18 GPU-min. Run after step 1's numbers: it is the placement read above.
- Predictions (P15):
  - Reach@512 by A canon .22-.25 (ceiling .278).
  - Reach@128 .18-.21.
  - The .74 was among a median 56 rejoins of the true pieces; here the truth competes with thousands of joins
    of all pieces.
  - A pmi beats A canon on crossover-only truths (A's structure prior reads RR .075 on clean-z truths in K1).

**Panel extension (lead: split crossover-only truths by whether the truth's series has training members).**
- Clean z is series-absent by construction, so the read adds familiar-series contrasts:
  - clean z_series (26; a training series member exists);
  - a seeded sample of 250 clean z_mate (a held z structure shares a half-core).
- Per truth, `series_members.py` counts A's measured training molecules that carry one of its half-cores (wpack2
  train less every novel_z structure and twin). Both reads split crossover-only truths by members > 0.
- The P(absent) split stays on clean z.
- 964 queries instead of 688: GPU about 34 GPU-min (A about 9, F about 17-25), still inside the 45 GPU-min
  envelope.
- Prediction (P16): crossover-only truths with a training series member read RR (S1, C3) at least .10 above
  series-absent ones, as A's direct rate does (mates .675 against clean z .18).

What does not transfer: the served c2 is not A, and v3 dev is not novel_z. The read gives the shape of the split
against P and whether crossover survives being listed beside the catalogue. Kaggle's board probe supplies P.

**slot_fill on S2o-nbL's ranking (kaggle's question; planned, CPU; `data/tmp/writer_20261121/s2o_slotfill/`).**
`weights_indep` reads W1 stage 2's fused score (`s_gap`) and the row's place in W1's release (`log_rank_w1`). If
kaggle ships S2o-nbL as the ranking under the writer stage, the weights either read S2o-nbL's score (substitute),
carry W1's stage 2 beside it, or are refitted.
- Base: S2o-nbL's served release rebuilt on dev (`rebuild.py`). Its OOF score (omni-full `parity_nbl_dev`) is fused
  with 2q within formula. c2's admitted writes are inserted by the INSERT rule against S2o-nbL's own group scores,
  and the list is deduplicated by metric key. The rebuild run on W1's score gives the bench's release RR on every
  query: 99.8% of places are identical, and the rest are score ties outside the best 25, broken by ik14 there and
  by metric key here. The fused score equals omni-full's `score_oof_2q` exactly.
- The S2o-nbL release reads .6803 against W1's .6636 (seen before the predictions). Writes and A′/prior coverage stay
  under W1's formula. In 30 queries S2o-nbL's top formula differs, and c2 wrote under W1's formula only. Rebuilding
  with S2o-nbL's own formula reads .6806.
- Reads, each slotted into S2o-nbL's hypothesis positions: A substitutes S2o-nbL's score and release rank; B carries
  W1's; C refits `indep` on S2o-nbL's features. Each is held out by truth-formula folds and by panel. A and B apply
  W1-fitted folds, C S2o-nbL-fitted ones. The ship reads apply `weights_indep` in sample.
- Known before predicting: the two fused scores have the same within-query scale (median SD 1.00 vs 0.99, top-25
  span 4.08 vs 4.24) and a median within-query Spearman of .97.
- Predictions:
  - P27: the harness reproduces place_v3's W1 hybrid reads exactly (+.0190 / +.0091, 0 queries differing).
  - P28: A panel held out − S2o-nbL release is +.004 to +.009. It shrinks from W1's +.0091 only by what
    S2o-nbL already fixed among hypotheses.
  - P29: |A − B| ≤ .002 (panel held out). So carrying W1's stage 2 buys nothing.
  - P30: |C − A| ≤ .003 (panel held out). So no refit is needed.
- **Result (`result.json`, `per_query.parquet`; 1,589 CPU-s, 4.7 GB peak, 13 min wall on 4 workers).** Δ RR against
  the S2o-nbL release (.6803), with 95% paired query bootstraps:

  | read | formula folds | panel held out | panel held out: C2 / C3 / e180 C3 |
  |---|---|---|---|
  | A substitute | +.0195 | **+.0098 [+.0055, +.0142]** | +.0002 / +.0232 / +.0549 |
  | B carry W1 | +.0174 | +.0075 [+.0028, +.0122] | +.0002 / +.0177 / +.0526 |
  | C refit | +.0196 | +.0092 [+.0049, +.0135] | +.0002 / +.0218 / +.0513 |
  | `weights_indep` in sample, A / B | +.0197 / +.0182 | | |

  - P27 holds: W1's hybrid reads are +.0190 / +.0091, the same as place_v3 on all 2,750 queries.
  - P28 is just over its band (+.0098 against +.004 to +.009). S2o-nbL fixed nothing among the hypotheses:
    slot fill adds what it adds on W1 (+.0091).
  - P29 is wrong in size, in the substitution's favour. A − B is +.0023 [−.0002, +.0048] with the panel held out and
    +.0022 [+.0004, +.0040] with formula folds. Carrying W1's score puts a second ranking's opinion in the hypothesis
    order. It loses most on pub and np C3 (B −.005 / −.012 against A +.002 / −.001).
  - P30 holds: C − A is −.0006 [−.0015, +.0002].
  - Without the 30 queries whose formula moves: A +.0095, B +.0072, C +.0090.
  - 1,620 of S2o-nbL's 814,621 hypothesis rows have no W1 features under B: the twins kept differ between the two
    orders.
  - Review (subagent; nothing changes the decision):
    - Those 1,620 rows score −inf under B and drop to the bottom; B should have used their twins' features. In
      query 631 the truth falls from place 2 to 511. This accounts for +.0002 of A − B, so A − B is about +.0021.
    - Rebuild ties are broken by metric key, serving's by ik14. S2o-nbL's OOF scores have 34.5k tied rows, but none
      of the 2,142 top-25 truth rows ties with a row of another key.
    - C's training features are OOF scores whose boosters saw C's test queries: a second-order leak that could
      flatter C, not A.
    - It confirmed that serving computes read A (`slot_fill_rows` takes `s` and the release from the fused S2o-nbL
      stage).
- **Decision for kaggle.** Ship `weights_indep.json` unchanged. Give the writer stage S2o-nbL's plain score, with
  `FLAGS`, as the ranking. The stage fuses 2q itself, so it must get the score before fusion, not `score_oof_2q`.
  `slot_fill_rows` already takes `s` from the ranking's fused score and the rank from the release, which is read A.
  So no W1 stage 2 is needed in that notebook and no code changes.
  - Stacked, held out by panel: S2o-nbL release + slot fill reads .6901, against W1 release + slot fill .6727.
    That is +.0174, all from S2o-nbL's own ranking (B_lopo − W1 hybrid +.0150 [+.0088, +.0208]).

**omni serve pack (lead: profile `fserve.pack`, 482 of 646 s and 8 GB scratch; branch `pack-gather` 38cc509, from
omni2; `data/tmp/writer_20261121/packprof/`).**
- The 482 s was not F0's. Job 22507 ran omni's serve path, and F0 (`fserve`) reads the cache in place with no pack.
  Featurisation took 1 s: all 197,309 structures were cached. The rest was `kpack.pack_store`, which copied each
  record out of the 538 GB shared cache (zstd btrfs). It page-faulted single-threaded in chunks of 8,192 and sat in
  disk wait. The 197k rows are a sparse subset of the cache's 24.9M, so each fault decompressed a 128 KiB extent.
- Scratch: the pack is a full copy, 8.41 GB, 42.6 KB a structure (`sizes_22507.json`): formulas 2.0 GB, frag_lo and
  frag_hi 3.3 GB, frag_cut_bonds 1.25 GB, frag_formula 0.84 GB, formula_mass 0.49 GB, pair codes 0.21 GB. omni's
  reader uses every column.
- Cold replay of 22507's rows at IOWeight=1, each pack byte-compared with the old path's (all equal):

  | path | wall | CPU | read from disk | read, logical |
  |---|---|---|---|---|
  | old (page faults, 1 thread) | 1,168 s | 113 s | 41.4 GB | 5.7 GB |
  | gather, 16 threads, 1 MiB gaps | 76 s | 123 s | 37.2 GB | 160 GB |
  | gather, 16 threads, 128 KiB gaps (default) | 102 s | 80 s | 19.8 GB | 22.1 GB |
  | gather, 16 threads, 32 KiB gaps | 99 s | 78 s | 19.3 GB | 9.2 GB |
  | gather, 4 threads, 128 KiB gaps | 247 s | 72 s | 21.7 GB | 22.1 GB |

  Each row is one run on a contended host: the old path's chunks ran from 83 s down to 20 s as other load moved. So
  the 76 s against 102 s does not rank the gaps by time. 128 KiB is the default: it halves the disk read and CPU of
  1 MiB, and below one compressed extent a gap costs no extra disk.
- The fix: coalesced concurrent preads per block of records (16 threads), copies and transforms outside the GIL,
  and pwrites at each column's place. Memory is bounded per request, the columns are fsynced before
  `packed.json`, and a failing block cancels the rest. Tests: 153 passed, 11 skipped across kpack, omni data,
  ktrain, kgroups, omni evaluate and omni serve. A reviewer subagent's medium finding (an unbounded per-column
  buffer) and five low ones were fixed.
- Kaggle: not measured, and the 11x does not carry over. On the T4 box the cache is written fresh for exactly the
  served structures, so the pack reads it almost densely, with no compressed extents. The pack's CPU here was
  0.4 ms a structure. With the box's slower cores that comes to tens of seconds on 4 threads for 200k structures,
  plus about 5.6 GB read and 8.4 GB written at the box's unmeasured disk rate.
- What would remove the pack altogether: omni reading the cache in place, as F0 does. The pack's own work is
  sorting formulas by mass and the pair codes (0.21 GB); the other 5.6 GB is copied verbatim. If featurisation
  wrote records with mass-sorted formulas and the scorer built pair codes at collate time, the 8.4 GB scratch and
  the pack's time would go. That needs omni's reader and F0's record reader to agree on the formula order, so it is
  for omni2 and kaggle to decide. I have not changed it.

