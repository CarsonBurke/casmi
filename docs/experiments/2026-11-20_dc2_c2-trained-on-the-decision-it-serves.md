---
date: 2026-11-20
line: dc2
arm: c2-trained-on-the-decision-it-serves
status: legacy
result: dc2 same-formula listwise c2 continuation: q +.0093 over MLE but -.0044 vs served, W1+2q -.0023 [-.007, +.002], release -.0019; MLE continuation itself loses q -.0137; not the lever on bench v3; panel read leaked
topics: writer, training-recipe, decision-layer-2q
moved_from: ABLATIONS.md line 21921 at b2b89c7b
---
## 2026-11-20: dc2, c2 trained on the decision it serves (agent dc2; brief `docs/briefs/2026-11-20/dc2.md`; code `src/casmi/aligned/dc2.py`; runs `runs/dc2/{listwise,mle}`; scratch `data/tmp/dc2_20261120/`)

Status: closed; GPU stopped at the lead's direction (107.0 min). The NP served-row read is pending: bench's NP pilot
has written no served projection. Conclusion at the end of this entry. On bench v3 no c2 continuation (mle, listwise,
raw) and no two-term serving (formula-only prior or donor bank) beats the served c2 at release. Every held-panel
truth is in c2's training pack, so the panels cannot decide the prior weight of a c2-derived score.

**Design.** Continuation of the served c2 (`runs/aligned/c2/best.pt`, sha256 b8aab786…, step 3,000) on formula groups:
formulas with k >= 2 measured training structures in `data/aligned/wpack2`. A step draws groups; each gives up to 4
of its members as bags (1..9 training spectra drawn as c2's own queries, 118-peak bag quota, as served) and one
16-slot candidate list shared by its bags (the bag members, then other measured members and catalogue isomers of the
formula, half each where both suffice). Every candidate is read against every bag of its group (canonical spelling:
the served q). Loss (arm `listwise`): per-token MLE of each bag's own structure + donor-centred listwise CE
(c[i, j] = s[i, j] - mean over the group's other bags of s[i', j]; CE over j with target own(i)), the CE summed per bag
over the MLE's token count. A per-structure offset cancels in c, so the loss cannot reward it. Arm `mle`: the MLE term
alone on the identical bags (same seed stream, checked), same 1,600 steps, optimizer (NorMuon 5e-4 / AdamW 3e-5,
c2's end-of-cosine rates, 50 warm-up, cosine to 0).
- Groups (`dc2.py groups`, 2 CPU-s): 21,347 formulas after the embargo (23,724 before), 162,207 members, 3.40M catalogue
  rows; 1,054 formulas are the `val` fold (hash 1/20), trained by neither arm. Embargo: every eval/S1 query formula and
  key, W1's first formula of every eval query, the Enveda external panel's 110 keys / 109 formulas, both prospective
  bench panels' keys and formulas: 3,387 formulas, 3,921 keys; catalogue rows of embargoed keys are not candidates.
- Reads: (1) val fold: per group up to 8 bags x 32 candidates; raw-score RR of the own structure (standalone q), centred
  RR, swap read (own structure's rank under another member's spectra: the offset alone), 2x2 interaction. Val spectra
  are c2 training spectra for every arm (in-sample for the origin; relative read only). (2) bench v3 dev: the eval side
  `data/aligned/c2tables/v1/eval` re-read with each checkpoint (key-representative rows, parity with released q),
  standalone q RR and W1 stage-2 + 2q, the release order with listed rows reordered by the new fusion, per panel and
  class, served vs MLE continuation vs listwise on identical rows. (3) eval swap: the 274 eval formulas shared by 2+
  queries (622 queries): a query's truth-formula rows read with a same-formula query's spectra.

**Price (written before queueing).** Listwise: ~7.8 TFLOP a step (768 reads x 55 tokens, fwd+bwd through the 8-layer
decoder; encoder 48 bags negligible); analytic minimum at ~200 TFLOP/s bf16 ~0.04 s/step, expected ~0.08 s/step:
1,600 steps ~2-3 min + compile ~1.5 min + val read ~0.5 min: ~6 GPU-min (limit 15). MLE arm: 48 reads a step, ~1.5
GPU-min + compile. Origin val read ~1 GPU-min. Bench re-reads: 222 GPU-s each (measured for the origin), x2, plus the
swap side (~0.3M pairs, ~50 s each, x3). Total ~20 GPU-min of the 60.

**Predictions.** Val: listwise raises centred RR and raw RR over mle and origin; swap RR falls (offset share down);
2x2 interaction stays >= origin. Bench: standalone q RR (truth-formula roster) +.01 to +.03 over the MLE continuation on
e180 and pub C2, less on np (whose C2 truths sit on catalogue/NP shortcuts c2 does not read); W1+2q +.000 to +.008
overall. The MLE continuation within +-.003 of the served c2 everywhere. If listwise falls behind mle on bench while
winning val, the in-sample val (and training on c2's own fitted spectra) misled the objective.

**Results.** Training: listwise 426 train-s (0.105 s/step; ~190 s of it torch.compile across the 3 length buckets),
10.7 GB peak; mle 386 s (0.07 s/step, ~250 s compile). Parity with `Writer.read` in fp32: max 1.1e-4 nats per sequence
(the bf16 read differs by 0.15 nats median from rounding alone, so the check runs in fp32). Listwise training: centred
top-1 .74 -> .82, raw top-1 flat ~.87, CE 1.58 -> .73.

Val fold (1,054 formulas, 4,576 bags, in-sample spectra):

| arm | raw RR | centred RR | swap RR | 2x2 interaction |
|---|---|---|---|---|
| origin (served) | .930 | .788 | .228 | .977 |
| mle | .924 | .781 | .228 | .977 |
| listwise | .922 | .859 | .224 | .978 |

Bench v3 dev, predicted roster, 2,750 queries, paired bootstrap (rep-only rows; served reproduces .6061 stage2_q /
.6605 release on these rows; `data/tmp/dc2_20261120/report2/report.json`):

| order | served | mle | listwise | listwise - mle | listwise - served |
|---|---|---|---|---|---|
| q | .4443 | .4306 | .4399 | +.0093 [+.003, +.016] | -.0044 [-.013, +.003] |
| W1 + 2q | .6061 | .6026 | .6038 | +.0012 [-.003, +.005] | -.0023 [-.007, +.002] |
| release | .6605 | .6571 | .6586 | +.0015 [-.003, +.006] | -.0019 [-.006, +.002] |

The truth roster agrees (listwise vs served at release, -.0017). Listwise vs mle on q by stratum: pub/C2 +.017
[+.005, +.029], e180/C2 +.014 [-.001, +.029], np/C1 +.057 (n=40). Listwise vs served on stage2_q pub/C2: -.010
[-.020, -.001]; at release pub/C3 +.0075 (n.s.).

Eval swap (598 queries of the 274 shared eval formulas; truth rank under a same-formula query's spectra):

| arm | own RR | swap RR | 2x2 (389 pairs) |
|---|---|---|---|
| served | .471 | .078 | .967 |
| mle | .441 | .072 | .954 |
| listwise | .462 | .081 | .941 |

Task arithmetic (no training; `origin + a * (listwise - mle)`; |listwise - mle| = 16.0 vs |mle - origin| = 18.3 in
weight norm): a = 1 gives q .4334 (-.011 vs served), release .6543 (-.0062 [-.010, -.002]), swap RR .080. a = 2
collapses: q .3400, release .6250 (-.036). The direction the objective learned is tied to the drifted continuation
point; it does not transfer to the origin.

GPU: ~43 min wall of the 60 granted (2 trainings ~16 min including compile, origin val ~1, 4 eval+swap re-reads ~4.3
min each, served swap ~1.5).

**Predictions vs outcome.** Centred val RR up for listwise: hit (+.071). Raw RR up: miss (flat/down). Swap RR down:
miss, on val (.228 -> .224, negligible) and eval (.078 -> .081). Standalone q +.01 to +.03 over mle on e180 and pub C2:
hit (+.014, +.017); overall +.009. W1 + 2q +.000 to +.008: +.0012, at the bottom of the range. MLE continuation within
+-.003 of served: miss (q -.0137 [-.022, -.005]; release -.0034). That miss is the result: continuing c2 with a fresh
optimizer at its end-of-cosine rates, no EMA, on canonical-spelled members of k >= 2 formulas only costs more than the
objective earns. The objective's gain is real against its matched control but smaller than the drift of the recipe.

**Diagnosis (measured; `scripts/dc2/diagnose.py`, `data/tmp/dc2_20261120/{diagnose.json,report_centred,report_prior}`).**
The first write-up claimed the served offset is a nuisance and proposed donor-centred serving. The measurements below
contradict both claims.
- *The objective transferred; the serving decision did not use it.* On the eval swap read (598 held-out bench queries
  in shared formulas; candidates per truth formula, median 567), score = own-spectra q - b x partner-spectra q is a
  one-donor centred read. RR at b = 1: served .049, mle .052, listwise .097 (+.048 [+.034, +.062] vs served); at
  b = .5: .187 / .190 / .285 (+.098 [+.077, +.118]). The spectrum-conditional part listwise trained roughly doubles out
  of sample. Raw q (b = 0) ranks the truth at .468 (served), so the term it improved is small next to the offset.
- *On bench v3 the offset is signal, not nuisance* (scope: bench v3's panels reward the structure prior by selection. On the
  held series panels catalogue popularity alone scores RR .0057 (Enveda) and .416 (NP), `data/bench/*-series/prior-v1`,
  and c2's own b(G) is unread there and leak-inflated: served c2 trained on most panel truths. The b share is settled
  only after the same sweep runs on both panels). Removing any share of it loses. Standalone, at b = .1 served
  -.033 [-.047, -.021] and listwise -.026; no b > 0 beats b = 0 for any arm. Fused (W1 + 2q and the release order,
  622 swap queries, other queries unchanged): b = .1 +.0006 (flat), b = .3 -.009, b = 1 -.139 [-.165, -.115]. The
  formula-only prior points the same way: q + g x q_prior (g = .2 / .5) lifts standalone q by +.017 / +.019 for
  mle and +.013 / +.007 for listwise (g chosen on this dev set: in-sample). Fused, it is flat (-.0002 to +.0010),
  so stage 2 already supplies that prior. The donor-centred serving proposed above is withdrawn. A K-donor mean
  lowers the noise of the subtracted term but still removes the offset, and b = 1 at K = 1 loses .139 fused.
- *Why the offset did not fall:* the listwise CE has zero gradient along any per-structure offset, so the MLE term
  alone sets it. The truth's median prior margin over served's top-25 same-formula rivals moved 2.69 -> 2.51 nats
  (mle -> listwise), and the swap RR stayed flat. This is a property of the loss, not a training failure.
- *Where the q gain went in fusion:* of listwise's +25.5 query-RR sum over mle on q, +19.3 lands on queries where
  stage 2 + 2q already ranks the truth first (fused there: -22.8); on stage-2 ranks 2-5, q +9.2 becomes fused +25.1.
  Three quarters of the q gain falls where the fusion cannot use it.
- *The continuation's drift (mle -.0137 q vs served) is in the same-formula ranking*, not in cross-formula levels:
  within the truth formula alone the truth's RR is .472 served, .457 mle, .467 listwise. It is not memorisation of
  trained structures: no truth-formula top-25 rival is a trained member or catalogue row, because the truth formulas
  are embargoed. The cause among fresh optimizer, no weight averaging and the member-only data stream is still
  unmeasured. A served re-read with the prior column (~2 GPU-min) would split the drift into prior and conditional
  parts; the cheapest test of the fix is the same continuation with EMA and c2's own MLE stream mixed in.
- *Task arithmetic:* cause unmeasured. Its per-row reads were deleted (contrary to the archive rule); the per-query
  RR is kept in `report2/queries_*.parquet`, and `dc2.py arith` rebuilds the checkpoints bit-exactly. The cheapest test
  is a val read plus a swap read of arith1 (~1.5 GPU-min). If the centred gain survives at the origin, the direction
  transfers and the raw loss is the offset effect above; if it does not, the direction belongs to the drifted point.

**What the optimal version changes.** Train the decision that is served, raw same-formula ranking, and keep the
offset learnable, since on this bench it is signal. The multi-bag shared list already blocks the structure-only
solution that broke the earlier 64-peak listwise continuation (truth probability > .99 on 29 of 32 lists). Each
member is the target of its own bags and a negative for the group's other bags, so an offset that helps one costs
it in the others. Only catalogue rows can still be pushed down one-sidedly, and "a measured structure, not a
catalogue-only isomer" is a property bench truths share. Cheapest test: arm `raw`, the identical recipe and draws
with the CE on raw scores (one line of the objective).

**Arm raw: price and predictions (written before queueing).** Same cost as listwise, measured: 0.105 s/step x 1,600
+ ~190 s compile + val ~60 s ~ 10 GPU-min wall; bench eval + swap re-read ~4.3 GPU-min; total ~14.5, cumulative
~57.5 of the 60 granted. Analytic minimum ~1 min training + ~1 min reads; the excess is compile (~3 min, a known
defect) and a step at ~2.6x the matmul minimum. Predictions: val raw RR .935-.95 (mle .924), centred .80-.84 (between
mle and listwise), swap RR up (> .228); training top-1 raw rises past .95 if the catalogue path dominates. Bench q
vs mle +.015 to +.035 and >= listwise; W1 + 2q and release vs mle +.000 to +.005, vs served -.003 to +.003 (the drift
remains, so raw cannot clear served by much). If q rises but fused stays flat, the q gain sits again where stage 2
already wins. Eval swap RR up: the offset is trained.

**Arm raw: result** (jobs 22270/22271, 408 + 196 s; `data/tmp/dc2_20261120/report3`). Val: raw RR .928, centred
.782, swap .2275 (mle .924/.781/.228). Bench, predicted roster: q .4313 (vs mle +.0007 [-.004, +.006], vs listwise
-.0086, vs served -.0130); W1 + 2q .6032 (vs mle +.0006); release .6584 (vs mle +.0013 [-.001, +.004], vs served
-.0021 [-.006, +.002]). Eval swap: own RR .451, swap RR .069 (down from mle's .072). Predictions: val raw RR, centred
RR, swap up, bench q +.015 to +.035 over mle: all missed. Release vs mle +.000 to +.005: hit. Why it fails (measured, from
the training logs): the origin already ranks these raw lists at top-1 .87 (CE .43 at step 100), and the arm ends at
.886 / .39, so the raw CE has almost no gradient beyond MLE and the arm stays mle. The centred task was hard (CE 1.58
-> .73), and listwise learned what it asked. The training lists are far easier than the bench's: val raw RR .93 against
.47 within the bench truth formula (median 567 candidates, including c2's own writes). What the optimal raw version
changes: negatives that resemble the bench (c2's top-written structures for the bag's spectra, W1-like near isomers),
not random catalogue isomers. Cheapest test: draw negatives from c2's beam writes on training bags; one arm, the same
recipe, ~15 GPU-min with the writes.

**Task arithmetic, for the record:** origin + (listwise - mle) loses -.0062 at release against served and a = 2
collapses (-.036). The continuation's drift is not a direction that can be subtracted from the objective's change.
The drift and the objective's change are entangled in weight space, not additive.

**Formula-only two-term serving, cross-fitted (CPU, archived reads; `data/tmp/dc2_20261120/twoterm_prior`).** q
split as PMI = q_cond - q_prior and b = q_prior (each arm's own formula-only read; served from the full re-read
`read/served_reread`), served as PMI + w b standalone and z(stage2) + a z(PMI + w b) inside the release order, (a, w)
picked on the other four truth-formula folds. The refactored order reproduces the served incumbent exactly (.6605).
Standalone, every arm takes more prior than q carries (w = 1.25-1.5 chosen in all 20 arm-folds):

| arm | q | two-term, cross-fit | vs own q | PMI alone (w = 0) |
|---|---|---|---|---|
| served | .4443 | .4659 | +.0215 [+.015, +.028] | .1089 |
| mle | .4307 | .4487 | +.0180 [+.012, +.024] | .1139 |
| listwise | .4399 | .4524 | +.0125 [+.007, +.018] | .0942 |
| raw | .4313 | .4546 | +.0232 [+.016, +.030] | .1327 |

Fused, the cross-fit picks the incumbent (a = 2, w = 1) in 19 of 20 arm-folds. Release: served .6605 (+.0000), mle
.6566 (-.0005 vs its incumbent), listwise .6586 and raw .6584 (+.0000). Every move off (2, 1) loses in-sample (served:
w = 1.5 .6579, w = .5 .6522; a = 1.5 .6563, a = 3 .6566). So the extra prior weight that helps q alone is already in
stage 2, and the fusion's (2, 1) is at its optimum on this bench. Listwise's PMI is the weakest of the four, standalone
.094 and fused at w = 0 .562 (others .607-.620). Centring trained the spectrum-vs-donor contrast, and that contrast
is not the formula-only PMI. Its gain shows only under a donor reference (centred RR .859 val, swap +.048). Scope: this
is bench v3, which rewards the prior by selection. The same script runs on the held panels
(`twoterm.py OUT ARM=READ --pack data/bench/<panel> --join qid isomer_row`) once their reads exist.

**Donor-bank two-term serving: price and predictions (written before queueing; lead-approved, ~17 GPU-min).**
`scripts/dc2/donors.py`. Bank: K = 4 guard-clean training molecules per eval formula (2,436 formulas, 9,742 bags;
same-formula donors 4/3/2/1/0 for 1,396/122/181/242/495 formulas; the rest from the same element set at closest mass,
reported as their own stratum). Each bag's size is drawn from the eval bag-size distribution. 5.25M (formula,
candidate, donor) reads per checkpoint against the measured 126 GPU-s per 1.38M eval pairs: ~8 GPU-min + ~1.5 load/plan
~ 9.5 min wall per checkpoint, served and listwise ~19. Analytic minimum ~4 min each: the shared reader always computes
the formula-only column too, so the decoder work doubles. Serving: b_hat(j) = mean over donors whose structure is not j
of s(d, j), PMI_hat = s(query, j) - b_hat. Orders standalone PMI_hat + w b_hat and fused z(W1) + a z(PMI_hat + w b_hat),
(a, w) cross-fitted by truth-formula fold (`scripts/dc2/twoterm.py`, which nests the incumbent at a = 2, w = 1).
Predictions: standalone, the cross-fit picks w > 1 (more prior than q carries, as with the formula-only prior:
w = 1.25-1.5, +.012 to +.023 over each arm's q); bank b_hat matches or beats the formula-only prior by +.000 to +.010.
Fused: served two-term within +-.003 of its incumbent (stage 2 already carries the prior); listwise two-term minus mle
two-term +.000 to +.005. Gains, if any, sit in the same-formula donor stratum.

**Donor-bank two-term serving: result** (jobs 22274/22275, 492 + 487 s wall, 0 of 5.25M pairs unread; the guard as
it stands at derive drops one bag the 51-owner supplement now holds; `scripts/dc2/{donors,twoterm,strata,donor_sim}.py`;
`data/tmp/dc2_20261120/{derived/*_bank*,twoterm_bank_*,strata_*,donor_sim_served.json}`). Strata are the truth
formula's same-formula donor count: same 4 (1,689 queries), same 1-3 (561), same 0 = nearest formulas only (482),
truth formula unread (18).

An identity governs every result below. PMI_hat + b_hat = q exactly, so any two-term score a PMI + b' b is
a q + (b' - a) b: the family is q + c b, and a PMI estimate can change an order only through b and c. Standalone the
cross-fit takes c = +.25 (w = 1.25 in all folds, both arms); fused it takes c ~ 0.

| read (bench v3 dev, predicted roster) | served bank | listwise bank |
|---|---|---|
| standalone two-term, cross-fit | .4568; vs formula-only two-term -.0091 [-.016, -.002] | .4480; vs formula-only -.0043 [-.009, +.000] |
| release, cross-fit | .6590; vs incumbent -.0015 [-.0029, -.0000] | .6567; vs own incumbent -.0019, vs served -.0037 [-.008, +.001] |
| b_hat alone vs formula-only prior alone | -.0172 [-.027, -.008] (same 0: -.051) | +.0009 [-.008, +.009] |
| PMI_hat alone vs formula-only PMI alone | -.0385 [-.045, -.032] (same 4: -.044) | +.0279 [+.021, +.035] (same 4: +.045) |
| Spearman of b_hat with formula-only prior (median within query) | .73 | .82 |

Listwise's PMI_hat vs served's PMI_hat: +.052 [+.046, +.058] overall, +.072 on same 4, +.017/+.022 on same 0/1-3. On
bench v3, then, listwise learned what it was trained on: the contrast of a candidate's score on the query against
same-formula donor spectra. This replicates val (centred RR .859 vs .781) and the swap read (+.048) on the transfer
bench. The combined orders cannot carry it because c > 0 here. Predictions: standalone w > 1, hit (1.25); bank b_hat
matches or beats formula-only +.000 to +.010, missed (served -.017, listwise +.001); served fused within +-.003 of its
incumbent, hit (-.0015); listwise two-term minus mle two-term, not readable (no mle donor read; vs served -.0037);
gains in the same-formula stratum, hit for listwise's PMI, absent in combined orders.

Why served's bank b_hat loses to its formula-only prior (measured):
- *Pooling.* Mean of donor log scores estimates E_s log q, below log E_s q = log p(G | F), the marginal PMI
  subtracts. Log-mean-exp (`derive --pool lme`, the same reads) sits a median 7.9 nats higher. It lifts b alone by
  +.009 (to -.0085 [-.018, +.001] vs formula-only) but leaves PMI at -.038 and the fused order at -.0015. Pooling is
  not the main cause.
- *Donor likeness.* With 4 same-formula donors, the bank's PMI deficit vs formula-only is -.038 when the truth's
  largest Morgan Tanimoto to a donor is < .3 (1,066 queries) and -.069 to -.082 at .4-.7 (250 queries); Spearman
  -.11. A donor resembling the truth scores the truth high on its own spectrum, and subtracting it removes genuine
  evidence. This explains roughly a third of the deficit at most.
- *Noise.* Donor-to-donor spread of s(d, j), bag-centred, is 5.3 nats median, so the 4-donor mean carries ~2.65 nats
  of per-candidate noise against within-query spreads of 7.3 (prior) and 11.2 (PMI): ~13% added variance on b.
- The formula-only read has neither problem: it is the model's own estimate of b(G), with no donor structure and
  no spectrum sampling.

What the optimal version changes, and its cheapest test: served's donor estimate is beaten by the formula-only prior
on bench v3, so that term should be the formula-only read. Listwise's PMI gain needs a panel where a smaller prior
weight is right (c < 0), which bench v3 is not by selection. The Enveda series panel (catalogue prior alone ~.006,
2,000 queries, median 1,410 identities) is that panel. Cheapest test: listwise and served own + formula-only reads
on Enveda (5.37M drawings at the measured 126 GPU-s per 1.38M pairs: ~8 GPU-min per checkpoint; NP 2.26M, ~3.5),
then `twoterm.py --pack ... --join qid isomer_row` with c free. Listwise's PMI would add a bank read (K = 4: 21.5M
pairs, ~33 GPU-min per checkpoint on Enveda). Before that, the read without
donors tells whether c < 0 is chosen there at all. If it is not, the donor read is moot.

**Held-panel reads: price and predictions (written before queueing; lead-approved for mle and listwise, served from
bench's incumbent job).** `scripts/dc2/panel.py`: every roster identity (Enveda 5,355,519, median 1,409.5 per query;
NP 2,248,402, median 166.5) read the served way (`casmi.aligned.serve.likelihoods`: RDKit canonical spelling,
`ListReader` with the formula-only pass, the query's own spectra, amp precision), the spelling done once per panel on
CPU. Price at the measured rate (126 GPU-s per 1.38M pairs) plus the donor jobs' measured ~70 s load/plan/compile per
job: Enveda ~9.3 min, NP ~4.6 min wall per checkpoint, mle + listwise ~27.8 GPU-min. That is above the ~23 first
quoted, which left out the per-job overhead. Analytic minimum ~2x lower (the shared reader's two passes at matmul
peak). Then `twoterm.py --pack <panel> --join qid isomer_row`, standalone on all identities and fused on stage 2's
listed rows once bench's incumbent pack lands. Lead's decision (approved at ~27.8): no full-roster served read.
The primary standalone comparison is on the rows bench's served q covers (its top-500 shortlist plus written
structures), which is where serving would use the score. Full-roster mle vs listwise is a secondary read. Written
structures outside the catalogue are not in these reads; if bench's served rows include such writes, mle/listwise
need them read too (small: at most the writes per query). Predictions:
- Standalone on Enveda (catalogue prior ~.006, but c2's own prior is leak-inflated: served c2 trained on most panel
  truths, and mle/listwise too): the cross-fit takes w <= 1 (c <= 0) for both arms. On NP (popularity prior .42-.48)
  it takes w >= 1.25, as on bench v3.
- Formula-only PMI alone: listwise <= mle on both panels, as on bench v3 (.094 vs .114); listwise's gain lives in the
  donor-centred PMI, which this read does not contain.
- q standalone, listwise vs mle: Enveda +.000 to +.015, NP -.005 to +.010.
- If Enveda takes c < 0 and listwise's q leads mle there, the listwise bank read (~33 GPU-min) is the next step.
  If Enveda takes c >= 0, the donor-centred PMI has no panel where it can be served, and c2 training on that
  objective is not the lever.

**Held-panel reads: standalone results, full roster, mle vs listwise (secondary read; jobs 22302-22305; CPU
post-processing `scripts/dc2/panel.py twoterm`; `data/tmp/dc2_20261120/panel/{enveda,np}-series/{mle,listwise,twoterm}`).**
All 2,000 truths on each panel are train-flagged in `data/aligned/wpack2`, c2's training pack (98.6% of its
molecules are). Served c2 trained on every panel truth. Both continuations then held them out (series-guard v2) for
their 3,000 steps. Score PMI + w x b over every roster identity, with w picked on the other four
truth-formula folds (RR@25; ties count half; an unscored truth counts 0; 222 of 5.36M Enveda rows and 384 of 2.25M NP rows
are unscored: unparseable spellings):

| panel | arm | q (w = 1) | cross-fit | w chosen per fold | PMI alone | b alone |
|---|---|---|---|---|---|---|
| Enveda | mle | .9379 | .9443 | .5 .5 .5 .75 .5 | .9243 | .0086 |
| Enveda | listwise | .9334 | .9429 | .5 x 5 | .8694 | .0093 |
| NP | mle | .7789 | .7877 | .75 x 5 | .6085 | .2849 |
| NP | listwise | .7595 | .7708 | .75 .5 .75 .75 .5 | .5083 | .2864 |

Paired (2,000 queries per panel): listwise - mle on q, Enveda -.0045 [-.0090, +.0002], NP -.0194 [-.027, -.012]; on
the cross-fit order -.0014 [-.0052, +.0023] and -.0169 [-.025, -.009]; on PMI alone -.055 [-.064, -.047] and -.100
[-.110, -.090]; on b alone +.0007 and +.0014 (both CIs span 0). Cross-fit over q: mle +.0065 [+.002, +.011] Enveda,
+.0088 [+.003, +.014] NP; listwise +.0095 and +.0113.

Predictions vs outcome:
- Enveda takes w <= 1: hit (w = .5 in 9 of 10 arm-folds).
- NP takes w >= 1.25: miss. NP takes w = .5-.75, the opposite side from bench v3's 1.25-1.5. Its prior alone is
  strong (.285), but the leaked PMI (.61 alone) is stronger.
- Formula-only PMI, listwise <= mle: hit. The gap is 3-5x bench v3's (-.055 / -.100 vs -.020).
- q, listwise vs mle (Enveda +.000 to +.015, NP -.005 to +.010): both missed low. Listwise led mle by +.009 on
  bench v3. It trails on both panels and loses outright on NP.

Interpretation (inferred, not measured): these panels are leaked for every c2-derived score. The likeliest reading is
that both the c < 0 choice and listwise's deficit come from that leak, not from the panels' chemistry. PMI alone reads
.92 on Enveda, against .11 on bench v3, where c2 never saw the truths. A model that memorised spectrum -> structure
for the truth gives the conditional term more weight than an unseen truth earns. Listwise forgets more of that
memorisation: its PMI deficit grows from -.020 on bench v3 to -.055/-.100 on the panels. Both arms had the panel
truths withheld. Distance alone does not explain the gap. Both arms sit almost equally far from c2 in parameter norm
(listwise 18.80, mle 18.26; 15.99 apart). Whatever erased more of the memorised conditional lies in the direction
listwise moved, not in how far it moved. Read this way, the panels measure departure from c2's memorised solution,
not transfer. Telling the two apart takes served c2's q on the same
rows, which bench's incumbent pack carries. Forgetting predicts served > mle > listwise there, with served's best w
lower still; transfer predicts no such ordering. On bench v3 the order was served .444 > listwise .440 > mle .431.
Until then the panel weight reads do not transfer to the hidden test, whose truths c2 did not train on.

Consequence for the pre-registered trigger: Enveda takes c < 0, but listwise's q does not lead mle there (-.0045).
The written rule needed both, so the listwise bank read (~33 GPU-min) is not triggered. The rule is also moot: on
leaked truths the bank read would compare a donor-centred PMI against memorisation. Cheapest leak-free test of
listwise's PMI on panel chemistry: a c2 retrained under series-guard v2. That is a full c2 training run, the lead's call.

**Served rows, Enveda pilot (CPU; bench's signed projection
`data/tmp/bench_20261120/incumbent/enveda-series/00000-00128/catalogue-q/q-and-prior.parquet`; `panel.py twoterm ...
--rows`; `data/tmp/dc2_20261120/panel/enveda-series/served-00000-00128`).** Bench's served c2 q and formula-only q_prior
on its top-500 shortlist plus written structures, catalogue drawings only. That is 11,180 drawings over panel queries
0-127, collapsing to 11,170 identities. 11,098 drawings are already the identity representative, every truth among
them, and bench's spelling equals my reads' canonical spelling on all 11,098, so served vs mle/listwise differ by model
alone. The other 82 drawings collapse onto their representatives; 10 identities had two drawings, max q spread 25.7
nats, first kept. Every query's truth is among the served rows. All three arms are scored on exactly these rows:

| arm | q (w = 1) | cross-fit | w chosen per fold | PMI alone | b alone |
|---|---|---|---|---|---|
| served c2 | .9264 | .9544 | 0 .5 0 0 0 | .9583 | .0711 |
| mle | .9512 | .9622 | .5 .5 .25 .5 .5 | .9616 | .0700 |
| listwise | .9330 | .9525 | .25 .5 .25 .5 .25 | .9345 | .0720 |

Paired (128 queries): served - mle on q -.025 [-.049, -.003], on the cross-fit order -.008 [-.027, +.010], on PMI
-.003 [-.023, +.017]. Listwise - mle on q -.018 [-.035, -.004], on PMI -.027 [-.048, -.011]; listwise - served on
PMI -.024 [-.047, -.004]. Row agreement with served: mle r = .97 on q (within-query rank correlation .96, served
3.5 nats higher at the median), listwise r = .90 (.88).

Against the forgetting prediction (served > mle > listwise, served's best w lower still):
- Served's best w is lower still: yes (0 vs .5).
- served > mle: no. On PMI they are level. mle held the panel truths out for 3,000 steps and lost nothing measurable.
  On q mle leads by .025, but only because served's prior weight (w = 1) is further from its optimum; under cross-fit
  the gap is -.008 [-.027, +.010].
- mle > listwise: yes. The PMI gap on served rows (-.027) is the size of bench v3's (-.020), where c2 never saw the
  truths. The full roster's -.055 lies mostly in identities serving never ranks.

So the forgetting reading of listwise's panel deficit does not survive on the rows that matter. On those rows
listwise's PMI is worse than mle's by about what it is worse on bench v3: a generic deficit, not leak-specific. This
corrects the interpretation above. What remains leak-confounded is the weight: every c2-derived arm takes w < 1 on
Enveda's served rows. Served takes w = 0. PMI alone is .96 here and .11 on bench v3, and no read on these panels can
say how much of that gap is memorisation.

GPU used by dc2, measured: 48.0 min before the served re-read, +2.4 (re-read), +16.3 (donor reads) = 66.8 min; +21.0
lost to the first panel jobs (KeyError after the GPU work, 22283-22287), +19.2 for the panel reads (NP 182/187 s,
Enveda 392/392 s wall) = 107.0 min.

**Conclusion.** dc2 trained the served c2 to rank same-formula candidates and asked how to weight q = PMI + b on
transfer-faithful data. The wording below separates measured results from inference.

Established on bench v3 (2,750 queries; c2 never trained on their truths):
- *Continuing c2 does not help at release.* Neither MLE continuation, the donor-centred listwise loss nor a raw listwise
  loss improves on the served c2 in the release order (.6605). mle reaches .6566, listwise .6586, raw .6584. The MLE continuation drifts
  -.0137 on q alone, inside the same-formula ranking.
- *Splitting q into its two terms does not help at release.* The formula-only split raises q alone by +.0215 at
  w = 1.25-1.5. The fused order keeps (a = 2, w = 1) in 19 of 20 arm-folds, so stage 2 already carries that extra prior.
- *The served donor bank is a worse b than the model's own formula-only read.* Fused -.0015 [-.0029, -.0000]; PMI
  alone -.0385. Measured causes: donors that resemble the truth subtract its genuine evidence, about a third of the
  deficit at most; 4-donor noise adds ~13% variance on b; pooling contributes little.
- *Listwise learned the contrast it was asked for, but bench v3 cannot use it.* Centred val RR +.071; donor-centred
  PMI +.028 over its own formula-only PMI and +.052 over served's bank PMI. Its formula-only PMI is weaker than mle's
  (-.020). Every two-term order is q + c x b, so a better PMI can matter only where c < 0 is chosen, and bench v3
  chooses c > 0.

Held panels (all 2,000 truths per panel are in c2's training pack):
- *Full roster.* Listwise trails mle on NP q (-.019 [-.027, -.012]) and is flat on Enveda (-.0045). Both panels take
  c < 0 (w = .5-.75), against bench v3's w = 1.25-1.5.
- *Enveda served rows, pilot of 128 queries.* Served and mle are level on PMI. Listwise's PMI trails mle by -.027,
  about its bench v3 deficit, so the deficit is generic and forgetting does not explain it. All three arms take w < 1;
  served takes w = 0.
- *NP served rows.* Pending bench's NP projection. On arrival:
  `panel.py twoterm data/bench/np-series OUT served=Q mle=READ listwise=READ --rows Q`.

What the leak prevents:
- Deciding whether c < 0 on the panels is chemistry or memorisation. PMI alone is .96 on Enveda's served rows and .11
  on bench v3; no read on these panels separates the two causes.
- Reading whether listwise's donor-centred PMI transfers to panel chemistry. Its donor-bank read on a leaked panel
  would compare that PMI against memorisation, so it was skipped (pre-registered trigger not met: listwise did not
  lead mle on Enveda).
- Any absolute panel level for a c2-derived score.

What a c2 trained from scratch under series-guard v2 (~88-114 GPU-min; deferred by the lead until the clean W1
reference and the judge/omni panel reads) would decide, in order:
1. *The weight.* Read q, q_prior and the served rows' cross-fit w on both panels, at bench's incumbent cost.
   - If the clean c2 still takes w < 1 on Enveda, c < 0 is the panel's chemistry. The release's fixed (2, 1) is then
     wrong there, and the weight should depend on the query or be learned.
   - If it takes w >= 1, the panels' c < 0 was memorisation and (2, 1) stands.
2. *Whether the donor-centred objective is worth training.* This matters only if (1) finds c < 0. The cheapest test
   is then a listwise continuation of the clean c2 plus the Enveda donor-bank read (~33 GPU-min). Bench v3's evidence
   says the bank should hold same-formula donors that do not resemble the truth.
3. *Whether a c2-derived term is still a lever at all.* Clean c2 in the fused release against the clean W1 reference
   on both panels.

Verdict: training c2 on its same-formula decision is not the lever on bench v3; that result is measured. On panel
chemistry it is undetermined, and only a clean c2 can settle it.

Scratch kept: `data/tmp/dc2_20261120/{groups,groups_guard,read/*,derived/*,donors/*,report2,report3,twoterm*,strata*,panel/*}`;
arith checkpoints rebuilt bit-exactly in `runs/dc2/arith{1,2}`; their per-row reads deleted (~4.3 GPU-min each to
restore).

