# Aligned: one model from the problem, writer first (2026-11-16)

Worktree `.worktrees/aligned`, branch `aligned` (off `omni-one` 672322d), package `src/casmi/aligned/`. Owner: the
aligned agent. Scratch: `data/tmp/aligned_20261116/`. This is a design from the problem's properties, not an
extension of omni or W1; it reuses their stores and infrastructure where those are per-structure or per-spectrum
facts.

## Measurements that set the order (2026-11-16, CPU, `data/tmp/aligned_20261116/w1ref/`)

Within-formula read (`casmi.omni.evaluate report`: W1's shortlist, each truth-present formula group reordered by the
score; study-weighted headline, expected ties). Scores written to `w1ref/scores/`.

| score | headline | same-formula RR@25, np/pub C2/C3 macro |
|---|---|---|
| W1 as served | .5415 | |
| fwd_readout + 4·natural + log1p(pc_literature), no fitting | .5288 | |
| fwd_readout | .3076 | .3209 |
| omni-full2 | .2921 | .3136 |
| fwd_ll | .2631 | .2516 |
| prior alone (4·natural + log1p(lit)) | .2641 | |
| W1 inverse, cross logit (`xe_mean`) | .1531 | .1958 |
| W1 inverse, embedding (`inv_mean`) | .1059 | .1336 |

Per cell (headline MRR@25 of the same reports; recall = truth in W1's pool):

| cell | n | recall | W1 | fwd_readout + prior | fwd_readout | prior alone |
|---|---|---|---|---|---|---|
| e180 C2 | 536 | .972 | .840 | .731 | .745 | .023 |
| e180 C3 | 464 | .239 | .165 | .171 | .178 | .000 |
| np C1 | 40 | 1.00 | .917 | .945 | .379 | .825 |
| np C2 | 113 | 1.00 | .812 | .946 | .284 | .854 |
| np C3 | 97 | .990 | .449 | .107 | .288 | .000 |
| pub C1 | 136 | 1.00 | .760 | .748 | .334 | .532 |
| pub C2 | 779 | .988 | .725 | .737 | .322 | .472 |
| pub C3 | 585 | .768 | .318 | .140 | .277 | .001 |

- The first table's aggregate hides the split (red team, 2026-11-16; an earlier reading here, "W1's lead is almost all
  prior", was a composition artefact). On np/pub C1 and C2 the prior carries W1: forward readout plus an unfitted
  prior equals or beats it. On np/pub C3 the prior is zero (the truth is in no database) and adding it unfitted
  costs .14-.18; W1 is +.16 (np) and +.04 (pub) over the forward readout there, from something this read does not
  separate (its ranker's handling of generated rows, its inverse and analog features). On e180 C3 every score is
  ~.17 because recall is .24: the pool, not the order, binds. The evaluation pools' truths are mostly natural
  products by construction (omni C5), so the prior's offline gain overstates its hidden gain (W1 offline .5415,
  public LB .484).
- The inverse model alone is the weakest spectral score in every read.
- Spectral scorers stand at ~.31 same-formula RR on np/pub against ~.77 on e180: the open spectral question is
  generalisation to natural-product chemistry, not the objective's form.
- LB probes (lb-forensics; ABLATIONS 10854-10858): the hidden loss is truths absent from the lists, not truths ranked
  low; about .38 of hidden truths are outside W1's top 25, fitted unreachable stratum Z ≈ .30.
- Where a writer can add offline: truths outside W1's pool (about 353 of e180 C3, 136 of pub C3, 1 of np C3). A
  written truth is worth what the decision rule gives a generated row; that rule is part of the design, not an
  afterthought (below).

So the order is: (1) the writer (structures no list holds), (2) whole-window scoring (database truths no list
holds), (3) the within-list scorer. Other agents are iterating the omni scorer ladder; this worktree starts where
nothing is being built.

### What W1's generators already reach (2026-11-16, `data/aligned/w1pool.parquet`, `casmi.aligned.reads pool`)

W1's pool is ~12-17k rows a query, 2.5k (e180) to 6.3k (np C3) of them made (structural edits or the guided
generator). Share of C3 truths (never retrievable) among the made rows' top k by W1's final order (its full ranker,
so a generous control), and in the pool at all:

| cell | n | @1 | @10 | @128 | @1000 | in pool | truths outside the pool |
|---|---|---|---|---|---|---|---|
| e180 C3 | 464 | .140 | .233 | .239 | .239 | .239 | 353 |
| np C3 | 97 | .278 | .784 | .938 | .990 | .990 | 1 |
| pub C3 | 585 | .202 | .581 | .733 | .754 | .768 | 136 |

So on np and pub C3 the made rows already hold most truths within 128, and a writer's reach there competes with
that. e180 C3 is where generation is missing: three quarters of its truths are in no pool row, and those the pool
holds are all inside the top 128. The writer's value as a source is read first on those 353 (and pub C3's 136).

## The model

One network, shared trunks, three heads. Built and measured head by head; each head is read standalone against
what it replaces.

- **Evidence encoder (query side, candidate-free).** Tokens: one per (spectrum, peak), plus formula and precursor
  tokens. A peak token carries its intensity, its spectrum's acquisition (adduct, collision energies, domain) and its
  **subformula annotation** under the hypothesised formula F: the ion subformulas of F + adduct within tolerance
  (`casmi.inverse.annotate`), as element counts, with the complementary loss F − f, the ppm error and the number of
  alternatives. Exact-mass arithmetic is done by the annotator, not learned.
- **Writer (de novo head).** An autoregressive SMILES decoder with cross-attention to the evidence tokens,
  formula-constrained (remaining heavy atoms; H checked on the finished structure). Stereo-free random SMILES.
  Reuses `casmi.denovo`'s tokens, decoder block, KV-cached CUDA-graph decoding and validity selection.
- **Retrieval head** (whole window): pooled evidence · pooled structure latent, cached for database rows. Later.
- **Aligned cross head** (rerank): (peak, fragment-row) edges joined on formula, attention over a cell's peaks,
  listwise loss with query-swap centring. Later; the omni edge machinery is the starting point.

Why the writer reads peaks directly: v13's decoder hit 30 of 83 dev truths @128 from the truth's clean inverse
embedding and 8 from the measured spectrum's (research.md:702). That gap is the spectrum-to-embedding error; whether
it is an information limit or an interface limit is unresolved (ABLATIONS 4556), and published end-to-end
spectrum-to-SMILES models trail fingerprint pipelines whose decoders are pretrained on millions of structures (FRIGID
6.05 against 16.09, MS-BART denoising-only pretraining 0.37 against 6.23 fingerprint-conditioned). The reading taken
here: the decoder must learn to use its evidence interface at structure-corpus scale, and the interface should be
one a structure determines. A peak's subformula annotation is that: computed from (m/z, F) alone for a measured
peak, and synthesisable for any structure from its fragments. The annotation adds computation, not information (it
is a function of m/z and F); whether it helps is an arm (m/z-only tokens), not an assumption.

## Writer v0: what is trained

- **Query rows:** corpus molecules outside the held-out keys, a query drawn as 1-9 of the molecule's training spectra
  (the evaluation queries' count distribution), each spectrum's heaviest peaks (118 over the query), annotated
  under the true formula; half the draws from Enveda-180 molecules, half from the rest.
- **Prior rows:** `data/denovo/corpus` (8.38M structures; its excluded rows and every held-out metric key left out,
  tautomers included; 384k natural products), formula token only. In the same batch as the query rows (one decoder
  pass, the two groups' mean losses summed), drawn from the batch's length bucket.
- **Loss:** next-token CE. One run, NorMuon + AdamW, bf16, compiled, one CUDA graph per length bucket.
- **Arms after v0:** synthesised evidence for the prior rows (the red team's first recommendation: without it the
  8M structures pretrain an interface the test does not use, and evidence use is learned from 274k molecules);
  m/z-only tokens; retrieved structures in the memory; joint training with the scorer heads. v0 is the arm these are
  read against, and it runs first because it needs nothing that is not built.

## Reads

- **Reach:** share of held-out truths whose metric key is among the top-k distinct valid structures (k = 1, 10, 128,
  1000) of 1,024 samples, under the true formula, per cell of `data/splits/queries.parquet`
  (`casmi.aligned.reach`).
- **Novelty (red team):** np/pub C3 truths sit close to training structures (Morgan r2 nearest neighbour in prior
  and training rows: median .85 np, .81 pub, .70 e180; ≥ .7 for .98, .86, .49), and W1's pool already holds .99 and
  .77 of them. Reach is therefore reported (a) by nearest-neighbour band (< .5, .5-.7, ≥ .7), and (b) on truths
  outside W1's pool, where a writer is the only source. (a) and (b) are the primary reads; whole-cell reach is context.
- **Controls on the same queries:** the writer with evidence dropped (formula only); the served edit generator at a
  matched budget (the truth among the top-k generated rows of W1's pool by its own order, same k).
- **Arms that separate what helps:** m/z-only peak tokens (annotation zeroed in training and reading); synthesised
  evidence on the prior rows against formula-only prior rows.
- **Formula:** v0 reads under the true formula. The system read uses W1's top formula and counts C3 truths whose
  formula no database row has (published formula-known inflation is 10-25% relative).
- **Scorer (added before any run):** the writer's likelihood of each row of W1's same-formula shortlist groups
  (`casmi.aligned.score`, 825,277 rows of 2,215 queries; scores in `casmi.omni.evaluate report`'s layout, so the
  same code reads it and `fwd_readout`): summed over a candidate's spellings with spectra (`writer`), its canonical
  spelling with spectra and under the formula alone, and their difference (`writer_pmi`, what the spectra add). This
  separates the writer's learned structure prior from its use of the spectrum on the cells where the earlier
  aggregate reading got that wrong. 84k of the table's 768,605 distinct candidates are prior rows, and the truths
  never are, so the raw likelihood carries a small bias against truths that `writer_pmi` does not.
- **Spelling (fixed before any run):** prior rows are canonical spellings; measured molecules were spelled randomly,
  so a formula-only and a with-spectra likelihood of one target differed by spelling style. Each molecule's first
  spelling is now canonical, drawn half the time in training and teacher-forced in every read.
- **System read (after reach):** samples added to the pool and priced by a stated rule, MRR@25 on C3 cells against
  W1. The rule: a generated structure's score is the writer's log probability plus a per-source offset fitted on S1
  (never on the evaluation queries), entering W1's list by that score.

### Where each read lands in TensorBoard (`runs/aligned/NAME/tb`)

Every read is a chart of the run; nothing is read from a terminal only.

| Section | Written by | What |
|---|---|---|
| `read/s1_slice_{own,pmi,prior}_{rr,top1}_{sel,e180,other,all}` | the trainer, every development read | S1 lists, each truth against the database structures of its formula. The rows and metric of omni's tag of the same name (`casmi.e2s.kread`, `slice` rivals), so the two overlay; omni-full2: sel .816 at step 2400, .783 at 4000 (e180 .928, other .638), its prior alone .077 |
| `val/{sel_slice,rr_slice_e180,rr_slice_other,top1_slice}` | same | the `own` headline again. Not omni's `val/sel`: that also ranks other-formula (`window`) and generated rows, which need a formula posterior and non-database structures the writer's list read does not hold |
| `dev*/{nll,nll_formula,evidence}` | the trainer | the likelihood read (selection and autocull) |
| `w1/<score>_<cell>`, `w1/fwd_readout_<cell>`, `w1_headline/...` | `casmi.aligned.score run` | same-formula RR@25 on W1's evaluation shortlist per cell, W1's forward score on the same rows, and W1's headline with the score swapped in |
| `reach/`, `reach_outside_w1/`, `reach_novelty/`, `reach_formula_only*/` | `casmi.aligned.reach` (evaluation set) | reach@k per cell; on the queries whose truth W1's pool lacks; by novelty band; W1's generator on the same queries as `reach/w1_made_*` |

`casmi.aligned.score dev --run RUN` writes the first two sections for a run trained before the trainer did (w0).

Every GPU job fits the queue's 15 minutes, prewarm and reads included: arms train 3,000 steps; the synthesised
store builds in `--minutes` slices and is usable after each. w0 (30,000 steps) was stopped at 13,000.

## Predictions (written before any run; revised after the red team, still before any run)

- Writer v0 (real evidence, formula-only prior rows), reach@128, true formula: np/pub C3 whole-cell .12 (range
  .05-.25); formula-only control under .02. On truths outside W1's pool (pub C3, n≈136; e180 C3, n≈353): .03-.10.
  In the nearest-neighbour band < .5: under .03.
- Kill line for the writer as a candidate source: reach@128 on truths outside W1's pool under .03 after the
  synthesised-evidence arm, or under the edit generator's reach on the same truths at the same k, means the writer
  adds nothing the pool lacks at a usable budget.
- Conditioning: the development read's `evidence` (nats the spectra remove from the formula-only likelihood) over 5
  nats per structure on non-e180 queries; under 2 means the decoder is not using the peaks.
- e180 whole-cell reach@128: .40-.70. Reach grows with k: @1000 about 1.6x @128 (1,024 samples bound it).
- Synthesised evidence on prior rows (arm): +.03 to +.08 reach@128 on np/pub, most in the low-neighbour band.
- Scorer on W1's same-formula groups (RR@25, against `fwd_readout` .768 e180, .29 np C3, .37 pub C3, .33 pub C2, .28
  np C2): `writer` .45-.65 on e180 (below the forward model: 53M parameters, one pass, no fragment grounding),
  .15-.30 on np/pub C2/C3; `writer_pmi` within .05 of `writer` on e180 and below it on np/pub (where the learned
  prior should carry part of the ranking). `writer` above `fwd_readout` on any np/pub cell would be a surprise worth
  a system read at once. `writer_pmi` under .10 on np/pub means the spectra barely order same-formula candidates
  there, whatever `evidence` says.
- m/z-only arm: within .02 of annotated on e180, .03-.06 below on np/pub (annotation matters more where formulas are
  large and training molecules few). No difference anywhere means the annotation is redundant with m/z and F.
- Compute, v0: ~53M parameters, 30k steps of ~21k target tokens (7.7M query rows, 11.5M prior rows), predicted
  45-75 GPU-min; analytic ~1e13 FLOP a step, 3e17 in all, ≈ 50 min at 100 TFLOP/s. Loader: pack arrays only.

## Open

- Hidden C3's chemistry (natural products or not) is unmeasured; reach is reported on np and pub apart.
- Formula at test: top formula right .97-.99 inside the database's formula window; a truth whose formula the database
  lacks needs formula enumeration from mass. v0 reads under the true formula and says so.
- How generated rows are priced against database rows in the decision rule (the generated class prior) is a system
  question the writer's reach does not answer.
