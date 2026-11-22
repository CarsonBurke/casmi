---
date: 2026-11-16
line: legacy
arm: aligned-writer-v0
status: legacy
result: aligned writer w0, same-formula RR@25 on W1 shortlist: all .542 vs fwd_readout .460 (paired +.082, CI90 .066 to .100); weighted headline only ~fwd_readout; reach@128 e180 C3 .925; judge heads j0-j3 failed
topics: writer, generation, forward-model
moved_from: ABLATIONS.md line 13349 at b2b89c7b
---
## 2026-11-16: aligned writer v0 (de novo head; queued, job 20891)

Design, measurements, reads and predictions: `docs/history/aligned-design-2026-11-16.md` (red-teamed before any run;
its per-cell table replaces an earlier aggregate reading that W1's lead is mostly prior). Code `src/casmi/aligned/`
(commit 2b05f91, snapshot b8b4eb877367). Store `data/aligned/wpack` (job 20873; `docs/data.md`).
- What runs: `casmi.aligned.wtrain`, 30k steps, ~53M parameters; query rows (1-7 spectra as annotated peak tokens)
  and formula-only prior rows in one decoder pass; dev read every 1k steps on S1 (nats per structure with spectra,
  with the formula alone, and their difference `evidence`).
- Predicted cost: 45-75 GPU-min (analytic ~3e17 FLOP, ≈ 50 min at 100 TFLOP/s); limit 150 min.
- Predictions (reach, kill line, conditioning, arms): the design's "Predictions" section.
- Truth novelty (`data/aligned/novelty.parquet`): median nearest neighbour .70 e180, .82-.84 np/pub; ≥ .7 for .47-.52
  e180, .83-.98 np/pub; < .5 for under .015 of any cell. Reach is read by band.
- 11 evaluation truths have no spelling within the vocabulary and 162 tokens (6 pub C2, 5 pub C3): unreachable.
- Requeued before it started (20886 cancelled, never ran): it spelled query rows randomly and prior rows canonically,
  so `evidence` (formula-only minus with-spectra nats, read on a random spelling) would have counted the spelling
  style as evidence. Now each molecule's first spelling is the canonical one (266,200 of 266,527 molecules have it
  inside the vocabulary and length; 4,368,287 spellings), training draws it half the time and reads teacher-force
  it. Pack spelling files rebuilt (197 s, 0.21 CPU-h, anon peak 5.3 GiB); spectra, peak and prior files
  byte-identical. Commit da83b2a, snapshot 2501a61a53ec.
- Staged, not in v0: prior structures with synthesised spectra as a third row group
  (`wtrain --recipe '{"synth": STORE}'`, commit 8dcbf52; the store is being built by `casmi.aligned.synth`).

**Ranking read added (same day; `read/s1_slice_*` in each run's TensorBoard, the rows and metric of omni's tag).**
Truth against the same-formula database structures of the 882 S1 lists, RR@25 as sel / e180 / other. An unspellable
rival (37 rows) ranks above the truth. Scope: within-formula ordering under the true formula only; not omni's
`val/sel` (which also holds other-formula and generated rows), not W1's evaluation shortlist, not reach.

| run | step | dev nll | own (likelihood with spectra) | pmi (with spectra - formula only) | prior (formula only) |
|---|---|---|---|---|---|
| w0 (job 20891 stopped at 13k of 30k; read job 20912) | 13,000 | 7.56 | .646 / .809 / .484 | .683 / .848 / .518 | .123 / .046 / .201 |
| w3k (job 20911; 3,000-step schedule, 12.9 min wall) | 3,000 | 14.50 | .290 / .273 / .308 | .337 / .352 / .323 | .119 / .058 / .180 |
| omni-full2 (its `read/s1_slice_own_rr_*`) | 2,400 / 4,000 | | .816 / .956 / .676 and .783 / .928 / .638 | | .077 (sel) |

- Predicted for w0: e180 .45-.65, other .15-.30. Measured far higher. A likelihood-only writer, mid-schedule, with
  no ranking loss and no candidate structure encoder, is within .10-.13 sel of omni-full2 on these rows.
- pmi > own by .03-.05 at every read of both runs: subtracting the formula-only likelihood helps against database
  decoys. Hypothesis: the learned prior favours typical structures and the truth is not typical among its formula's
  database rows. Unresolved: whether this holds on W1's shortlist, whose decoys come from other generators.
- Ranking rose at every read with falling nll in w3k (.09 -> .29 over 3k steps) and is much higher in w0 at nll
  7.56; nothing here shows a plateau. 3k-step arms are far from where a design lands.
- Process: every GPU job now fits the queue's 15 minutes (`wtrain --minutes`, `synth build --minutes` pause and
  resume). w0 is being continued to 30k in such slices (jobs 20918+), predictions in
  `data/tmp/aligned_20261116/predictions.md`.

**w0 to its end, and on W1's shortlist (same day).** Resumed in 15-minute slices (jobs 20918+); culled at step
24,000: dev nll 6.90 at 20-22k then rising (7.05), evidence falling 7.38 -> 6.81: the 263k molecules with spectra
are being fitted. S1 slice read at the end: own .707 / .864 / .550, pmi .715 / .881 / .549, flat within .01 from
18k. best.pt = step 21,000.

`score run` on best.pt (job 20927, 283 s wall, 225 GPU-s; 823,057 of 825,277 rows scored; `runs/aligned/w0/w1/`,
TensorBoard `w1/`). Same-formula RR@25 on W1's evaluation shortlist rows, unweighted, expected ties:

| cell | n | fwd_readout | writer (sum of spellings) | writer_canon | writer_prior (formula only) | writer_pmi |
|---|---|---|---|---|---|---|
| all | 2215 | .460 | .542 | .537 | .146 | .392 |
| e180 C2 / C3 | 517 / 111 | .773 / .745 | .778 / .746 | .772 / .746 | .046 / .057 | .659 / .603 |
| np C1 / C2 / C3 | 40 / 113 / 95 | .385 / .284 / .295 | .521 / .590 / .522 | .514 / .586 / .503 | .280 / .299 / .253 | .238 / .288 / .214 |
| pub C1 / C2 / C3 | 136 / 769 / 434 | .334 / .330 / .374 | .453 / .422 / .443 | .455 / .417 / .442 | .202 / .162 / .163 | .302 / .288 / .313 |

- writer - fwd_readout, paired per query: all +.082 (CI90 .066 to .100); np C2 +.305, np C3 +.228, pub C2 +.091,
  pub C3 +.069; e180 equal. Predicted np .22-.30, pub .22-.32, e180 .60-.72: all exceeded.
- Here the prior helps and pmi loses (-.068 against fwd_readout), the opposite of the S1 slice read (pmi +.01-.04).
  The decoys differ: S1's are database structures of the formula, W1's shortlist holds generated and edited ones,
  which the learned prior marks as untypical. So "subtract the prior" is a property of the decoy set, not of the
  writer. On np the formula-only prior alone (.25-.30) matches fwd_readout.
- W1's headline with its truth-present formula groups reordered by a score: W1 .541, writer .300, fwd_readout .308.
  Traced to the headline's obscurity weights, not to a different row set: in the headline's own cells the writer's
  unweighted `mrr` leads fwd_readout everywhere (np C2 .585 vs .284, np C3 .511 vs .288; paired all +.065, CI90 .052
  to .079), but weighted `mrr_w` the lead shrinks or flips (np C3 .315 vs .285, np C2 .524 vs .285, e180 C2 .702 vs
  .715). The writer's gain sits on the queries the weights discount (typical structures, where its learned prior
  does the work) and it loses a little on the obscure ones. Hypothesis to test: a score between `writer` and
  `writer_pmi` (prior partly removed) does better under the weights. Either score alone is far under W1's learned
  ranker (.541).
- Tested (CPU, `runs/aligned/w0/w1/report_lambda.json`; lambda chosen on these same queries): writer_canon -
  lambda x writer_prior under the headline weights: lambda 0 .2989, .15 .3017, .30 .2937, .50 .2747, .70 .2494, 1
  (pmi) .1948. The hypothesis is not supported: removing part of the prior does not recover the weighted
  headline. The weighted deficit against fwd_readout is in pub C2 (`mrr_w` .253 vs .304) and e180 C2 (.699 vs .715);
  np C1-C3 lead (.506/.522/.304 vs .379/.285/.285). Standalone, the writer is about fwd_readout on the headline.
- Not measured yet: other-formula ranking, any fusion.

**Reach of w0 (best.pt, step 21,000; jobs 20934 + 20938, 1,024 samples a query, true formula given;
`runs/aligned/w0/reach/`, TensorBoard `reach/`).** Share of evaluation queries whose truth is among the writer's
distinct valid structures within rank k; `W1 made` = W1's generator pool on the same queries.

| cell | n | reach@1 | @10 | @128 | W1 made @128 |
|---|---|---|---|---|---|
| e180 C2 | 536 | .440 | .804 | .914 | .246 |
| e180 C3 | 464 | .489 | .795 | .925 | .239 |
| np C1 / C2 / C3 | 40 / 113 / 97 | .275 / .363 / .268 | .575 / .664 / .588 | .625 / .726 / .753 | 1.0 / .991 / .938 |
| pub C1 / C2 / C3 | 136 / 779 / 585 | .228 / .231 / .263 | .456 / .494 / .520 | .588 / .635 / .651 | .912 / .890 / .733 |

- On the queries whose truth W1's pool lacks: e180 C3 (353) reach@1 .453, @10 .779, @128 .918; pub C3 (136) .213 /
  .412 / .485. Predicted e180 C3 reach@128 .15-.35, outside the pool .05-.20: wrong by a wide margin.
- By novelty (largest Tanimoto to a training or prior structure): e180 C3 under .6 (49) reach@10 .592, .6-.7 (173)
  .809, .7-.85 (217) .816. Reach falls with novelty but does not collapse.
- Leak checks run: 0 of 2,750 evaluation metric keys among the training molecules' keys; 0 among the usable prior
  rows' ik14 (5,384 corpus rows excluded). Not checked: near-duplicates the keys do not merge.
- Scope: the true formula is an input here. The served pipeline must infer it; reach under an inferred formula is
  unmeasured. np/pub reach is under W1's pool, which is database retrieval the writer does not have.
- The formula-only control (job 20939) is running.

**j0: writer + judge, alternating updates (job 20951, cancelled at ~1,300 steps; `runs/aligned/j0`).** From
ws0/best.pt (step 12,000, dev nll 7.09, own sel .691), the judge head added, every other step a batch of candidate
lists with its own optimiser update (listwise loss + the list truths' likelihood).

| read | dev nll | own sel | judge sel | queries' train nll/token |
|---|---|---|---|---|
| init (ws0) | 7.09 | .691 | - | .236 |
| 500 | 13.18 | .531 | .543 | .43 |
| 1,000 | 18.88 | .302 | .355 | .58 |

- The writer was lost: past the written line (dev nll over 7.6) at the first read. Train nll/token was .209 at step
  100 and rose with the warm-up; list_loss 2.88, list_top1 .49 at step 1,000.
- Supported: the batches are sound (step 100 sits at ws0's loss on both kinds). Not separated: the list steps'
  normalised updates (a 24-truth likelihood term and the head's gradient moving the weights as far as a 576-row
  writer batch) against a fresh optimiser at the full rate (ws0 stood at .69 of it).
- j1 changes all of these at once (one update from both losses, the lists' gradient capped at half the writer's norm
  on shared weights, no truth term, the rate at .67): if it holds, the cause is still not attributed beyond what
  `train/grad_norm_lists` against `train/grad_norm_writer` shows.

**j1-j3: the judge head, three ways (jobs 20953 lost, 20959 lost, 20961 cancelled; one partial slice each; `runs/aligned/j{1,2,3}`).**
All from ws0/best.pt (dev nll 7.09, own sel .687 as read at step 6), one update from a writer batch and a list batch.

| run | lists' gradient | lists | step | dev nll | own sel | judge sel |
|---|---|---|---|---|---|---|
| j1 | head + shared weights, capped at .5 of the writer's norm | half measured, half synthesised | 500 | 8.31 | .653 | .664 |
| j2 | head only | half and half | 1,000 | 7.34 | .683 | .672 |
| j3 | head only | synthesised only | 500 | 7.59 | .682 | .648 |

- The lists' gradient is what costs the writer: without it on the shared weights (j2, j3) train nll per token stays
  at ws0's .23; capped at half (j1) it rises to .285 by step 900. Its norm there passes the writer's by step 200.
- The head lowers its training loss (j2 .74 -> .53) and ranks S1 below the likelihood it starts from, in every arm.
  Training top-1 is .91 on measured truths and .82-.84 on synthesised ones against ~.55 on S1, but synthesised-only
  lists (j3) hurt S1 more, not less: fitted truths are not the cause.
- Supported: a head over the writer's pooled decoder states, trained on lists of uniform prior isomers, is not a
  judge. Not shown: whether the fault is the inputs or the rivals. No arm ran past 1,300 steps (systemd-oomd killed
  the queue's unit three times: swap held by other projects).
- Review fixes in this code (commit 998b889): zeroed gradients after an update, an initial read, simulated
  precursors with a measured error, the cap per tensor.


