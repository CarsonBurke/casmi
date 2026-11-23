---
date: 2026-11-22
line: gen
arm: crossover-read-at-donor-cap-512
status: stopped
result: "crossover at donor cap 512 under F0 + .1 A pmi (C3): clean z X-D -.001 [-.009, +.007] (registered +.010), z_np +.0045 [-.013, +.024]; its 35 new truths gain +.010 MRR but the new decoys cost the draw truths -.011"
topics: generation, c3-absent-truth, writer, likelihood-q, np-chemistry
---

## 2026-11-22: crossover read at donor-order cap 512 (gen; astra GEN.md §5 step 1, in place of the G1 gate by the lead's decision)

**Question.** Single-cut crossover of writer A's draws proposes 35 of clean z's 688 truths that A doesn't write (9 of
z_np's 171). astra's CPU replay (data/tmp/astra2/GEN.md) puts the ceiling at +.0151 z_np / +.0251 pooled MRR@25,
counting only the new correct keys under frozen F0. Do the products convert once their decoys are also in the list?

**Found before registering** (`records find crossover`): 2026-11-20_writer_absent-truth-system-reach-ceiling-independent
(crossover reach .279 vs direct .180 on all 1,424 queries; x1@512 holds every direct hit); writer handoff
(data/tmp/handoff_20261121/writer.md, P13-P16); GEN.md's ranked verdict.

**Prediction** (registered before any score, data/tmp/gen_20261122/xover512/PREDICTION.md): clean z C3 S1 X - D +.010
(+.003, +.018), z_np +.006 (.000, +.013). Decision rule: advance to the selector stage only if z_np X - D >= +.003 with at
least 5 new NP keys present, or clean z X - D >= +.008 with its interval above 0.

**Treatment and control.**
- Pipeline: `casmi.absent.crossover cap --n 512`, which gives 665,285 rows over 964 panel queries: 182,102 A draws and
  483,183 crossover products.
- Candidate store: cands_512, built by `casmi.aligned.score cands` (t256), 978 CPU-s.
- A scores: job 23058, 182 s.
- F0 (runs/one/forward/f0/step4737, its EMA, read by name after the loader fix of 48200f3f): `casmi.one.fread`, job
  23107. That is 1.84M instances in 284 s; 663,891 rows were scored, 1,499 were not, and no truth was missed.
- Then `crossover read --n 512` (mlq 23137, 1,116 CPU-s) and `reach --n 512` (23164).
- Arms: D is the draws only; X is the draws plus the crossover products. C3: the truth is a row only if proposed. S1 =
  F + .1 x A pmi; S2 = F; S3 = canon. Rows are deduped by metric key, top 32 per scorer.
- GPU: about 8 min in total (registered: under 12).
- Outputs: data/tmp/writer_20261120/xover/{read,reach}_512.{json,parquet}.

**Result** (MRR@25, 90% interval on the paired X - D):

| read | registered | measured |
|---|---|---|
| clean z, C3 S1, X - D | +.010 (+.003, +.018) | **-.0012 (-.009, +.007)** |
| z_np, C3 S1, X - D | +.006 (.000, +.013) | +.0045 (-.013, +.024); survival share .30 of .0151 |
| z_other, C3 S1, X - D | +.011 (+.003, +.020) | -.0030 (-.012, +.005) |
| clean z, C3 S1, D | .075 (.06, .09) | .064 |
| crossover-only truths present, clean z / z_np | 35 / 9 | 35 / 9 |
| their mean RR, X S1 | .20 (.08, .35) | .20 (z_np .22) |
| draw truths' loss, X vs D, C3 S1, in MRR | -.004 (-.010, -.001) | **-.011** (124 draw truths, mean RR .353 -> .290) |
| C2 (truth listed), clean z, X - D, S1 | -.008 (-.020, -.002) | **-.055 (-.065, -.046)** |
| split, clean z, held-out offset at P = .2-.3 | +.000; offset negative | +.0000; chosen offset -inf (proposals last) |
| S1 vs S2 on crossover-only truths | S1 within .03 of S2 | S1 .20 vs S2 .33: **S2 better by .13** |
| reach: crossover truths X_pmi vs X_canon | pmi >= canon | @512 equal (.97); @128 pmi .29 vs canon .51: **pmi worse** |

**What it says.**
- The gain is real: the 35 new truths land at mean RR .20, which adds +.010 clean z MRR, as registered.
- The cost was underpredicted by about 3x. The 483k products are near-isomer decoys of A's draws. They take a draw
  truth's place often enough to cost -.011 on the 124 draw truths, so the two terms cancel (-.0012 net).
- z_np gains more than it loses (+.0117 new, -.0073 draws, net +.0045). The 9 new keys are within z_np's 14 draw truths
  in count, but the interval is three times the effect.
- A's pmi hurts the products. It ranks crossover truths worse than F alone does (S2 .33 vs S1 .20), and at @128 worse
  than canon (.29 vs .51). The pmi is A's own, and A didn't write these structures; it is a writer's likelihood scoring
  structures outside its mass.
- With the truth listed (C2), X costs -.055: the decoys bite hardest where nothing else is wrong.

**Decision under the registered rule.**
- Clean z fails (-.0012, interval spans 0).
- z_np passes on the letter: +.0045 >= +.003, with 9 new NP keys. Its interval (-.013, +.024) includes 0, and a
  9-truth effect can't separate it from noise.
- So the rule's own condition opens the selector stage (GEN.md §5 step 3). The selector stage has to test what this
  read shows: a spectrum-specific selector (real vs swapped spectra) that keeps the products' new truths and drops
  their decoys. Pricing them with A's pmi is not that selector (S2 > S1 on them).
- Opening it is the lead's call. A reading that "crossover adds MRR" is not supported at this n.

**Caveats.**
- F0 is a labelled proxy reader, not the serving omni + inverse, which are in-sample on clean z.
- The panel is 964 queries.
- The donor order is A's draw rank at cap 512 only.
- The S1 weight .1 was fixed before the read and not tuned. S2 is the better scorer for products here, but S2's own X
  - D is -.0054 (clean z), so no scorer turns X positive on clean z.

**Lead's decision (2026-11-22): closed as "proposes, doesn't convert".**
- A pass on the letter, with an interval three times the effect and a null on clean z, does not earn the selector
  stage.
- The selector problem is npchem's measured wall: keeping a product's truth while dropping its near-isomer decoys.
  56-60% of near-isomer losses are spectrally inseparable (2026-11-22_npchem_isomer-separability), so the prior that any
  spectrum-specific selector converts is low.
- The selector idea is parked until the Neon advisor's C3 directions land (data/tmp/neon/DIRECTIONS.md). The generation
  line's next step will be decided against those.

**For the next generation design, reuse both:**
- **A's pmi is mis-scoped outside its mass.** A writer's log q(G|S,f) - log q(G|f) prices structures it would write,
  not products assembled from its draws. On the crossover truths it ranks them worse than F alone (S1 .20 vs S2 .33)
  and worse than canon at @128 (.29 vs .51).
- **S2 (F alone, the forward reader) is the better scorer for proposals outside the writer's mass.**
