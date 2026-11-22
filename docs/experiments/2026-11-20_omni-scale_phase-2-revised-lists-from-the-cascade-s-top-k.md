---
date: 2026-11-20
line: omni-scale
arm: phase-2-revised-lists-from-the-cascade-s-top-k
status: legacy
result: design change, CPU: K2 top 1k/2k/3k truth-formula share .81/.75/.72, generated share of negatives .41-.45 vs .35 kgroups vs .13 v2 whole-pool; 56% of in-pool truths have a generated copy; no negatives from c2 writes (in-sample)
topics: omni, training-recipe, shortlist
parent: 2026-11-20: omni-scale, is omni under-trained or under-sized? (agent omni-scale; brief `docs/briefs/2026-11-20/common.md`; code `src/casmi/omni/{train,mine}.py`; runs `runs/omni/ladder/omni-{long,w}`, `runs/e2s/ktrain/kin2-w`; scratch `data/tmp/omniscale_20261120/`)
moved_from: ABLATIONS.md line 22445 at b2b89c7b
---
### 2026-11-20 · omni-scale phase 2, revised: lists from the cascade's top K, origin carrying no label · CPU measurement, design change

**Why it changed.** The lead's architect review made two changes before
round 1 queued.
1. No negatives from the served c2's writes. They are in-sample (c2
   wrote the truth for 376 of 400 visible bags) and would teach "looks
   generated = wrong".
2. Lists come from what the serving cascade passes (the inverse's top
   K2), not the whole pool.

Writes were already out of m1's lists (2c1108e: they were scored only as
a diagnostic). They will now leave the draw too.

**Measured: K2's formula share and origin mix.** Exposed v3_frag cross
head (`xe_mean`) on the served eval pool (`data/eval_v2g`). 2,236 queries
with an in-pool truth; median pool 13,104 rows, 5,709 in the truth's
formula. Output in `data/tmp/omniscale_20261120/k2share/out.json`.

| top K | truth-formula share | median truth-formula rows | generated share of truth-formula negatives |
|---|---|---|---|
| 1k | .81 | 970 | .41 |
| 2k | .75 | 1,817 | .43 |
| 3k | .72 | 2,546 | .45 |

- 56% of in-pool truths have a generated copy.
- Generated rows' share of the negatives:
  - serving's K2: about .43;
  - kgroups' lists: about .35 (REACH_GEN quota, plus REACH_DB drawn at
    .5);
  - the v2 whole-pool draw: .13 (353k reach rows of 2.69M candidates).
- Drawn truths stay at .347 of list truths in every case, because
  training truths always come from kgroups. So the v2 lists would have
  made generated origin a cue *for* the truth: the mirror of the writes
  problem.
- Caveats: the eval pool is selection-biased (guided rows picked by W1),
  and the inverse is the exposed fit.

**Revised design (pending the lead's approval of the inverse read).**
- Per query, the universe is the guarded inverse's (bench v3_frag, EMA
  step 4805) top K2 = 2k across formulas, restricted to the truth
  formula. Its candidates are the catalogue pool, each member's full
  reach output within serving's budget, and the truth (forced in).
- A group's list draws from the union of its members' sets. Hard rows
  come by omni margin. Uniform rows are sampled per origin stratum, each
  with log-weight log(N_rest / m).
- A probe reports the drawn flag's AUC, truths against negatives, in the
  final lists.
- The inverse trained on these owners, so its top K on training queries
  is in-sample: sharper than at serving, so the negatives come out
  somewhat harder.
- Price:
  - 53,690 queries x their truth-formula pools = 262M cells, 39-65
    GPU-min one-off at bench's archived 67-112k cells/s.
  - Rounds reuse it. m1 itself stays about 23 GPU-min.

