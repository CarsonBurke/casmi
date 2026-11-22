---
date: 2026-11-21
line: ranker
arm: the-guided-gain-under-the-lead-s-three-checks-rdkit
status: legacy
result: unknown
parent: 2026-11-21: crosshead, a peak x atom cross readout over omni's explanations (agent crosshead; brief: the lead's crosshead brief, archscout REPORT.md §3 rank 3; design `docs/crosshead-design-2026-11-21.md`; code `src/casmi/omni/crosshead.py`; runs `runs/omni/crosshead/`; scratch `data/tmp/crosshead_20261121/`)
moved_from: ABLATIONS.md line 30907 at b2b89c7b
---
### 2026-11-21 · ranker: the guided gain under the lead's three checks; RDKit NP-likeness; a C1 query-level feature · pre-registration and reads

**The guided gain (e-m1@800 minus e-m1-noguide@800), against the lead's three leak paths.** Script:
`data/tmp/ranker_20261121/diag/guide_routes.py`; read `read_guided_vs_noguide.json`.

(3) **With 2q off**, the gain is larger, not smaller:

| | raw | +2q |
|---|---|---|
| np/C3 | +.127 [+.074, +.182] | +.088 [+.047, +.131] |
| pub/C3 | +.059 [+.037, +.081] | +.037 [+.017, +.057] |

The exposed c2 2q compresses the gain; it does not make it.

(2) **By the truth's generation provenance** (eval_v2g/guided.parquet at the truth's rows). Raw guided gain on C3:

| truth's routes | np/C3 | pub/C3 |
|---|---|---|
| not reached | −.014 (n=10) | +.002 (n=195) |
| 1 | n=5 | −.042 [−.081, −.005] (n=88) |
| 2–3 | +.122 (n=15) | +.051 [+.015, +.084] (n=113) |
| 4+ | +.163 [+.094, +.231] (n=67) | +.168 [+.129, +.208] (n=189) |

- The gain also sits where the truth's seed shares its Murcko scaffold (pub +.093, np +.172 raw), and where seed similarity is ≥ .5. The few truths with a seed below .5 lose.
- So the guided features carry one signal: generation reached the truth by many routes from seeds of its own scaffold.
- That is the generator-route shortcut by another name. It holds wherever test-time generation is seeded the way dev's was. The cost is truths reached once: pub/C3 at 1 route loses −.042. pub/C1's librival losers (generated, guided rivals over library truths) look like the same mechanism from the other side.
- Whether it is a leak depends on why the seeds sit next to the truth, which check (1) answers.

(1) **Stage-1 training structures against the C3 truths' metric keys.** Running (a delegated check).

**RDKit NP-likeness in place of COCONUT's (`variant npl --replace`; arms g-m1:npl and g-m1-noguide:npl, against g-m1 and g-m1-noguide).**
- The store's np_likeness is COCONUT's annotation: NaN on 88% of rows, and cleared on the member copies, where it acts as a second in_coconut flag.
- RDKit's Ertl score (casmi.studies.prior.np_scores, the np_score_rdkit cache) is defined on 99.97% of rows. It is the same on a member and its cleared copy: the variant leaves it uncleared, checked on X_aug, while in_coconut is still cleared.
- Prediction:
  - np·non (np/C3) +.00 to +.02 (a structure score where COCONUT's is absent).
  - Members within ±.01 (in_coconut still carries the flag).
  - pub within ±.01.
  - P(any population beyond ±.02) ≈ .25.
- Cost: two GPU arms of about 10 min each.

**A C1 query-level feature (lead: a per-query interaction for pub/C1; `variant qlib`; arm g-m1:qlib against g-m1).**
- The pub/C1 losers are library-member truths beaten by generated, analogue-similar rivals.
- lib_sim_max and lib_frag_max are set on library members only (2% of rows), so a generated rival's row cannot read how strong the query's library evidence is.
- q_lib_sim and q_lib_frag are the query's best library spectral match, on every row: over the full list for scoring, and over the held-filtered list for training (83,819 rows differ).
- They are read raw, as query-level columns. The relativisations of a per-query constant are constant, so `lab.context` drops them.
- They separate the classes: the query mean is .69 on pub/C1 and .78 on np/C1, against .44–.53 on C2 and C3.
- Prediction:
  - pub/C1 +.01 to +.03. P(≥ +.015) ≈ .4.
  - C2 and C3 within ±.01.
  - e180 within ±.005.

