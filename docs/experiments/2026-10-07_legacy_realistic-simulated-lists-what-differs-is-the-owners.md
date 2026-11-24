---
date: 2026-10-07
line: legacy
arm: realistic-simulated-lists-what-differs-is-the-owners
status: completed
result: simulated critic lists differ from real in owners: real truths 99.5% COCONUT/LOTUS vs 52.8% simulated; regime weights lift NP weight to .996; v4 templates TV per list .07-.22, novel nests still too few close products
topics: omni, generation, spectrum-density
moved_from: ABLATIONS.md line 1333 at b2b89c7b
---
### Realistic simulated lists: what differs is the owners (2026-10-07, analysis)

`casmi.critic.realism`, three versions. Measured against the real training lists' top 150 (`train_lists_v7`,
np and pub: 1,000 lists). Total variation (TV) is between 10-bin histograms of the Tanimoto to the truth
(Morgan radius 2, 2048 bits).

- **v1, importance weights on the draw.** Weighted medians matched (0.36-0.61 against 0.38-0.62), but a red
  team found the draw barely moved (TV up to 0.59). A sampled-softmax correction undoes a proposal's weights in
  expectation anyway, so realism has to live in the pools.
- **v2, pools by similarity quota.** Novel pool: every generated product of the owner's formula, whoever it
  was made for. Novel nests stayed far: drawn median 0.21 against 0.50-0.55, TV 0.56. Known nest: 0.26 against
  0.18-0.22, TV 0.33.
- **Diagnosis.** The generated table is the generator itself run per structure as a class-3 query. For the
  real lists' own truths it reproduces their lists' generated candidates:

  | 293 real known truths | median | >= 0.5 | TV against their lists |
  |---|---|---|---|
  | class-3 table, top 32 | 0.542 | 0.56 | 0.083 |
  | class-2 run (the truth's own seeds kept), top 64 | 0.596 | 0.63 | 0.084 |
  | real lists' generated candidates | 0.554 | 0.59 | |

  So class-2 generation for known truths is not needed (not built). What differs is the owners:

  | | real truths | simulated owners (by weight) |
  |---|---|---|
  | in COCONUT or LOTUS | 0.995 | 0.528 |
  | close products (Tanimoto >= 0.5, of 32), median | 22-32 | 0 overall, 13 for members |

  Non-member owners have almost no close products (drawn median 0.19). Members whose truth the generator
  regenerates were already close to real (novel/novel TV 0.11). Other structures' products of the formula,
  which filled the far owners' pools, are a quarter as similar.
- **v3 (the runs').**
  - Novel nest: the owner's own products of its formula, all of them. Other formulas' products are taken by
    quota at the real nests' 4-5%.
  - Known nest: drawn by quota per formula cell, at the real other-formula share (27% for a known truth, 18%
    for a novel one), and per similarity bin. Candidates are the owner's mined, hard and near-mass decoys and
    its formula's database structures; the last fill the far bins the others lack.
  - Owners weighted to the real truths' regime: the density ratio over (membership x close-product bin, 10
    cells). The natural products' share of the weight goes from 0.528 to 0.996; effective owners from 28.9k
    to 9.6k.

  TV, regime-weighted, known / novel truth:

  | nest, formula | v3 |
  |---|---|
  | known, same | 0.067 / 0.102 |
  | known, other | 0.008 / 0.027 |
  | novel, same | 0.064 / 0.113 |
  | novel, other | 0.43 / 0.33 (1-2 products for 1k owners) |

  The novel-other cell is 4-5% of a real novel nest and about 1% of a simulated one. The table holds
  other-formula products only where the owner's formula has fewer than 32.
- **Runs.** v9_a (regime weights) against v9_c (v9's weights, 28.9k effective owners) asks whether the
  regime match is worth a third of the owners; v9_b keeps v7's data with v9's head.
- **Red team of v3.** Owners were drawn without replacement, so the regime weights' ~10k owners ran out and
  the rest of an epoch came from owners weighted near zero: now drawn with replacement (a repeat is a new
  list). Nest sizes and per-list makeup were not matched, only pooled shares.
- **v4 (v9_d's), templates.** Each simulated owner takes a real list of its kind of truth and regime cell
  as its template: that list's nest sizes and its (nest, formula, similarity bin) counts are the quotas. The
  novel nest draws from the generated table extended with a far sample (`casmi.data.generated --far 128`:
  128 of the formula's other products per regenerated NP owner, 1.15M rows behind the base's 3.5M, which
  the table's readers range as before). TV per list (not pooled), known / novel truth:

  | nest, formula | v4 | share >= 0.5, simulated / real |
  |---|---|---|
  | known, same | 0.073 / 0.149 | 0.24 / 0.29, 0.22 / 0.33 |
  | known, other | 0.021 / 0.025 | ~0 |
  | novel, same | 0.219 / 0.221 | 0.30 / 0.48, 0.30 / 0.43 |
  | novel, other | 0.273 / 0.196 | ~0 |

  Templates fill 84% (other-formula novel groups 4-8%: few such products exist). Nest size quartiles are
  close to real except the known nest for a known truth (median 41 against 70); log(novel / known)
  quartiles [-0.71, 0.39, 1.5] against [-0.99, 0.01, 1.25]. The remaining gap: too few close novel
  products. Log `data/tmp/v9/realism4.log`; run v9_d (12077) queued after it.
- **v9_a restart.** Its first attempt OOMed at step 1,590 (a game held 2.7 GiB of the GPU). The retry
  refused to resume, since the far table changed the batch shapes (3,635 against 3,636 chunks), and is
  requeued fresh (12078); the old checkpoint is in `runs/critic/v9_a_oom1590`.
- **Both OOMed at the step-2,000 evaluation** (v9_d 12077, v9_a 12078), the first to rank by the likelihood
  view too: the trainer holds 23.5 GiB (a 20 GiB graph pool) and the desktop 4.8 GiB of the 32, and the
  evaluation's eager first call held the critic's encoding of the whole batch (`EvalPass.enc`) while the
  likelihood view ran over that same batch (3,635 chunks, against training's 692 for it). `OnePass` now
  reduces the likelihood view to its row before encoding: the two never coexist, and the scores are the
  same. Not enough: resumed (12102), v9_d OOMed again at step 2,000, in the encoding. The cause is the
  pass's first call, which is eager (compilations, and a whole batch's working set outside any graph's
  pool): taken beside the step's graph it needs ~4 GiB that is not there. LITE passes took theirs at step 0,
  before the step's graph; the likelihood pass first runs at step 2,000, and after a resume every pass does.
  Now every evaluation pass takes its eager call on one pool batch before training starts, and evaluations
  only capture into the step's pool (which LITE did at steps 500-1,500 without trouble). Requeued: v9_d
  12110, v9_a 12111, from steps 1,765 and 1,730. A stale test (`list_posterior` without the counts v9's head
  needs) is fixed; critic suites 104 passed.

