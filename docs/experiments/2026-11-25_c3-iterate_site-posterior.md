---
date: 2026-11-25
line: c3-iterate
arm: site-posterior
status: completed
result: "K16 one-port menu contains 4/204 z_np and 0/534 z_other outside-direct truths. Atom and shuffled masks both reach the same 3/204 at K25."
topics: generation, editsearch-guided, c3-absent-truth, shortcut-leakage
code: scripts/editsearch/c3_site_benchmark.py, src/casmi/absent/shift_seed.py
scratch: data/tmp/c3_site_20261125
---

## 2026-11-25 · Predict edit anchors from exclusive shifted ions

The [old shift-motif test](2026-11-25_c3-iterate_shift-motif-site.md) used a top-four donor roster and a route-specific mask score. It found one truth also recovered by the shuffle. The [five-formula blind beam](2026-11-25_c3-iterate_formula-c3-reach.md) found zero exact keys outside its direct catalogue lanes. The [fitted posterior](2026-11-25_c3-iterate_formula-posterior.md) now supplies blind formula candidates. Test a separate atom-level distribution on more measured donor slots. [ModiFinder study](https://doi.org/10.1021/jasms.4c00061)

Use the existing 738 clean-z physical query roster, the signed top-five fitted formulas, and the original 16 analog slots per scanful query, subject to the current full key, series and acquisition-copy exclusion. Keep the earlier donor order. Require compatible physical carrier, nonzero exact precursor formula delta corroborated by the observed masses, and unique direct or shifted fragment-peak evidence. Within a donor, combine assigned fragment masks to estimate each atom's probability of belonging to an exclusive shifted ion and of being absent from a direct ion. Marginalize ambiguous masks and include a background/noise term. Balance the two channels and weight paired intensities. Give missing annotations no signed vote. Test the same geometry with fragment-mask association shuffled inside each physical pair.

Use the one-port grammar over substitutions, bridge deletions and rooted motif exchanges with donor-derived and existing fixed motifs. Apply exact formula verification. Cap sketching before assembly using chemistry geometry independent of site evidence. Compare the same menu by formula/donor prior, existing route score, atom posterior and mask shuffle. Also compare fixed two-anchor admission per donor/formula under prior, atom and shuffle where supported. Seal candidates and rank tapes first. Late read exact Reach@25, capped-menu availability, exact outside variant/MSG support and the best witnessed anchor rank. An exact topology witness requiring two separate edit sites may fall outside this grammar. A null mass delta also cannot identify shifted peaks by the precursor change alone.

Predict 0–5 new outside-direct truths across both panels and a positive atom-vs-shuffle retention on the feasible anchor subset. Require at least five new outside-direct keys as a production gate before verifier scoring. Keep unknown and unsupported bags in the denominator. No GPU in this prototype.

Minimum work is the signed 11,792 donor-slot projection, bounded graph and peak cache reads, and exact comparisons for feasible formula/donor combinations. Forecast 90–450 CPU-s, floor 35 CPU-s, and <2.25 GiB anonymous, with one CPU, 3 GiB and zero VRAM through cpujob. Bound each opportunity by at most 384 chemistry sketches per query and the entire proposal attempt at fifteen minutes.

## 2026-11-25 · Exact support of the historical beam

Join prior exact one- and two-edit certificates to the current guarded founder's qid, exact metric key and specific drawing. Replay `_slates` runtime order and the signed founder cap per truth formula. Count outside the union of MassSpecGym and drawing-variant lanes, which already contain 23 z_np and three z_other exact truths. This is a late structural diagnosis, and no certificate is available to proposal inference. The [signed audit](../../data/tmp/c3_site_20261125/support/audit.json) took 4.74 CPU-s and .89 GiB peak RSS.

| Outside-direct audited support | z_np | z_other |
| --- | ---: | ---: |
| Exact witness among all projected guarded founders | 8 | 6 |
| Exact witness at one edit | 3 | 0 |
| Exact witness from spectral founders | 5 | 6 |
| Spectral exact witness with nonzero formula delta | 3 | 4 |
| Exact witness with the correct formula among guard K1 plans and its admitted founder prefix | 7 | 4 |
| Exact witness with the correct formula among old reserved K5 plans | 8 | 5 |
| Same old K5 with its witnessed founder in the actual admitted prefix | 7 | 4 |
| Same old K5 with admitted spectral witness and nonzero formula delta | 2 | 2 |

The earlier intermediate 5/2 estimate used parquet storage order. The corrected 7/4 uses actual proposal admission. Five and two of the all-founder witnesses have zero formula delta and cannot yield a unique precursor-shift alignment. An edit certificate counts graph support and can include a topology change outside the evaluated nomination grammar. These counts apply to founder pairs with archived distance certificates. Reach from unmeasured founders remains open.

Job 26221 ran the six-arm experiment with fixed-menu and top-two anchor comparisons for prior, atom and mask shuffle. The legacy route scalar appears only in the linked historical comparison. The spectral admission uses the project-registered held-series release veto in addition to the exact-key and scan-copy guards. The additional global Morgan-radius ablation remains unmeasured.

## 2026-11-25 · Sealed held read

CPU job 26221 retained 11,211 of 11,792 original measured donor slots after the guards, without backfill. Both direct and shifted channels appear in 144/204 z_np and 338/534 z_other bags. The one-port grammar finds 320 and 755 feasible donor/formula pairs across 79 and 213 bags. At least one fragment annotation in each channel survives on 43 and 114 bags. Scores vary across anchor sites on 36 and 76. The proposal assembles 3,239 and 3,098 exact routes. No query reaches the 384-route cap. The proposal scope used 73.98 CPU-s and 1.02 GiB anonymous. The queued wrapper used 92.14 CPU-s and 224.94 wall-s with zero VRAM. The input-array digest accounted for much of the file cache charge.

| Ranker and proposal mode | z_np exact K25 | z_other exact K25 | z_np standalone MRR@25 | Replay assembly routes |
| --- | ---: | ---: | ---: | ---: |
| Formula and donor prior, full menu | 2 | 0 | .00221 | 6,337 |
| Atom evidence, full menu | 3 | 0 | .00531 | 6,337 |
| Mask shuffle, full menu | 3 | 0 | .00392 | 6,337 |
| Formula and donor prior, two anchors | 3 | 0 | .00282 | 2,376 |
| Atom evidence, two anchors | 3 | 0 | .00531 | 2,357 |
| Mask shuffle, two anchors | 3 | 0 | .00403 | 2,387 |

The untruncated exact menu contains four z_np truths and zero z_other truths. All four are outside both direct catalogue and historical fit-only rooted exchange. The K25 atom and shuffle arms recover the same three truths. The biggest within-query difference is true rank 3 versus 20 for fixed-menu atom/shuffle, with rank 8 under two-anchor prior. Only three exact-witness queries have annotated multi-anchor support. Every ranker places a correct anchor first on all three. The fourth attainable candidate remains outside the K25 structure budget under every arm. Top-two pruning would save 63% of route assemblies on replay with almost the same reduction under all three scores. The timed job assembled the common full menu. The three new NP keys raise the existing full direct-support union from 23 to 26 and the other union stays at three. This union measures exact support over separate slates, with no shared K25 reservation or verifier rerank.

The test misses the five-key promotion gate and produces no demonstrated site-selection advantage over the shuffle. Exact witnesses are rare before scoring. The one-port menu is a restricted graph hypothesis and excludes two-site and mass-neutral edits. A learned edit-site head trained on edited library pairs remains untested.

The signed proposal and held read are `data/tmp/c3_site_20261125/slate/proposals.json` and `read/read.json`, with exact per-query ranks under `read/per_query.parquet`.
