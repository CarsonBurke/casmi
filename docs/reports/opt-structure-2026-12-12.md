# What a candidate still needs to tell the spectrum reader

**Keep Structure for the controlled comparison. Replace the point at which it forgets molecular sites.** I found no exact 9,216-bit ambiguity affecting the 17,592 catalogue answers in TRAIN. Yet on 845 historical menus even a judge that knows the answer and can set a different nonnegative balance of the two final components on every query reaches only .27346 RR@25. An earlier spectrum model reaches .30363 using just 2,048 bits. That makes a more informative interaction between the spectrum and the structure a higher priority than adding coordinates or tuning the final temperatures.

[Experiment, predictions, methods and costs](../experiments/2026-12-12_discovery_structure-envelope.md) · [Representation and envelope code](../../scripts/discovery/structure_envelope.py) · [Blocker attribution](../../scripts/discovery/structure_blockers.py) · [Proposed model](../ideas/rooted-ion-credit.md)

## What actually reaches the score

The single [Structure architecture](../../src/casmi/inverse/capacity.py) consumes four binary channels. The [molecular cache](../../src/casmi/inverse/fingerprint.py) contains counts for the last three. The [training projection](../../scripts/discovery/refit_structure_build.py#L98-L107) checks positivity and then keeps only presence. A repeated substructure can alter other graph features, but this projection exposes neither how many times each feature fired nor which atoms or bonds caused it.

For a spectrum state h and bit vector b, the [scoring paths](../../src/casmi/inverse/refit.py#L83-L97) give

`40 × cosine(Lh, b) + 24 × cosine(Qh + q, structure(b))`.

The [actual candidate path](../../src/casmi/inverse/isomer.py#L57-L72) uses a 9,216 → 1,024 affine map, LayerNorm, an additive nonlinear residual, LayerNorm and unit length. The fingerprint predictor adds FIT log prior for BCE but leaves that prior out of the cosine term. In consequence, two alternatives sharing an active bit can receive different contributions from that bit when their total active counts differ. A learned residual can compensate for this. [38072](../experiments/2026-12-11_discovery_isomer-mechanism.md) found little effect from cancelling the shared explicit contribution on an earlier close-pair test.

I read the authenticated 38350 Structure matrices and recomputed .286775 linear alignment between the two paths, reproducing [the capacity audit](../experiments/2026-12-12_discovery_capacity.md). Each column below is a different share. Weight norms are measured before normalization and the residual.

| Channel | Active answer positions | Squared norms in molecular stem | Squared norms in ion readout |
|---|---:|---:|---:|
| Morgan radius 2 | 16.30% | 21.47% | 24.51% |
| Morgan radius 3 | 22.00% | 48.42% | 45.70% |
| Atom pairs | 50.53% | 18.84% | 19.05% |
| Torsions | 11.17% | 11.27% | 10.75% |

Atom pairs occupy half of the explicit active coordinates. My prior that they would carry over 30% of molecular stem squared weight was wrong. Radius 3 carries almost half, partly because 4,096 of the 9,216 coordinates belong to it. These are neither causal attribution nor evidence that deleting a channel will help. The earlier linear approximation leaves only .60% of learned squared singular energy beyond 256 dimensions. The actual 1,024-wide model still gained .01529 [.00983,.02076] over the 256-wide candidate tower in [38364](../experiments/2026-12-12_discovery_adaptive-grade.md), principally against less similar competitors. Static matrix energy cannot establish the optimum dimension.

## Can a perfect downstream model identify the answer?

There are three distinct questions.

**Was the answer discarded?** The supplied-formula panel gives 88,171,434 comparisons, 17,592 reached owners out of 18,038, 446 misses. A perfect ordering of that catalogue tops out at .97527. The formula itself is given, so this says nothing about formula recovery.

**Do two different keys have to tie?** In 38456 I reused every Morgan-2 neighbor with similarity one from the signed ≥.65 ledger and checked the remaining channels. Any identical packed vector must be in that set. There are 23 competing keys for 22 owners equal in Morgan-2, an average tie debit of .000313 to the ideal M2-only score. Radius 3 resolves every one of those collisions. This is a census of rivals to the covered answers, with one representative per metric identity. There could still be collisions among unrelated negatives or outside this population. Distinct binary vectors would allow an oracle that knows the target bits to win by cosine alone. They need not be easy for a spectrum encoder to predict.

**Does the learned score carry the distinction?** Of 9,363 covered queries with a different first item, 9,362 had a strict superior. The median wrong winner differs from the answer by 250 active-bit flips, with 10th and 90th percentiles 102 and 404. A total of 8,503 differ by at least 100. Bit equality explains none of those strict losses. Conversely, 949 alternative drawings of the same correct metric key differ in radius 3 from their reference literals. RR is .48408 there versus .59684 for 16,320 bit-identical literals. Even making all 949 first could add at most .02714 overall. This bound includes all other reasons they lost, and the subset is chemically selected. The [323 torsion disagreements on identical graphs](../experiments/2026-12-11_discovery_refit-torsion.md) remain a genuine invariance bug in the original projection. Removing every loss on those rows could add at most .00639. An invariant re-encoding would need to be used for fitting, search and serving together.

### Two actual failures

TRAIN owner 44911 has the following correct catalogue drawing and Morgan-2 alias.

```
COC1=C(C=C(C=C1)C(=O)N2CCCCC2)S(=O)(=O)N3CCCC3
COC1=C(C=C(C=C1)C(=O)N2CCCC2)S(=O)(=O)N3CCCCC3
```

The six- and five-membered nitrogen rings exchange their carbonyl and sulfonyl attachment contexts. The difference counts are 0 / 4 / 5 / 0 across the four channels. The correct drawing has 167 strict superiors, so solving just the alias cannot recover it. This is a concrete reason to keep the ring associated with its attachment and the measured loss supporting that attachment.

Owner 71489 is the median by Hamming distance among the wrong firsts. Correct drawing followed by actual winner.

```
CCC1=CC(=O)NC(=N1)CN2C[C@@H](C[C@@H]2C3=CC(=CC=C3)OC)O
CCC1=NN(C=C1C(=O)N2CC(CC2C3=CC(=CC=C3)OC)O)C
```

The winner relocates the carbonyl next to the saturated ring nitrogen. The four difference counts are 37 / 64 / 116 / 33. Only that winner outranks the correct structure. Here an informative observation about the linkage could recover half a point for this owner. No assertion is made that such an ion was observed.

## Local optimization of the actual two response channels

On the separate 845 exposed historical lists the model faces 34,615 retained keys with 792 answers. Every nonnegative pair of weights is equivalent for ranking to a point on the unit line between explicit and learned scores, apart from both weights being zero. The answer crosses each rival at most once. I swept all 9,859 crossing locations and adjoining intervals using exact rational comparisons of the FP32 terms, preserving the historical lexical tie convention. The native weighted sum reproduces .182112. This uses .85 × 607 member mean plus .15 × 238 masked mean. All misses remain zero.

| Scoring rule | Mixed RR@25 | Attainable firsts |
|---|---:|---:|
| Structure learned term only | .16755 | 58 |
| Structure explicit cosine only | .17979 | 69 |
| Structure as trained | .18211 | 72 |
| Best global ratio, answer-assisted | .19158 | — |
| Best independent ratio per query, answer-assisted | .27346 | 131 |
| Best independent ratio with raw active evidence replacing normalized cosine | .26723 | 128 |
| Archived v4 active Morgan-2 alone | .30363 | 155 |

Even oracle global calibration has only .00947 here. In 638 cases at least one rival wins both components. In 23 more, different rivals require incompatible coefficients. The [38474 attribution](../experiments/2026-12-12_discovery_structure-envelope.md) found 5,540 strict blockers. The earlier Morgan-2 evidence beats 3,394 and puts 110 of those 638 answers first. Structure's own prior-restored M2 scores put just 17 first. The 638 contribute +.14871 [.11976,.17767] of the earlier model's +.12151 overall advantage. Selection on native errors favors alternatives within that subgroup. The earlier score also loses 48 of 72 native firsts. These facts establish an existence result for better evidence on this support. They do not justify transferring historical weights or an ensemble.

A frozen precursor model's sensitivity to mass precision did not establish that a sharper histogram or extra bit supervision was sufficient. [38468](../experiments/2026-12-12_discovery_mass-grade.md) measured .56860, .56066 and .55860 respectively for mass, anchor and joint versus .57697, and [38459](../experiments/2026-12-12_discovery_mass-live.md) found no resolved change on these 845 menus.

## The design I would test

The ideal target is the posterior over answer keys given all scans. Preserve a conditional distribution over plausible molecular drawings per key. Learn one energy over an atom-indexed graph, partial or complete. Make the cheap retrieval vector a projection of that representation. Keep the current index until that projection independently preserves support.

1. **Keep structural sites addressable.** Cache an atom and bond graph with rooted neighborhoods and their multiplicities. Tie equivalent sites by graph symmetry while retaining their multiplicity. Keep atom-set incidence for proposed fragments and their complements. Score each unique physical event once even when several search paths propose it. Pool aliases by a normalized distribution over physical draws per metric key so repeating a database record has no effect.
2. **Allocate evidence before pooling.** A scan contains exact m/z, corresponding neutral loss, abundance and acquisition context on the same row. Let each measured peak attend to candidate atom sets and a background option. Normalize competition among explanations for one ion. A fragmented graph can support multiple peaks, but one measured peak cannot become independent evidence every time the same fragment recurs. Use residual mass error and charge as observations, retaining uncertainty about adduct and calibration.
3. **Check relations at the same sites.** Carry atom–atom, peak–atom and within-scan peak–peak states. Let two peaks update a site relation only through consistent shared atoms, complementary sets or explicitly modeled rearrangements. Update the next partial-graph proposal using the same site posterior. Search then asks which attachment changes the likelihood of the remaining ions. [GLACIER](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/glacier/joint_model.py#L315-L335) retains atom incidence through slot decoding, [ICEBERG](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/iceberg/inten_model.py#L593-L677) retains fragment and complement features before pooling by mass, and [Protenix](https://github.com/bytedance/Protenix/blob/85767b811c40ed46e73a9b39519cf6bfca8701ba/protenix/model/modules/pairformer.py#L161-L222) updates pair state via shared third positions before using that state in token attention. The proposed ion-to-site coupling is specific to this task.
4. **Supervise the full competition.** Preserve broad rotating competitors. Include current-model false winners from both catalogue and generated proposals, with source sampling probabilities accounted for. Optimize the independent per-query key posterior, including an outside-support event trained from withheld keys. A reciprocal assignment can be correct while both queries prefer the same answer, as [38420](../experiments/2026-12-12_discovery_join-grade.md) demonstrated. A graph lookup can be correct while its writing policy worsens the score, as [38424](../experiments/2026-12-12_discovery_join-decisions.md) demonstrated.

**Decisive experiment and forecasts.** Start with the independently held family split and the same full 24-pass rotating schedule. First test one encoder that keeps continuous ion tuples up to interaction with the same bit targets. Keep architecture and training budget fixed between a site model and a control that permutes atom incidence within each candidate while preserving fragment features, counts and ion masses. Compare a third treatment where only scan membership is scrambled. At every stage score the entire query, including all answers dropped by the retrieval projection. Use the training complement's own selected wrong structures. No list or hard-negative selection uses the grading labels.

I predict .215 mixed RR for the continuous tuple model on the exposed 845 and .235 for intact site binding. For a paired full-catalogue test I predict intact − shuffled site assignment of +.008 RR, roughly equivalent to a net 289 second-to-first rescues among 18,038. That forecast assumes roughly 3% of the 9,363 wrong-first cases have decisive site evidence beyond the pooled control and that other ranks roughly balance. It is a hypothesis about the available signal. The earliest informative rejection is intact and shuffled tying on independent full-list RR while both beat the original. That would favor scan preservation over the proposed site interactions. Require a separate live-search comparison under each model's own selections. In particular, record all newly lost and newly reached answers and the unadjusted indexed score. The prior .029 improvement in apparent displacement hid a weaker catalogue control. No leaderboard extrapolation is warranted.
