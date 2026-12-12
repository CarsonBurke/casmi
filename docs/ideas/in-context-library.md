---
idea: in-context-library
title: In-context library
status: open
since: 2026-11-09
pitch: the k nearest library spectra and their structures as context: analog reasoning inside one forward pass
topics: analogs, architecture
---

# In-context library

## Claim

**In-context library**. Give the model the k most similar library spectra with their structures as
context: "this spectrum belonged to that structure; yours differs in these peaks". Analog reasoning in
one forward pass instead of a separate analog feature.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts

### 2026-11-12: notepad status tag (migrated)

The notepad marked it `[building: design Revision 5, both memories inside attention]`. No result was recorded.

Failure locus: pending


### 2026-11-30: `specuni` `incontext-v1` (peak-level `LibraryAnalogFusion` + Rank-4 co-variation inside `SpecUni.run_head2_cross`, 12k Stage-2a on V4-clean `fit-r4`)

Wired `LibraryAnalogFusion(d_model=256, width=32, separate_alignments=True)` + Rank-4 co-variation pair bias right before `cross_layers[0]` in `SpecUni` (`4L/3L d=256`, `p=0.45` bag-level conditioning dropout, strict `same_metric_key` masking, 50/50 permuted-spectrum donor pairing in SwapGuard pass). Passed official NP500-k64 SwapGuard (`.63023/.09757/rho=.13109`) with zero RAG-vs-NoRAG SwapGuard leak (`+0.00055` perm, `0.00000` rho on NP500-k128) and gave positive RAG-minus-NoRAG lift on `W1 strict` (`+0.00464`, `.33832 -> .34296`) and `W1 EnvNP` (`+0.00791`, `.24949 -> .25740`), but trailed `SpecUni v3` frozen-trunk `LibraryDonorReadout` heavily on all panels (`W1 strict .34296` vs `.48147`, `W1 disj .33621` vs `.43333`, `H1 .22680` vs `.31791`, `NP500 .62976` vs `.65225`). Record: `docs/experiments/2026-11-30_specuni_incontext-v1.md`.

Failure locus: training-signal, implementation (feeding bag-i `pair` Tanimoto into SwapGuard perm bags during from-scratch Stage-2a caused bimodal `r_cross` collapse on 90% of candidates; peak-only `LibraryAnalogFusion` uses candidate-blind values over `R_peak=4` without `tanimoto*mcos`/mass-shift/`ctx_gap` values)

### 2026-12-12: Family-routed acquisition memory

[Measured-neighbor assay](../experiments/2026-12-12_discovery_analog-memory.md) uses the same query-selected donor set for every candidate and a single allocation across conserved and shifted ions. The goal is to distinguish which part of an analog can transfer to a proposed graph. Exact-key retrieval is evaluated separately on cross-source measurements.

Failure locus: pending

### 2026-12-12: Family-routed measured support

[38841](../experiments/2026-12-12_discovery_analog-memory.md) on 18,038 supplied-composition TRAIN decisions including all misses, with 70,902 authenticated FIT donors. Drawing vote .441477 RR@25 versus displaced .034489. The primary two-channel count adjustment of Structure reached .610969 from .576972 (+.033997 simultaneous family [.029884,.038110]), and the side-inventory adjustment .616100. On raw inputs only the transport experiment can establish applicability. Exact labelled port transfer is strongest standalone after localization but conditional effects favor the weaker inventory constraint. Simple shared paired-peak power carries most of the effect.

Failure locus: comparison, inputs. Family withholding makes every exact bit match a rival. Strong analog coincidence can unfairly penalize an exact reference in this role. The conditional effects may be explained chiefly by candidate-only measured bridge agreement. The weaker aggregate evidence of atom identity omits rearrangements, multicut products and the 96-peak truncation.

### 2026-12-12: Distinguish candidate support from genuinely transferred evidence

[Anchor controls](../experiments/2026-12-12_discovery_analog-anchors.md) separate candidate-side incidence from conditioning on a matched spectrum and its exact donor chemistry. [Raw exposure](../experiments/2026-12-12_discovery_analog-raw.md) checks role integrity in the presence of multiple candidate compositions, reprocessed observations and carrier ambiguity.

Failure locus: pending

### 2026-12-12: Train reference-supported fragment odds with the physical model

[Context reader](../experiments/2026-12-12_discovery_context-reader.md) tests measured conserved regions of a known neighbor in competition with a directed cleavage likelihood, and with the surrounding rooted chemistry visible to each endpoint.

Failure locus: pending

### 2026-12-12: Coupled conditional reader results

[38973](../experiments/2026-12-12_discovery_context-reader.md) monotone donor support trained alongside physical events adds .00513 [.00311,.00716] on supplied formula. The much larger .0391 inventory read on Structure does not carry over intact. Both factors can recognize the same measured cleavage.

Failure locus: none for a conditional increment. Generalization to raw menus and library sources remains open.

### 2026-12-12: Measured reference access before pruning

[39009](../experiments/2026-12-12_discovery_raw-references.md) authenticates scan-level evidence under whole-source, measured copy and identity exclusions. The strongest ≥.70 edge was correct for 66/78 open alternate winners and 16/107 masked-history winners. Eighteen and five true winners respectively were already missing from the first 128 positions.

Failure locus: comparison, inputs. Correct edges can be outside the shortlist and raw match strength confounds support with spectral similarity. Reference edges are accessible before the truncation, although the prior chance of an actual answer match varies substantially across populations.

### 2026-12-12: Local residual after accounting for candidate fragmentation

[39074](../experiments/2026-12-12_discovery_analog-anchors.md) isolates a .006202 [.004121,.008284] supplied-formula 18,038 RR increment from adding localized donor support to reliable candidate support. Unconditional inventory .616100 and candidate power .616415 are tied. On the stronger .745698 posterior, localized support retains a positive conditional log-likelihood derivative.

Failure locus: comparison, inputs. The conditional residual may reflect structural similarity and global match quality in addition to transferred atom identity. The assay cannot distinguish their contributions.

### 2026-12-12: Transfer to generative decisions

[Site transport](../experiments/2026-12-12_discovery_analog-sites.md) preserves orientation uncertainty on a shared correspondence. May the same evidence identify where to alter a measured donor, then verify the proposed grouping against signed candidate graphs?

Failure locus: pending

### 2026-12-12: Reference identity likelihood with an outside state

[39141](../experiments/2026-12-12_discovery_reference-odds.md) puts a source-held physical measurement likelihood upstream of the admission cut. Exposed alternate raw RR rose .54868 → .57145, of which .00457 requires pre-cut access. Among 92 admitted independent exact measurements RR rose .571 → .942. Historical C1 rose .256 while C2 lost .017. With all exact identities denied, a same-query FIT control lost .00589.

Failure locus: negatives. Similar independent spectra of different identities are common in the historical C2 population. Natural unmatched FIT and masked answers leave the outside state overconfident on that exposure. The conditioned result leaves hidden availability unresolved.

### 2026-12-12: Indexed mass displacements from a measured donor

[39169](../experiments/2026-12-12_discovery_analog-sites.md) used the top eight measured donors per query to supply a declared-channel, orientation-constrained formula change for 161/845 and 358/1,438 raw queries. Only one such opportunity was missing from the represented formula branches.

Failure locus: inputs, comparison. Topological feasibility and whether the correct molecule is among these combinations remain unresolved. Eight matched spectra supply a small slice of all possible edit parents.

### 2026-12-12: Destination of a measured displacement

[Placement](../experiments/2026-12-12_discovery_analog-placement.md) holds donor and elemental change fixed, then tests whether a shift-resolved ion pair identifies where the change lies among all legal positions.

Failure locus: pending

### 2026-12-12: Conditional edit evidence after family segregation

[39244](../experiments/2026-12-12_discovery_analog-placement.md) found .76646 [+.19895,+.33396 over ties] pair accuracy on 34 competitive literal edits, versus .43245 forcing all assignments direct. Only 35/18,038 answers were generated under the transitive scaffold and skeleton exclusions.

Failure locus: inputs, comparison. Genuine donor contact is rare under this split. Supplied formula and a witnessed parent are strong conditions. Eight comparisons among actual menu survivors are insufficient to claim a ranking gain.

### 2026-12-12: Admitted measured keys with explicit ambiguity under the production physical law

[39273](../experiments/2026-12-12_discovery_reference-null.md) scores every extra reference with the deployed product and environmental event terms. On the same 1,438 alternate observations, .696445 → .707428, simultaneous gain interval [.00286,.01910]. On the matched zero-support control, loss shrinks to .00071. Added same-source negatives reduce false accepts on historical 62 → 29, and reduce correct alternate accepts 65 → 51. Gains on 738 tims observations average only .00061 under a policy that leaves seven true independent references.

Failure locus: negatives. The prevalence and similarity of nonidentical close isomers differ across candidate inventories. The conditional support law still assigns false access on masked C2. The availability of independent measurements and the chosen library policy remain confounded in these diagnostics.

### 2026-12-12: Unmeasured parent by physical counterfactual

[Counterfactual placement](../experiments/2026-12-12_discovery_analog-counterfactual.md) asks which unmeasured catalogue fragments would preserve their ion mass, and which would shift, if an edit occurred at a particular atom. State both orientations once per precursor equation and share actual peak assignments across every attachment.

Failure locus: pending

### 2026-12-12: Parent-bridge intervention at all legal placements

[39356 and 39374](../experiments/2026-12-12_discovery_analog-counterfactual.md) expand measurable position support to 30,696 parent equations. The inherited mechanism reproduces seven operations' independently matched child coverage within 3.30e−8. The weaker lower bound misses support on 250/512 sampled ring openings.

Failure locus: inputs. A previously cyclic bond may become an ordinary bridge once an adjacent ring bond disappears. That new event was unavailable in the parent representation.

### 2026-12-12: Recover newly exposed fragment routes

[Child completion](../experiments/2026-12-12_discovery_analog-all-child.md) inherits all valid single-edit placement witnesses and projects only the missing newly exposed cut opportunities into the same carrier-conditional observation model.

Failure locus: pending

### 2026-12-12: Complete the exposure after an edit

[39402](../experiments/2026-12-12_discovery_analog-all-child.md) recovers new coverage on 50.41% of ring openings and 3.84% of attachments. The added support resolves 623 more sets, collapses 18 and leaves the rest equally distinguishable by whether score variation is positive.

Failure locus: comparison, inputs. Fragment availability differs strongly by operation. Whether a newly matched peak resolves the correct edit requires independent measurement.

### 2026-12-12: Do measured fragment witnesses survive final competition?

[Retention](../experiments/2026-12-12_discovery_analog-retention.md) separates missing ion assignments from failure to reward them, and both from the prior difference faced by an off-catalogue proposal.

Failure locus: pending

### 2026-12-12: Conditioning false access on comparable acquisitions

[39422 and 39482](../experiments/2026-12-12_discovery_reference-portable.md) apply strict public masks and control evidence strength by its empirical null tail under similar measured peak counts. On deployed independent K2 controls the 738 tims read lost .00027 RR and 496 historical tims lost zero. Zero guarded posterior values reached .50. Among 423 positive FIT tims probes, guarded acceptance fell 131 → 41.

Failure locus: comparison. The conservative public mask withholds every target in the two exposed controls. No independent positive owner read yet measures the sensitivity cost. The orientation-overlap probe warns it could dominate the precision gain.

### 2026-12-12: Same formula physical arbitration

[39487](../experiments/2026-12-12_discovery_analog-retention.md) observed identical combined assignment flags in 43 of 86 historical same-formula losses, and a mean −6.446 pre-physical logit gap against 76 catalogue winners. The held gradient still favors K1 assignment power on all 94 retained.

Failure locus: inputs, comparison. Peak presence alone cannot distinguish identical assignment sets. The pre-physical gap also includes the structural model's conditional odds, so it cannot be taken as a library exposure effect.

### 2026-12-12: Does localized spectral evidence transfer to unmeasured edit parents?

[Parent-conditioned evidence](../experiments/2026-12-12_discovery_analog-localization.md) distinguishes edit positioning from selecting a particular parent by comparing signed site responses, reversed assignment, complete child coverage and the Structure model within a fixed proposed parent and displacement.

Failure locus: pending

### 2026-12-12: Identify physical evidence for source-conditioned calibration

[Exchange projection](../experiments/2026-12-12_discovery_analog-exchange.md) freezes raw branches of measured support for the catalogue and both completion paths, with candidate-local H assignment and complementary support surviving removal of another row.

Failure locus: pending

### 2026-12-12: Candidate-local H channels transfer across writer sources

[39576, 39579 and 39582](../experiments/2026-12-12_discovery_analog-exchange.md) froze direct, loss, joint and orientation-marked support, removing the slate-dependent column. Stronger absolute direct power among all active generated candidates persists in both panels.

Failure locus: comparison. Any estimated source preference must separate this baseline asymmetry from evidence for an individual structure.

### 2026-12-12: Separate the cost of source, formula and conditional ambiguity

[Source factorization](../experiments/2026-12-12_discovery_analog-hurdle.md) measures which conditional event suppresses correct writer winners, and tests whether physical evidence discriminates them from retained catalogue winners.

Failure locus: pending

### 2026-12-12: Measured source gap dominates 41 exchange winners

[39620](../experiments/2026-12-12_discovery_analog-hurdle.md) measured −4.107 pre-physical source logits against 41 historical H writer firsts, partly offset by +.412 conditional concentration. Single-H transfers show selective support on the other completion path.

Failure locus: inputs, comparison. Spectral assignment strata that distinguish completion firsts from strong listed controls lack clear contrast for exchanges. Source-conditioned controls are needed because formula share and concentration move differently by path.

### 2026-12-12: The edit site varies with alternate reachable parents

[39554](../experiments/2026-12-12_discovery_analog-localization.md) controlled the correct parent and exact formula difference. Child ion support favored the truth in .619 of masked NP comparisons with half credit to ties, below .696 for Structure. Reciprocal opportunity lifts conditional RR .545→.737. The strongest explanation is additional independent parent support and few alternatives per parent.

Failure locus: inputs, comparison. K1 evidence tied 48.4% of these comparisons and most fresh natural contacts have no other offer from that parent. Metric rejection changes three masked NP drawing outcomes and must be respected before attributing actual writer RR.

### 2026-12-12: Parent count and sibling ambiguity contribute independently to the score

[39661](../experiments/2026-12-12_discovery_analog-localization.md) reproduced all 2,283 issued endpoints and separated masked NP writer gains +.03672 distinct parents and +.02768 fewer siblings. Natural gains concentrate almost entirely in parent count.

Failure locus: comparison. Distinct structures can share the same local edit path. Apparent support must be separated from density of indistinguishable alternatives.

### 2026-12-12: Independent support as uniqueness among shared sibling products

[Convergence](../experiments/2026-12-12_discovery_analog-convergence.md) certifies all H parent paths and measures how many independent local edits point specifically at a candidate after accounting for alternatives shared by the same donors.

Failure locus: pending

### 2026-12-12: Shared alternatives matter after exact graph verification

[39767](../experiments/2026-12-12_discovery_analog-convergence.md) measured +.501 [.184,.818] effective parent log advantage against the highest-priced wrong H proposal on 24 previously missed, contact-clear masked NP. Of strict listed prospective owners with a competing same-formula H offer, withholding the winner would erase the top alternative's only donor on 435/1,163.

Failure locus: comparison. Convergence separates masked NP, while genuine natural absences have few parents and E180 likelihood slopes are negative. A symmetric global weight loses on the latter problems.

### 2026-12-12: Price missing centers by attributable support beyond shared siblings

[Source odds](../experiments/2026-12-12_discovery_analog-odds.md) integrates an independent parent arrival rate beyond the competing local neighbourhood. The same law evaluates unlisted placements and controls obtained by omitting an indexed node from its support.

Failure locus: pending

### 2026-12-12: Sibling-adjusted excess support rescues some masked edits

[39844](../experiments/2026-12-12_discovery_analog-odds.md) raised the combined historical writer by five masked NP firsts and lost two strict prospective listed firsts. None of 89 naturally unindexed owners gained a first.

Failure locus: comparison, inputs. The geometric and Poisson assumptions give materially different answers. Synthetic hidden truths have stronger local agreement than genuine omissions. Omission training needs to represent these exposure differences.

### 2026-12-12: Compare independent donor evidence across different chemical transitions

[Wide support](../experiments/2026-12-12_discovery_analog-wide.md) decomposes reciprocal sibling multiplicity under each parent pair by edit operation, elemental displacement and natural-product provenance.

Failure locus: pending

### 2026-12-12: Composition changes and the missing-center signal

[39918](../experiments/2026-12-12_discovery_analog-wide.md) found uniquely maximal independent pair support in 57/84 hidden NP, 18/28 strict incremental and 0/9 naturally absent reaches. The active Structure price overrules considerable private agreement for the simulated omissions.

Failure locus: comparison. A simulated catalogue hole is often much denser than a genuine absence. The support statistic needs conditioning on whether any measured catalogue alternative has comparable closure and whether a formula was already present.

### 2026-12-12: Corroboration from disjoint sets of parents

[Quartets](../experiments/2026-12-12_discovery_analog-quartets.md) asks whether agreement from additional independent parent pairs supplies the missing probability of unusual synthetic holes in an otherwise observed composition class.

Failure locus: pending

### 2026-12-12: Strong agreement among edits can overcome a missing-source penalty

[40001](../experiments/2026-12-12_discovery_analog-quartets.md) added six masked NP firsts over preserved physical competition. Removing the listed subtraction added ten with no lost firsts on either exposure. High-support positions are rare for the naturally absent chemistry measured on FIT.

Failure locus: inputs, comparison. Hiding a highly connected catalogue molecule simulates unusually favorable graph agreement. Real undiscovered chemistry can lack every independent four-parent group. The physical source needs evidence for both regimes.

### 2026-12-12: Does visible chemistry have the same dense holes?

[Visible measurement](../experiments/2026-12-12_discovery_analog-visible.md) tests the availability of unlisted corroborating products from public parents on unlabelled competition acquisitions.

Failure locus: pending

### 2026-12-12: One acquired drawing after the different chemical routes agree

[Alias closure](../experiments/2026-12-12_discovery_analog-closure.md) resolves measured completion, exchange and cross-formula outcomes under the same inverse and physical prices, separating the rescue of unseen formulas from denser simulated omissions.

Failure locus: pending

### 2026-12-12: Cross-formula proposals have distinct beneficiaries

[40198](../experiments/2026-12-12_discovery_analog-closure.md) resolves aliases jointly across all three writer routes under one physical score. Four new prospective firsts, entirely among missing molecular formulas away from timsTOF. Ten new historical masked NP firsts require high parent agreement on identities that also occur in earlier hypotheses.

Failure locus: inputs, comparison. Opening new formulas and recognizing highly connected hidden molecules address different populations. Current natural gaps mostly require producing structures and compositions that no public beam reaches.

### 2026-12-12: Measurable agreement on unlabelled spectra

[40222](../experiments/2026-12-12_discovery_analog-visible.md) counts 274 visible high-support edit placements surviving graph and metric checks. Only four owners cross log 2 disjoint evidence close to their best selected precursor branch. The same rule with graph verification alone reaches 74/845 and 44/1438.

Failure locus: comparison. Visible E180 rehearsal composition differs strongly across the exposed groups. No hidden distribution estimate follows from this support measurement.

### 2026-12-12: Same chemistry regardless of where a drawing comes from

[Full geometry](../experiments/2026-12-12_discovery_analog-geometry.md) joins all three local writer menus through the explicit transition and graph mechanism used to recognize catalogue positions. Source probabilities are separately identifiable given the shared reader.

Failure locus: pending

### 2026-12-12: A single probability that the formula's answer is missing

[Shared novelty](../experiments/2026-12-12_discovery_analog-presence.md) allows all chemically plausible proposals to compete for the same missing-identity mass on each observed formula. Parent convergence and physically recognized fragments can alter that mass only through explicit likelihoods.

Failure locus: pending

### 2026-12-12: Common physical representation across writers

[40409](../experiments/2026-12-12_discovery_analog-geometry.md) measured all 857,773 C,H,W physical offers with the same reader interfaces as the catalogue. Of 41,126 shared literals, 17 had a different increment under like. Peak absolute difference .00818 can change close decisions.

Failure locus: implementation, comparison. Independently packed menus preserve chemistry and scan evidence, with sparse numerical differences that need a direct deployment ranking check.

### 2026-12-12: Recognition within a measured formula differs from recognizing absence

[40559](../experiments/2026-12-12_discovery_analog-presence.md) gives shared − catalogue +.02983 historical and +.00294 prospective for geometry. Free C/H/W on like reaches .550885 historical but .741295 prospective, below the preserved disjoint .744329. Letting graph corroboration and a single physical reader jointly overturn catalogue support succeeds on dense hidden NP. Existing W reaches additional real omissions mostly outside the catalogue formula set.

Failure locus: inputs, comparison. A held natural omission is less likely than a masked NP to have a strongly converging parent neighborhood. Pooling source evidence conditional on a formula alone does not restore those lost paths.

### 2026-12-12: Independent chemical explanations can earn different physical evidence

[Path marginalization](../experiments/2026-12-12_discovery_analog-writer.md) distinguishes the ubiquitous opportunity to reconstruct a close neighbor from evidence of independent parent agreement. One physical model updates both pathway terms, with a shared conditional source normalization only on the former. Preserve true charged-spelling competition up to the final metric-key price.

Failure locus: pending

### 2026-12-12: A new formula and independently witnessed chemistry warrant opening an answer

[40603](../experiments/2026-12-12_discovery_analog-writer.md) improves like .548961→.551950 and .744139→.745407 when W is accepted only for an unrepresented measured formula or disjoint chemical corroboration. The filter gives up 15 historical reaches while retaining every first and improving paid answers. Combining three routes is unnecessary for this measured intervention.

Failure locus: inputs, comparison. This recognition improvement remains conditioned on 40205, active K128 and the permitted catalogue. A genuine chemical target with weak parent coverage needs retrieval beyond that neighborhood.

### 2026-12-12: Condition physical evidence on the retrieval energy of a novel structure

[Calibrated reader](../experiments/2026-12-12_discovery_analog-scalar.md) asks whether one correction for correlated inverse evidence can remain valid when no catalogue key exists. [Portable writer](../experiments/2026-12-12_discovery_analog-portable.md) recovers current raw proposals and exact graph-level identity within the same inference package.

Failure locus: pending

### 2026-12-12: A newly drawn structure can survive the calibrated competition

[40684](../experiments/2026-12-12_discovery_analog-scalar.md) gives simultaneous lifts on both exposed original products cohorts, +.03207 historical and +.00667 prospective, after accounting for native energy shared by catalogue and generated proposals. All 27 historical firsts gained at zero first losses.

Failure locus: inputs, comparison. Of 89 natural absences, only 25 are represented after filtering. Four out of seven acquired natural firsts lie outside known formulas and outside tims. Fresh proposal generation under the production inverse and genuinely different chemistry still require verification.

### 2026-12-12: Restore measured identities excluded by physical selection

[Reference scalar](../experiments/2026-12-12_discovery_reference-scalar.md) preserves the full calibrated reader price, including generated competition when available, and gives an independently measured identity one opportunity even outside the retained prefix. Measure how the empirical-null correction trades cross-source sensitivity against false insertions.

Failure locus: pending

### 2026-12-12: Evidence after the calibrated 128

[40818](../experiments/2026-12-12_discovery_reference-scalar.md) found +.00477 RR@25 from independent alternate references over the physical reader, just +.00032 from including measured keys discarded before 128. Direct application lost .00528 on historical controls despite improving .09732 among 34 with the correct reference.

Failure locus: inputs, comparison. The number of eligible donors varies strongly by source. Neither evidence against true reference absence nor a conservative cap alone resolves close isomers or characterizes production access.

### 2026-12-12: Production-only measured reference coverage

[40850 and 40865](../experiments/2026-12-12_discovery_reference-production.md) verified 228,764 public keys on a 2.64 GB mount and 22.63 s cold matching on visible inputs. 361 of 400 had at least one veto. Expanding beyond the reader changed thousands of lower ranks without additional firsts.

Failure locus: comparison. This independent production source contains training identities excluded by the development protocol, so no paired offline utility grade belongs to that package.

### 2026-12-12: Portable completion branch

[Portable C](../experiments/2026-12-12_discovery_portable-c.md) reuses the learned branch vocabulary for fresh raw compositions. All 7,852 sampled retained proposals matched the original selector. All 437,373 visible native scores matched under streaming. [Balanced grade](../experiments/2026-12-12_discovery_writer-balanced-grade.md) measures the resulting competition including the donor branch.

Failure locus: none

### 2026-12-12: Reissue both proposal sources under production retrieval

[40894/93](../experiments/2026-12-12_discovery_writer-balanced-grade.md) with 40125 plus D and the 40469 scalar recovered 26 new historical firsts, zero lost, and nine new prospective firsts, two lost. Completion C found all five prospective firsts with known composition, disjoint reconstruction W all four outside the known inventory. W shifted prospective tims RR by −.000012 over C. All 15 firsts among the deliberately masked historical NP came through W.

Failure locus: inputs, comparison. Only 22/89 naturally unlisted owners reached the first 25. The contribution of W under unknown chemistry and acquisition frequencies remains unresolved.

### 2026-12-12: Portable completion and reconstruction

[40760/64](../experiments/2026-12-12_discovery_analog-portable.md) represented 5.455 billion legal actions via shared encodings and sparse active addresses. [40885/88 and 40923](../experiments/2026-12-12_discovery_observed-writer.md) matched 10,000 independent output strings on the visible set after the full measured search and both generators. Thread-dependent arithmetic in the DB entropy changed tiny prior terms and no ranks in a separate replay.

Failure locus: comparison. Visible replay measures portability. No inference about which analogue family occurs in hidden data.

### 2026-12-12: Propagate both amplitude scales into completion

[40957–88](../experiments/2026-12-12_discovery_duplex-completion.md) changed the observations, caps, catalogue evidence and seeds consistently. No direct certificate refusals in 2,520,193 attempts. All 51,200 compact visible proposals match the isolated runtime. Accuracy depends on the joint grade.

Failure locus: pending

### 2026-12-12: Public mounted measurements

[Reference sidecar](../experiments/2026-12-12_discovery_reference-mounted.md) recovers exact public B4 measurements from mounted raw competition train, keeping additional audited public observations directly. The full set of acquired rows of each nominated key determines its copy veto.

Failure locus: pending

### 2026-12-12: Complete proposals on full Duplex transfer

[41021/22](../experiments/2026-12-12_discovery_duplex-regate.md) recovered 30 historical firsts and lost zero, recovered ten prospective firsts and lost two relative to the new catalogue. Compared with balanced full writer and reader, RR@25 moved by +.00014 historical weighted and +.00792 prospective.

Failure locus: comparison. Additional W above C contributes +.01932 on historical but +.00242 on prospective with a simultaneous interval crossing zero. Most prospective transfer over balanced was already present before adding the writers. The live writer uses structural analogs, with no in-context spectral conditioning.

### 2026-12-12: Compact sidecar and scan-copy controls

[41035 and 41051](../experiments/2026-12-12_discovery_reference-mounted.md) reproduced 40865 with an 82.54 MB package and mounted train. Recovered 35,212,154 peaks for 194,652 selected records. All 1,075 admitted known visible scan-copy links vetoed. The remaining 39 owners have no admitted copy link. Every raw .04 access above half occurred alongside a vetoed, separate nomination.

Failure locus: comparison. The visible stand-ins are known copies. A physical-link audit can establish successful exclusion on these 1,075 links. It cannot validate sensitivity when an independent reference is genuinely available or justify using a different spectral neighbor.

### 2026-12-12: v13's precursor-independent reference window

[Reference-v13](../experiments/2026-12-12_discovery_reference-v13.md) measures the value and maximum attainable credit from references at another ion mass of the candidate. Require independent measurements for comparison and retain every exposed owner.

Failure locus: pending

[41096 / 41102](../experiments/2026-12-12_discovery_reference-v13.md) retained exactly 25 historical opportunities and added two to 77 prospective by opening the same-polarity mass window. Broad uniform .04 mass gained .00477 prospective, lost .01298 weighted history. On history 14/97 of the strongest ≥.7 fragment contacts were correct vs 52/60 prospective.

Failure locus: access. A similar fragment spectrum is weak evidence of access when most queries come from absent identities with measured near-isomers. On these roles other precursor masses add little true contact.

### 2026-12-12: Negative measured evidence on v13

[Reference-veto](../experiments/2026-12-12_discovery_reference-veto.md) separates positive and negative evidence against v13 after its own measurement-bearing scores.

Failure locus: pending

[41151](../experiments/2026-12-12_discovery_reference-veto.md) found perfect v13 recall at one for all 25 admissible true contacts on historical 845. Yet 26 leaders with measurements were wrong. Oracle rejection on every measured key gains .00740, negative-only .00037 [−.00039,+.00112]. Direct promotion −.02322 [−.03966,−.00677].

Failure locus: comparison and information. This archive already ranks all available positives first. Weak adduct-matched evidence helps only three owners. Rejecting a difficult false match requires better information than the reused pair-level agreement alone.
