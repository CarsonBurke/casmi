# GLACIER and the value of a distinguishing ion

[Dark model guide](solution-2026-12-11.html#comparison) · [Ranker bottlenecks](rank-bottleneck-2026-12-11.md) · [Proposed experiment](../ideas/fragment-proposal-credit.md)

**GLACIER turns a difficult search over fragments into a small search over the atoms just outside a fragment.** It predicts a spectrum for each supplied structure. The most useful idea for CASMI is to keep the identity of each proposed fragment through prediction. I would also teach the model *which fragments change a decision between real rivals*. In this implementation the final ranking loss cannot directly correct the discrete choice of fragments.

This is a source audit of [the October paper, v2](https://arxiv.org/html/2606.29161v2) and [ms-pred at e2fc3a9](https://github.com/samgoldman97/ms-pred/tree/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6). No external weights, spectra or leaderboard predictions were used. The code describes one revision. It cannot establish exactly which paths produced a paper result or a public notebook score. See the [prior eligibility review](../experiments/2026-11-25_foundations_released-model-provenance.md).

## Follow one candidate through the network

```text
Candidate graph + instrument + adduct + collision energy
                  │
            Graphormer
          ╱            ╲
  shared atom states   200 parallel proposals
          │             each deletes 0–3 boundary atoms
          │                        │ discrete selection
          │             unique connected components
          ╰───────────────┬────────╯
               fragment reads its atoms
               fragments read each other
                          │
               26 ion rows per fragment
                          │
                  predicted spectrum
                          │
       distance to the observed spectrum → candidate rank
```

1. **Condition early.** The [MassSpecGym recipe](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/configs/glacier/joint_train_msg.yaml#L7-L61) specifies protonated ions, Orbitrap and QTOF, five graph layers, width 256 and ten-hop edge features. [Atom inputs](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/glacier/dataset.py#L332-L456) include charge, hydrogen count, ring environment and partial charge. Each atom also gets the adduct, instrument and a sine/cosine encoding of collision energy. A missing energy maps to zeros. Thus two energies can change which fragments are proposed for the same molecule. [Conditioning code](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/glacier/joint_model.py#L256-L312)
2. **Predict the outside boundary.** For each connected fragment suggested by the MAGMa heuristic, label its neighboring atoms outside the fragment. [Learned queries](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/nn_utils/nn_utils.py#L715-L760) attend to atoms and a graph token enriched with the molecular formula. [Each query](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/glacier/joint_model.py#L314-L330) scores atoms by dot product and predicts how many to remove. A constrained soft selection supplies alternatives for counts one, two and three. A count of zero keeps the molecule. Hungarian matching pairs proposals to distinct target boundaries using cross-entropy on both atom choice and count. The code trains matched proposals at all four decoder depths. A MAGMa target is a proposed explanation of a spectrum, with uncertainty about which atoms really produced a peak. [Targets and matching](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/glacier/joint_model.py#L1144-L1267)
3. **Build connected fragments.** Take the most likely count, select that many atoms, delete them, find connected components and deduplicate atom sets. One proposal can give several fragments. Conversely, several proposals can give the same fragment. [Selection](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/glacier/joint_model.py#L1092-L1131) · [Components](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/glacier/joint_model.py#L549-L627)
4. **Estimate intensities.** A fragment starts with the whole molecule's representation, fragment formula, lost formula and a boundary feature derived from the sum of crossing bond orders. Four decoder layers let it attend to its own atoms. Three further encoder layers let fragments interact. A sigmoid predicts intensities for two charge choices times thirteen hydrogen shifts from −6 to +6. The [actual shift mask](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/glacier/joint_model.py#L332-L441) checks hydrogen counts inside and outside, capped at six. The number of broken bonds informs the embedding, without further limiting the shift in this code.

### Exactly what can the proposals represent?

For a connected region S, consider all atoms **outside** S adjacent to it. S can be isolated by deleting at most three atoms exactly when that outside set has size at most three. Every outside neighbor must disappear or it stays joined to S. Removing precisely those neighbors suffices because all internal paths survive. This is a bound for an exhaustive detector. Two hundred learned proposals can miss eligible regions.

Four crossing bonds ending at three outside atoms are possible under this rule. A three-bond enumerator would miss that particular region. A disconnected product still requires another mechanism. A separate implementation detail matters for one-atom products. [The adjacency](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/glacier/dataset.py#L135-L139) starts without self-loops. [Reachability](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/glacier/joint_model.py#L603-L627) never initializes the diagonal, so an isolated surviving atom produces an empty row. The code drops empties and falls back to a whole-molecule mask if nothing survived. Another fragment could still explain the same measured mass.

One additional porting hazard concerns large graphs. [Boundary deduplication](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/glacier/joint_model.py#L1157-L1187) packs masks into signed 64-bit words and recovers them with a positive-value test. The high bit has a negative value. A boundary on atom index 63, 127 or another word end can therefore disappear from the recovered training target. A nonzero check preserves it. The frequency and effect in trained models are unknown.

## Where training credit stops

The [training loop](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/glacier/joint_model.py#L629-L688) scores two sets of fragments in parallel, one suggested by MAGMa and one chosen by the model. Early training uses the teacher's intensity loss plus 0.1 times the boundary loss. The [scheduler](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/glacier/joint_model.py#L799-L806) keeps teacher weight 1 through step 4,999 with this recipe, then multiplies it by .9 every 2,500 steps. Predicted-fragment cosine loss gets the complementary weight.

[The hard choice runs under `no_grad`](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/glacier/joint_model.py#L444-L460). Spectral loss trains the intensity reader and shared graph encoder. The detector's own parameters get direct supervision from boundary matching. If a discriminating fragment was never proposed, the ranking loss has no direct gradient telling the detector which missing atom set would have fixed the decision. The shared atom states can still change future proposals.

[Fine-tuning](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/configs/glacier/joint_contr_finetune_msg.yaml#L33-L76) retains a positive spectrum loss and an auxiliary boundary loss. The [decoy builder](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/glacier/dataset.py#L793-L864) tries ten same-formula PubChem draws and ten mutations when a formula pool exists, otherwise twenty mutations. It removes invalid or repeated structures and the target, then draws up to five remaining structures. Five actual rivals need not have a 50/50 split.

The [loss](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/glacier/joint_model.py#L735-L784) compares each predicted spectrum to the same measurement using normalized Jensen–Shannon divergence. It soft-sorts the candidates by matching each distance to the sorted, gradient-detached list of distances. Sinkhorn normalization estimates the target's weight p in first place. The extra cost is `max(0, −log(p + .4))`. It vanishes at p ≥ .6. This favors winning small contests. The loss alone supplies neither a calibrated full-catalogue posterior nor a missing-structure probability.

**Reproduction trap.** The [paper's Appendix E, equations 17–18](https://arxiv.org/html/2606.29161v2#A5) gives signed differences dᵢ − dⱼ and temperature .5. Taken literally, exponentiating the negative differences gives a row factor times a column factor. With uniform row and column constraints, Sinkhorn then gives a uniform matrix for every input. The [code](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/glacier/joint_model.py#L743-L747) uses absolute differences to sorted distances and the [recipe](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/configs/glacier/joint_contr_finetune_msg.yaml#L56-L69) sets .05. The latter is a meaningful ranking signal.

## Why 26 outputs can describe only 14 masses

For a protonated molecule, let F be the neutral mass of the selected atoms, H the mass of a hydrogen atom, and e the electron mass. The [two mass offsets](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/glacier/dataset.py#L86-L90) use [H − e and −e](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/common/chem_utils.py#L150-L154).

| Channel | Reported mass |
|---|---|
| Proton retained, shift h | F + hH + H − e |
| Charge only, shift h + 1 | F + (h + 1)H − e |

These are identical before rounding. With q consecutive allowed shifts there are 2q outputs but only q + 1 ideal masses per fragment. All thirteen shifts give fourteen masses. This identity holds even before two different fragments collide. It depends on the protonated adduct.

The [paper's Appendix D, equation 16](https://arxiv.org/html/2606.29161v2#A4) adds overlapping intensities. The checked-in [sparse training loss](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/glacier/joint_model.py#L1323-L1353) takes the maximum per bin, so weaker coincident rows get no direct intensity gradient there. The [reference runner](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/run_scripts/glacier/03_run_retrieval.py#L88-L155) keeps the [100 largest ion rows before merging](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/glacier/joint_model.py#L1024-L1056). The benchmark defaults to [addition for predictions](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/retrieval/retrieval_benchmark.py#L189-L195) and [maximum for measured bins](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/common/misc_utils.py#L2319-L2358). It computes cosine or entropy distance per energy, then [weights the result](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/retrieval/retrieval_benchmark.py#L418-L450) four times as much for five or more measured bins as for one through four.

**A ranking reversal with no new information.** Suppose the measured two-bin vector is [.6, 1]. A predicts two explanations .4 and .2 in the first bin. B predicts .5 there. Both predict 1 in the second bin.

| Reduction | A cosine | B cosine | Winner |
|---|---:|---:|---|
| Maximum | .98724 | .99705 | B |
| Sum | 1.00000 | .99705 | A |

Adding is correct only for contributions that genuinely add. A redundant encoding of the same event should not buy extra probability. Preserve the candidate, atom sets, energy and charge hypotheses, normalize over alternative explanations, then allocate peak slots to distinct physical observations. Our [PathIon implementation](../../src/casmi/forward/path_ion.py#L85-L109) already combines paths at a physical ion. The [full PathIon fit](../experiments/2026-11-26_path-ion-full_generative.md) lost on clean W1 pairs, .6056 versus .7022. Merely changing the pooling operator has no demonstrated CASMI gain.

## What this suggests for our ranker

On the [paper's MassSpecGym formula task](https://arxiv.org/html/2606.29161v2#S4.T1), top-1 was 44.35% for ICEBERG 2.0, 48.49% for GLACIER and 49.88% after contrastive tuning. At most 256 structures competed. The [fine-tuning sweep](https://arxiv.org/html/2606.29161v2#A5) reported 49.0% for five decoys and offset .4 versus 49.9% for three and .6. The recipe and headline should be distinguished. [Table 17](https://arxiv.org/html/2606.29161v2#A6) shows +1.1 and +1.4 percentage points on that task from changing evaluation resolution from .1 to .01 Da under the two training resolutions. No corresponding CASMI gain follows. The [benchmark reader](https://github.com/samgoldman97/ms-pred/blob/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6/src/ms_pred/retrieval/retrieval_benchmark.py#L780-L791) skips missing targets or unmapped answers. We count those as zero.

Our [catalogue inverse](../experiments/2026-12-11_discovery_isomer-grade.md) already trains on many candidates, yet only wins 58.87% of nearest-rival contests at similarity ≥.80. [Replacing random negatives with harder ones](../experiments/2026-12-11_discovery_isomer-hard-grade.md) damaged full reciprocal rank. [Energy moments](../experiments/2026-12-11_discovery_energy-grade.md) helped against a corrupted control but did not clearly beat the baseline. Our [earlier 96-slot model](../ideas/grammar-free-forward.md) learned [soft atom membership](../../src/casmi/neuralms/model.py#L132-L160) and reached only .013 versus .310 on its W1 test. It lacked GLACIER's explicit boundary task. Its failure does not isolate the effect of that difference.

**The experiment I would run is [selection credit from independent acquisitions](../ideas/fragment-proposal-credit.md).** Retain the full catalogue objective and the same broad rivals. Use graph regions from each candidate to propose a fixed number of fragment alternatives. On training molecules only, replace one region with another at equal cost. Score the change in the correct identity's log probability on a second independent acquisition with the same competitors. Train a selector to predict this signed improvement. Require family exclusion for the scoring teacher. Keep the original broad ranking loss so a gain against one neighbor can be outweighed by new mistakes elsewhere.

Separate three questions. How often could any region under the boundary rule explain a distinct, reproducible ion? How much of that support survives the learned budget? How often does keeping the ion actually change the right candidate's rank? Compare the same reader and proposal budget under boundary labels alone, then with selection credit, then with shuffled credit within matched acquisition conditions. Keep all test misses and report how many training molecules supply independent repeats.

My **untested prediction** is +.020 nearest-rival win rate over the boundary-only control at ≥.80 and +.003 overall RR@25 on the family-held, supplied-formula TRAIN task. A shuffled gain of similar size would undermine the proposed mechanism. The [existing interval](../experiments/2026-12-11_discovery_isomer-grade.md) on 1,032 close cases spans roughly six percentage points. This panel may not resolve a two-point effect. Track paired family uncertainty and repeat on independent families before any deployment claim.
