---
date: 2026-11-26
line: forward-v3
arm: full-spectrum-readout
status: completed
result: Best passing readout LL + relative ion mass reached 65.28% clean W1 (+1.03 pp, CI crosses zero). LL + JSD reached 63.92%. All fixed full_2q fusions lost W1 disjoint MRR.
topics: forward-model, spectrum-density, architecture, shortcut-leakage, eval-protocol
code: scripts/forward_v3/distribution.py
scratch: data/tmp/forward_v31_20261126/full-spectrum
---

## 2026-11-26 · Frozen full-spectrum falsifier

Use the native peak Forward-v3.1 EMA with SHA256 `7c5cc914e135e3cb476a528bd515e69d4d826f0332e84365416e531b62901eca`. Its native reading is 64.24% on exactly 1,548 W1 pair identities with two unexposed endpoints, native NP500 perm MRR .09436 and right-vs-perm median Spearman .20706. Isotope scoring on the same weights reached 64.79% W1. The legacy monoisotopic Fwd-v2 LL won 70.22%. The .174 archival comparison is Fwd-v2 versus Omni observed-ion mass budget on 213 incumbent-selected common-ion rescues. The matched frozen Fwd-v2 readout ablation is .691 to .720 on 2,088 W1 pairs and .676 to .722 on its 216 cleared rescues. H1 heavy archival LL .03581 to readout .05067 is a +41.5% MRR difference.

Run a single inference replay of the same signed W1/H1/NP500 K128 and independently nominated NP500 right/perm K64 tiles. Keep the graph, fitted weights, physical acquisitions, noise head, ion validity, measurement tolerance, candidate inventories, parent/epoch/tile seals and eligible held rows fixed. Carry native LL and edge counts as parity controls. Bind the existing native score tape, exact candidate identities and instance counts before reading the new fields. No labels enter the spectrum scorer, no retraining, and coefficients are fixed before any results.

Project each valid ion's probability onto its nearest observed peak within the native acceptance window and pool the remaining probability in one unobserved bin. Collapsing that bin gives an exact assigned probability and an explicit penalty for predicted mass outside retained support. It gives a lower bound on divergence relative to resolved unobserved bins and does not identify why a predicted peak was absent. Linear intensity is recovered by squaring the packed square-root weights and renormalizing. Register negative JSD as the primary standalone arm and locked `z(LL) + .5 z(neg_jsd)` as primary augmentation. The diagnostic basis is projected assigned mass, linear cosine, matched-support sqrt cosine, Bhattacharyya affinity, base peak, top-five overlap and peak-noise-reweighted measured Bhattacharyya affinity. Only measured peaks have a defined peak gate. The unobserved probability is still included in the full-distribution denominator. Base/top-five use observed bins with positive predicted support, so they test rank after projection.

Aggregate spectra equally within a candidate bag. The fixed slate feature standardizes log assigned mass across the exact nominated candidates of each query/acquisition, with standard deviation floored at .25, then means across scans. This tests acquisition-specific ion-mass competition on the signed slate. It does not use the legacy head's per-peak competitor features. For multi-CE, compare slopes of predicted and observed relative intensity-weighted m/z across eligible recorded, positive single-energy scans from the same dataset, instrument domain and adduct. Response is negative absolute difference of projected slopes in the group's own standardized CE units. Give each eligible group one vote. Zero eligible groups result in a candidate-neutral zero. H1 has no recorded CE by design. Report coverage by panel, including the reason this comparison can apply only to a subset.

Read standalone and the locked half-z LL augmentation, then separately fuse each at the archived weight .5 with full_2q or v7. W1 family-paired 95% intervals compare exact pair wins to native LL, PathIon-v3 and Fwd-v2. Read W1 disjoint_1713 fixed full_2q and v7, H1 overall/heavy/Na/Cl using exact expected-rank ties, NP500 K128 and independent right/permuted K64. Require permutation MRR ≤ .100 with and without its frozen tail and median Spearman ≤ .25 in the actual candidate score form. Read reference and continuation gates with their unchanged scope. Diagnostic columns are prespecified, and selecting the best held column gives a hypothesis for independent replication.

Prediction. Penalizing missing mass may help candidates with concentrated, correctly supported emissions. Conditional shape and rank can expose abundance signals lost under the observed-peak mixture. Zero-retrain success requires ≥68% W1 clean pairs at both shortcut gates and a positive W1 disjoint_1713 full_2q transfer. H1 and NP500 transfer test whether the same fixed readout is broadly useful. A negative read constrains how much signal this frozen emission and projection expose under these coefficients. A successful read would motivate a supervised loss contrast to see whether those geometry signals can be increased during training.

Compute. The exact signed work is 1,750,180 scan–candidate instances, with about 255M native edges and all modeled ion items in each staged static shape. The native replay required 183.04 warm panel seconds and 3.22 GiB Torch reserve. New feature work requires one native forward, one native sparse match, reductions by edge/item/peak and per-scan top-five on a fixed 128-peak width. No predicted mass grid and no checkpoint re-forward for each arm. Useful GPU floor about 185 s based on the native replay plus a conservative bandwidth component for the new linear reductions; forecast 300–900 panel seconds including cold compilation and shared contention, 4–5.3 GiB Torch reserve and 3.4–4.6 GiB anonymous. First declaration 7.0 GiB host, 7.5 GiB GPU, 4 CPU slots, 1,200 s cap. CPU reducer expects .01–.03 CPU-h, floor .003 CPU-h, 1.2–2.2 GiB anonymous with one signed read per panel and one joined frame of fixed features. Use two CPUs and 3.5 GiB cap.

[Native continuation](2026-11-26_forward-v3_continuation-ablation.md) · [Archived readout contrast](2026-11-26_frag-physics_w1-readout-ablation.md)

### Preflight refinements

Pooling the unmatched bins leaves JSD unchanged if the measured target has zero probability in every one of those bins, since their contributions are linear in predicted mass. The read remains coarse with respect to variations inside the native acceptance windows and any peaks censored before the signed pack. Linear cosine uses the single pooled other coordinate as registered.

The kernel uses one int64 ownership key per potential native ion, at most 63 MiB for one shape and 190 MiB across three live graph pools, plus at most 33 MiB for the across-tile feature output of the largest individual lane. The previous native tape and exact packed row census justify 5.75 GiB VRAM for the replay. Keep the conservative original host and time caps for first-run compiler variation. The combined CPU report uses up to 21 score forms. Revised forecast 45–110 CPU-s, minimum 12 CPU-s, peak anonymous 1.5–2.8 GiB, 4 GiB cap and two CPUs. Both acquisition-pooling fixtures passed.

GPU 27233 scores all five physical lanes once. CPU 27234 depends on its successful seal and compares ten standalone readouts and their locked LL augmentations on the unchanged populations. No selector sees held labels before these fixed comparisons.

### Independent preflight review

Before GPU admission, register negative maximum unmatched valid ion probability as a separate bright-absence diagnostic. Total unmatched mass and the brightest single absent ion measure different quantities. The latter is a lower bound on unresolved missing-peak concentration. Exactly identical retained m/z coordinates are coalesced into the first bin before calculating full-distribution geometry. The signed W1 scans contain two such duplicates. CPU 27235 replaces the unstarted 27234 and evaluates eleven standalone readouts, eleven LL augments and the native control.

The signed acquisition census measures CE eligibility in 992 of 2,749 physically scored W1 bags, 152 of 500 NP500 K128/right bags, 154 of 500 NP500 perm bags and zero of 154 H1 bags. These contain 1,047, 232, 230 and zero eligible comparable-energy acquisition families, respectively. The W1 source has 2,750 bags, of which 2,749 have physically scored rows. CE weight never changes H1 ordering. The registered shortcut gates qualify the raw or LL-augmented score forms in the independently nominated K64 lanes. The archived full_2q/v7 fusions remain fixed-slate transfer measurements.

The CPU reducer fixture 27232 reopened all five original native lanes, reproduced the archived ranks and clean pair wins exactly, and used 14.48 CPU-s and 1.42 GiB anonymous memory.

The four added GPU kernels compiled offline for SM120. A host Triton fixture verified nearest assignment, duplicate centroids, both intensity geometries, empty overlap, brightest unmatched ion and full predicted mass moments against independently calculated numbers. The signed static shapes sum to 1,377,640,448 ion rows. At 42 items each, owner initialization implies 462.9 GB of device writes over all panels and owner/logit reads at most 694.3 GB. The result buffer uses 11 scalars per valid instance and is released after candidate-level pooling.

### Physical replay

GPU 27233 sealed 464,268 candidate rows, 1,750,180 physical instances and 254,921,876 native monoisotopic edges across all five lanes, with zero edge or hit overflows. Panel clocks sum to 292.02 seconds including compilation and shared load. Peak Torch reserve 3.25 GiB, peak anonymous 3.55 GiB and job CPU 338.40 s. Five score tables occupy 29,243,818 bytes. Inductor emitted mutation-analysis warnings for two Triton kernels and conservatively treated their inputs as mutable. The captured GPU path completed with the archived shapes. The held reducer checks numeric parity before interpreting the metrics. CPU job 27236 passed all seven focused distribution, pooling, report and peak-feature fixtures.

### Held result

CPU 27235 ran the initial reduction. A constant feature standardized LL unnecessarily and changed a few floating-point tie boundaries. CPU 27241 applied the intended exact no-op to constant features and kept unsupported scores null. The sealed score tape was reused. Final report used 29.06 CPU-s and 1.62 GiB anonymous. Maximum absolute LL replay drift was 6.92e-6 nats per candidate row across all five lanes. The reducer uses precisely the archived native LL once parity is established. All NP500 permutation MRR figures below are identical with and without the frozen tail.

| Candidate score | W1 clean pairs | NP500 right K64 | NP500 perm K64 | Median rho | W1 disjoint full_2q + score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native LL | 64.24% | .57976 | .09436 | .20706 | .58100 |
| Negative JSD | 62.82% | .54917 | .10644 | .07895 | .57856 |
| Native LL + JSD | 63.92% | .59102 | .09930 | .14759 | .58036 |
| Native LL + slate-relative mass | 65.28% | .58671 | .09707 | .12328 | .58176 |
| Native LL + Bhattacharyya | 64.50% | .59068 | .09693 | .15481 | .58123 |
| Native LL + brightest-unassigned veto | 63.05% | .56554 | .09700 | .29657 | .58060 |
| Native LL + CE slope | 59.75% | .56416 | .09471 | .19724 | .57805 |

The W1 slate-relative arm adds +1.03 pp, 95% family-paired interval [−0.64, +2.86] pp, with 101 pair improvements and 85 deteriorations. It trails legacy Fwd-v2 by 4.94 pp and falls short of 68%. The primary JSD augmentation adds −0.32 pp [−2.23, +1.52]. No standalone arm beats native LL on clean W1, and no full_2q fixed fusion beats raw full_2q .58520 on W1 disjoint_1713. The best passing relative-mass fusion is −.00344 [−.00666, −.00034] versus raw full_2q. Brightest unassigned ion alone wins 57.11% with .10360 perm and .47197 rho. On the 592 predeclared CE-eligible W1 clean pairs, slope augmentation drops 68.83% to 57.09% (−11.74 pp, interval [−16.03, −7.41]). There is no CE contrast on H1, and the corrected CE augmentation reproduces the H1 native ranks exactly.

| Candidate score | H1 overall | Heavy | Na | Cl | NP500 K128 | NP500 v7 + score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native LL | .20295 | .09971 | .12205 | .06000 | .57800 | .63082 |
| Native LL + JSD | .19126 | .07811 | .14457 | .06111 | .58911 | .63225 |
| Native LL + slate-relative mass | .19294 | .05192 | .16120 | .06233 | .58751 | .62896 |
| Native LL + noise-weighted Bhattacharyya | .19048 | .07741 | .14385 | .06000 | .59188 | .63136 |

NP500 v7 without forward scores is .62375, and Kin2 standalone is .60023. The JSD fusion adds +.00850 [−.00059, +.01727] over v7, close to native LL fusion's +.00708. The highest passing standalone K128 arm is LL + noise-weighted Bhattacharyya at .59188. The H1 Na gains on the registered combinations coexist with H1 overall and heavy losses. H1 stage2 stays .50158 in all frozen tables.

The likelihood normalizer already accounts for all valid ion mass. Unmatched probability indirectly lowers the density that can explain observed peaks. The tested distribution geometries make missing energy explicit and test its concentration and intensity shape, but show no stable cross-panel gain from this frozen representation and half-dose recipe. The prespecified trigger for a Forward-v3.2 JSD/cosine fit is unmet. Training directly on a different objective remains an untested intervention for this checkpoint line.

[Final complete held report](../../data/tmp/forward_v31_20261126/full-spectrum/report-exact-ties/report.json) · [Signed score tape](../../data/tmp/forward_v31_20261126/full-spectrum/scores/scores.json)
