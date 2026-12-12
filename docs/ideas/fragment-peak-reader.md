---
idea: fragment-peak-reader
title: Read structures by matching the measured spectrum to their fragments
status: open
since: 2026-11-28
pitch: "Rank isomers by which fragments explain their observed peaks and which expected fragments are missing."
topics: architecture, forward-model, neural-ranker
---

# Read structures by matching the measured spectrum to their fragments

## Claim

A spectrum reader can distinguish isomers by identifying which candidate
subgraphs could produce each observed ion at the measured collision energy.
The reader learns to assign the observed intensity to compatible fragment
structures, penalize expected ions that are absent, and account for ions
that need rearrangements beyond the enumerated cuts. Train this decision on
exact-identity rivals so that the same observations can arbitrate between
catalogue candidates and newly generated structures.

## Attempts

### 2026-11-28: Native reader preflight

The [Arm A implementation](../experiments/2026-11-28_specworld_specreader-frag.md)
uses sparse formula-grouped attention over native fragment origins and
a soft all-fragment path. Matched ions explain peak intensity, and
unobserved valid variants contribute missing expected fragment mass.
The full-peak packed update replay measured 11.24 ms and 70.72% warm GPU
activity across 4,096 updates on 64 V4 owners.

Failure locus: data. The current archive leaves three-cut
overflow drawings and the full training proposal pools unresolved.
The profile measures execution on the legacy-rival slice. Ranking
accuracy and shortcut behavior on the frozen panels remain open.

### 2026-11-28: Fold 0 update and overflow checks

The [fold 0 debug](../experiments/2026-11-28_specworld_specreader-frag.md#fold-0-optimizer-and-mining-debug)
verified current-model negative selection and finite, changing AdamW
and EMA weights with weight decay disabled. The same update path
worked on native packs containing repaired three-cut truth drawings.

Failure locus: pending. These checks establish execution. The shared
training roster, full V4 fit and held comparisons are still pending.

### 2026-11-28: Sealed three-source fold 0 debug

The [combined-roster check](../experiments/2026-11-28_specworld_specreader-frag.md#shared-fold-0-three-source-debug)
verified CUDA mining and optimizer updates on catalogue, Writer and
edit rivals from the same signed roster. Five captured calls averaged
16.13 ms wall on the 32-owner check.

Failure locus: implementation. The check reused two fixed tiles and ran
zero V4 epochs. A full fit still needs the all-fold seal, compact
acquisition and drawing staging, and a measured live refresh path.

### 2026-11-28: Quarter-data fit preparation

The [quarter-data record](../experiments/2026-11-28_specworld_specreader-frag-quarter.md)
binds the fold 0 drawing and acquisition banks and the locked W1
and SwapGuard replay. The drawing bank has exact three-cut geometry
for every selected proposal. The epoch descriptor census covers
59,741 training owners, with 1,200 separate selection owners.

Failure locus: pending. Input preparation is complete and the live
GPU qualification and plateau fit are queued. Ranking, throughput,
and the shortcut gates still need measurements on this path.

### 2026-11-28: Quarter-data plateau read

The [quarter fit](../experiments/2026-11-28_specworld_specreader-frag-quarter.md#rosterw1-gap-diagnosis)
reached a plateau at epoch 26 and scored W1 MRR@25 .258 against .457
for Forward-v4.0, a paired -.200 [-.224, -.176]. SwapGuard perm
was .111 against the .090 limit. The reader falls to chance under donor
spectra by construction of its null loss. It scores W1 queries at .639
when their pools are cut to ten random rivals. Its deficit to Forward grows from -.07 at four rivals
to -.20 at the full 111.

Failure locus: data and model. The training rivals sit far from their
truths, and half of them are graph edits that the reader already
separates. The reader also loses to 13.2% of the W1 rivals that
Forward-v4.0 ranks below the truth, so it is broadly weaker on W1.
Its donor null is flat by construction and does not show that it reads
the spectrum. Near-first negatives are necessary but not expected to be
sufficient.

The quarter attempt's locus was revised the same day after an
independent review of its gap diagnosis.

### 2026-11-28: Candidate-local isotope availability

W1 C1/C2 M+1 true-spacing support has .02309 of top-five opportunity above mean nearby offsets. H1 is much weaker, and this read provides no candidate-level attribution. Compare exact candidate fragment formulas at the same observed anchor mass before using the channel. [Spacing audit](../experiments/2026-11-28_ideate-system_fragment-isotope-eligibility.md)

Failure locus: pending

### 2026-11-28: Fix the monoisotopic anchor and compare candidate isotope geometry

Among 1,449 W1 and 134 H1 exact packed finalist pairs, one per panel has disjoint natural M+1/mono ratios for a fragment both candidates can explain. Only one supports a visible satellite and none recovers a rank-two truth. [Fixed-anchor audit](../experiments/2026-11-28_ideate-system_isotope-assignment-contrast.md)

Failure locus: inputs
### 2026-11-29: Frozen-Forward anchor with a listwise residual

The [anchored fit](../experiments/2026-11-28_specworld_specreader-frag-quarter.md#2026-11-29-frozen-forward-anchor-and-listwise-residual-stopped-at-epoch-2)
added a gated reader residual to frozen Forward-v4.0's per-acquisition
log-likelihood on near-first rivals. Epoch 1 scored W1-200 .58378
against .58329, a paired +.00049 [−.0025, +.0042]. Epoch 2 scored
−.00068 [−.0019, +.0003] while validation loss rose. Most of the
change came from the anchor scale, which reached 3.12 and then 3.78
while the gate stayed near zero. Over the five-checkpoint Forward
ensemble, the epoch-1 residual added −.00025 [−.0104, +.0100]. Its
scores were uncorrelated with the ensemble's correction (−.018).
Epoch 2's residual added +.0046 [−.0010, +.0126] over the ensemble
while scoring −.00068 on stock. The stack's sign changed between
epochs, and every interval spanned zero.

Failure locus: objective. The frozen-Forward listwise residual learns
only a temperature, and the variance the ensemble removes is not
learnable by a residual head on one Forward.


### 2026-12-05: FragAttrScorer v1 on frozen and gently unfrozen Forward-v5/v6b

The [FragAttrScorer v1 run](../experiments/2026-12-05_specworld_frag-attr-scorer-v1.md)
built a strictly candidate-independent `ScanCEEncoder` + `FragAttrHead` + `AtomBondAttrHead`
(exact `0.0` null-spectrum vanishing, `0.0 ULP` `q_ce` slate-addition invariance, `2.55-2.56 GiB`
FP16 VRAM `<= 4.0 GiB` T4-safe) on top of `Forward-v5` + `Forward-v6b` cut-trees, trained on
tautomer-canonical V4/H2-clean reciprocal isomers (`443,951` pairs), S3 blockers (`11,783` bags),
and writer/edit siblings (`1,960` bags) in two arms (Arm 1 frozen, Arm 2 gently unfrozen `v5` at
`0.05x` LR + `w_l2sp=1.5` + anchored `ll_q_v5` `L_gen`). Verdict: NO-GO for v1. Arm 1 / Arm 2
scored `H1-k128` `0.17543 / 0.18649` (vs `SpecUni v29 NoRAG 0.29855`, `50/50` blend `+0.0008 /
+0.0053` n.s.), failed full SwapGuard (`perm 0.1082 / 0.1061 > 0.100`, `z_perm_true 0.0860 / 0.0956`,
though Arm 2 `frag_attr` alone passed at `0.5152 / 0.0993 / med_rho 0.0912 / z -0.0024`), and landed
at chance on exact symmetry-aware same-graph `regio_swap_diff_bond_auc` (`0.5001 / 0.4945`, `n=472`
tight regioisomers `MCS >= 0.80`). Positively, Arm 2's anchored `L_gen` + L2-SP solved
`contrastive-v1`'s `-2.0 nat` collapse (`gen_ll_v5 -3.401 -> -2.055`, `+1.35 nats`, lifting `v5`
standalone `+0.00914` on `H1-k128` and `+0.01432` on SwapGuard right while cutting `v5`
`z_perm_true` `2.5x`).

Failure locus: implementation, inputs (`row-pooling` at `src/casmi/specworld/frag_attr_scorer.py:777-783` and
`:1397-1430`) and CE estimation. Taking `cap_t.amax(-1)` over charged-item states, averaging across
CE nodes, and collapsing to one scalar weight per fragment per formula row discards item/pathway-
and CE-specific assignments before observed-ion, absence, and neutral-loss attribution, stranding
same-graph bond localization at chance and making `frag_attr` slightly degrade `frag_phys`. In
addition, candidate-independent peak-only `ScanCEEncoder` loses `~0.04` on `0%-CE` Orbitrap `H1` vs
`Forward-v5` Anchored Latent-CE, and frozen `v6b` (`H1 0.129`, `SG right 0.569 / perm 0.117-0.121`)
drags down both ranking and SwapGuard. Next attempt (`FragAttr v2`) should preserve exact cut-set +
charged-item/transition + CE intact via `src/casmi/forward/path_ion.py` with legal-edit value
supervision while carrying forward Arm 2's anchored unfreezing recipe and zero-prior invariants.

### 2026-12-11: Measured peaks first at fixed bilateral capacity

[Measurement coverage](../experiments/2026-12-11_v33_measured-first.md) tests giving observed peaks priority on the combined bilateral peak axis. Forward already receives every packed observation. On 5,355 fold-1 training questions, the bilateral reader exposed 197,001/266,953 packed measurements. Prioritizing measured ions gives 246,347 at unchanged capacity and removes all absence slots from 389 questions. Test ranking with paired training before changing defaults.

Failure locus: inputs

### 2026-12-11: Measure coverage on new development owners

[Dense-spectrum replication](../experiments/2026-12-11_v33_peak-replication.md) improved expected RR .01756 on 752 retained-answer questions, simultaneous [−.00090,+.03545]. The 194 dense cases improved .05951 [.02074,.09779].

Failure locus: comparison. The fixed trained checkpoint failed its validation controls. This isolates evidence lost at allocation time, without proving a complete serving gain.

### 2026-12-12: Measured bond assignment interventions

[Cleavage audit](../experiments/2026-12-12_discovery_cleavage-audit.md) holds the learned model fixed and compares support-only, charge assignment, exposure normalization and missing-event sensitivity on two full menus. The central unresolved case is distinguishing equally compatible peak signatures after accounting for the cost of each proposed explanation.

Failure locus: pending

### 2026-12-12: Directed rates and candidate opportunity

[38954/55](../experiments/2026-12-12_discovery_cleavage-audit.md) measured .70374→.61495 exchanging endpoint fields on supplied inventory rivals, vs .62046 for simple peak coverage. Historical np250 chains often gain many extra chances to explain peaks with one bridge.

Failure locus: inputs. A bridge-only channel omits many valid fragmentation paths through cycles and the fitted negative integral did little to balance these extra opportunities among the observed first-place losses. A compensator intervention is needed before attributing causality.
