---
idea: structure-prior-pretraining
title: Pretrain a whole-graph generator on spectrum-free structures
status: open
since: 2026-11-28
pitch: Pretrain whole-graph topology on admitted spectrum-free structures, then learn how measured spectra select among formula-compatible graphs.
---

# Pretrain a whole-graph generator on spectrum-free structures

## Claim

Every molecular structure supplies supervision for its complete bond and charge configuration. A formula-conditioned graph denoiser can learn connectivity, ring construction, and valence from far more structures than have measured spectra. Supervised fine-tuning then learns which of those configurations explain the spectrum and its admitted analogs. The denoiser predicts over all heavy-atom pairs, so the pretraining corpus teaches reusable chemistry without imposing a candidate catalogue or edit menu at inference.

## 2026-11-28 design and deciding read

The measured-only [AR control](../experiments/2026-11-27_specworld_gen-ar-v1.md) reached 1.14% and 2.05% exact W1-disjoint recall at K16 and K48. V5 reached 59.68% and 64.46% on the same comparison. Gen-v3 reached 5 raw and 10 projected exact hits at K16 on the [locked development panel](../experiments/2026-11-27_specworld_gen-v3.md). These reads motivate isolating structure exposure. V5 also differs in representations, conditioning, and training recipe.

Reuse the exact packed graph reader and Kekulé labels for the signed copy-clean 236,586-owner population. Train from scratch with the formula as the only condition and the same categorical mask/corruption objective. Compare a continuation pretrained on this measured-owner graph roster with an expanded-roster continuation at matched graph token budgets. Give both the same supervised measured-spectrum fine-tuning, frozen posterior, dropout, selection, and stopping rules. Keep the prior-only checkpoints and the measured-only control. Read the measured-only control at the same paired spectral dose and at equal useful compute. This separates additional structural diversity from extra graph optimization and from the compute allocation between phases.

The first expansion candidate is the documented 391,095-row measured-free COCONUT/LOTUS representative pool in `data/tmp/simdata_20261124/pool-v2/np-catalogue.parquet`. Requalify its physical row identities against the current V4 normalized keys, blocked owners, and copy closure. Exclude the complete internal selection and locked keys and their copy roots before any graph objective. Open only admitted source rows and require a digest-bound zero-exposure witness covering all embargoes while H2 remains sealed. Use a separately signed structure-only selection roster to stop the prior fit. The existing aligned prior pack deliberately adds catalogued evaluation truths, so it requires a newly qualified source view.

The deciding comparison is paired K16 on the fixed locked development roster after plateau. Read raw connectivity, exact formula validity, and exact-key reach ahead of repair, and then the same projected metrics and total latency. Use a shuffled-spectrum control for the fine-tuned writer to check that any exact-reach gain depends on spectral evidence. Check prior-only samples and scaffold-disjoint exact hits to distinguish a generalizing chemical prior from a roster memorization effect. Require improvement in raw graph validity and spectrum-conditioned exact reach at fixed inference cost. Reserve a fixed unused subset of the remaining locked owners for confirmation. W1, NP500, and z_np remain sealed during these development reads.

## Attempts

### 2026-11-28: Formula-only admission for the Writer V5 decoder

The measured-free NP roster passes the current V4 exact and acquisition
copy exclusion with zero additional exact-key vetoes. A separately
registered outer Murcko filter removes 66,900 of 391,095 rows. The
existing Writer vocabulary supports 320,401 of the 324,195 survivors.
The measured-owner control has 203,592 fit rows and shares the fixed
838-owner formula-only selection tape.

Failure locus: implementation. 3,794 family-admitted structures lack a supported
Writer spelling under its vocabulary and length cap. This census
establishes structure-prior training custody. It measures no
spectrum-conditioned reach. [Role admission](../experiments/2026-11-28_np-denovo_formula-only-roles.md)

### 2026-11-28: Measure exact string likelihood and fixed same-formula rival rank

At fixed qualified graph-only checkpoints NP36 improves z_np routed
residual canonical truth likelihood by median 13.34 nats over NP12
and 2.24 over measured36. On the 109 certified-far residuals, the
NP36 advantage over measured36 is 1.80 [.05,3.80] nats. Fixed-rival
pair wins on the far group fall −7.25 pp [−13.33,−.79] versus NP12
and −2.50 [−8.71,+3.54] versus measured36. The fixed 122-menu
full-residual comparison ranks the truth median fifth of five
under NP36. Three or fewer evaluated traversals per truth place
no inspected key over .00044 under unconstrained likelihood.
This is a lower bound on its represented strings. The treatment
has no comparable plateau-qualified spectral reach tape yet.

Failure locus: objective for selecting a prior by token NLL alone

[Likelihood and rank](../experiments/2026-11-28_ideate-reach_formula-prior-support.md) · [Far-only read](../experiments/2026-11-28_ideate-reach_far-prior-selectivity.md)

### 2026-11-28: Re-evaluate known spelling mass with the native masks

At the NP36 prior snapshot, strict grammar adds median .0328 nats
to the 131 known residual canonical paths and vetoes none. No
inspected truth crosses .00044 total observed spelling probability.
The fixed-rival pair-win remains about .18. The full-vocabulary
diagnosis is robust on the measured paths. Invalid mass and
recall during free-running decode still need the signed draw read.

Failure locus: objective for standalone probability renormalization

[Native mask replay](../experiments/2026-11-28_ideate-reach_masked-prior-support.md)

### 2026-11-28: Attribute losses on the 109 certified-far baseline misses

Nine are missing the true formula prompt, 97 receive it without an
exact sampled key, and three exact same-formula keys disappear
before K48. The CPU read isolates graph proposal supply as the
largest measured failure on the clean Writer tape. Raw support for
the plateau-qualified spectral treatment is still unmeasured.

Failure locus: inputs for ordering or formula-only levers

[Far loss attribution](../experiments/2026-11-28_ideate-reach_far-loss-attribution.md)
