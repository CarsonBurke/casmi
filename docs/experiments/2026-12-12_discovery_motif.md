---
date: 2026-12-12
line: discovery
arm: motif
status: running
result: unknown
topics: inverse, training-recipe, retrieval-recall, dev-panels, eval-protocol
code: scripts/discovery/motif_bank.py, scripts/discovery/motif_fit.py, src/casmi/inverse/motif.py
scratch: data/tmp/discovery_motif_20261212/
---

## 2026-12-12 · Which structures remain plausible at the same formula?

Search for uncertainty, motifs, rival, variable bits and Fisher information found [the gradient estimator](2026-12-12_discovery_risk.md), [older formula priors](2026-11-27_specworld_substructure-v1.md) and [complete FIT inventories](2026-12-12_discovery_rel-bank.md). No exact census of variable coordinates for this FIT release was found. [39071](2026-12-12_discovery_observed-anatomy.md) measured how the explicit channel of one Structure reader loses 94% of its atom-pair target slope after centering on actual formula alternatives on 38 exposed natural products. The 670 offered Enveda-180 controls retain 60%. The model may be paying a large part of its supervision to predict broad chemistry while genuine structural distinctions remain unresolved.

### Frozen comparison

Test [the conditional motif idea](../ideas/motif-frequencies.md) against [the original Structure reader](2026-12-12_discovery_adaptive-grade.md), including every reported arm. Preserve the original spectra, architecture, optimizer, 24 passes and 1,680-step rotation schedule, in-batch and catalogue losses, same-formula measured pair loss, scoring geometry, candidate enumeration and tie policy. Both new models stand alone. Change only their auxiliary bit objective. No source, document, query, acquisition identifier or observed grade enters the network. Only the physical FIT complement of 70,902 owners and 424,020 scans trains it. Include every measured drawing in the objective, including the 1,790 whose keys are absent in the physical catalogue. An explicit target varying from an indexed drawing can add noise and is measured separately where possible.

For the 18,957 composition groups, count set bits of the current 31,835,794 native representatives after excluding the later member of the two known aliases in FIT (documented [certificate exceptions](../data.md)). Treat all candidates as equally eligible for this statistic. No negative sampling, observed test responses, retrieval outcomes or answer indices enter the census. Count a coordinate only when it varies. Any group with one structure contributes no conditional loss. Save exact uint16 counts because the authenticated layout's maximum width is 43,743. The 28 singleton inventories remain in the data and every retrieval loss.

Write p for the mean presence over distinct representatives, x for the reader's log-odds residual, y for the measured FIT bits and V_c for the sum of p(1−p) over channel c. Global loss is the existing Bernoulli cross entropy on FIT prior logits plus x. All bit losses sum over channels then divide by 9,216, retaining the weight of 64 in the original objective.

* **conditional** replaces the global loss by Bernoulli cross entropy on logit(p)+x, with every constant coordinate excluded.
* **balanced** takes half the original loss and half the same conditional loss, with each conditional channel weighted by (n−1)/n times sqrt(V_global / (4 × (V_c + 1))). V_global sums the global FIT prior variances and n is the number of distinct alternatives including any matching key. For a uniform candidate, V_c is the expected squared norm of the channel's logit gradient at x = 0. This matches four channel budgets to the starting global gradient scale. One extra natural unit of variance regularizes tiny groups and the prefactor accounts for drawing the same candidate twice. The two changes in this second arm are coupled, so a difference cannot attribute them independently.

### Predictions and gates before fitting

18,038 owners and all 88,171,434 supplied-formula positions, including 446 absences, paired family uncertainty as in [validation](../validation.md). Baseline and both treatments get exact standalone RR@25, paid and first counts. Report both with and without potential unlabeled rotation contacts and the additional limitation of FIT catalogue exposure. The complete candidate frequency statistic can expose unlabeled receiver structures whenever the formula was seen at FIT. Preserve these outcomes. This is development, with no access to the reserve or board claim. Predict conditional −.006 and balanced +.002 RR vs Structure. Predict balanced is better on the receiver and conditional has larger mismatch risk on raw search.

If either arm preserves overall retrieval within .004 RR or gains in a chemistry or close-rival subset by at least .005, test both on all 1,438 previously opened prospective raw owners with full original search. Otherwise send both results to the lead for a decision on transfer expense. Score the fixed evidence policy standalone before any conditioning and measure the same-formula diagnostic separately. Do not use any labels to form the menus. Expected raw change conditional −.004, balanced +.003 and NP within-formula +.011 for balanced, with substantial 38-owner uncertainty. No historical sealed access, no visible test or Kaggle use.

### CPU release and verification budget

Reuse [the two monotone FIT files](2026-12-12_discovery_rel-bank.md) and bounded descriptor reads, with independent workers owning disjoint groups, no replication. Read each eligible structure once. Analytic floor 36.68 GB input at 4.2 GB/s (~9s), 31.84M × ~1µs sparse counting per row (~32 CPU-s from 39071), 349.4 MB count output, verification and imports ~.4 GiB. Profile 1/16 interleaved real ranges and parity first. cpujob 4 CPUs 4G cap 43s, predict 5–15 CPU-s (.0042 CPU-h), 1.5 GiB RSS and 1.0 GiB anonymous. Full 4 CPUs 4G cap 74s, 35–58 CPU-s (.0162 CPU-h), 2.1 GiB RSS and 1.5 GiB anonymous. Isolated CPU train-policy validation, target support check, plan, fixtures and checks per job 2 CPUs, 3G cap 39s, 3–15 CPU-s, 1.5 GiB RSS and 1.0 GiB anonymous vs ~.5 GiB imports. GPU only via prior approval and mlq after measured verification.

### 2026-12-12 · Bank range checks

39133 passed five edge and alias fixtures, .47 GiB anonymous. 39135 stopped before reading any candidates on calling the integer dtype limit as a function. Use the NumPy integer maximum attribute and repeat the same profile.

39140 checked 1,205 groups and 2,016,491 representatives with sampled literal unpack parity. 2.08 s total including 1.54 s reading files and .17 s waiting for parallel counts. 4.82 CPU-s, 1.09 GiB process RSS, .69 GiB anonymous. Cold extrapolation 24.4 s for nonconsecutive descriptor reads and 33 s with conservative counting. Proceed with the full census under the same CPU count and a tightened 3G cap, 58s including verification and output.

### 2026-12-12 · Complete isolated FIT release, 39143

[Signed moments](../../data/tmp/discovery_motif_20261212/moments/receipt.json) 6a819f25880fee8b2c6322027cf252f79c6cd1eb66cb2eab91da7b5d867bc08a. All 31,835,794 rows processed exactly once in 12.02 s, 9.23 s direct reads and 2.65 s on the critical path waiting for workers. 38.63 CPU-s, 1.35 GiB RSS and .94 GiB anonymous. 127,895,432 varying group coordinates. The [FIT-only diagnostic](../../data/tmp/discovery_motif_20261212/audit.json) 39147 counted 89,155,856 constant coordinates across repeated owners and 14,625 disagreeing measured bits on 1,672 owners. These may include alternate drawings or absent keys. Both treatments still see every active truth on a varying coordinate, 20,047,085 of 20,351,551. 28 owners have singleton inventories. No FIT or receiver answer slot was loaded. 2.68 CPU-s, 1.48 GiB RSS, 1.12 GiB anonymous.

### 2026-12-12 · Matched fits

39156 seven fixtures passed, .44 GiB anonymous, including exact conditional gradients against formula frequencies and invariance of constants. 39157 signed plan 7bc93e10b00b5a31bb67656d458e456d0dd6652a47a9e2b530d01f921a6bf0d0 and source df8de5bf5ec5241d91eb08187a53d84a542c180d5bc611b12fc8bee1f158d8f2. The GPU kernel reads uint16 counts for each physical owner group and fuses the loss with its derivative. It retains one dense derivative and nine partial losses per owner. Before capture compare both forward and gradient values to direct binary cross entropy on 50 real examples including the smallest and largest groups plus padding.

Use approved mlq priority 2 with gpuscope, two CPUs, no exclusive lease, after 39151. The previous identical geometry [38350](2026-12-12_discovery_adaptive-fit.md) ran 24 passes in 25.36 GPU-s. Two passes each over both arms require ~4.2s of steady compute plus ~5s input transfer, .35 GB moment transfer, compilation, checks and capture. The extra per-step memory floor is one 1024 × 9216 × 2-byte count read (~19 MB), logits, targets and gradient (~113 MB) with the prior resident in cache. Profile 18–28 GPU-s, .008 CPU-h, peak process RSS 2.9 GiB and anonymous 1.9 GiB, 15–17 GiB allocated / 20–22 GiB reserved. 4G host, 22G GPU, limit 39s. If parity and costs agree, expect 60–78 GPU-s, .022 CPU-h, static controller + worker weights .8 GiB, peak process RSS 3.4 GiB, anonymous 3.1 GiB and 22 GiB reserved. Full job 5G/22G and 102s with allowance for concurrent GPU work. Original forecasts recorded before profile. Add ≥4 oxygen and N-free diagnostics using formula directly on the supplied population and on opened prospective assignments if transferred.

### 2026-12-12 · Profile and release decision

39186 passed nine fixtures. 39163 finished both real passes for each model. Maximum absolute gradient error 2.91e−11 against direct PyTorch in both treatments including extreme group counts and padding. Loss differences 9.54e−7 and zero. Input materialization 7.38 s, total worker 16.95 s, 17.10 CPU-s, 2.48 GiB RSS, 1.4 GiB anonymous, CUDA 14.69 GiB allocated and 20.16 GiB reserved. Warm epoch 1.04576 vs 1.04597 s. The inferred 50.2 s training floor matches the original. Proceed with both full fits under the registered budget.
