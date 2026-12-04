---
idea: rollout-confidence-head
title: Confidence head trained on the model's own rollouts
status: open
since: 2026-11-11
pitch: a head trained on the model's own candidate lists predicts each candidate's distance to the truth: graded targets on near rivals
topics: training-recipe, neural-ranker
---

# Confidence head trained on the model's own rollouts

## Claim

From the AlphaFold 3 mapping (2026-11-11, lead).

Confidence head trained on the model's own rollouts (stop-grad). Analogue: generator + scorer produce a
candidate list at current weights during training; a head predicts each candidate's binned distance to
the truth (MCES / Tanimoto bins, like PAE/PDE bins), not just a softmax label. Graded targets give
gradient on near rivals that a one-hot softmax spends almost nothing on, and it is self-generated hard
negatives by construction.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts

### 2026-11-11: first-principles review (architect-wild, read-only; an argument, not a measurement)

Verdict: survives as self-mined hard negatives; distance bins auxiliary at most.

Failure locus: review

## Revision 2026-11-27

The user (2026-11-27), on AF3: its generator is a diffusion model trained by supervision, and its confidence head is
trained on its own sampled outputs by supervised regression on how wrong each sample was, not by RL. They called
this route "quite promising. We don't have to do RL".

So, at full strength: sample from the current generator (`one-step-deep-generator`) and pool the samples with the
database shortlist. Regress each sample's distance to the truth (MCES or Tanimoto bins, plus exact key match),
stop-gradient into the generator. Rank the whole pool with that head. It gives graded supervision on exactly the
near misses the generator makes, it is self-mined hard negatives by construction, and its targets come with the
data, so there is no reward model or policy gradient to destabilise.

### 2026-11-27: Tanimoto centrality proxy probe (ed97bc12, `data/tmp/tanimoto_proxy_20261127/probe{,2}.py`)

On `eval_lists/v1` same-formula shortlists (Morgan-2048), spectrum-free shortlist centrality (mean Tanimoto of a
candidate to the other candidates) alone achieved RR@25 `.554` on all rows top-50 (vs served `weight2` `.537`),
`.616` on DB-only top-50 (vs `.412`), and `.479` on DB-only top-200 (vs `.570`), with median Spearman `.77` between
centrality and Tanimoto-to-truth among wrong candidates. Moreover, `1.5%` of distinct-key pairs had Morgan-r2
Tanimoto `1.0`, `29%` of queries had a wrong rival at `>= .8`, and `8%` at `>= .9` (all receiving zero competition
credit). Consequence: regressing directly on raw Tanimoto leaks shortlist centrality into `table_perm`; the primary
confidence/ranking target must be exact metric-key match (`pred_exact_match`), keeping any graded structural target
auxiliary and centrality-residualized (or per-atom MCS correctness) and gated by spectrum-shuffled controls.

Failure locus: training-signal (raw shortlist Tanimoto is confounded by spectrum-free candidate centrality)

### 2026-11-27: Unit centrality subtraction (ed97bc12)

The follow-up probe on truth-present same-formula top-50 slates found a
median within-query OLS slope of 1.92 for Tanimoto-to-truth on centrality.
The unit-subtracted target still had median Spearman .51 with centrality.
[Judge v2](../experiments/2026-11-27_specworld_judge-v2.md) now uses
exact-key confidence alone and reports its own spectrum-shuffled gate.
Per-atom MCS correctness and per-slate OLS residuals remain untested graded
targets.

Failure locus: training-signal (spectrum-free centrality remains after unit subtraction)
### 2026-11-27: supervised confidence on SpecWorld graft rollouts

The native judge trained on 8,867 detached V4-signed offers, including 333 exact-key hits, in joint bags
with the database shortlist. Mean training Morgan MSE plus exact Brier loss was 0.1501 in one pass.
The export contains wrong-key candidates with Morgan Tanimoto 1.0, which verifies the need for separate
exact and structural-fidelity targets. The fit establishes the measured joint-bag training path. Held
confidence calibration and spectrum-shuffled controls are pending. [Generator record](../experiments/2026-11-27_specworld_generator-v1.md)

Failure locus: pending (held ranking and confidence controls).


### 2026-12-03: Supervised Per-Atom MCS Correctness (`Atom-pLDDT`) with Mass-Matched Shuffled-Spectrum Anti-Shortcut Loss

Trained a `524,749`-param per-atom MCS correctness head (`AtomPLDDTHead` on frozen `SpecUni v29`, `33,082` V4-clean same-formula near-miss pairs with `0.15 < frac_wrong < 0.85`) with explicit zero-variance + uniform-low-target anti-shortcut losses on mass-matched (`0.95 Da`) foreign spectra.
- **Anti-shortcut localization verified:** Held-out `W1` within-molecule AUROC `0.72136` real vs `0.57079` mass-matched shuffled (`+0.15057` gap; `W1 NP` `+0.15003`; val `0.79738` vs `0.53297`, `+0.26441` gap).
- **Official `SwapGuard` (`NP500-k64`) STRICT PASS:** `plddt_score` (`0.6*mean_logp + 0.4*softmin_logp`) achieved `right = 0.54399 / perm = 0.09879 <= 0.100 / med_rho = 0.24758 <= 0.250` (PASS) and `softmin_logp` achieved `0.52399 / 0.09870 / 0.22747` (PASS), eliminating the whole-molecule raw-Tanimoto centrality leak (`med_rho = 0.77`).
- **Graded isomer scoring lift:** Blending `ll_fwd + alpha * plddt_score` lifted `SpecUni v29` Head-1 `ll_fwd` across all 3 unsealed panels (`H1-k128` `0.21626 -> 0.22209 [+0.00583* SIG]`, `NP500-k128` `0.60779 -> 0.61396 [+0.00617]`, `W1 EnvNP` `0.22323 -> 0.22794 [+0.00471]`) while tightening `SwapGuard` (`0.61603 / perm 0.09326 / med_rho 0.15108` PASS vs `ll_fwd` `perm 0.10093`). Standalone `plddt_score` trails generative `ll_fwd` (`0.540` vs `0.608` NP500; `0.130` vs `0.216` H1) because it was trained only on `C=2` near-miss pairs rather than full same-formula candidate bags.

Failure locus: negatives (solves shortlist-centrality leakage, passes SwapGuard, and lifts Head-1 across 3/3 panels; standalone ranking ceiling limited by `C=2` pair-only negatives vs full-slate multi-candidate supervision)

[Atom-pLDDT Head & Error-Map Search](../experiments/2026-12-03_plddt_atom-mcs-head-and-errormap.md)
