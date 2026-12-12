---
date: 2026-12-12
line: discovery
arm: fit-prior
status: running
result: unknown
topics: inverse, architecture, training-recipe, formula-adduct, eval-protocol
code: scripts/discovery/fit_prior*.py, tests/test_discovery_fit_prior.py
scratch: data/tmp/discovery_fit_prior_20261212/
---

## 2026-12-12 · Learn from errors of the same excluded search without using the receiving family

Search for 38539 and 68664e89 found [FIT menus](2026-12-12_discovery_rel-issue.md), [conditional residuals](2026-12-12_discovery_transfer-residual.md), [39283/84](2026-12-12_discovery_observed-path-mass.md) and [39338/39](2026-12-12_discovery_observed-yield.md). Search for false formulas found no previous unconditional raw FIT correction. The held calibration menus have a supplied formula. Their conditional logit objective cannot identify absolute offsets between different formulas. An actual raw cross-formula training menu needs a family-independent prior on each queried molecule. A conventional regression over all *other* folders leaks information through search checkpoints that used this query.

For each scoring fold i in {1,2,3,4}, directly train only on p(i), where p swaps 1↔2 and 3↔4. The 38539 issuer for both folds used a Structure fit that excludes 0, i and p(i). Bind that exact parent and use panel_inner with receiver i and protected selection fold 0, no actual selection. Each direct fit's acquisition bytes must equal the full p(i) role. Check family exclusions through the full ancestry and signed menu metadata before training and on every release load. No development, protected-fold, visible or reserve labels. These four models are training inputs only. No on-panel metrics or release. The external production model remains fixed.

Estimate the graph and ion response on p(i) only. Inside p(i), split families into two deterministic, balanced partitions. Each coefficient-training feature comes from the opposite partition and its active ion vocabulary only. Fit both the no-public transfer and public joint models with the original 38664 conditional Newton objective and separate outside logit. At scoring, use the memory of all p(i) and the fitted coefficients of that one role. Never pool fitted parameters, donor counts, active features or optimization statistics across recipients. Share only immutable catalogue and observation inputs. The nested role controller owns serialization. A separate script supplies a verified fold dispatch table and bounded scalar table projection to the raw candidate selector.

Predictions. Every one of 70,902 owners should have exactly one route. No direct or inherited score donor may touch its target family or fold 0. Expect 1,100–1,800 active ion/loss cells per full donor and a smaller vocabulary for each inner fit. Native correction coefficient .7–1.2 for both arms, public synonym coefficient 1.3–2.1 given 1.678 on 38664. On the real supported cross-formula training draw, additional false branches should increase missed firsts beyond [38566](2026-12-12_discovery_rel-issue.md), especially on the 428 examples ≥550 Da. Separate evaluation must measure that. A future refit on authentic competitors could lower formula NLL by .10–.25 nats on historical retained answers relative to K2 independent. Neither training diagnostics nor synthetic priors can resolve it.

Fixtures and plan via cpujob 2 CPUs 3 GiB and 39s each, forecast .002–.005 CPU-h, 1.4 GiB RSS / .75 anonymous vs 3s .5 GiB imports and one physical identity audit. Profile a single real calibration fold and its held-family transfers with no artifact, mlq priority 2 2 CPUs gpuscope 4 GiB host 9 GiB VRAM and 37s cap. Estimate 9–18 GPU-s and ~.006 CPU-h, 4.6 GiB mapped RSS on immutable sites and 1.7 anonymous. Device ~6 GiB allocated, 8.5 reserved with expandable segments. Lower bound 38657 ~3.84s table validation and staging plus 1.7s cold accumulation and .27s scoring, 2.33 GB de-duplicated graph contexts and <1 GB site, ion moment and active batches. Keep inner and outer posterior estimation independent, reuse each donor moment once. Stop before the full fit for cost review and renewed GPU authorization.

### 2026-12-12 · Calibration and ancestor scope

Per [38515](2026-12-12_discovery_rel-oof.md), the upstream negative proposal population omits every FIT positive identity. Its optimizer, positive counts and physical scan chains exclude the target family. The inherited candidate exclusion still depends on which identities have spectra, so the protocol cannot establish independence of negative support. Retain that dependence explicitly in the contract and quantify it separately. This preparatory fit cannot qualify a submission. The nested direct producer uses the single exact donor role, the declared 38515 Structure parent and panel_inner.Split(receiver, 0), checking both exclusions including ancestors, without a selection role. Inner vocabularies and normalized ion cells depend only on the donor half for each calibration row, including in the denominator of the normalized query.

### 2026-12-12 · Before profile

39397 training plan d16d0932c1dd8c1d6beee7ac3845aa712be347777614d68adf0ae67287b2152a read all four ancestry bindings and donor-only roles. Inner counts 8,807/8,807, 8,831/8,831, 8,950/8,949 and 8,864/8,863. 1.45 CPU-s .79 GiB RSS .37 anonymous. 39403 passed five adversarial fixtures (.44 anonymous) including changed target-family labels and unmatched normalized cells, bitwise equality of their own calibration features and reconstruction of the complete sufficient statistics. Profile first direct donor using the above caps with expandable CUDA allocator segments.
