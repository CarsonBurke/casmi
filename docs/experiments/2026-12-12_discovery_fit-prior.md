---
date: 2026-12-12
line: discovery
arm: fit-prior
status: completed
result: "39429 issued four nested donor priors covering all 70,902 training owners. 39470 reproduced 33,685,504 routed responses bitwise. Upstream Structure omitted all FIT positives from negative support."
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

### 2026-12-12 · Measured profile and release envelope

39410 profiled 17,614 donors from fold 2 with 8,807 in each inner partition, 1,390/1,358 active cells and 1,526 in the full memory. 1,625 outside labels. Native coefficients .9230 transfer, .9159 joint, synonym 1.6466 joint. The donor-only worker used 10.10s with verified physical upload 5.40s, sufficient statistics 3.62s including cold specialization, both Newton fits 1.02s. 11.04 CPU-s, 4.30 GiB mapped peak RSS and 2.32 anonymous, 6.60 device allocated / 6.80 reserved. The 4 GiB memory setting reclaimed mapped pages during upload. Use immutable catalogue codes once across fits, never reuse labels or mutable evidence between calibration roots.

Full four approved after profile. Same plan d16d0932, 2 CPUs, mlq priority 2, 4 GiB host, 9 device, 45s allowance including ancestry audit, spawned worker and simultaneous filesystem pressure. Expect 21–30s total, .009 CPU-h, 4.3 GiB mapped worker / 2.9 GiB job anonymous, 7.5 GiB device vs 6.60 for one donor. Extra acquisition checks and 4 × ~150 MB publication dominate the required 3–5s beyond profile. CPU API adversarial fixtures 3 GiB 2 CPUs 39s .002 CPU-h, .65 GiB anonymous vs 39403 3s imports and .44. Fresh API parity against raw joint implementation plus checks of omitted public arm, sparse owner permutation and verified contexts by original fold on the supplied TRAIN inputs only. mlq 2 CPUs 3 GiB host, 3 device, 23s, expected 8–14s and .004 CPU-h, 1.5 GiB anonymous and 2 mapped vs ~4s import and 1.1 GiB model plus observations, ≤1.7 device. No grades in parity.

### 2026-12-12 · Direct and ancestral support

39429 [four fitted roots](../../data/tmp/discovery_fit_prior_20261212/fit.json) c2ab12e9f93a5ff89e4d54420823ce4d9edb75152dfb035b71e81310e7ca97df. Every normalized cell in the inner design and the full donor memory had its own declared donor support. Among 70,902 calibration rows, 6,577 had no answer in the supplied 128 and contributed to the outside logit. Retain 582,933,781 bytes for the raw FIT search via scripts.discovery.fit_prior.load, including the declared acquisition pairs and training receipts.

|Scoring fold|Donor|Donor owners|Ion or loss cells|Transfer slope|Joint slope|Synonym slope|LIPID MAPS weight|
|---|---:|---:|---:|---:|---:|---:|---:|
|1|2|17,614|1,526|.9230|.9159|1.6466|1.243|
|2|1|17,662|1,455|.9280|.9190|1.6637|1.908|
|3|4|17,899|1,451|.9120|.9060|1.6782|.050|
|4|3|17,727|1,449|.9099|.8980|1.7119|−9.789|

The native and synonym slopes reproduced the anticipated range. Rare flags show large donor variation, particularly LIPID MAPS. No correction made from labels. Keep the no-public path as an intervention, and measure flag prevalence among retained choices for each route. A solver trained against the single donor can encounter a different distribution of prior strength at deployment. The full-data serving prior is separate.

Elapsed 36.32s, 25.69 process-group CPU-s, max worker RSS 3.87 GiB, group anonymous 2.79 GiB, device 6.60 allocated and 6.80 reserved. The actual worker ran 8.04s on the first role and .73, 1.13 and .68 thereafter. Additional cost was dominated by outer producer verification and synchronization, including staging, hashing and disk publication on each of four roots. A future trial could separate GPU computation from readback verification if it preserves the nested producer protocol. 39457 eight adversarial CPU fixtures .44 GiB anonymous. 39470 fresh parity on 1,028 alternating training owners, 257 per route. Full link and observation verification 1.52s, 2.75s total, 3.80 CPU-s, RSS 2.24 GiB, anonymous 1.44, device 1.02 reserved. All 16,842,752 transfer and 16,842,752 joint entries reproduced the original single-model projection exactly, including padding and reordered queries. All coefficients and null parameters agreed. No performance grades.

[39469](2026-12-12_discovery_fit-prior-exposure.md) checks the inherited exclusion. Excluding only direct training positives during replay would have put 15,885 of 53,426 formula-supported receiving answers into the negative stream, versus zero in the fitted ancestor. That is a selection channel. The effect of retraining with a truly independent sampler cannot be inferred from the fitted coefficients or this parity test.
