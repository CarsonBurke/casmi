---
date: 2026-11-29
line: ideate-system
arm: v4-reciprocal-isomer-census
status: completed
result: '4,375,939 signed V4 pairs, 1,091,326 same-fold and 41,073 component-disjoint. Forward profile supplies 1 complete pair (2/2 strict and 1/1 crossed), no E2E pair found. Direct W1 wrong-winner ceiling +.00849 on 14/1,713. No-go for a fine-tune.'
topics: forward-model, instrument-shift, shortcut-leakage, eval-protocol
---

## 2026-11-29 · Predictions before the census

The earlier [held archive census](2026-11-28_ideate-system_existing-reciprocal-controls.md) found 28/2/0 owner-disjoint mutual W1/H1/NP500 nominees before family and copy closure. The [legacy TRAIN inventory](2026-11-20_legacy_symmetric-two-owner-isomer-coverage-and-natural-admission.md) found 21 fit and two read pairs with identical ordered acquisition settings. The new denominator is the signed measured V4 training corpus. Use two distinct metric keys with the same signed formula, at least one shared reported adduct and known instrument domain, and unequal combined family/copy components. Count unique pairs overall and within each instrument/source cell. Cells may overlap. Categorize acquisition source as enveda-np-examples, enveda-180 or other admitted public spectra. Report the single-held-fold subset, and count an owner- and component-disjoint feasible pair roster as a lower bound. Acquiring in the same domain is weaker than matching collision energy, adduct chemistry, precursor isolation and acquisition method.

Predict at least 500 component-disjoint same-fold pairs (P=.85), no qualified cached four-score Forward or E2E pair set in the signed V4 archive (P=.85), and less than +.010 gross weighted W1 headroom specifically against measured V4 wrong winners in the same formula and acquisition condition (P=.65). Match the signed 1,713-owner held W1 ordering ledger, use only misranks whose actual wrong winner is a measured V4 metric key, and report a looser same-formula inventory ceiling beside the direct-winner regret. Weight C1/C2/C3 .16/.45/.39. Check overlap with V4 truth keys and remove any such W1 owner from eligible support. H2 remains sealed. No read of reserved spectra, fits or GPU work.

For margin accuracy count strict correct directions and both directions correct on the same two candidate drawings and two raw owner observations under a single checkpoint excluding both components. Report ties separately. The difference between single-direction and double-correct rates measures one-sided wins divided by two, and can occur without a structure prior. A crossed score interaction cancels a fixed preference, but its observed gap alone cannot identify one. Kill a fine-tune now if four-cell held score coverage is insufficient to read crossed accuracy or if direct-regret headroom is below +.010. Minimum compute is a narrow signed scan-metadata join, formula-local pair counts and one small held ledger join. Expect under 90 CPU-s and 1.5 GiB anon, with two CPU slots and a 2.5 GiB cap through cpujob.

### Cached shard discovered before inspecting its scores

A retired [native K64 profile](2026-11-28_ranker-union_matched-formula-stack.md) binds a fold-0 Forward complement and 60,559 candidate scores. Test its natural right-view rows for exact four-cell coverage before calling the archive empty. Ignore its conditioned wrong-view scores. Count holdings for both own and foreign literal drawing rows, shared raw acquisition adduct/domain, same formula and unequal family/copy component. Predict fewer than 10 qualified pairs (P=.80). No equivalently certified E2E shard was found.

## 2026-11-29 · Signed inventory

| Shared instrument and acquisition source | Unique pairs within cell | Same held fold |
| --- | ---: | ---: |
| timsTOF, e180/e180 | 4,219,092 | 1,053,156 |
| Orbitrap, pub/pub | 142,123 | 34,547 |
| QTOF, pub/pub | 18,083 | 4,436 |
| ITFT, pub/pub | 154 | 38 |
| All instruments, deduplicated | **4,375,939** | **1,091,326** |

The census binds 1,601,698 signed acquisitions and 240,400 distinct keys. There are zero signed `enveda-np-examples` acquisitions and zero mixed-source matched cells. Public-source rows can contain natural products. Instruments can share the same key pair, so the deduplicated totals differ from the column sums. timsTOF/e180 meets the shared condition for 96.4% of all pairs. Shared conditions here mean an exact adduct and instrument class. Collision energy and detailed acquisition programs may differ.

A deterministic greedy roster yields **41,073** globally component-disjoint same-fold pairs, 10,219–10,308 per fold. A fit excluding one fold has 2,416,932–2,509,429 eligible pairs, with 30,765–30,854 pairwise component-disjoint examples on the conservative roster. A study detecting .10 paired improvement at 80% power and .05 two-sided size would need about 189 independent pairs under .25 policy discordance, with more required for instrument/source-specific inference. With one observed pair the archive cannot estimate that improvement. CPU job 30382 used 6.01 scoped CPU-s and .823 GiB peak anon. [Census and source bindings](../../data/tmp/ideate_system_20261128/v4-reciprocal-census.json) · [Pair counter](../../data/tmp/ideate_system_20261128/v4_reciprocal_census.py)

## 2026-11-29 · Cached margins and held W1 regret

The pinned fold-0 Forward right view has 960 owners and 60,559 scored candidate rows. It supplies 731 owners with their own metric key scored, two directed comparisons satisfying the reciprocal roster conditions, and exactly **one** matched pair with finite scores on both literal drawings in both views. Its margins are +.06891 and +1.22164 nats. On this pair single-direction accuracy is 2/2 and crossed accuracy 1/1, so the descriptive gap is 0 percentage points. There are no ties. Even a nominal exact 95% interval for one double-correct success spans .025–1. The profile retry addresses the same 960 owners and checkpoint. The 134-owner selection reserve is outside the signed V4 query population. No certified E2E four-cell tape on this population was found. The first forecast of zero Forward support missed, and the narrower forecast of fewer than 10 pairs held. [Score census and literal matches](../../data/tmp/ideate_system_20261128/v4-cached-reciprocal.json) · [Score join](../../data/tmp/ideate_system_20261128/v4_cached_reciprocal.py)

| W1 exposure among 349 same-formula misranks | Owners | Gross class-weighted RR if all become first |
| --- | ---: | ---: |
| Some signed V4 key shares the truth formula | 259 | +.12844 |
| Some signed V4 key also shares an adduct and instrument | 201 | +.09388 |
| Actual wrong winner is a measured same-formula V4 key | 27 | +.01487 |
| Actual wrong winner also shares an adduct and instrument | **14** | **+.00849** |

All 1,713 held W1 truth keys are absent from the signed V4 census. The 14 direct cases contribute +.00328 C1, +.00248 C2 and +.00273 C3, already weighted by board class mass. Giving C3 zero credit reduces the ceiling to +.00577. The broad rows grant an oracle promotion even when the measured mate is distinct from the wrong winner. The direct rows price a narrower mechanism. All are gross W1 ceilings before false overrides, acquisition differences, and board transfer. Three of four forecasts held.

**No-go for a reciprocal Forward fine-tune on this evidence.** A later scoring-only decision could use roughly 190–400 preregistered independent measured pairs with four exact score cells per checkpoint and a separate out-of-source sensitivity. The current direct-error scope remains below +.01 even with perfect rescue. Reopen for a broader transport claim only with a held benchmark that can separate improvement from ordinary spectral ambiguity and composition loss.

Failure locus: comparison. The inventory supports constructing a benchmark. One cached pair cannot estimate the population margin gap or justify a fit.
