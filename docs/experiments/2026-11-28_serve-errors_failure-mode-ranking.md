---
date: 2026-11-28
line: serve-errors
arm: failure-mode-ranking
status: completed
result: "Carrier-reader board ceiling ≈+.004 at perfection under both board priors (Enveda-like placeholder: 2.25% no-protonated, 0% ≥550 Da; probe-fitted W1-chem: ≈12% no-protonated), so no carrier-grammar fit. Panel-level: non-protonated W1-chem +.0054, H1 pure-Na RR .199 vs .485; overflow no served loss. Adduct-mix Stage-2 fix fails: W1 any-Na −.0176 [−.0369,−.0004]."
topics: formula-adduct, forward-model, omni, ranker-gbdt, kaggle-serving, dev-panels
code: scripts/serve_errors/stage2_adduct.py, src/casmi/chem.py
scratch: data/tmp/serve_errors_20261128
---

## 2026-11-28: failure-mode-ranking (serve-errors)

An external audit found that four failure modes from the week's error analysis never reached the served pipeline: sodium and other non-protonated adducts, non-water neutral losses, the ≥550 Da fragment-table overflow, and heavy-mass heads. Searched first (`records find` sodium, adduct, neutral loss, overflow, heavy). The evidence is [the ceiling audit](2026-11-28_lead_ceiling-audit.md) physics strata, [the physics-v6 ceiling](2026-11-28_specworld_physics-v6-ceiling.md) (NP500 Na +14.01 pp, ≥550 Da +13.94 pp lattice TIC over the cascade) and [heavy fragment support](2026-11-25_omni-np_heavy-fragment-support.md). All of it measures Forward-v4 or lattice coverage. None of it measures the readers v7-fix serves.

### What v7-fix serves

The v7-fix board kernel (58811858, .518, overlay `casmi-overlay-s2o-nbl-mk-em1-safe-fix`) serves no Forward-v4.0, E2E, TreeCross or CasReadout. Those reach the board only through active-v8. Its fragment evidence enters the 184-feature Stage 2 (`ranker_s2o_nbl_mk_em1_r300`) through the following:

- inverse `v3_frag` with its cross head (`inv_*`, `xe_*`, `joint_*`);
- Fwd-v2 (`runs/forward/v2/best.pt`, `fwd_ll`, `fwd_explained`) plus its readout;
- Omni-kin2 (`omni_*`).

The readers share two pieces of code:

- **The molstore table.** `MAX_K=3` and `MAX_FRAGMENTS=8192`. An overflow falls back to 2 cuts (`status=1`), and a second overflow leaves the molecule empty (`status=2`).
- **The forward item grammar.** It allows ±3 H and 0–2 waters as the only loss. Each fragment is offered both protonated and with the adduct's carrier retained.

Stage 2 has no adduct input.

### Ranking by loss on the served pipeline

Every row below is v7-fix itself:

- W1: the release fit's fold-held Stage 2 (`parity_nbl_mk_em1_dev.parquet`, `score_oof`) with kaggle-v8's chemistry weights (`board_query_weights.parquet`).
- H1: the issued v7-fix RR (`v7fix-slotfill-append/h1`).
- NP500: the issued v7-fix answers (`np500-right/scores/base-answers.parquet`).

Query adducts come from the query scans. W1 `q_spectra` are corpus row positions, not `spec_id`s. A first join on `spec_id` was wrong and is discarded. Excess loss is stratum share × (panel RR − stratum RR).

| Panel | Stratum | n | RR | Excess loss |
| --- | --- | ---: | ---: | ---: |
| W1 chemistry | all | 2,750 | .758 | — |
| W1 chemistry | no protonated scan | 284 | .714 | +.0054 |
| W1 chemistry | pure [M+Na]+ | 68 | .640 | +.0026 |
| W1 chemistry | ≥550 Da | 347 | .781 | −.0035 |
| H1 | all | 154 | .485 | — |
| H1 | pure [M+Na]+ | 21 | .199 | +.039 |
| H1 | ≥550 Da | 49 | .533 | −.015 |
| NP500 | all | 500 | .719 | — |
| NP500 | any Na | 174 | .694 | +.009 |
| NP500 | ≥550 Da | 166 | .662 | +.019 |
| NP500 | Na and ≥550 Da | 76 | .613 | +.016 |

The mechanism shows in single-feature RR on W1, within the served shortlist:

| Reader | protonated only (2,019) | no protonated (284) | pure Na (68) | ≥550 Da (347) |
| --- | ---: | ---: | ---: | ---: |
| `fwd_ll` (Fwd-v2) | .356 | .136 | .108 | .130 |
| `fwd_readout` | .413 | .149 | .130 | .154 |
| `omni_ll` (Omni-kin2) | .350 | .137 | .074 | .114 |
| `inv_mean` | .204 | .124 | .088 | .139 |
| `log_pc_synonyms` | .138 | .196 | .174 | .306 |

H1 shows the same pattern. The truth is in the shortlist for 90% of pure-Na queries, but RR given presence is .168, against .563 otherwise. `fwd_ll` gives .049 against .185 and `omni_ll` .057 against .164. Fwd-v2 explains .355 of the TIC of these spectra, against .687 otherwise.

Every served spectral reader loses about two-thirds of its within-shortlist accuracy on non-protonated and heavy queries. On W1, Stage 2 covers the loss with popularity. H1, where popularity is weak, exposes it. The board priced popularity low ([nopop board read](2026-11-24_lead_board-member-advantage-from-nopop.md)), so W1 probably understates this loss for the board.

**Overflow.** It does not cause the heavy loss. Heavy truths are `status=1` for 113/404 W1 drawings, 22% on NP500 and 32% on H1. But same-formula rivals share the status (95% of rivals in a `status=1` query are also `status=1`). Truncated truths rank no worse than the others:

- NP500 heavy: .818 truncated vs .769 not.
- H1 heavy: .633 vs .517.
- Fwd-v2 single-feature on W1 heavy: .124 vs .149.

Raising the table cap would change the 2-cut versus 3-cut support of whole formula groups at once. No mechanism in v7-fix's readers turns that into a ranking change. The NP500 heavy loss is part truth absence from the issued list (13–17% in every mass and adduct cell) and part present-RR deficit, the latter concentrated on Na and heavy queries (.740 against .81–.89).

**Non-water losses.** These have no stratum of their own. Physics-v6 attributes over 97.8% of the lattice's coverage gain to the neutral box (deeper cuts and other losses), not to carrier states. The gap is part of the same reader weakness on non-protonated and heavy spectra.

**Ranked by served loss:**
1. Non-protonated / Na reader collapse.
2. Heavy reader collapse, not from overflow.
3. Non-water losses, which sit inside 1 and 2.
4. Overflow, with no measured served loss.

### Fix 1: the served Stage 2 reads the adduct mix

The ranker blends readers whose reliability depends threefold on the ion type, yet it cannot see the ion type. `casmi.chem.adduct_mix` gives each query's share of scans by kind: protonated, sodium, ammonium, other carrier, water-loss precursor, and negative mode. The six shares enter Stage 2 as raw query-level columns. At serving they come from the test scans' `adduct` column per `mol_id`.

The treatment is `e-m1-r300:adduct`. The control is `e-m1-r300`, the v7-fix release recipe refit on the same reflink-cloned release matrices (`release/mk`, every W1 row, family folds). The control must reproduce the stored release OOF. Both are read out of fold by family on W1 (plain and chemistry-weighted) and on H1. For H1, the frozen v7-fix `rank.py` re-featurises the archived K128 Stage-2 dump. The served boosters must reproduce its `stage2_score`.

**Prediction:**
- W1 overall Δ within ±.005.
- W1 no-protonated and pure-Na Δ positive, +.01 to +.04 on the stratum.
- H1 pure-Na Δ positive.
- H1 overall Δ −.005 to +.02.

The treatment can only reweight readers that are already weak. A large gain would need a reader that works on Na, so this is scaffolding by the 100% test. The structural fix is a reader that explains non-protonated and heavy spectra.

**Cost:** each fit is 5 folds × 300 rounds on 1.37M rows, at a measured 257 s wall and 909 CPU-s and 3.4 GiB anon for the release fit. At 4 threads, predict 6 min a fit (floor: the same boosting, roughly 900 CPU-s). The H1 read is a 76,619-row re-featurisation plus 15 booster predictions, predicted under 2 min. No GPU.

### 2026-11-28 Fix 1 result: the adduct mix does not pass

Both fits ran under CPU job 29493 (4 CPUs):

| Arm | Wall | Anon peak |
| --- | ---: | ---: |
| control | 299 s | 3.67 GiB for the job |
| treatment | 377 s | (shared) |

The control reproduces the stored release OOF at rung 300 exactly (max abs 0.0). On H1, the served v7-fix boosters reproduce the archived `stage2_score` exactly (0.0). Intervals are paired 95% family bootstraps (2,000 draws on W1, 5,000 on H1). Treatment minus control:

| Panel | Stratum | n | Control | Treatment | Δ [95% CI] |
| --- | --- | ---: | ---: | ---: | ---: |
| W1 plain | all | 2,750 | .6339 | .6321 | −.0017 [−.0060, +.0023] |
| W1 chemistry | all | 2,750 | .7578 | .7576 | −.0002 [−.0069, +.0065] |
| W1 chemistry | protonated only | 2,018 | .7594 | .7637 | +.0043 [−.0044, +.0132] |
| W1 chemistry | no protonated | 284 | .7142 | .6984 | −.0158 [−.0453, +.0086] |
| W1 chemistry | pure Na | 68 | .6401 | .6038 | −.0363 [−.0874, +.0090] |
| W1 chemistry | any Na | 367 | .7374 | .7198 | −.0176 [−.0369, −.0004] |
| W1 plain | any Na | 367 | .6161 | .5985 | −.0176 [−.0338, −.0025] |
| W1 chemistry | ≥550 Da | 347 | .7814 | .7753 | −.0061 [−.0165, +.0027] |
| H1 | all | 154 | .4929 | .4977 | +.0048 [−.0133, +.0223] |
| H1 | pure Na | 21 | .2341 | .2464 | +.0123 [−.0045, +.0397] |
| H1 | no protonated | 75 | .4435 | .4598 | +.0163 [−.0010, +.0387] |
| H1 | ≥550 Da | 49 | .6004 | .6004 | .0000 [−.0314, +.0291] |

The prediction fails on W1: the stratum it targets loses significantly. H1 moves in the predicted direction, but not significantly. The W1 and H1 signs disagree, so this is no release feature, and no NP500 SwapGuard lane was spent on it.

Failure locus: the inputs. The ranker can only re-weight readers that are all weak on these spectra. With 367 Na queries in training, the query-level split mostly fits noise. This says nothing against ion-aware ranking with a reader that works on Na.

### 2026-11-28 What the Na gap is

**Background was ruled out.** I took one scan per molecule for 6,000 molecules per adduct across the corpus (CPU job 29536, 20 s, 1.41 GiB). Product m/z that recur in ≥2% of molecules carry 13.8% of `[M+Na]+` product TIC, against 37.0% for `[M+H]+`. The top bins are ordinary fragment ions (91.055, 77.04, 105.07), not salt clusters. So Na scans hold less shared background, not more.

**Instrument explains part of it.** W1 Na scans are 123 QTOF, 152 Orbitrap and 72 timsTOF. QTOF is worst for every adduct. Within one instrument the gap stays, measured as lattice TIC from the ceiling audit's per-scan tape:

| Instrument | Adduct | Scans | 2-cut | Forward-v4 | Lattice |
| --- | --- | ---: | ---: | ---: | ---: |
| timsTOF | [M+H]+ | 1,796 | .771 | .913 | .968 |
| timsTOF | [M+Na]+ | 72 | .480 | .732 | .884 |
| Orbitrap (W1) | [M+H]+ | 527 | .683 | .845 | .911 |
| Orbitrap (W1) | [M+Na]+ | 152 | .723 | .779 | .827 |
| Orbitrap (H1) | [M+H]+ | 526 | .652 | .913 | .937 |
| Orbitrap (H1) | [M+Na]+ | 264 | .493 | .554 | .624 |

On timsTOF, which is the protocol panel's board domain, the full lattice reaches .884 of Na TIC but 2 cuts reach only .480. The Na gap there is grammar depth: Na-retaining ions beyond two cuts with ±3 H and water. H1's Orbitrap Na is a separate case that even the lattice leaves at .624.

Fwd-v2 and Omni-kin2 index a fixed item head of (H shift, 0–2 water, 2 carriers). Adding a loss state changes that head, so no zero-training grammar fix exists for the v7-fix readers. The reader fix has to train, in the Forward-v4.0 path that active-v8 serves through CasReadout.

### 2026-11-28 Board ceiling: small under both board priors

The lead asked for the ceiling before any fit: the hidden board's share of these queries times the reader gap. The private test is unprofiled ([input audit](../../data/tmp/hidden_20261120/RESULT.md)). The visible competition file (`data/raw/competition/test.parquet`: 400 bags, 1,213 timsTOF scans) is a placeholder made of Enveda-180 training copies, so it shows what an Enveda-like board would look like, not the board itself. I size the ceiling under two priors:

- **(a) Enveda-like board:** the visible placeholder's acquisition mix, which Enveda-series reproduces.
- **(b) Probe-fitted pool mixture:** kaggle-v8's chemistry weights on W1's own acquisitions. These weights fit the pool × PubChem-absent mixture to the public probes; they do not model ion mix or mass.

| Share of queries | (a) visible placeholder | (b) W1-chemistry | H1 |
| --- | ---: | ---: | ---: |
| any carrier scan (Na, NH4, K, Cl, formate) | 9.5% | 34.2% | 48.7% |
| no protonated or deprotonated scan | 2.25% | ≈12% | — |
| any [M+Na]+ / pure [M+Na]+ | 4.0% / 1.25% | 16.6% / ≈2% | — / 13.6% |
| neutral mass ≥550 Da | 0% (range 246–439 Da) | 14.9% | 31.8% |

I post-stratified v7-fix's per-query RR to (a) by exclusive ion class: any carrier scan; otherwise positive-only, negative-only, or both polarities (`board_ion_mix.py`, CPU job 29549; about 2 s of compute after 11.8 min queued behind a priority-3 drain).

| Panel | Class | n | Panel share | RR | Share under (a) | Excess under (a) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| W1 chemistry | positive only | 1,356 | .420 | .744 | .645 | +.0081 |
| W1 chemistry | negative only | 284 | .104 | .776 | .0625 | −.0012 |
| W1 chemistry | both polarities | 379 | .134 | .793 | .1975 | −.0071 |
| W1 chemistry | any carrier | 731 | .342 | .755 | .095 | +.0002 |
| H1 | positive only | 39 | .253 | .436 | .645 | +.0109 |
| H1 | negative only | 40 | .260 | .641 | .0625 | −.0118 |
| H1 | any carrier | 75 | .487 | .444 | .095 | +.0009 |

The query bag carries the ion type's cost. On W1-chemistry, carrier queries rank better than positive-only protonated ones (.755 vs .744), because most of them also hold a protonated scan. Only the bags with no protonated scan fall behind: .714, or .640 when pure [M+Na]+. A perfect carrier reader can lift at most those bags to the protonated rate:

- **(a):** 2.25% × (.744 − .714) ≈ +.0007, or +.004 at H1's pure-Na gap (1.25% × (.485 − .199)).
- **(b):** ≈12% × (.744 − .714) ≈ +.004; pure Na ≈2% × (.744 − .640) ≈ +.002.
- **H1:** larger, but H1 is Orbitrap. There even the full lattice explains only .624 of the Na TIC, so a grammar cannot reach that gap.

The ≥550 Da modes cost nothing under either prior: heavy queries rank better than the panel (W1-chem .781 vs .758) and the overflow does not move rivals apart.

Decision: the Forward-v4.0 carrier-grammar extension gets no fit. Its board ceiling is about +.004 at perfection under either prior. That is below one paired standard error on 400 bags, before composition shrinks it further. None of the four audited modes justifies serving work. The ion-mix shift between panels and an Enveda-like board is itself a finding. Under (a), W1-chem's 34% carrier and 15% heavy weight would misweight arm comparisons whose effects depend on acquisition.
