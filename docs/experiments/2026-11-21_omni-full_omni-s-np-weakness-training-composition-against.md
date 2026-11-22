---
date: 2026-11-21
line: omni-full
arm: omni-s-np-weakness-training-composition-against
status: legacy
result: pre-registration only: omni-kin2 NP weakness, training composition vs architecture vs information profile (S1, S2, memo); predicts S1 non-e180 RR gap +.15 to +.30 persisting after information matching; read in the results record
topics: omni, np-chemistry, training-recipe
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 26601 at b2b89c7b
---
### 2026-11-21 · omni-full: omni's NP weakness, training composition against architecture · pre-registration

Regime: omni-kin2's own reads (`runs/omni/ladder/omni-kin2`, EMA step 2822, u alone, `casmi.e2s.kread`'s definitions), not bench. The lead asked for the separating test after the omnidom red team. Same lab and instrument, np reads .13 against e180's .77 like-for-like, and the board is NP-heavy timsTOF. Requested: predictions for both readings with what each implies, plus a control for spectra per molecule and peaks per spectrum at matched NP-likeness (an information-profile reading that is neither).

**Sets** (molecule level, all read by omni-kin2 at its last checkpoint):
- S1: 882 validation molecules (`data/splits` validation; `casmi.e2s.ksel`). Held out from fwd-v2, kin2 and omni, so trained on at no stage. Fit is own RR against the "all" rivals (about 64 same-formula database rows chosen by the s0 tower, plus 32 generated), swap RR (donors' spectra), and margin per spectrum.
- S2: 4,920 members of 1,000 held kgroups lists. fwd-v2 trained on their spectra; kin2 and omni did not. Own RR, swap RR and margin.
- memo: 1,000 R members of training lists, trained at every stage. Own RR and margin.

**Covariates** (`data/tmp/omnifull_20261120/omnifit_prep.py`, `omnifit/covariates.parquet`; no fit numbers looked at):
- NP-likeness (RDKit NP_Score) and heavy atoms.
- e180 (libs == [enveda-180]).
- The read's spectra: count, and per spectrum peaks and normalised entropy.
- Exposure against kgroups' 262,318 members minus S2's (what omni's lineage trained on): nearest neighbour, and members and their spectra at Tanimoto ≥ .5 / ≥ .7. A molecule never counts as its own neighbour (by mol id or metric key).

**Known going in** (descriptives, `omnifit_desc.log`):
- **No e180 molecule is NP-like.** The e180 molecules are synthetic or mid, with about 243 peaks per spectrum against public spectra's 25-50. A pooled synthetic-against-NP gap would be e180 acquisition against public acquisition, so the primary scope is non-e180.
- Within non-e180, by chemistry bin (synthetic NP-likeness < -0.5, NP-like > 1):

  | set | synthetic | NP-like |
  |---|---|---|
  | S1 | 115 | 237 |
  | S2 | 684 | 275 |
  | memo | 147 | 44 |

- NP-like non-e180 molecules have *richer* spectra than synthetic ones: peaks 45 against 28 (S1), 50 against 27 (S2); entropy .71 against .59. Spectra per molecule are about 3.4 against 3.4.
- NP-like non-e180 molecules have *denser* training neighbourhoods. The median spectra of members at ≥ .7 is 10 against 0 (S1) and 13 against 0 (S2). 64-85% of synthetic ones have no member at ≥ .7, against about 33% of NP-like ones.
- So among public molecules, omni's lineage saw *more* close NP-like neighbours than close synthetic ones. Composition in the lead's sense lives at the level of the whole mix (67% e180-flagged members, all synthetic, peak-rich), not local scarcity.

**Reads** (`omnifit.py`; primary scope S1 non-e180, then S2 and memo; "all" beside):
- R1, the gap: synthetic minus NP-like mean, for RR and margin.
- R2, information profile: the gap with NP-like reweighted to synthetic's joint distribution of peaks tercile × entropy tercile × spectra count (and peaks × count alone). Also heavy atoms, and swap RR (structure-only list difficulty).
- R3, exposure:
  - The gap within each exposure bin (spectra at ≥ .7: 0, 1-20, > 20) and reweighted to synthetic's bin distribution.
  - Dose-response: within NP-like and within synthetic, RR and margin regressed on log(1 + spectra at ≥ .7), alone and with peaks, entropy, spectra count and heavy atoms.
- R4, the exposure ladder: the margin gap on memo (trained) and S2 (trained by fwd-v2 only) against S1 (never trained).

**Predictions:**
- R1: S1 non-e180 RR gap of at least +.10, point +.15 to +.30.
- R2: after peaks × entropy × count, at least 75% of the RR gap remains. NP-like spectra are richer, so matching may grow it.
- R3:
  - NP-like dose-response (RR per log unit, controlled) within -.02 to +.03.
  - The gap stays above +.05 in every exposure bin with at least 10 molecules on each side.
- R4: memo's margin gap is at least half S1's.

**What each reading predicts and implies:**
- **Composition** (NP-like members underweighted or too few against the e180 mass):
  - Predicts: NP-like dose-response clearly positive (lower bound above 0); the gap in the densest bin at most half the sparsest bin's; memo's margin gap under half S1's (NP chemistry fits once trained on).
  - Implies a data-side fix for omni-scale's m1: sample by chemistry so NP-like members are not swamped by the e180 mass, and add NP spectra.
- **Architecture** (omni cannot express NP chemistry at matched exposure):
  - Predicts: the gap survives R2 (at least 75%); NP-like dose-response flat (upper bound under +.03); the gap present in every exposure bin; memo's gap at least half S1's.
  - Implies a model-side fix. These reads cannot separate it from *identifiability*: NP isomers (positional glycosides, stereo and regio variants) may be less separable from MS/MS by any model. Separating those needs another model's read on the same S1 lists.
- **Information profile** (NP spectra carry information differently):
  - Predicts: R2 removes at least half the gap.
  - Implies neither data nor architecture: spectrum handling.
- Anything else is reported as mixed.
- My lean: architecture or identifiability 60%, composition 25%, information profile 15%. The reasons are omnidom's flat nn_other and the denser NP neighbourhoods above.

**Caveats fixed in advance:**
- The dose-response is observational. Neighbour-rich NP families (lipids, glycoside series) may be intrinsically harder, which would push the slope down.
- Morgan saturation on lipid homologues inflates their exposure.
- memo has 44 NP-like non-e180 molecules, so R4 is low-powered.
- S1's 882 have one drawing per truth, so the np drawing split does not arise here.

**Price.** CPU only: covariates 855 CPU-s, 1.22 GB (done); the read a few minutes, under 2 GB.

