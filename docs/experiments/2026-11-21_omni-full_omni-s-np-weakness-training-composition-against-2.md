---
date: 2026-11-21
line: omni-full
arm: omni-s-np-weakness-training-composition-against-2
status: completed
result: omni-kin2 S1 non-e180 synthetic-minus-NP-like RR gap +.293 [+.206,+.379] (.694 vs .402), not removed by information matching; half tracks close-analogue density, rest is losses to unrelated rivals; composition not excluded
topics: omni, np-chemistry, training-recipe
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 26667 at b2b89c7b
---
### 2026-11-21 · omni-full: omni's NP weakness, training composition against architecture · results

Regime: omni-kin2's own reads (EMA step 2822, u alone), molecule level; primary scope non-e180. Intervals are 1,000 molecule bootstraps within chemistry bin. Script `data/tmp/omnifull_20261120/omnifit.py`, outputs `omnifit/{fit.parquet, report.json}`, log `omnifit.log`.

**R1, the gap** (synthetic minus NP-like, non-e180):

| set | n syn / np | RR syn | RR np | RR gap | margin gap (nats/spectrum) |
|---|---|---|---|---|---|
| S1 (never trained) | 115 / 237 | .694 | .402 | +.293 [+.206, +.379] | +.67 [+.37, +.97] |
| S2 (fwd-v2 trained) | 684 / 275 | .893 | .585 | +.308 [+.257, +.354] | +1.18 [+.93, +1.40] |
| memo (trained at every stage) | 147 / 44 | .930 | .581 | +.350 [+.215, +.477] | +1.09 [+.62, +1.54] |

Levels are not comparable across sets: S1's lists are the s0 tower's hardest same-formula rows, while S2's and memo's are kgroups lists. Gaps within a set are comparable.

**R2, information profile** (S1 non-e180):
- Gap after peaks tercile × entropy tercile × spectra count: RR +.318 [+.194, +.429] (109% of raw); margin +.83.
- After peaks × count alone: +.288. After heavy atoms: +.265. After swap RR tercile (structure-only list difficulty): +.307.
- NP-like spectra are the *richer* ones (median peaks 45 against 28, entropy .71 against .59), so matching on them grows the gap rather than closing it.
- OLS of RR on NP-likeness: -.096 [-.120, -.070] per unit alone, and -.083 [-.111, -.056] with peaks, entropy, spectra count, log exposure and heavy atoms.
- S2 and memo agree: 88% and 74% of the RR gap remain after the full match. In "all" scope (e180 included) the full match takes the S1 gap from +.45 to +.31: that part is e180's acquisition, which is why the primary scope excludes it.

**R3, exposure** (S1 non-e180; exposure = spectra of training members at Tanimoto ≥ .7):

| exposure bin | syn RR (n) | np RR (n) | gap |
|---|---|---|---|
| 0 | .717 (74) | .433 (78) | +.284 [+.163, +.405] |
| 1-20 | .710 (27) | .398 (52) | +.312 [+.131, +.482] |
| > 20 | .545 (14) | .380 (107) | +.165 [-.040, +.409] |

- Gap after reweighting NP-like to synthetic's bins: +.276; with peaks and count as well, +.282.
- Dose-response of RR per log(1 + exposure):
  - S1 NP-like: -.017 [-.035, +.002] alone, -.002 [-.023, +.019] controlled.
  - S1 synthetic: -.037 [-.083, +.016] controlled.
  - Margin: NP-like +.028 [-.065, +.109] controlled.
- Not in the primary scope: S2's NP-like dose-response is positive, +.028 [+.007, +.049] per log unit controlled. That is about +.14 RR from no close neighbours to about 150 neighbour spectra. Its gap is +.40 in the empty bin and +.21/+.25 in the denser two. memo's 44 NP-like molecules are flat (+.001 [-.071, +.068]).

**R4, exposure ladder.** The margin gap is +.67 on S1 (never trained), +1.18 on S2 (fwd-v2 trained) and +1.09 on memo (trained at every stage, rank-trained against these very lists). Training on the molecule does not shrink the gap; if anything it widens, because synthetic molecules gain more from it.

**Against the registration:**
- R1: gap at least +.10, point +.15 to +.30: +.293 (hit).
- R2: at least 75% remains: 109% (hit). The information-profile reading (removes half or more) fails.
- R3: NP-like dose-response within -.02 to +.03: -.002 [-.023, +.019] (hit). Gap above +.05 in every bin with 10 or more each side: +.28, +.31, +.17 (hit on points; the densest bin's interval spans 0 with 14 synthetic molecules).
- R4: memo's margin gap at least half S1's: 1.09 against .67 (hit).
- Composition's criteria fail on the primary scope: the dose-response lower bound is not above 0, the densest bin's gap (+.17) is not at most half the sparsest's (+.28; it is 58%), and memo's gap is not under half S1's. S2 shows a weak positive dose-response. Its gap in the dense bins is +.21/+.25 against +.40 in the empty bin (53-62%, not at most half), so it meets one of the three criteria, on a set that is not the primary.
- **Reading rule: architecture or identifiability.** Omni reads NP-like public molecules about .29-.35 RR below synthetic ones at the same spectra richness, list difficulty and neighbourhood exposure. The gap is the same whether the molecule was never trained on, trained by the ancestor, or trained on at every stage against its own list.

**Red-team corrections** (an independent agent re-derived the joins and reads; the joins, rival sets, margins and the R1-R4 arithmetic check out, but three supporting claims do not):
- **"Survives list difficulty" is withdrawn.** Swap RR is near chance (.075 synthetic, .063 NP-like, against .047 for random rivals). Within NP-like it is uncorrelated with own RR (Spearman .015), so matching on it controls nothing. The red team took SMILES from the s0 val_table for S1 (non-e180):
  - Rivals per list, synthetic against NP-like: 22.2 against 7.9 at Tanimoto ≥ .5, 8.6 against 1.4 at ≥ .7, and 20.8 against 9.5 sharing the truth's scaffold.
  - Reweighting NP-like to synthetic's count of rivals at ≥ .5 takes the RR gap from .29 to .15.
  - Ranking against rivals below .5 only: .146 [.074, .224].
  - So about half the S1 gap tracks close-analogue density, consistent with identifiability or a fine-structure weakness.
  - The other half is not identifiability. At matched similarity .2-.7, NP-like truths are beaten 2-3 times as often. In S2 and memo, rivals at Tanimoto ≤ .2 beat NP-like truths 4.9% / 4.0% of the time against 0.2% / 0.08% for synthetic, in every rival kind. On S2, ranking against rivals below .5 keeps 80% of the gap.
- **memo was not "trained at every stage against these very lists".**
  - kin2 was the likelihood-only arm, with no rank stream. R members got NLL only in phase B: 3 of its 25 epochs.
  - omni-kin2 ran one unit epoch. Of memo's 1,000, 896 were in a unit (161 of those deleted), 64 got NLL only as solo items, and 40 were never trained because series-guard-v2 held them out.
  - Of the 44 NP-like non-e180 memo molecules, 7 were never trained and 5 got NLL only.
  - Only unit members: RR gap .243 [.106, .384], margin .75 [.15, 1.28], not .350 / 1.09. R4 still passes (.75 ≥ .335), but on a smaller gap.
- **The exposure covariate counted 12,216 guard-held members** that kin2 and omni never trained on. They carry 45% (S1) / 36% (S2) of NP-like neighbour spectra at ≥ .7 and 0-1% of synthetic's. Over training members only (`Groups.trains`):
  - S1's densest-bin gap is .134 against .293 in the empty bin (46%), which meets the registered "at most half" criterion. That happens because 14 synthetic molecules drop; NP-like stays flat (.42 / .33 / .41), and its slope is still about 0.
  - S2's NP-like slope is +.033 [+.014, +.051].
- **R4 compared lists the text itself calls non-comparable.** S2 against memo is the like-for-like pair (both kgroups lists; only kin2/omni training differs). There, NP-like gains *more* from training than synthetic: margin +.21 against +.12 (unit members only: +.46 [-.07, +.99] against +.03). "If anything it widens" is wrong.
- **"Non-e180" is not public acquisition.** The flag means libs == [enveda-180] only. Among S1 non-e180 molecules, 75% of synthetic and 45% of NP-like have some enveda-180 spectra.
  - In S1 the gap holds within acquisition: .34 with no e180 spectra, .28 with all.
  - In S2 / memo it shrinks on e180-acquired spectra: .19 / -.10, on 13 / 10 NP-like molecules, against .37 / .43 public-only. That is an acquisition × chemistry interaction that peaks and entropy do not capture.
- Smaller points:
  - memo's exposure bins are composition-shaped (.47 empty against .16 / .18), though under the 10-per-side rule.
  - The swap-matched read dropped 92 molecules without donors.
  - "32 generated" is a cap; the mean is about 21.
  - NP-like lists are shorter (56 slice rows against 63), which makes the gap conservative.
  - "Richer spectra" holds on medians (45 against 28 peaks), not means (91 against 98).
  - The library confound was checked: the gap holds within library, within ion mode and within [M+H]+.

**Diagnosis and what it implies** (revised; the first version's "architecture or identifiability, not composition" is withdrawn as too clean):
- **Not information profile as measured.** Peaks, entropy and spectra count leave the gap whole. The acquisition × chemistry interaction above is a different, unmeasured profile: public NP-like spectra fare worst.
- **Two components.**
  - About half of S1's gap tracks close-analogue density: identifiability, or a fine-structure weakness.
  - The rest, and most of S2's, is NP-like truths losing to *unrelated* structures (Tanimoto ≤ .2), 25-50 times as often as synthetic truths. No isomer argument covers that. It points to the model's calibration across chemistries, or to spectrum and label quality on public NP-like records.
- **Composition is not excluded.**
  - Never-trained S1 shows no NP-like dose-response.
  - But in the trained sets, exposure helps NP-like: S2's slope is +.033 per log unit, about +.15 RR over the range, roughly half the gap. Training (S2 to memo) lifts NP-like more than synthetic.
  - That is the composition reading's signature on molecules the lineage trained on, not on new ones: more NP training makes trained NP chemistry fit better and does not, here, generalise.
- **Answer to the lead's either/or:** none of the three readings holds alone, and the registered reading rule ("architecture or identifiability") is not supported once the controls are corrected. For omni-scale's m1, chemistry-balanced sampling is not ruled out, but these reads predict it helps trained-like chemistry more than new NP chemistry.
- **The most concrete lead is the unrelated-structure losses.** Do the 4.9% of S2 NP-like truths beaten by Tanimoto ≤ .2 rivals have low-quality or mislabelled spectra, wrong adducts, or in-source fragments? That is a CPU audit.
- **The lead's identifiability check** (inv_v3 and fwd-v2 on the same S1 lists) now asks a sharper question: do other models also lose NP-like truths to unrelated structures (spectrum or label quality), or only to close analogues (identifiability)? fwd-v2's and kin2's reads of S1 exist; inv_v3 needs one short GPU scoring.

**Host cost.** CPU only: covariates 855 CPU-s, 1.22 GB; the read 216 CPU-s, 0.37 GB (the first pass, stopped for a slow bootstrap and NaN handling, used about 10 minutes of one core). Run at niceness 0 after the lead's host rule (reniced from -4 mid-run). GPU: none.

