---
date: 2026-11-22
line: omnirow
arm: isomer-discriminator
status: completed
result: "no reference-free read separates W1's inseparable near-isomer pairs beyond omni's .618: the fragment LightGBM .574 [.475, .667] (.611 capped at 128 peaks), the zero-shot inverse f844f216 .618 [.500, .724] (paired vs omni .000 [-.145, +.145]), their fixed sum .684 [.579, .789] (+.066 [-.079, +.211]); the margin is shown neither a bound nor an artifact. The inverse scores a bag as the mean of its spectra; weak peaks inside the 128 cap carry the near-isomer signal (all - strong +.056 [+.004, +.109] W1 >= .6), peaks past the cap nothing measurable; high-CE spectra alone lose .040. At Tanimoto >= .8 inseparable (12 pairs) inverse .75 against omni .25""
topics: np-chemistry, omni, forward-model
---

## 2026-11-22: isomer-discriminator (omnirow)

**Question (lead).** npchem's isomer-separability record
(`2026-11-22_npchem_isomer-separability`) puts 56–60% of omni's near-isomer losses on "inseparable" pairs. Inseparable
there means an entropy margin of .10 or less between single measured spectra, against replicate noise. That bounds
one fixed similarity function, not the information in the query's spectra. So: on the same pairs, does a learned,
structure-aware, pairwise discriminator, given the query's whole bag of spectra, separate truth from rival well above
the margin? If so, which information carries it?

**Already in npchem's data** (computed from `separability_w1.parquet` before any model):
- The entropy-margin read is an oracle. It needs a measured replicate of the truth beside the rival's spectrum.
  Read as a discriminator (margin > 0), its AUC is .803 at Tanimoto ≥ .6 (195 classified pairs) and .886 at
  ≥ .8 (35).
- omni (kin2, no references) wins .744 of the 262 ≥ .6 pairs and .600 of the 45 ≥ .8 pairs.
- On the 81 inseparable ≥ .6 pairs, omni wins .617 ± .054, about 2.2 SE above chance. The 13 inseparable ≥ .8
  pairs give .31 ± .13.
- So the margin label is not an information bound at ≥ .6. omni already extracts information from pairs it calls
  inseparable. At ≥ .8 the read is too small to say.

**Pairs (evaluation; nothing trained on them).**
- **W1:** npchem's 262 (query, rival) pairs at Tanimoto ≥ .6 (45 at ≥ .8) over 194 queries, with the separable
  and inseparable split at entropy margin .10 on the 195 classified pairs.
- **Intensity-ceiling np:** `ceiling/other-lib/pairs.parquet`, np pool, the 181 queries with a shared-fragment
  rank. The rivals are random catalogue isomers (mostly distant), up to 64 per query. AUC is per query (the mean
  over its rivals), then the mean over queries, as that record reads it. omni on the same pairs: ll .873, total
  .895. The ceiling's rank is .672.

**Discriminator (the fastest credible version; CPU, no GPU minutes).**
- **Input:** the query's bag of measured spectra (every scan, every collision energy, both polarities where a bag
  has them, every peak up to the precursor, weak ones included) and the two candidate structures.
- **Structure-aware evidence:** each candidate's bond-cleavage fragments (`casmi.fragments`, up to 3 cuts, the
  molstore featuriser's enumeration). Each peak is explained at its cheapest fragment ion: fewest cuts, then
  fewest H shifts (−2..+2), within max(10 ppm, 3 mDa).
- **Features per candidate:** the intensity-weighted (sqrt) and count shares of peaks explained at ≤ 1, 2 or 3
  cuts with no H shift, and at any shift; and the mean cost of the explained intensity.
  - Each is computed over all peaks, strong peaks (a spectrum's 5 most intense) and weak peaks (the rest).
  - Each is also computed over the bag's low- and high-energy halves, plus their difference: the cross-energy
    trend.
  - And by polarity.
- **Model:** a pairwise LightGBM on feature(A) − feature(B), each pair also entered swapped, with bag context (spectra,
  peaks, energies) beside it. Its score is P(A is the truth).
- **Training:** roster training bags (`Roster.queries("train")`), sampled across libraries. Each truth is paired
  with its catalogue's nearest isomers (Tanimoto ≥ .4, up to 8) and 4 random ones.
- **Family split:**
  - A training bag is dropped when it shares a kgroup with any evaluation query.
  - It is also dropped when its truth's ik14 is an evaluation truth or rival, or its truth sits at Tanimoto ≥ .6
    to any evaluation truth or rival.
  - Model choices are made by kgroup-grouped cross-validation on training bags alone.
- **Attribution:** each ablation retrains on fewer features:
  - no weak peaks;
  - energies pooled (no low/high halves, no trend);
  - intensities dropped (counts only);
  - one polarity (where any bag has two).
- **Stage 2, only if stage 1 is ambiguous:** add the inverse's per-spectrum scores (f844f216 holds W1 out).
  Training then moves to inverse-held bags (np-series). That needs about 10–20 GPU-min.

**Prediction (before any feature is computed).**
- W1 ≥ .6: AUC .66 [.58, .74]. That is below omni's .744 and well below the margin oracle's .80, which reads a
  replicate.
- W1 inseparable ≥ .6 (81 pairs): .58 [.47, .68]. W1 ≥ .8: .58 [.42, .72].
- Intensity-ceiling np (distant rivals): .80, below omni's .895 and above the ceiling's .672.
- Attribution: weak peaks are worth ≤ .02 and energy splits ≤ .02. Polarity can't be read: bags are almost all
  single-mode.
- Lean: a fragment-cost discriminator recovers part of omni's skill. It does not beat omni on the near isomers.

**Decision rule.**
- **The wall is a metric artifact** if the discriminator's AUC on W1's inseparable ≥ .6 pairs has a 95%
  pair-bootstrap lower bound above .60, or if it beats omni on them by over 2 SE (paired). Then the ablation that
  costs most names the information.
- **Below that,** stage 1 can't say the wall is real: a weak model can't show absence. Stage 2 runs, and the record
  reports both against omni.
- **The ≥ .8 read** (45 pairs, 13 inseparable) is reported, not decided on.

### Stage 1 result (2026-11-22)

`scripts/omnirow/isomer_disc.py` (`pairs`, `train`, `feats`, `fit`, `report`), CPU only; outputs in
`data/tmp/omnirow_20261122/isodisc/`.

**What ran.**
- **Training:** 55,244 pairs over 7,945 roster training bags after the family split (8,000 drawn across 9
  libraries). 11,833 pairs are at Tanimoto ≥ .6 and 5,074 at ≥ .8.
- **Features:** 126 per candidate.
- **Two departures from the design:**
  - **Charge carriers by adduct:** each spectrum's fragments are read with its polarity's H carrier and with its
    adduct's own (Na, NH4, K, Cl, formate, acetate). W1 has sodiated bags that read as unexplained without it.
  - **Peak cut:** peaks within 1.5 Da of the precursor, or above it, are not read.
- **CV:** kgroup-grouped 5-fold CV AUC .923 on the training pairs. That is mostly the easy random rivals.

**Discriminator AUC.** P(truth) > .5, ties half. W1 is read per pair with a pair bootstrap, as registered; the
ceiling set per query, then over queries. "omni" is kin2's total win on the same pairs, and Δ is paired. The
oracle is the margin read (m_e > 0) on W1 and the shared-fragment ceiling rank on the np set.

| stratum | pairs | disc | 95% | omni | disc − omni | oracle |
|---|---|---|---|---|---|---|
| W1 ≥ .6 | 262 | .576 | [.521, .628] | .744 | −.168 [−.239, −.099] | .800 |
| W1 ≥ .6 separable | 114 | .618 | [.544, .693] | .789 | −.171 [−.268, −.070] | 1.000 |
| **W1 ≥ .6 inseparable** | 81 | **.574** | **[.475, .667]** | .617 | −.043 [−.179, +.099] | .519 |
| W1 ≥ .8 | 45 | .578 | [.456, .689] | .600 | −.022 [−.178, +.133] | .886 |
| W1 ≥ .8 separable | 22 | .773 | [.659, .886] | .727 | +.045 [−.114, +.205] | 1.000 |
| W1 ≥ .8 inseparable | 13 | .462 | [.231, .692] | .308 | +.154 [−.192, +.500] | .692 |
| ceiling np (181 q) | 1,170 | .722 | [.669, .771] | .895 | −.173 [−.223, −.127] | .672 |

- **Against the prediction:**
  - W1 ≥ .6: .576, below the predicted .66 [.58, .74].
  - Inseparable: .574, against the predicted .58.
  - ≥ .8: .578, against the predicted .58.
  - Ceiling np: .722, below the predicted .80. It is above the ceiling's .672: the discriminator reads no
    reference spectrum, and the ceiling's rank does.
- **Decision rule: not met.** The inseparable lower bound is .475, not above .60. The discriminator does not beat
  omni (−.043 ± about .07). So stage 1 can't call the wall a metric artifact, and, as registered, it can't call it
  real either.

**Ties.** 52 of the 262 W1 pairs (20%) get identical features, so p = .5. Every peak is explained the same way by both
structures: positional isomers (a sugar or methoxy on another position) share every fragment formula up to 3 cuts.
Excluding ties, the discriminator wins .595. A formula-level read is blind to these pairs by construction; only a
model of which bonds break (intensities) can see them. On the ceiling set, ties are 1.3%.

**Ablations** (each retrained on fewer features; arm minus full, paired by pair key):

| arm | W1 ≥ .6 | W1 inseparable | ceiling np |
|---|---|---|---|
| no weak peaks (strong only) | −.132 [−.183, −.078] | −.272 [−.377, −.167] | −.014 [−.052, +.025] |
| energies pooled | −.032 [−.071, +.006] | −.006 [−.068, +.056] | −.015 [−.044, +.012] |
| counts only | −.044 [−.103, +.017] | −.037 [−.148, +.074] | −.095 [−.147, −.045] |
| no polarity split | −.015 [−.048, +.017] | −.031 [−.086, +.019] | +.009 [−.013, +.034] |

Post hoc, after the registered arms were read: **weak peaks only** gives W1 ≥ .6 .536, inseparable .593 [.494, .685]
and ceiling np .666.

- **Weak peaks.** On the inseparable pairs the strong-only arm reads .30, significantly below chance; weak only reads
  .59 and full .57.
  - That fits what "inseparable" selects. The two structures' measured spectra agree in their strong peaks (that is
    what a small entropy margin means). So the strong-peak explanation, learned on ordinary isomers, points the wrong
    way on these pairs.
  - Whatever separates them sits in the weak peaks, about .59, and that is not significant.
  - On the ceiling's distant rivals, weak peaks add nothing (−.014): the strong peaks carry it.
  - The prediction "weak peaks worth ≤ .02" holds on ceiling np and fails on W1.
- **Energies:** worth ≤ .03 everywhere. That fits the prediction.
- **Intensity weighting:** worth .095 on ceiling np and inside noise on W1.
- **Polarity:** "unreadable" was wrong. 61 of 194 W1 bags and 68 of 181 ceiling bags have both polarities. The split
  is worth ≤ .03 and inside noise.

**Reading.** A cheap structure-aware read of the query's whole bag, with no references, recovers .57 on
the inseparable ≥ .6 pairs. That is the same level as omni's .617, and it beats the margin oracle's .519 on the same
pairs. Its interval covers chance, so this does not show information beyond the margin. Both models beat the margin's
own read, so it doesn't show the margin is a bound either. On these pairs a formula-level read is limited by
positional isomers and by strong peaks that agree, not by a lack of bag spectra.

### Stage 2, registered before scoring (2026-11-22)

**Design.**
- **Model:** the served inverse, f844f216 (`runs/inverse/guarded-w1-whole-source-v2`), zero-shot. Nothing is
  trained here, so the inverse's training set can't leak through a fitted head.
- **Inputs:** the eval bags' 962 spectra are copied into three small stores:
  - all peaks;
  - strong (each spectrum's 5 most intense below the precursor margin);
  - weak (the rest below it).
  - The precursor region is kept in all three.
- **Queries:** each bag whole, and each of its spectra alone, scored for every candidate of its pairs (`inv_inputs`,
  `inv/score.sh`).
- **Read:** the pair's win on `joint_mean` (and `xe_mean` and `inv_mean`, reported), by stratum as above.
  - The CE read compares the bag's low-energy and high-energy spectra alone against the whole bag.
  - The polarity read compares a single polarity against the whole bag, on the bags that have both.

**Leakage.** 11 of the 194 W1 truths and 189 of the 257 W1 rivals with a corpus record are inverse training
molecules (the rivals have measured spectra by construction). Of the ceiling set, 19 of 181 truths and 727 of 969
rivals are.
- So the read drops pairs whose truth was trained.
- A trained rival tilts the read toward the rival, so the read is conservative for the truth.
- The ceiling set is reported, not decided on, because the inverse's np-series exclusion is of the bench's truths,
  not these.

**Prediction.**
- W1 ≥ .6: joint .66 [.58, .73].
- Inseparable ≥ .6: .56 [.45, .67].
- ≥ .8: .55 [.40, .70].
- Peaks: all minus strong-only is +.04 on W1 inseparable. Weak-only is .55 on W1 ≥ .6.
- Energy and polarity: a single CE half or polarity loses ≤ .03 against the whole bag.
- Lean: the inverse lands near omni, below it on all W1 ≥ .6 and inside noise on the inseparable pairs. It does
  not show the wall to be an artifact.

**Decision rule (as stage 1).** The wall is a metric artifact if the inverse, or the mean of its standardised
pair margin with stage 1's logit (fixed equal weights, nothing fitted), has an inseparable ≥ .6 lower bound above .60
or beats omni by over 2 SE paired. Otherwise the record concludes: at these pair counts, no reference-free read we
have (omni, the inverse, a fragment discriminator) separates the inseparable pairs measurably beyond omni's .62, and
the margin is not shown to be a bound.

### Peak truncation (lead's addition to stage 2; 2026-11-22, post hoc)

**What the models ingest.** All three read each spectrum's top 128 peaks by intensity, with no intensity floor:
- omni: `PackedSpectra`, `max_peaks` 128 (`FWD_V2_PACKING`; the kgroups pack's longest spectrum is 128 peaks), sqrt
  weights.
- f844f216 and S1-P: the encoder takes 128 peaks (`spectrum_peaks`, `max_peaks` 128 in both configs). The cross
  head's peak queries are the top 64 of those (`cross_peaks` 64).
- Upstream, the corpus store itself keeps at most 512 peaks a spectrum.

**What the caps cut.** Weak peaks are those under 1% of the base peak. Shares are of the weak peaks' count and
sqrt-intensity mass:

| bags | spectra | peaks/spectrum median (p90) | weak share of peaks | over 128 peaks | weak cut at 128: count, sqrt mass | at 64 (cross head) | bags losing any weak peak at 128 | per-bag median cut at 128 |
|---|---|---|---|---|---|---|---|---|
| W1 | 508 | 80 (512) | .83 | .43 | .68, .48 | .86, .71 | .54 | .39 |
| W1 inseparable | 187 | 275 (512) | .90 | .65 | .71, .50 | .89, .74 | .76 | .70 |
| ceiling np | 458 | 142 (512) | .75 | .53 | .68, .58 | .87, .79 | .72 | .52 |

So the models truncate most weak peaks, and the inseparable bags most of all (dense spectra).

**Does the cut lose stage 1's signal?** Stage 1 was rerun with every bag cut to its top 128 peaks
(`ISODISC_MAX_PEAKS=128`; training and evaluation alike; `isodisc_top128/`). Top-128 minus uncapped, paired:

| arm | W1 ≥ .6 | W1 inseparable | ceiling np |
|---|---|---|---|
| full | +.046 [+.006, +.086] (.576 → .622) | +.037 [−.056, +.130] (.574 → .611) | +.010 [−.008, +.029] |
| strong only | +.124 [+.092, +.156] | +.204 [+.148, +.259] (.302 → .506) | +.016 [−.003, +.034] |
| weak only | −.002 [−.046, +.040] | −.037 [−.142, +.056] | −.016 [−.038, +.004] |

- **The weak peaks past rank 128 carry nothing measurable for this read.** The weak-only arm doesn't move. With the
  cap, full is better, not worse.
- **Correction to stage 1's weak-peak reading.** The strong-only arm's features are identical under the cap (the
  top 5 are inside the top 128); only the bag context `peaks_med` changed. Its .30 on the inseparable pairs was
  therefore the peak-count context, not strong peaks pointing the wrong way:
  - the inseparable bags are denser (median 275 peaks against 80 for all of W1);
  - a model conditioned on peak count misreads them, as `docs/model.md` notes for S1-P ("reads peak density as an
    acquisition cue").
  - With the count capped, strong only reads .506. Full minus strong-only is then +.105 on the inseparable pairs.
  - Withdrawn: "the strong-peak explanation points the wrong way on these pairs".
  - What remains: weak peaks within the top 128 add something over the top 5 alone (full .611 against .506 under the
    cap). Within noise, nothing past the cap does.
- **Lever.** On this read, lifting the 128 cap is not the lever: the cut peaks carry no measurable signal for a
  fragment-explanation read. A model that reads peak count as context is fragile to density instead (the .30). So
  the bag model's lever, if any, is density invariance, not more peaks.
- A stronger learner could use what this one can't. The inverse stage 2 reads all, strong and weak stores, all
  inside its own 128 cap.

### Stage 2 result (2026-11-22)

**Run.** mlq 23292 scored the eval bags through f844f216 zero-shot (`inv/score.sh`; 76 s, anon peak 2.1 GiB, fp32).
The read is `isomer_disc.py inv_report` (`inv/report.parquet`, `inv/contrasts.parquet`). 131 pairs with an
inverse-trained truth are dropped, which leaves W1 ≥ .6 at 248 pairs (76 inseparable) and the ceiling set at 1,035.
Wins are on `joint_mean`, with ties counted as half. Intervals are 95% pair bootstraps (query bootstraps on the
ceiling set). Every "− omni" difference is paired on the same pairs.

| read | W1 ≥ .6 | − omni (.754) | W1 inseparable | − omni (.618) | W1 ≥ .8 (41) | ≥ .8 inseparable (12) | ceiling np |
|---|---|---|---|---|---|---|---|
| inverse, whole bag | .621 [.560, .681] | −.133 [−.206, −.056] | .618 [.500, .724] | .000 [−.145, +.145] | .659 | .750 (omni .250) | .799 [.751, .845] |
| inverse xe_mean | .633 | −.121 | .632 | +.013 | .659 | .750 | .809 |
| inverse inv_mean | .569 | −.185 | .605 | −.013 | .634 | .750 | .753 |
| inverse + stage 1 (fixed z-sum) | .645 [.585, .706] | −.109 [−.181, −.032] | .684 [.579, .789] | +.066 [−.079, +.211] | .659 | .833 | .792 |

Paired contrasts (`contrasts.parquet`; win of read a − read b, on the pairs both read):

| contrast | W1 ≥ .6 | W1 inseparable |
|---|---|---|
| all peaks − strong only | +.056 [+.004, +.109] (.565) | +.118 [−.013, +.250] (.500) |
| all peaks − weak only | +.052 [+.004, +.101] (.569) | +.066 [−.026, +.158] (.553) |
| low-CE spectra alone − bag | +.005 [−.038, +.048] (186 pairs) | +.034 [−.051, +.136] (59) |
| high-CE spectra alone − bag | −.040 [−.075, −.012] (173) | −.035 [−.088, .000] (57) |
| positive alone − bag | −.019 [−.047, +.005] (211) | +.014 (70) |
| negative alone − bag | .000 [−.059, +.059] (119) | −.036 (28) |
| mean of single-spectrum scores − bag | .000 [.000, .000] | .000 |

**Decision (as registered).** The rule is not met. Neither the inverse (inseparable lower bound .500) nor the fixed
inverse + stage-1 sum (lower bound .579, +.066 over omni with a paired interval spanning 0) clears .60 or beats omni
by 2 SE. So the record concludes as registered: at these pair counts, no reference-free read we have (omni, the
inverse, a fragment discriminator, or the inverse and the fragment discriminator summed) separates the inseparable
pairs measurably beyond omni's .62. The entropy margin is also not shown to be a bound on them. Stage 1 and stage 2
together don't show the wall to be either real or an artifact.

**Against the prediction.**
- Held, inside the registered intervals:
  - W1 ≥ .6: .621 (predicted .66 [.58, .73]);
  - inseparable: .618 (predicted .56);
  - ≥ .8: .659 (predicted .55);
  - weak only on W1 ≥ .6: .569 (predicted .55);
  - polarity: ≤ .02 on W1 ≥ .6 (predicted ≤ .03; −.036 on the 28 negative-mode inseparable pairs, unresolved).
  - The lean held too: the inverse is below omni on W1 ≥ .6 and level with it on the inseparable pairs.
- Missed:
  - all minus strong on the inseparable pairs is +.118, against +.04 predicted (interval −.013 to +.250);
  - the high-CE half alone loses .040 [.012, .075] on W1 ≥ .6, just past the ≤ .03 predicted.

**Reading.**
- **The inverse reads no bag.** Its whole-bag score is the mean of its single-spectrum scores: the largest gap is
  .028 and the correlation is 1.000 over 307 multi-spectrum bags. Every pair wins identically either way (last
  contrast row). So the bag reads in this record are per-spectrum reads averaged. A model that fuses a bag's spectra
  has not been tested on these pairs.
- **Peaks.** The inverse gains from weak peaks inside its 128 cap: all peaks beat strong only by +.056 on W1 ≥ .6,
  with the interval excluding 0. On the inseparable pairs strong only reads .500, and the gain is +.118 there but
  unresolved. This agrees with stage 1 under the cap (full .611 against strong-only .506 there). Together with the
  top-128 rerun, both learners say the same thing: the weak peaks inside the cap carry the near-isomer signal, and
  past the cap nothing measurable.
- **Energy.** Low-energy spectra alone hold the bag's skill (+.005) and high-energy alone lose .040. A plain average
  dilutes the low-energy information with high-energy spectra that carry less of it, which matters to a bag model
  that weighs spectra. (I) A bag model should learn per-spectrum weights, not average.
- **The ≥ .8 inseparable pairs** (12; reported, not decided). The inverse wins .750 and omni .250, paired +.500
  [+.083, +.833]. Stage 1 recorded omni at .31 on the 13 such pairs before the trained-truth drop. On the closest
  near isomers omni is below chance and the inverse isn't. Twelve pairs can't carry a claim. (I) It is a candidate
  complementarity worth a panel of its own: the inverse's prior over close analogues against omni's emission read.
- **Ceiling np** (reported, not decided): the inverse reads .799 against stage 1's .722. omni's .895 was measured
  on the full 1,170 pairs, so it isn't paired here.
