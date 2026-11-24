---
date: 2026-11-23
line: gen
arm: lowlit-prior-vs-spectral-and-d1-prediction
status: running
result: on dev the prior demotes no catalogued truth class, obscure or not (in-PubChem truths with more than 25 more-cited rivals lose .11 without it), and no prior arm lifts truths served at 26-500 by more than .02, so (c)'s deep mass is spectral. The prior's only victims are uncatalogued truths. A parameter-free cap fix is board14w -.001 [-.008, +.009]; not worth a slot. D1 registered at .11 [.01, .19], P(<= .035) .20
topics: board-probes, popularity, prior-shift, c3-absent-truth
parent: 2026-11-23 gen zero-stratum-b-c-d (docs/experiments/2026-11-23_gen_zero-stratum-b-c-d.md)
---
### 2026-11-23 · (c) on dev: is the prior the reason catalogued, obscure truths rank 26–500? And D1's registered prediction

The lead's question: the board's (c) reading says catalogued but obscure truths rank 26–500. Is that the
popularity/prior term or the spectral score? Is there a least-tuned fix? And what does dev predict for D1
(`rows_lowlit_np`) before it runs? Everything here is CPU, read from frozen eval lists and existing stage-2 refits.
Nothing is tuned to H1, and no covariate below is used as a weight. Code and outputs are in
`data/tmp/lowlit_20261123/`.

#### Stratum (`stratum.py`; shared with farrival)

- **Definition:** one row per dev query. The truth row is the earliest weight-2 listed row with `is_true`, and its
  catalogue flags are D1's mask:
  - lowlit = `in_pubchem` and `pc_literature` ≤ 10;
  - lowlit_np = lowlit and COCONUT or LOTUS.
- **Depth:** the served weight-2 incumbent rank of the truth's key (`issued_key_rank`).
- **Dev np has no support:** 2 of 250 truths are lowlit_np, both at rank 1. The 7 np truths at 26–500 are 6 C3 with
  every flag False and 1 C2 with literature 509.
- **Pub carries it:** 458 of 1,500 truths are lowlit_np, at RR .744, against .587 for the rest of pub. So on dev, low
  literature in itself is not where depth comes from. The 26–500 share is .046 against .039.

#### Absolute literature: the literature prior helps at every level (`decomp.py`)

The W1 stage-2 refits without feature groups (rival-ranker q1_loo, paired against the same-recipe base) are read by
the truth's own literature level.

- **no_lit:** removing the literature group lowers RR in every bin, including pub lit 0 (−.013 [−.037, +.011]) and
  lit 1–10 (−.028 [−.048, −.008]).
- **no_prior:** removing lit, member and npl together gains only where the truth is outside PubChem:
  - np not_pc +.137 [.088, .190];
  - pub not_pc +.103 [.080, .127].
  - It costs every PubChem bin −.11 to −.17 in pub.

#### Relative obscurity, split by PubChem membership (`relpop.py`, corrected in `relpop2.py`)

The covariate is the count of same-formula listed rivals more cited than the truth (ties count as not more cited).
RR falls with it: np + pub .91, .74, .64 and .53 for top, 2–5, 6–25 and >25.

- **First read, withdrawn:** removing every prior feature gains +.046 in the >25 bin and costs −.13 at top.
- **Red-team correction:** a truth outside PubChem has its literature filled with 0, so it lands in the high bins.
  Those truths are 71% of the >25 bin, and the gain was the membership penalty on them.
- **Split by the truth row's `in_pubchem`**, paired against the base:

| np + pub | rel | n | rr510 | no_prior (W1 refit) | noPRIOR through the fusion | cap through the fusion |
|---|---|---|---|---|---|---|
| in PubChem | top | 408 | .913 | −.137 [−.165, −.110] | −.179 | −.010 [−.017, −.004] |
| in PubChem | 2–5 | 295 | .759 | −.113 | −.137 | −.013 |
| in PubChem | 6–25 | 218 | .701 | −.114 | −.120 | −.015 |
| in PubChem | >25 | 128 | .655 | −.107 [−.150, −.067] | −.121 | −.036 [−.065, −.010] |
| not in PubChem | all | 541 | .531 | +.109 [+.089, +.131] | +.088 | +.034 [+.022, +.046] |

- **Among catalogued truths, the prior helps at every level of relative obscurity**, including truths with more than
  25 more-cited rivals. The mechanism the lead asked about, catalogued but obscure truths demoted by the prior, has
  no support on dev.
- **The prior's only dev victims are truths outside PubChem**, through the membership features. On dev these are
  mostly C3 truths, whose database rows the eval catalogue deletes. On the board the catalogue is whole, so only
  truths that really are uncatalogued fall here. `rows_not_pubchem` on the board (.063 against board14w's .056) puts
  their share near dev's mix.
- e180 also gains from the prior in every catalogued bin.
- The 97% of 26–500 truths with a more-cited rival says little: the base rate is 73% over all listed truths, and 90%
  at 2–25.

#### Prior against spectral at the served depth, and the fixes (`fix.py`)

These use the anatomy stage-2 refits (`full`, `noPRIOR` without the 33 prior features; OOF on the same folds),
each through the release fusion (s2 + 2q within formula, no writer inserts), paired against `full|s2q`.

- **Fixes, both parameter-free:**
  - `avg` takes the mean of the two refits' within-query z scores.
  - `cap` takes their max: the prior can lift a candidate but cannot push it below where the spectral-only expert
    puts it.
- **Checks:** the red-team confirmed the z scores are computed over listed rows only, the qid join is right
  (corr(full, rr510) .867, against .003 shuffled) and the bootstrap.

| read | noPRIOR | avg | cap |
|---|---|---|---|
| board14w, all | −.092 [−.125, −.061] | −.025 [−.039, −.013] | −.001 [−.008, +.009] |
| pool_posterior, all | −.053 | −.013 | +.000 [−.006, +.007] |
| uniform, all | −.050 | −.011 | −.004 [−.009, .000] |
| pub lowlit_np (458), D1's stratum | −.162 [−.187, −.136] | −.057 | −.017 [−.026, −.008] |
| pub served 26–500 (62) | +.007 | .000 | +.002 |
| np served 26–500 (7) | +.019 | +.009 | +.012 |
| pub lowlit_np served 26–500 (21) | .000 | −.001 | −.002 |

- **The 26–500 depth is not the prior's doing on dev.** No arm lifts those truths by more than .02. The upper CIs are
  +.016 for pub (n 62) and +.044 for np (n 7).
  - The null is not conservative, as the first draft said. Regression to the mean favours an arm only insofar as it
    is less correlated with .510 than `full`, and `full` already scores .004 there.
  - It mostly reflects a structural floor: scoring needs a jump of 25 places or more.
  - The deep mass is spectral, which is farrival's side.
  - The same selection biases depth 1 against every arm and depth 2–25 in their favour, so the depth-sliced arm
    gains are not read.
- **D1's stratum benefits from the prior.** pub lowlit_np loses .16 without it.
- **Fix: none recommended.**
  - `cap`, the least-tuned candidate, moves RR from catalogued truths (−.015) to uncatalogued ones (+.034). It is
    dev-neutral on the whole board.
  - Predicted effect: board14w −.001 [−.008, +.009], × (1 − z) ≈ −.001; D1's stratum −.017.
  - Its board value rises only if the hidden set holds many more uncatalogued truths than dev does, and
    `rows_not_pubchem` says it doesn't.
  - It needs a second stage-2 model in the kernel, so it doesn't earn a slot.
  - A confidence-gated prior needs a threshold, which would be tuned; it is not pursued.

#### D1 prediction, registered before D1 runs (`d1pred.py`, `nponly.py`; SD rule corrected)

D1 is the board credit of answers whose row is lowlit_np. Each population model gives its prediction under
board = (1 − z) × dev.

- **SD rule (red-team correction):** board.py's rule (per-query SD / √133, .002 in quadrature) plus the dev side's
  own error (var / effective n), which differs by weighting. The first draft added .002 linearly.
- **Fit:** LOO rms z over the 11 board reads, which are strongly correlated. board14w's own bootstrap 95% interval is
  [.26, 1.45].

| population | n_eff | LOO rms z with dev error (board.py rule) | z | D1 predicted |
|---|---|---|---|---|
| board14w | 242 | .82 (1.00) | .30 | .168 ± .045 |
| np only, obscurity-weighted within np | 62 | .89 (1.54) | .30 | .070 ± .046 |
| boardw | 180 | .96 (1.24) | .33 | .187 ± .050 |
| np only, uniform (np-ex-like) | 250 | 1.29 (1.60) | .33 | .005 ± .010 |
| np + e180 | 336 | 1.33 (1.57) | .29 | .005 ± .009 |
| pool_posterior | 1,133 | 1.62 (1.71) | .23 | .078 ± .027 |
| uniform | 2,750 | 2.56 (2.62) | .13 | .108 ± .028 |

- **The spread comes from obscurity weighting**, mostly of pub lowlit_np: pub's credit is .432 under board14w
  against .227 uniform. The np half rests on few truths: 2 of 250 with the earliest row's flags, and 7 if any true
  row counts, which moves board14w's dev D1 from .241 to .251.
- **Prediction: a continuum, not two modes.**
  - Point .11, 80% interval [.01, .19].
  - P(D1 ≤ .035) = .20 and P(D1 ≥ .07) = .65.
  - The three best-fitting models predict .07, .17 and .19. The np-ex-like uniform end (.005) fits worse but is not
    excluded.
  - That differs from ideate's registration, famous .02 at P .45, chiefly because every weighting that fits the
    reads carries pub-like low-literature NP truths, or obscurity-weighted np ones.
- **Inversion:** under board14w, each .01 of D1 above the pub-like part is about .045 of the hidden np truths being
  lowlit_np, at pub's lowlit_np RR.
- **Reading:**
  - D1 ≥ .10 says the board holds low-literature NP-member truths that .510 ranks well, which the prior helps. A
    prior cut would cost the board.
  - D1 ≤ .03 says the hidden NP truths are famous, as in np-ex. Then the obscure part of z is not lowlit NP members:
    it is non-member or uncatalogued truths, or spectral misses.
  - Neither outcome makes the prior the cause of the 26–500 stratum, which dev already says it is not.

#### Red-team (2026-11-23; `data/tmp/lowlit_20261123/review/`)

Two claims held, three were qualified, none broken. No misjoin or leakage.

- **Corrections applied above:**
  - the not-in-PubChem confound in the relative-obscurity bins, which flipped the sign of no_prior and cap within
    the bins;
  - the SD rule, which moves board14w's rms z from .80 to 1.00 under board.py's rule;
  - the depth null is not "conservative";
  - D1 is a continuum, not bimodal.
- **Also qualified:** "no_lit lowers RR at every level" overreads. Pub lit 0 is −.013 [−.037, +.011], and np lit
  0–10 has 2 truths. What holds is that no bin shows the literature prior demoting low-literature truths.
