---
date: 2026-11-17
line: legacy
arm: unlabelled-spectra-as-supervision-for-the-writer-feasibility
status: legacy
result: GeMS pseudo-labels feasibility: no measured rule gives .8 label precision at pi <= .1 (best rule B accepts .15, accepted open .008 np/.039 pub); P(+.02 RR) ~.1 (author's guess); nothing trained
topics: data-sources, writer
moved_from: ABLATIONS.md line 13730 at b2b89c7b
---
## 2026-11-17: unlabelled spectra (GeMS) as supervision for the writer: feasibility (CPU only; nothing trained)

Question: can real unlabelled spectra, pseudo-labelled with the writer's posterior over catalogue members in the
precursor window, supervise the writer? Scratch `data/tmp/aligned_20261116/agents/self-train/` (`feat.py`,
`curves.py`, `combine.py`, `bands.py`, `near.py`, `formula.py`, `gems_basic.py`, `gems_match.py`, `gems_yield.py`,
`gems_c.py`, `taxon.py`, `link.py`; `curves.log`, `gems_match_500k.log`). Store: `data/raw/gems/` (`docs/data.md`).

**Label confidence on labelled queries** (c2's whole-bucket read, 700 queries; candidates = catalogue-member rows of
the truth's formula; `closed` keeps the truth, `open` removes it, so every label is wrong: the blind pass with the
truth out of the catalogue). accept / precision of accepted / (open: accept):

| rule | np closed (249) | pub closed (297) | np open (238) | pub open (259) | e180, no truth a member (100) |
|---|---|---|---|---|---|
| top-1, all | 1.00 / .58 | 1.00 / .57 | 1.00 | 1.00 | 1.00 |
| softmax p1 >= .9 | .47 / .88 | .46 / .91 | .35 | .37 | .60 |
| p1 >= .99 | .35 / .92 | .37 / .96 | .20 | .23 | .39 |
| canonical log-likelihood >= -2 | .34 / .69 | .23 / .68 | .11 | .09 | 0 |
| >= -1 | .09 / .91 | .05 / .80 | .008 | .012 | 0 |
| share of the whole bucket's mass >= .8 | .34 / .89 | .33 / .86 | .16 | .17 | 0 |
| PMI (with spectra - formula only) >= 6 | .11 / .93 | .15 / .82 | .013 | .046 | 0 |
| fwd readout picks the same member | .49 / .87 | .54 / .87 | .25 | .31 | .23 |
| A: fwd agrees and bucket share >= .5 | .37 / .90 | .37 / .87 | .105 | .154 | 0 |
| B: cross-validated GBM of all of these >= .8 | .17 / .98 | .14 / .95 | .008 | .039 | 0 |

- The relative posterior is not a confidence (reproduces the lead's read). Absolute evidence (likelihood, bucket
  share, PMI) rejects every e180 label (the wrong member is at Tanimoto .17 to the truth) but not a removed truth:
  AUC of closed-correct against open labels is .67-.81 for every single quantity, best the forward readout.
- What survives is a near isomer: accepted open labels sit at median Morgan Tanimoto .66-.71 to the truth (85-89%
  at >= .5); all open labels at .44-.49. The confidence measures "this scaffold explains the spectrum".
- Label precision in an unlabelled pool is pi y / (pi a_c + (1 - pi) a_o), pi the unknown share of spectra whose
  structure is a member. Rule B (y .15, a_c .155, a_o .008 np / .039 pub; 2 and 10 accepted open queries, so a_o is
  known to a factor of ~3): pi .05 -> .52 / .15, pi .1 -> .69 / .27, pi .25 -> .86 / .53 (np / pub). Rule A:
  .14 / .25 / .51. No measured rule gives .8 at pi <= .1.
- By band (rule B, np): nn_lib < .6 accept .22 at 1.00 (n 23), .6-.85 .20 at 1.00, >= .85 .10 at .83; open accept
  0 / .006 / .016. Accepted labels are the prior's first choice among members 28% of the time (all correct tops 38%).
- Replicate agreement and per-spectrum scores need a GPU read (not queued): `score run --lists bucket` once per
  spectrum of a query, ~2.2M rows x 2.4 spectra, ~250 GPU-s. Reasoned, not measured: an absent truth's nearest
  isomer wins on every replicate, so agreement removes noise errors, not open-set ones.
- Unknown formula (`formula.py`): NP formulas within 10 ppm of the neutral mass, median 3 (p90 6); the truth's
  formula holds most member rows of the window (window / truth-formula rows 1.14 np, 1.19 pub, 3.2 e180). The share
  of peak weight a formula explains does not pick it (truth strictly best .43 np, .45 pub; median .944 against the
  best rival's .956). Precision under an unknown formula is not measured: it needs c2's likelihood of the window's
  member rows each under its own formula plus a formula term (~170k rows over the 2,750 queries, < 60 GPU-s on
  the `w1_all` path; not queued).

**GeMS** (HF `roman-bushuiev/GeMS`, MIT). Read: `GeMS_A1_DreaMS_rand500k` whole, `GeMS_C.0` 1-D fields.
- Fields: precursor m/z (f32), charge, RT, an accuracy estimate, an LSH code, file name (MassIVE id + run), up to
  128 (A) or 60 (C) peaks, base peak 1. No adduct, collision energy, polarity or instrument field; instrument and
  species come by dataset from `massive_metadata.tsv` (96% of spectra covered).
- A1 sample: 410 datasets, 94% Orbitrap, .4% QTOF, .06% timsTOF; charge 1 everywhere; median 54 peaks. By
  dataset keywords (rough): human/animal/microbiome 60%, environmental 16%, microbial culture 11%, plant/food 5%.
  `GeMS_C.0` (20.1M spectra, 1,016 datasets): Orbitrap 60%, QTOF 37% (Bruker maXis/impact 29%), timsTOF .2% (two
  datasets, 47k spectra); charge unknown on half. Peak quality of C not read (h5dump too slow on its chunking).
- Precursor m/z quartiles 195 / 273 / 378 (test positive: 300 / 329 / 347, 72% in 300-400; A1 has 20% there). 68%
  carry a peak within 50 ppm of the stated precursor, 87% of those within 10 ppm.
- 72% have >= 1 catalogue member within 10 ppm as [M+H]+ (median 19 members, p90 98, p99 479; median 2 NP
  formulas): 15.5M member rows for the 500k. [M+Na]+ 46%, [M+NH4]+ 61%, [M+H-H2O]+ 69%: the adduct is as open as
  the structure.
- Redundancy: 75% have another sample spectrum within 10 ppm at cosine >= .7 (median 16 of them); ~177k clusters
  by 1 / (1 + neighbours), 138k with a member window.
- Library: 3.5% match a labelled spectrum at cosine >= .8 within 10 ppm (7.6% at .7): 2,257 molecules, 84% of the
  matched spectra to a catalogue member, 84% to a training molecule. 13% of those matches (.46% of all spectra)
  are to an evaluation truth: 180 truths at .8 (88 of the 250 np queries), 245 at .7.
- Organism as an outside scorer (`taxon.py`, LOTUS pairs): on library-identified spectra the identified structure
  is reported in the dataset's genus .20-.24 of the time against .02-.03 by chance (about 10x), but only 14% of
  spectra come from a single non-host genus and 13% of their windows hold a member of that genus.
- Linkable repeats (`link.py`, `GeMS_C.0`): 72% of spectra share file, precursor (10 ppm) and RT (30 s chain)
  with another (3.0M features); 94% share dataset, precursor and RT (15 s), 1.0M features across >= 2 files. No
  energy is recorded, so views are replicate scans and samples, not labelled energies.

**Read.** Yield per 500k A1 spectra at rule B: 138k clusters x pi_new (members without a library spectrum: 1 / 4 /
10%, assumed) x .15 = 200 / 800 / 2,100 correct new structures against 138k x (1 - pi) x a_o (.005-.02) =
700-2,700 near-isomer labels: precision ~10% / ~45% / ~75%. Probability of +.02 RR on held-out natural-product
cells from confidence-filtered pseudo-labels: ~.1 (mine). Design, safeguards and the first experiment are in the
agent report of this date; the first step is a blind audit on the 17k library-identified GeMS spectra (accepted
label against library identity, truth in and out of the catalogue), which costs two scoring jobs and no training.

