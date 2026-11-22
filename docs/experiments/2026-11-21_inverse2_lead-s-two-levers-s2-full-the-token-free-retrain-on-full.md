---
date: 2026-11-21
line: inverse2
arm: lead-s-two-levers-s2-full-the-token-free-retrain-on-full
status: planned
result: pre-registration only: S2-full (token-free S1-PF at K512 plus explained_share < .6 filter; predicts np113 +.12 [+.05,+.19] vs S1-A) and S2-ft (cross-fitted np-examples fine-tune; predicts np113 own +.10 [+.04,+.17]); planning measured: top-128 drops 19.4% of e180 sqrt intensity (66% over 128 peaks), K512 2.04x tokens; S2-ft runs in inverse5-s2-ft-as-it-will-run
topics: inverse, spectrum-density, training-recipe, domain-token
parent: 2026-11-21: inverse2, fix the inverse model and build its release fit (agent inverse2; brief `docs/briefs/2026-11-21/new-lines.md` "inverse2"; code `scripts/inverse2/`; scratch `data/tmp/inverse2_20261121/`)
---
### Lead's two levers (2026-11-21 late): S2-full, the token-free retrain on full peak lists, and S2-ft, cross-fitted in-regime fine-tuning on Enveda's NP examples · design and predictions, before any GPU

Why (lead, from an outside frame review): on np C2, inverse+formula .672, fwd/omni +.001, then the COCONUT-selected
prior +.160. The evidence models bind, and omni's token effect is small (omnirow: np qtof - own about +.017), so the
token shortcut is mostly the inverse's. The board keeps weak peaks.

Facts measured for this design (`s2design/peaks.py` -> `s2design/peaks.parquet`, CPU seconds, f844f216's split):
- The spectrum store already caps at 512 peaks, so "full" is K = 512. f844f216 trains and serves top-128 by intensity.
- Enveda-180 training spectra: median 210 peaks, 66% over 128. On those, the top-128 cut drops 19.4% of the sqrt
  intensity (top-256: 7.1%). np-examples: median 129-154 peaks, 50-55% over 128, 24-26% of sqrt intensity dropped.
  Public libraries: median 8-49 peaks; under 5% over 128, except gnps 22% and mona 39%.
- Training tokens (peaks + condition tokens): K128 119.6M, K256 180.9M (1.51x), K512 244.0M (2.04x).
- explained_share (`casmi.quality`, every corpus spectrum) below .6, training spectra: riken 39%, mona 30%, gnps 20%,
  msdial 26%, massbank 13%, spectraverse 13%, e180 7.3%, pluskal 4.1%, np-examples 6-8%. Below .6 is about 200k of
  1.76M training spectra.
- Density identifies the library: in training every dense spectrum is Enveda-180's or np-examples' (none trained).
  Lifting the cap sharpens that cue, the same class of problem as the token. S1-PF's prior head reads log peak count
  for that reason.
- The dev np pool is exactly the 250 np-examples (C1 40, C2 113, C3 97). All 250 are on S2o-nbL's shortlist, and
  npchem's folds (`data/e2s/npft/v1/folds.parquet`, sha256 295a3cbd; Tanimoto >= .7 or shared Murcko scaffold
  clusters, 5 folds of 50) split np113 24/27/21/23/18.

#### S2-full: the token-free retrain on measured physics and full peak lists

- Recipe: S1-PF (domain and library embeddings removed; conditioned on precursor m/z, CE, n CE and adduct; the
  stop-gradient prior head b(a, m) over every acquisition input the encoder can read, log peak count included,
  dropped at serving, its b columns delivered to stage 2), plus:
  - max_peaks 512, row_len 520, at training and serving (graph tower and cross head unchanged: cross_peaks 64);
  - training spectra with explained_share < .6 removed (NaN kept). It is chemistry-neutral by construction, and
    npchem (79be1827) showed the low-share NP tail is contamination. A filter, not a weight: below .6, 43-45% of
    queries lose to unrelated structures whatever the model (omni-full a63aecf), so the share carries no graded
    signal worth keeping.
  - Same steps, selection and splits as S1-PF, so S2-full minus S1-PF is cap plus filter at fixed compute in steps.
- One arm, queued right behind S1-PF on the same snapshot, with no dependency on S1-PF's result: neither arm's design
  changes with the other's read. If S1-PF loses to S1-P at K128 (the prior head hurts), the same change goes onto
  S1-P (S2-full-P), about 45 GPU-min more.
- Predictions (joint_mean, catalogued keys as issued, paired, the reads and invariance checks of the S1 entry):

  | read | vs S1-A | vs S1-PF |
  |---|---|---|
  | np113 (served: no token) | +.12 [+.05, +.19] | +.02 [-.02, +.06] |
  | e180 517 | -.05 [-.09, -.01] | +.01 [-.01, +.03] |
  | pub C2 | +.01 [-.01, +.03] | +.01 [.00, +.02] (the filter) |
  | stage 2 (lab.py, inc), np C2 | +.02 [-.01, +.05] | - |

  The cap's gain should concentrate in dense queries: np113 split at the query's median peak count, the dense half
  +.04 against S1-PF and the sparse half 0.
- Code: `min_explained` (InverseTrainConfig; drops training spectra in `populations`, never validation or reads), a
  unit test that held and validation spectra are untouched. K512 needs no code: max_peaks and row_len are config.
- Cost: S1 arms are 25 GPU-min (184 ms x 7,182 steps plus eval). The spectrum tower sees 2.04x the tokens in rows
  3.8x longer, so attention per token is up to 3.8x if rows attend densely. Estimate 1.4-2.0x per step: 35-50
  GPU-min, plus 10 of reads. Analytic minimum: the K512 step's FLOPs at measured MFU, which the profile gives.
  Before queueing: one `casmi.inverse.bench step` and `memory` profile at max_peaks 128/256/512 on the S1-PF config
  (about 5 GPU-min, pri 2). It sets the time limit, the VRAM (S1-A peaks at 22.4 GiB, so K512 may need the
  activation budget) and whether row attention is block-diagonal. If K512's step exceeds 2x, K256 (7% of e180's
  sqrt intensity dropped, 1.51x tokens) becomes the arm.
- Serving: one spectrum encode per query at K512 on the T4, negligible against candidate scoring.

#### S2-ft: in-regime fine-tuning on Enveda's NP examples, cross-fitted on npchem's folds

- What: fine-tune a base inverse with the np-examples molecules of four folds released into training and boosted;
  read the fifth fold strictly. Five fold arms plus a control (nothing released, otherwise identical), as npchem's
  npft does for omni. The folds are npchem's file as is, so the two lines' fold arms hold the same molecules.
- Base: f844f216 first, because it exists, is today's served inverse, and the question (does in-regime data move the
  inverse?) does not wait on S1. Under the timstof token the fine-tune also teaches that Enveda spectra can be NP.
  That overlaps S1's fix, so the read is at own and qtof: an own gain far above the qtof gain means mostly the
  shortcut unlearned, which won't add to S1. Then the same cross-fit on the S1/S2 winner, and the release recipe is
  that winner trained on all data, plus this fine-tune on all 250.
- Recipe: f844f216's contrastive objective (as the control) at its final rates x 1 with a fresh optimiser, 1,000
  steps, 8 released molecules per 256-molecule batch (about 40 visits each, 4 spectra per visit), no selection
  (fixed steps; nothing reads the held fold before the end).
- Leak controls, from npchem's red-team:
  1. Every arm holds all 250 (their spectra and keys); a fold arm releases only its four other folds' 200.
  2. The held fold's shortlist rivals must not train as negatives: a released molecule of a held truth's formula
     would push those rivals down and lift the truth. Every arm, the control included, excludes the metric keys of
     all 250 queries' S2o-nbL shortlist rows (about 125k keys) from every negative table. It is the lists_masks
     --extend path; f844f216 trained with those as negatives, so the control, not f844f216, is the comparator.
  3. An independent check before GPU: no training scan, molecule or negative is a held structure or a held
     shortlist rival; the control trains 0 np-examples, and each fold arm exactly its 200.
- Code (the trainer is invfast's, so on a branch for its review, as the binding fix):
  - `release` (a parquet of mol_ids) and `release_boost`: removes them from the held-out set after the manifest
    check, adds their spectra to training, samples them at the boosted rate;
  - the split binding records the released keys; an initialiser that released X passes only a run that releases a
    superset of X; tests in both directions.
- Reads (strict, by fold): each fold arm on its own 50 queries; stitched, that is all 250 np-example queries out of
  fold. Scopes: np113 (matched packs; primary), the 250 on the S2o-nbL shortlist known and all rows (the
  release-train contract file: np-example qids from their fold's arm, every other qid from arm qid mod 5, so the
  file is one fine-tuned model per query, as served), e180 517 and pub C2 for forgetting. Canonical drawing beside
  issued. Against the control and against f844f216.
- Predictions (paired; np-example SE about .025 on np113 and .015 on the 250):

  | read | fold arms - control |
  |---|---|
  | np113 own | +.10 [+.04, +.17] |
  | np113 qtof | +.04 [-.01, +.09] |
  | all 250, own, all rows | +.08 [+.04, +.12] |
  | e180 517 own | -.01 [-.03, .00] |
  | pub C2 | +-.01 |
  | in-sample (each arm on its 200, own) | +.25 [+.12, +.40] |
  | control - f844f216, np113 own | -.01 +- .02 (npchem's control fell .05; ours stays near its training distribution) |
  | stage 2, np C2 | +.02 [.00, +.05] |

  omni's f0 gave +.116 +- .040 on all rows; I expect less on qtof because the inverse's NP deficit is partly the token
  and the qtof column already removes that.
- Decision: np113 own >= +.05 with its interval above 0, and e180 >= -.02: in-regime data is a lever for the
  inverse. Repeat on the S1/S2 winner and make the "all" fine-tune the release's last stage. Below +.02 on both
  columns: the inverse's NP deficit is not missing in-regime data, so S1/S2 carries the line.
- Cost: per arm about 1,000 x 200 ms = 3.5 min of steps plus 3-4 min of startup (stores, compile from the warm
  cache): about 7 GPU-min, so 42 for the six. Reads: the shortlist rows split across arms make about two full
  shortlist reads (control plus the stitched fold set), with np113 and e180, about 25 GPU-min. Total about 70
  GPU-min. Analytic minimum: 6 x 3.5 min of steps plus the read forward; the rest is startup, which one job running
  the six arms in sequence (one store load, one compile) would remove. That's the make-fast item before the submit.
- Masks: about 20 CPU-min through cpujob (the --extend path). The check is another 10.


#### 2026-11-22 · amendment (lead, from the user): no checkpoint-selection windows

S2-full takes "the same steps, selection and splits as S1-PF", and invfast is replacing S1's `ema_selection_epochs`
window with every evaluated epoch. S2-full selects over every evaluated epoch, whatever S1-PF's config then says.
When it is written, its config carries the every-epoch list explicitly, converted at its pinned steps.
