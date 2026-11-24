---
date: 2026-10-08
line: legacy
arm: the-v6n-submission-failed-on-the-hidden-test
status: completed
result: v6n submission 56924226 failed (format error, no file on hidden rerun; likely placeholder check on null peak list); fixes incl. atomic write and CCO fallback; resubmission 56964234 LB 0.434 (vs v3frag_s2 .466, npv .442)
topics: kaggle-serving, omni
moved_from: ABLATIONS.md line 1570 at b2b89c7b
---
### The v6n submission failed on the hidden test (2026-10-08)

Submission 56924226 (`casmi-submit-v3frag-v6n-s2` version 2): "Your notebook generated a submission file
with incorrect format", total bytes 0 (scored submissions show the rerun's file, about 616 KB). The commit
run behaved: it recognised the placeholder in 5 s and wrote the sample. The companion full run on Kaggle's
T4 (`casmi-full-v3frag-v6n-s2`, `CASMI_FULL=1`) completed the pipeline on the placeholder in 2.0 h (pool
7 min, inverse 70, analogs 15, ranking 12, forward 6, critic 5), 400 rows. So the rerun on the hidden test
left no file. The only code it ran that `npv_s2` (scored 0.442) did not is the placeholder check, which
raises on a null peak list or m/z. That is the likeliest cause; the rerun's log is never shown, so it is
not confirmed.

Fixes (a new overlay dataset version, kernel version 3):
- The placeholder check never runs in the scoring rerun (`KAGGLE_IS_COMPETITION_RERUN`) and is null-safe.
- `casmi.data.test_set` queries hold only readable spectra (a spectrum of an adduct outside the
  vocabulary stopped stage 1).
- `casmi.submit` writes atomically, after `check_submission` against the metric's rejection rules
  (columns, ids, repeats, values pandas reads as missing, 1-25 guesses).
- If the pipeline raises, the kernel writes a valid file whose every answer is CCO: a failure then
  scores 0 instead of failing as a format error.

Rehearsal (12074) on a hidden-like test (`data/tmp/kaggle_dry/make_hidden.py`: NP examples and 150
enveda-180 molecules, the ten test adducts, 1,873 spectra; an adduct outside the vocabulary, an empty
spectrum, a null collision energy, a null peak list and a null m/z): 43.2 min, 14.4 GiB peak, 398 rows (3
with only the fallback, the unreadable ones). The competition metric's own `score()` (`metric_score.py`)
accepts it and the fallback file; the 9,707 unique guesses all pass its RDKit calls.

**Result: resubmission 56964234 scored LB 0.434** (2026-10-08). The pipeline ran on the hidden test (a failure
would score 0). That is below the estimate of 0.46 (80 % 0.44-0.48), but within the public LB's noise (sd 0.040),
so it is not a gross failure. The critic score on novel candidates did not show on the LB; v3frag_s2 scored 0.466,
npv 0.442 and s2_readout 0.458.

