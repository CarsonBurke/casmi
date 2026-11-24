---
date: 2026-11-19
line: legacy
arm: a-f-resynthesised-catalogue-neighbours-restored-to-the
status: legacy
result: killed: restoring 39,334 F-resynthesised catalogue neighbours gives clean z reach@25 .122 vs A .111, paired +.012 +- .009 (pass .20, kill .14); S1 sel .721 vs .727
topics: generation, catalogue-prior, training-recipe
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11147 at b2b89c7b
---
### A′: F-resynthesised catalogue neighbours restored to the series-absent writer (2026-11-19, agent basin; jobs 21453-21459; `data/tmp/aligned_20261116/predictions.md`, A′ amendment and outcome; `data/tmp/basin_20261119/a1/`)
- Setup:
  - 39,334 `synth_near` rows of `novel_z` v3 were restored, with spectra resynthesised by f0 step 4737 (`synth2-f0a1`, hold-out `novel_z_a1`, bound to that store).
  - The branch from A's trunk ran 3k steps at an equal dose of 2.16 draws per restored row (`wdata.focus_shares`).
- Result, clean z (688): reach@25 .122 against A's .111, paired +.012 ± .009.
  - Pass was ≥ .20, kill < .14, predicted .125: so KILL.
  - written@512 .181 against .179; bucket_rr .485 against .497.
  - The gain does not rise with nearness to a restored row (≥ .7: +.015 ± .026; < .5: −.010 ± .017).
  - S1 sel .721 against .727.
- Reading: a training molecule's branch dose of F spectra on catalogue neighbours does not recover series coverage. Higher doses and a trunk retrain are untested.

