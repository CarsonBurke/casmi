---
date: 2026-11-09
line: legacy
arm: second-lead-takeover-orphaned-results-recorded-two-pre
status: legacy
result: inverse domain remap Stage 2 LightGBM: np +.0195 [+.005,+.033], pub +.003, e180 +.002, but weighted headline -.003 and LB mix -.011; sf_lists_a npx same-formula MRR .364 -> .424 (unknown domain); fgate fg_ll .415 vs fwd_ll .398, gf_ll_80 .432
topics: domain-token, inverse, forward-model
moved_from: ABLATIONS.md line 9694 at b2b89c7b
---
## 2026-11-09: second lead takeover: orphaned results recorded, two pre-registrations (nothing new run yet)

The previous lead and the weight-space lead both stopped without a handoff. Finished outputs nobody had read:

- **Inverse zero-row domain remap, end to end** (`data/tmp/weight_space_20261108/domain_e2e/compare.json`,
  prereg in the same directory; A3 recipe, control A3's stored chain). LightGBM Stage 2 single fit, arm minus
  control: np +.0195 [+.005, +.033], pub +.003 [−.001, +.007], e180 +.002 [−.004, +.008]; np/C3 +.041.
  Stage 1: np +.032 [+.018, +.046]. The pre-registered serving rule (np interval excludes 0, e180 > −.01)
  passes on LightGBM. The weighted headline and LB mix are negative (−.003, −.011): pub/C1 −.015 (unweighted,
  n 136, 27 queries changed, five carry −.013) and weighted pub/C2 −.024 (unweighted +.001; effective n 99, five
  queries carry −.021; the same cell was +.015 at Stage 1 with five queries carrying +.017). The pub inverse
  inputs are identical in both arms, so these are refit flips of a few queries, as large as the effect. The np
  gain is mostly the simulated class: np/C1 +.004, np/C2 +.007, np/C3 +.041. PoE arms: np +.019 (`poe_v2`),
  +.010 [−.001, +.020] (`full_lme_dppm`).
- Correction to the `sf_lists_a` table below: .253 → .424 mixes conditionings. Like for like under the unknown
  domain it is .364 → .424; the rest is the remap. Pre-registration A's control (W1, v3_frag) does not isolate
  the list objective from `v3_mined8x`, which the forensics put at np C2 −.037 ± .019 at Stage 2.
- **`runs/inverse/sf_lists_a`** (same-formula list objective with joint library/domain dropout, planned above;
  2,914 steps from `v3_mined8x`, completed 19:31). Step 0 is `v3_mined8x` itself. Same-formula MRR:

  | panel, conditioning | `v3_mined8x` | `sf_lists_a` |
  |---|---|---|
  | val, served | .548 | .584 |
  | npx, native timstof (what W1/A3 serve) | .253 | .364 |
  | npx, unknown domain (`serve_domain`) | .364 | .424 |
  | npx, qtof | .404 | .452 |

  Mixed-decoy `val_mrr` .751 → .742. No pool scoring, Stage 1 or Stage 2 has been run on it.
- **`runs/forward/fgate_v1`** (candidate-independent noise gate, "running" above; completed). Standalone RR@25 on
  the 2,212 A3 truth-present groups (`data/tmp/fgate_20261109/a3/report.json`): `fwd_ll` .398, post-hoc
  `gf_ll_80` .432, retrained `fg_ll` .415, `fg_ll` with the gate logit shifted +4 .442, readouts on fgate peaks
  .459 (query) / .460 (rival5). The retrained gate does not beat the fixed 80 % gate on its own; raising the
  noise share helps monotonically over the tested range. No Stage-2 result.
- **np-examples membership** (my count): 250 of 250 np-pool truths are PubChem compounds and 249 are in COCONUT;
  each has spectra in 3 to 9 public libraries. The np pool's C3 is a simulated deletion like e180's.
- **Kaggle**: the CLI's OAuth token stopped refreshing at 04:28 UTC on 2026-11-10; submissions 58180352,
  58180353 and 58169834 were still pending at the last successful read. Needs an interactive `kaggle auth login`.

