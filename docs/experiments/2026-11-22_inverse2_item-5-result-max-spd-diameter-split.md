---
date: 2026-11-22
line: inverse2
arm: item-5-result-max-spd-diameter-split
status: completed
result: MAX_SPD diameter > 16 split: held np-series f844f216 inv_mean -.087 [-.157,-.015], joint -.040 [-.109,+.032]; eval pub inv_v3 +.122 (opposite sign); no dose-response, glycoside-confounded (adjusted -.123); ceiling about .013 joint; no MAX_SPD=32 retrain
topics: architecture, inverse, np-chemistry
parent: 2026-11-21: inverse2, fix the inverse model and build its release fit (agent inverse2; brief `docs/briefs/2026-11-21/new-lines.md` "inverse2"; code `scripts/inverse2/`; scratch `data/tmp/inverse2_20261121/`)
---
### Item 5, result: MAX_SPD diameter split (CPU analysis, no retrain; 3,240 CPU-s, ~1,190 of it wasted on an OOM and a kill)

Scripts and outputs: `data/tmp/inverse2_20261121/diameter/` (collect.py, features.py, analyze.py, extra.py;
effects.parquet, report.json, extra.json). Diameter is heavy-atom hops, as the graph tower sees the molecule; the
difference is truths with diameter > 16 minus those with diameter <= 16, stratified by heavy-atom band, with a 95%
bootstrap within band x group cells.
- Shares with diameter > 16: eval np 16%, e180 2.2%, held np-series 31.5%, held enveda-series 3.9% (matches the audit).
- Held np-series, f844f216, same-formula: inv_mean -.087 [-.157, -.015], joint_mean -.040 [-.109, +.032], xe_mean
  -.018. Eval pub, inv_v3: +.122 [+.077, +.166] inv, +.162 joint (the opposite sign; long-chain lipids). Eval np and
  e180: intervals span 0 (n >16 = 40 and 14).
- No dose-response: diameter > 20 vs 17-20 inside the > 16 group is -.039 [-.119, +.047] on held np; the share of
  atom pairs beyond 16 hops is -.039 per +.1 [-.089, +.005] on held np and +.10 on pub.
- Confounded: the NP > 16 truths are 52-60% glycosides (9-18% of the <= 16). A regression adjusting for sugars,
  chain length, ring systems and rotatable bonds keeps held-np inv at -.123 [-.189, -.061], so glycoside chemistry
  the measures miss (labile sugar losses) remains a candidate cause.
- The cap blurs rivals too: 75-90% of the top-25 same-formula rivals of a > 16 truth also have diameter > 16.
- Ceiling, if all of it were the cap and fully fixed: about .087 x .315 = .027 on inv alone, .013 on joint, under 5%
  of the np-vs-enveda gap.
Decision: no MAX_SPD=32 retrain on this evidence. The cheapest further test, if ever wanted, is an inference-only
read with distance buckets beyond 16 (out of distribution for the bias table). Lead's requested heavy-atom bands
(<16, 16-25, >25) are reported beside every item-1/2/3 read instead.

