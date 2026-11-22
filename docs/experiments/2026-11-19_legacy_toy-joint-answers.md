---
date: 2026-11-19
line: legacy
arm: toy-joint-answers
status: completed
result: joint CCA scorer: distant-pair top-1 .827 (forecast .86-.95) vs Bernoulli-sum .884 (paired .254, CI .194-.311); full-bucket MRR@25 joint .161, tree .103, Bernoulli sum .211; none reaches adoption line
topics: toy, likelihood-q
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11268 at b2b89c7b
---
### toy-joint-answers (2026-11-19, follow-up, completed)

The first tree run motivated a test of pooling corroborating answers. Freeze 32 regularized canonical correlation directions between graph answers and out-of-fit spectral predictions, and score every candidate by the conditional measurement likelihood. Same inputs, split and nested training prefixes as toy-question-tree. Independent controls sum all calibrated per-bit likelihood ratios or route those same values through the tree. At full scale, the joint model scored .827 distant-pair top-1 (forecast .86–.95), .651 nearest-pair and .268 all-measured. Distant-pair top-1 through the training prefixes was .630/.683/.775/.827. The Bernoulli sum on exactly those same split questions achieved .884; using one Bernoulli answer per tree node achieved .630. The paired difference was .254 (95% formula-bootstrap interval .194–.311). The joint model gained .333 over strict source/domain/adduct/formula-matched swapped bags on the 183 eligible distant pairs.

Full-bucket MRR@25 was .161 joint, .103 tree, .211 Bernoulli sum and .223 independent Gaussian sum. On the prespecified additional 411 clean z_mates with rivals it was .134 joint, .036 tree and .671 writer PMI. The 26 broader half-core-or-.70 components are very uneven (largest 333/411), and 408 molecules belong to components represented on the primary panel. Giving each component equal weight gives .153/.100/.576, respectively. No model reached the full-bucket adoption line. A writer can use several observations to answer a local question; these results favor retaining that ability and leave a substantial gap to the standalone incumbents. The rank-32 compression itself lost ground to summing independent answers. No leaderboard or open-generation read. Corrected and follow-up models shared job 21488 (192.81 scope CPU-s, 1.46 GiB process peak RSS, zero GPU). See `data/tmp/toys_20261119/astra/REPORT.md` for predictions, cutoffs, costs, matched controls and per-domain results.

