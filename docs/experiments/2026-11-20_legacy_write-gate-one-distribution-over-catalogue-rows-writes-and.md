---
date: 2026-11-20
line: legacy
arm: write-gate-one-distribution-over-catalogue-rows-writes-and
status: legacy
result: catalogue/write/null gate vs .510: full +.0107 [+.0069,+.0145] with formula folds but -.0080 [-.0121,-.0035] with panel held out; nomem +.0016; membership hurts across labs, EM prior fails; not shipped
topics: decision-layer-2q, prior-shift, popularity
moved_from: ABLATIONS.md line 24459 at b2b89c7b
---
## 2026-11-20 — Write gate: one distribution over catalogue rows, writes and neither (proposed, predictions)

**Question.** The .510 release places up to 50 c2 writes per query at a fixed bias of −.5. Can a calibrated,
per-query split of rank mass between the catalogue and the writer, read from serving-time evidence, beat it on
identical rows? How much does such a gate rest on catalogue membership, which the internal panels' selection rewards?

**Design.** `casmi.gate` (branch `gate`). Per query, one conditional logit over every ordered catalogue row (logit
monotone in the fused score gap to the head and in log release rank, so the catalogue keeps its order), every
admitted write (writer evidence: q gap to the best write, sampled gap, log sample rank, q − prior) and a null outcome
(truth in neither). Query evidence (catalogue margins and mass, formula spread, writer-vs-catalogue q, whether the
writer's own top samples are listed, scans/mass/size, and in `full` only membership/popularity of the head) sets the
write and null offsets relative to the catalogue. Listwise NLL of the truth's key, aliases summed. Items are ranked
by P, which maximises expected RR if P is calibrated. Cross-fit over five truth-formula folds; L2 by inner formula
CV. Variants: `const` (no query evidence), `full`, `nomem` (no membership), `member` (membership only). Read on
`data/bench/v3` dev, roster `all`, against the archived .510 order on its exact ordered rows.

**Predictions (before running).**
- Absent-from-catalogue truths: about 530/2,750 under the release's ordered rows (from the manifest rates; e180 C3 about 350 of them).
- `full` − release, all 2,750: +.003 to +.015; C2 between −.002 and +.003 (less write displacement), C3 +.005 to
  +.03. np within ±.003.
- `nomem` within .004 of `full` overall; membership importance concentrated in pub.
- `const` − release within ±.005 (the release's placement rule is already fitted, in sample, on these queries).
- Per-query scalar-shift oracle − release: +.03 to +.06.
- Held-out gate AUC for "truth not among catalogue rows": .85-.93 (`full`).
- Cost: 4 variants x 85 L-BFGS fits at about 8 s each, about 45 CPU-min on 8 threads; peak RSS below 3 GB. No GPU.

**Result (completed).** Read on `data/bench/v3` dev, roster `all`, against the archived .510 order on its exact
ordered rows. 532/2,750 truths are absent from the catalogue rows. Δ RR vs release [95% paired query bootstrap]:

| Read | all | pub | np | e180 |
|---|---|---|---|---|
| `full`, formula folds | +.0107 [+.0069, +.0145] | +.0015 | −.0064 | +.0287 |
| `nomem`, formula folds | +.0080 [+.0044, +.0116] | +.0020 | −.0067 | +.0207 |
| `full`, panel held out | −.0080 [−.0121, −.0035] | −.0039 | −.0070 | −.0143 |
| `nomem`, panel held out | +.0016 [−.0022, +.0054] | −.0037 | −.0048 | +.0111 [+.0029, +.0196] |
| `relative`, panel held out | −.0192 [−.0236, −.0149] | −.0154 | −.0095 | −.0273 |

- **Where the gain is.** Gates gain on absent truths (C3), mostly e180, and lose on displaced catalogue-present
  truths (C2) and on np. On labs they were fitted on, the C3 gain dominates. Across labs, the two roughly cancel.
- **Membership.** It helps in-distribution (+.0027) and hurts across labs (−.0095, e180 −.0255). On held-out e180,
  "head is not an NP-database member" reads as absent, and e180 C2 falls −.038. Shuffling membership columns in the
  fitted `full` model costs .015 RR.
- **Prevalence.** Reweighted to a 2–10% absent share, `nomem` (panel held out) costs .003–.007; at 30–50% it gains
  .007–.016. A known prior removes the loss.
- **EM prior adaptation (Saerens) fails across labs.** On held-out e180 it estimates a .79 absent share against a
  true .37, giving −.114 RR. Even the true-share correction there (+.0026) is below no correction (+.0111): the
  evidence's distribution moves between labs, not only the prior.
- **Predictions.**
  - `full` +.003 to +.015: held (+.0107).
  - `nomem` within .004 of `full`: held (.0027).
  - Oracle +.03 to +.06: held (+.039).
  - AUC .85–.93: held (.913).
  - `const` within ±.005: wrong (−.023). The release's insert rule is query-adaptive and was fitted, in sample, on
    these queries.
  - The `relative` variant (within-query contrasts only), pre-registered to transfer better: falsified.
  - The absent count was predicted at about 530: observed 532.
- **Cost.** 3,134 + 1,718 CPU-s, peak 1.39 GB, no GPU.
- **Decision.** Do not ship a gate on dev evidence. Read `nomem` on the prospective panels once incumbent W1/c2
  predictions exist there. Closed: membership-aware gates, contrast-only gates, and EM over the channel prior.

[RESULT](data/tmp/gate_20261120/RESULT.md) · [Run 2](data/tmp/gate_20261120/run2/result.json) ·
[Adaptation](data/tmp/gate_20261120/run2/adapt.json) · [Run 3](data/tmp/gate_20261120/run3/result.json)

