---
date: 2026-11-24
line: c3-search
arm: switch-guided-beam
status: planned
result: unknown
topics: generation, editsearch-guided, c3-absent-truth, inverse, writer
---

## 2026-11-24 · Bound the edit density and measure the net issuance effect

Evidence searched before registration includes [inverse editft](2026-11-23_inverse2_inverse-editft.md),
[biosynthetic editing](2026-11-21_gen_biosynthetic-edit-arm-on-clean-z-np.md), and
[crossover conversion](2026-11-22_gen_crossover-read-at-donor-cap-512.md). Direct `switch` joint recognizes hard switch
decoys better than its matched control. Crossover's extra keys lost as much rank to new decoys as they gained from
coverage. The deciding read is a paired change on a provenance-free issuer with the added candidates present.

- Panels: guarded 204 z_np, 534 z_other, 500 np500. Use the observed true formula to test search, with no truth injection.
- Baseline: archived lossless w=0 samples and same-formula catalogue nominees, chosen by lossless PMI. Compare baseline
  plus first edit round, then both rounds. The w=.60 guided archive gets an independent add-only arm and its union
  with the beam. The six copy-exposed spectra and four affected scored archives are excluded in the [input record](2026-11-24_c3-search_guarded-seed-pools.md).
- Round 1 uses the top eight eligible distinct seeds per catalogue, writer, any-formula analog and delta-first analog
  lane. Evaluate up to twelve graph nominees per parent and at most 96 drawings per query round. Preselect using
  similarity to the first four permissible spectrum-conditioned writer structures and soft shifted/invariant evidence
  on analogue donor cleavage fragments. The latter is applied only with compatible adduct and exact neutral delta.
  Deduplicate committed states by metric key. The next 16 paths use the switch checkpoint's joint spectral evidence.
  The second round admits only the target formula. A third round is conditional on continued measured reach/quality
  improvement. Record whether extra rounds help, and charge all new rows in the common-score ranker.
- Primary final score is unweighted addition of per-query baseline-standardized switch joint, lossless writer PMI and
  guarded cuts-only forward likelihood. Serving Omni sees clean-z series. A guarded Omni replay is a valid np500
  diagnostic. Scope the primary metric to the common guarded scoring stack. No source indicator or catalogue popularity
  enters the score. Issue one answer per metric key and report Reach@25/100, expected-tie MRR@25, paired 95% intervals,
  and new-hit gain versus old-hit displacement.

### Predictions and compute before proposing

Predict z_np reach@25 .19 [.12, .29] for baseline + search + guided and net MRR@25 +.014 [-.012, +.047],
with about 30% probability of both the .30 reach and positive MRR gates. First-round z_np exact proposal reach
will be .17 [.10, .26] including direct writing; the next round adds 4–13 new exact keys before final scoring.
Predict np500 and z_other net MRR effects +.012 [-.009, +.038] and +.009 [-.010, +.032]. The observed-formula
condition can overstate deployment reach. A T4 budget cannot be inferred from the host GPU job duration.

Estimate per edit round 0.45 CPU-h for nomination and competition keys; floor around 0.30 CPU-h mostly
tautomer-canonical keying of the admitted distinct drawings. Cached candidates reuse shared graph and fragment
features. Inverse featurization estimate 0.05 CPU-h per round, floor 0.025. Per stage peak anon 2.4 GiB, minimum
0.75 GiB (workers plus finite candidate/graph arrays). Zero GPU is reserved during generation or feature building.
Inverse applications expect roughly 300–450k candidate/acquisition pairs for a round, from 1,238 x at most 96
candidates x mean valid acquisition count. Extrapolate useful GPU time of 24–42 GPU-s from the prior yardstick,
floor 20–35 GPU-s for the same tower/cross forwards. Allow warm graph setup separately and measure actual GPU busy.
Predict peak VRAM 16 GiB and base model/packed-block minimum 5 GiB. Aim for 75% busy with prebuilt cache rows.

### Continuation score registration

Keep up to four of 16 continuation slots for off-formula intermediates, scored by inverse embedding affinity.
The cross-head's fragment annotations depend on the candidate formula, so raw joint scores on those states would
penalize their outstanding formula gap. Use joint scores for target-formula states and report both lane counts.

### Masked peripheral rewrite arm, registered before scoring

For a query whose best target-formula joint score improves between rounds, take its top three second-round
parents. Cut a single bridge and use mass-supported fragment intensity to find the two least supported
peripheral groups of 3–16 heavy atoms. Keep the core and its bond to the group fixed. Propose exact-formula
switch isomers within the masked group, up to 22 nominations per query. Sample up to eight distinct masked
completions with weights from (1 + .6) times canonical lossless log q minus .6 times its formula-only log q.
Keep this arm separate from the independently sampled guided-writer union. This is a restricted writer rewrite
over a finite graph menu.

Predict an extra 0–4 z_np exact hits and mean MRR change within .008 of beam + guided. Forecast .05 CPU-h
including keys, floor .03 CPU-h, anon peak 1.1 GiB and a 0.45 GiB working minimum. The small masked lane's
additional inverse budget is 2–8 useful GPU-s and can share the same model shapes as the beam. Final combined
forward and writer passes over approximately 250k exact-formula keys are estimated at 50–110 and 45–105
useful GPU-s respectively, with 40–85 and 35–80 GPU-s floors for model work. Host peak estimates are 4.6 and
3.1 GiB anon, floors 1.5 and 0.9 GiB. Forward and writer GPU peak estimates are 14 and 10 GiB, with 6 and 4 GiB
resident minima for the models and full inference batches. Preserve precomputed graph, fragment and spelling
features from the CPU stages. Run the guarded benchmark through `scripts/editsearch/c3_benchmark.sh`, which
binds the audited checkpoints and input digests.

### Separate guarded Omni comparison on np500

After the common score read, score the identical target-formula np500 slate with the series-guarded
`omni-kin2/ema_2822.pt`. Substitute its provenance-free spectral score for cuts-only likelihood on np500,
with identical inverse, writer, and candidate membership. Use the audited weight digest in the launcher.
Estimate 15–35 useful GPU-s and a 12–25 GPU-s floor for model kernels, 4.5 GiB host peak and 1.2 GiB minimum,
14 GiB VRAM peak and 6 GiB minimum. The two-worker scorer reads prewarmed graphs and scope resources.
