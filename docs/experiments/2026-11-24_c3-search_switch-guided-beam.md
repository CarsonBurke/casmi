---
date: 2026-11-24
line: c3-search
arm: switch-guided-beam
status: completed
result: "gate missed. Full guarded fusion z_np Reach@25 .0539→.0490 and ΔMRR −.00508 [−.01126, −.00072]; z_other ΔMRR +.00067, np500 −.00612. Guarded np500 Omni full-arm Reach@25 .206→.230, ΔMRR −.00263. z_np exact slate ceiling 12/204"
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

### Panel-sharded first round

Run clean-z round 1 from its complete catalogue, unguided writer and analog seed lanes while the other writer
archives finish. Those same rows are consumed after the full pool seals. The independent guided writer does not
enter the search and can finish separately. The stage has 738 queries and at most 70,848 nominations.
Base the revised cold-key budget on the W0 lane: forecast 0.60–1.05 CPU-h, with 0.48 CPU-h floor for
certificate work over unique admitted drawings and array-mode expansions. Expected anon peak 1.5 GiB, necessary
working set .65 GiB. Use four CPU workers, zero GPU. The 96-drawing cap is unchanged.

For np500 use the same round-one options with its separate exact K=40 unguided writer slate. Expect
0.45–0.78 CPU-h (floor .38 CPU-h), 1.2 GiB peak anon and .6 GiB working minimum. Zero GPU. Its
2,000–4,000 acquisition count is retained by the signed queries, independent of writer guidance.

### CPU-pack the inverse cross-head

The prior warmed switch scorer's 34.5% busy and 23.21 GiB VRAM show that graph-cache hits alone leave too much
pair preparation inside the lease. Use the existing bench inverse physical packer on the CPU. It prepares
fragment windows and every candidate/acquisition tensor, caps a block at 16,384 pairs, and binds the emitted
record identities to the switch shape. The GPU reads one-batch lookahead from the packed CPU output and reuses
the same inverse model across panels. Forecast 0.22 CPU-h per round (floor .15), 2.5 GiB anon peak and 1.2 GiB
minimum for Torch pools and bounded block state. Use four CPU workers and a 5 GiB cap. Declare 24 GiB GPU
memory and measure both actual peak and busy. The score's useful GPU work estimate remains unchanged.

### Key only candidates with a possible identity match

The first cold clean-z nomination job reached 219 of 1,065 keying batches after 235 wall-s in the key stage.
This extrapolates to roughly four CPU-s/query before either verifier runs. The full-key implementation fails
the latency objective even before its MRR read. Stop it and reuse `casmi.chem.key_duplicates` and
`keys_sharing`. The heavy-atom skeleton is a necessary condition for metric-key equality. Use it to key only
drawings that can alias another candidate or a fixed slate key. An otherwise unique drawing receives a
physical row ID. Confirm exact metric keys on the ranked continuation shortlist before the series veto and
at evaluation wherever a drawing can share its query's truth key. This preserves the nominal endpoint,
candidate cap and exact identity decisions.

Forecast 0.14–0.30 CPU-h per panel for nomination and selective key checks (floor .10), 1.2 GiB peak anon
and .6 GiB working minimum. Compute costs of parent certification are charged to their round's CPU job.

Stage the writer/catalogue baseline concurrently with round-one CPU nomination. Its exact drawing union
uses the same per-round CPU packer and switch weights. Forecast .19 CPU-h for those pairs (minimum .13),
plus .035 CPU-h for cold shared drawing features. Peak anon 2.5 GiB and floor 1.2, zero GPU during this
stage. The output is reused by the final comparison.

### First-round nomination result

Selective certification jobs 24976 and 24977 finished in 418 and 364 CPU-s, with anon peaks 2.47 and
1.56 GiB. They emitted 69,981 unique clean-z candidates and 47,363 np500 candidates before the formula
cut, reducing the cold-key work considerably. On target formula, the 41,651 clean-z nominees contain
7 z_other and 0 z_np truths absent from the unguided/catalogue base. The 26,065 np500 nominees contain
26 new truths. The read uses the same exact metric-key endpoint as the two-edit audit. These are raw
nominations before the switch verifier or final spectral score.

For diagnosis, replay the actual first-round proxy only on the known one-edit successful z_np parents
from the registered witness audit. Count target matches among each parent's first 12 candidates and
after the full blind 96-slated nomination. This is a read-only attribution. Predictions: the parent
quota / proxy identifies fewer than 15 of 46 one-edit reachable queries, and the global slate keeps
fewer than half. Estimate 0.02 CPU-h (minimum .012), 0.75 GiB peak anon and .35 minimum, zero GPU.

Job 24986 replayed the blind first-round proxy on the witnessed one-step z_np parent rows. All 46 witnessed
queries still had an eligible parent. Two truths entered a parent's first 12 children (parent ranks 6 and 8),
and neither entered the combined 96-candidate slate. This isolates the principal first-round loss before
inverse scoring. The run cost 2.1 CPU-s with .637 GiB peak anon.
[Nomination diagnosis](../../data/tmp/c3_search_20261124/nomination_diagnosis.json) ·
[Diagnosis script](../../data/tmp/c3_search_20261124/diagnose_nomination.py).

The verified support is 68/204 z_np when direct writer draws and two-edit witnesses are unioned. More
accurate ranking of the 96 emitted rows cannot restore candidates that the graph proxy already discarded.
The next proposal mechanism needs spectral evidence when selecting moves.

### Direct writer-only read

While the switch lease is queued, compare exact K=40 unguided archive candidates to their union with the K=40
guided archive. Order by the maximum stored conditional score for each key across the available archive
spellings. This diagnostic omits catalogue and edits. It tests the diversity and displacement of the archived
writer samples before teacher rescoring. Given the first two archive lanes' direct reach, predict a small z_np
change and a nonpositive np500 change. Estimated CPU less than 8 s (floor 1) and less than 0.75 GiB
working memory (floor .25), zero GPU.

The archived writer-only read used common scores on shared keys. Adding guided draws changed expected-tie
MRR@25 by −.00002 on z_np, −.00008 on z_other, and +.00003 on np500. The guided slate contributed 0, 11 and
3 new keys that matched truths, respectively. Reach@25 was .049 → .049, .088 → .086, and .198 → .200.
Every new z_other hit fell below rank 25. This records the archive's additive contribution under its native
conditional scores. The full beam test uses teacher PMI and separate spectral evidence.
[Archive read and paired intervals](../../data/tmp/c3_search_20261124/archive_writer_read.json) ·
[Archive read script](../../data/tmp/c3_search_20261124/archive_writer_read.py).

The baseline and round-one inverse packs retained 116,755 and 117,344 candidate rows. CPU jobs 24980 and
24984 used 171 and 197 CPU-s and peaked at 3.36 and 3.35 GiB anonymous. The original .22 CPU-h estimate
overstated this packed path's compute. The packs occupy 1.6 and 1.9 GiB. Job 24987 is the first guarded
GPU lease (snapshot `d065e914ee57`). It is queued under the shared GPU admission controller.

### Lower-memory compiled inference lease

Job 24916 from hwopt read the identical inverse architecture and matched control checkpoint with bounded
compiled blocks and no CUDA graph capture. Its measured peak was 6.93 GiB VRAM, substantially below the
captured yardstick. Use the same compiled scorer without capture for the staged C3 read, with 16,384-pair block
caps and pinned input lookahead. Reserve 10 GiB VRAM and keep 6 GiB host. Estimated necessary model memory
is 5–7 GiB. Measure GPU busy and peak directly. The seed, evidence, model and metric inputs are unchanged.
Cancel the earlier 24 GiB lease before it starts and reuse the complete CPU preparation.

### First inverse result and parallel CPU continuation

Lease 24994 completed on the packed evidence. It scored 117,344 rows, peaked at 5.7 GiB VRAM and 2.2 GiB
anonymous, and measured 16% lease GPU busy. This hardware gate missed despite removing graph and pair
featurisation from the lease. Startup, input transfer and score aggregation remain in the measured path.
Continue CPU round-two nomination and packing in parallel with the already queued baseline inverse.
Estimate .33 CPU-h for parent certification, nomination, and deduplication (floor .22) and .065 CPU-h
for native spectrum/candidate packing (floor .045). Expect 3.5 GiB peak anon, 1.2 GiB working minimum,
and zero GPU for this stage. Reuse these exact outputs in the comparison.

Round-one pinned-input stalls totalled .060 s across the two panels. The score loop took 15.76 s of the
22.8 s lease. Input starvation alone cannot explain 16.4% busy. Future inverse stages use a 7.5 GiB GPU
and 5 GiB host declaration from the measured 5.73 GiB GPU and 2.19 GiB anon peaks; rounded capacity includes
the uncharged mapped rows. This is a resource update without a change to inference or evidence.

The first baseline lease (25005) exited before model load because its resumed pack symlink was relative
to the wrong directory. Resolve the existing baseline pack to an absolute path and check its receipt before
submission. The reused features and declared CPU/GPU budgets are unchanged, except the inverse declaration
already revised from the measured round-one peak.

Record an inverse-only issuance diagnostic on the same frozen rounds before adding the forward and writer
heads. The score is switch joint alone. Preserve the final combined score as the gate. Expect ≤.10 z_np
Reach@25 because round one supplied no new keys and the direct base's reach is .054 at K=40.
Estimated CPU under 20 s (floor 5) and peak anon .7 GiB (floor .35), zero GPU.

Read the first round and the matched baseline by switch joint alone as soon as both are sealed.
This intermediate read uses the same comparison and metrics code, with only round-one edit rows. Forecast
nonpositive z_np MRR change because it supplies no new truth, and a small gain on np500 if its new keys
convert. Reuse the CPU pricing from the complete inverse-only read.

### Round-one switch-only issuance

The baseline replay succeeded in job 25015 at 5.91 GiB GPU peak and 20.5% busy. The exact key read
(25018) used the common switch score for both slates. Reciprocal rank is in expectation over ties.

| Panel | Reach@25, base → round 1 | Reach@100, base → round 1 | MRR@25, base → round 1 | Paired MRR change, 95% interval |
|---|---:|---:|---:|---:|
| z_np | .0539 → .0539 | .0539 → .0539 | .02008 → .01980 | −.00028 [−.00062, −.00002] |
| z_other | .1011 → .1124 | .1086 → .1217 | .02960 → .03020 | +.00060 [−.00201, +.00376] |
| np500 | .1980 → .2340 | .2140 → .2660 | .07572 → .08184 | +.00612 [−.00082, +.01412] |

The 26 new np500 truths add +.01120 MRR; existing truths lose −.00507. Four exact new np500 keys
came from delta-first donors in the retained slate, 20 from catalogue starts and two from writer starts.
[First-round inverse metrics](../../data/tmp/c3_search_20261124/benchmark/read_inverse_round1/read.json).

### Two-round candidate ceiling before learned fusion

Round-two job 25009 produced 116,225 rows for 1,237 queries and prepared them for switch scoring. It
used 8,830 target-formula and 2,938 off-formula clean-z continuation parents, and 5,986 and 1,999 on
np500. Nomination, including exact parent key checks, took 616 CPU-s. The complete job peaked at 3.2 GiB
anonymous. Record the unranked number of truths available after each emitted round while the switch replay
runs. This is an upper bound on same-slate Reach@25 under every reranker. The base omits guided writer in this
contrast. Use the exact key reader and retain the three full panel denominators. Predict no more than four
round-two added z_np truths given the parent-cap diagnosis. Estimated under 20 CPU-s (floor 5), peak .8 GiB
anon (minimum .35), zero GPU.

The ceiling read (25034) used 9 wall-s and .56 GiB peak anonymous memory. It found the following exact
truths anywhere in each slate, before rank truncation.

| Panel | Base | Round 1 union | Round 2 union | Round 2 union + guided draws |
|---|---:|---:|---:|---:|
| z_np | 11/204 | 11/204 | 12/204 | 12/204 |
| z_other | 58/534 | 65/534 | 68/534 | 78/534 |
| np500 | 107/500 | 133/500 | 145/500 | 148/500 |

The second round contributes one new z_np truth. The production slate caps z_np Reach@25 at .059 before
the masked rewrite arm. Compare the exact witness audit's .333 across edit paths and direct writer draws.
[Stage ceilings](../../data/tmp/c3_search_20261124/benchmark/slate_ceiling.json).

The round-two GPU pass (25031) took 26.1 lease-s, peaked at 5.81 GiB VRAM and 2.19 GiB anon, and was
20.5% GPU busy. Ranking the two-round beam using switch joint only (25035) gave Reach@25 .0441, .1105,
and .2240, and Reach@100 .0588, .1273, and .2780 for z_np, z_other, and np500 respectively. Their MRR@25
changes from the matched base are −.00242 [−.00476, −.00014], −.00147 [−.00408, +.00145], and
+.00235 [−.00755, +.01266]. On np500, the extra round adds 12 exact truths to the slate but gives back
.00378 MRR versus round one at the same switch score. The replacement proposer needs to choose more
informative edits per nomination. The full fusion and masked arm read follows separately.
[Two-round switch-only metrics](../../data/tmp/c3_search_20261124/benchmark/read_inverse/read.json).

### Final score CPU preparation budget

Prepare the complete target-formula slate, including the masked menu, once outside both verifier leases.
The inverse stages have already populated shared molecule records. The additional work is one canonical
writer spelling per distinct drawing, checkpoint-vocabulary token encoding, one cached molecule lookup per
row and construction of the sorted candidate map. Forecast .12–.22 CPU-h (floor .10), 3.5 GiB peak anon
(working minimum 1.0 GiB) and zero GPU. Use four CPU workers and preserve the shared fragment records.
The two fixed score joins and paired bootstrap are expected under 20 CPU-s each (floor 5) with peak anon
under .85 GiB (working minimum .35), zero GPU.

The masked menu (25037) retained 15,737 candidates across 869 queries from 2,661 continued parents. Its
nomination scope took 212 CPU-s and 2.15 GiB anon, versus the registered .05 CPU-h and 1.1 GiB estimates.
The rewrite pack took 57 CPU-s and 2.69 GiB peak anon (25042). The inverse replay (25044) used 11.3 lease-s,
5.38 GiB VRAM peak and 2.3% GPU busy. Final-slate preparation (25045) used 134 CPU-s and 1.07 GiB peak
anonymous. It delivered 315,916 target-formula rows, all supported by the forward cache, and 313,867
supported canonical spellings for 314,529 distinct drawings.

Submit the forward, writer and np500 Omni verifiers as independent leases on the same sealed final slate.
This arrangement lets controlled admission fit any eligible lease while an older, larger lease waits.
The original candidate memberships, checkpoint digests, predictions and resource declarations hold.
[Final CPU preparation receipt](../../data/tmp/c3_search_20261124/benchmark/final/prepare.json).

The same lossless checkpoint and `ListReader(prior=True)` in job 24893 peaked at 3.25 GiB VRAM and
1.54 GiB host anon. Its fixed batch buckets match this verifier. The C3 replay has a separate graph pool
per bucket, so allow 8 GiB VRAM for those captures and keep the 5 GiB host cap for its longer input table.
Lower queued job 25051's declaration using the measured replay. Scoring and its compute forecast are unchanged.

Job 25051 loaded the checkpoint and failed before scoring on a nonexistent writer config field. The
writer's conditioning is `board`; the sealed config loads with `lossless=True` and `board=0`. Fix the
compatibility guard and share one CUDA graph pool across its fixed buckets, as in job 24893. The retry
uses the same prepared slate, digest, 8 GiB VRAM, and 5 GiB host. No prior scores need replacement.

The guarded cuts-only checkpoint's matched reader measured 11.77–12.1 GiB VRAM across np500 and H1
leases. Reserve 16 GiB for this candidate mix, retaining headroom for the generic reader's batch fitting.
Adjust queued job 25047 in place. The registered 6 GiB host cap, query bags and candidate rows are unchanged.
[Measured forward rereads](2026-11-24_simdata_matched-forward-read.md).

Read switch joint plus teacher writer PMI as an ablation once the writer replay seals. Compare the same
candidate slates, including the sampled masked completions. Expect z_np Reach@25 below .08 from the
measured slate ceiling. On np500, predict guidance and the masked lane each change net MRR by less
than .006 in magnitude. This measures the writer's contribution before adding either forward model.
Estimated CPU work under 20 CPU-s (floor 5), peak .85 GiB anon (floor .35), zero GPU.

### Switch + writer PMI ablation

Job 25069 scored the complete 315,916-row slate. It took 97.3 lease-s, peaked at 2.47 GiB VRAM and
1.75 GiB anon, and measured 36.9% GPU busy. Use 4 GiB host and 4 GiB VRAM for future same-shape writer
reads. The paired ablation (25078) compares the matched base to beam + guided archive + masked samples.

| Panel | Reach@25 | Reach@100 | MRR@25 | Paired MRR change, 95% interval |
|---|---:|---:|---:|---:|
| z_np | .0539 → .0490 | .0539 → .0588 | .01467 → .01065 | −.00402 [−.00712, −.00134] |
| z_other | .0993 → .1105 | .1086 → .1442 | .02375 → .02171 | −.00204 [−.00740, +.00360] |
| np500 | .1760 → .1360 | .2140 → .2780 | .04056 → .03193 | −.00863 [−.01457, −.00289] |

The sampled masked arm adds zero exact truths across the three panels and adds about 5–6 scored decoys
per query. It lowers MRR@25 relative to beam + guided under switch and writer PMI. The complete emitted
z_np ceiling is 12/204, including both writer arms. That rules out the reach gate on this candidate set.
[Switch and writer metrics](../../data/tmp/c3_search_20261124/benchmark/read_inverse_writer/read.json) ·
[Writer replay receipt](../../data/tmp/c3_search_20261124/benchmark/writer.json).

### Bounded forward batch replay

The guarded cuts-only checkpoint uses a 1.9M-pair training batch. The shared admission controller has
repeatedly had only 9–15 GiB free while the declared 16 GiB forward job waits. Set the forward inference
batch cap to 950k pairs. Existing `fit_batch_shape` still fits all supported candidate/acquisition units
and the likelihood and reduction are unchanged. Predict 8–10 GiB VRAM peak from the training recipe's
6.8 GiB/M pair slope and the fixed model/buffer allocation, a 6.5 GiB working minimum. Declare 11 GiB VRAM,
retain 6 GiB host (predicted 4.6, floor 1.5), and charge 50–125 useful GPU-s (floor 40–85) for the same
315,916 rows, with potentially more launches. The model/checkpoint and candidate digests are fixed.
Replace the queued larger-batch job before it starts.

The native OmniServer split-path profile reached 3.58 GiB VRAM on the H1 inputs. The np500 replay packs a
larger slate and can fit new count/read shapes, so allow 12 GiB and retain the 6 GiB host cap. Update the
still-queued np500 job 25052. The useful GPU and minimum compute estimates remain unchanged.
[Split-path scope log](../../data/tmp/hwopt_20261124/local-stage-leases/split/rss.jsonl).

### Stream the Omni graph records

Job 25052 found all 126,182 distinct np500 graphs in the shared molecule cache. The native reader then
tried to copy them to a single in-memory window and hit its host cap before scoring. It ended at 5.9 GiB
resident, 5.6 GiB anonymous, and 181,533 memory-high reclaim events. Switch to `OmniServer(table=False)`
so its bounded native batches read from the existing memory map and read-ahead, preserving the same
graphs, cases and model. Expect 3–4.5 GiB anonymous (floor 1.2) and the same 12 GiB VRAM declaration;
retain the 6 GiB host cap and original useful GPU estimates. Precomputed fragment rows remain shared.

The streaming replay (25112) completed at 3.5 GiB anon, 5.7 GiB inclusive host peak, and 10.6 GiB VRAM
within the same host cap. It measured 237 lease-s, 280 CPU-s, and 14% GPU busy. Read the registered Omni
comparison independently on np500 using its completed score table. The fixed paired query set and all
memberships are unchanged. Expect below 15 CPU-s (floor 4), .65 GiB peak anon (floor .30), zero GPU.

### Guarded Omni + switch + writer PMI on np500

Job 25138 read all 500 queries. The paired interval is against the base using the same three heads and
fixed baseline normalization. Omni uses its spectral score with the separate structure prior omitted.
This checkpoint has the list-dependent head disabled. The canonical writer read uses one spelling of
each frozen drawing. The archived clean-z writer used tautomer-normalized drawings, so its nominal
PMI values are a different scoring surface.

| Arm | Reach@25 | Reach@100 | MRR@25 | Paired MRR change, 95% interval |
|---|---:|---:|---:|---:|
| Base | .206 | .214 | .10151 | — |
| Round one | .236 | .266 | .10321 | +.00170 [−.00559, +.00952] |
| Two-round beam | .228 | .286 | .10234 | +.00083 [−.01075, +.01341] |
| Beam + guided | .232 | .286 | .09918 | −.00233 [−.01639, +.01223] |
| Beam + guided + masked | .230 | .284 | .09888 | −.00263 [−.01689, +.01194] |

The two-round beam adds 38 exact keys and +.01994 MRR from new truths; displaced incumbent hits cost
−.01911. Guided and masked draws increase displacement. The point gain from round one alone is small,
with a paired interval that includes zero. The Omni replay's major scope times were 66.2 s for edge
counting, 91.6 s to build or prewarm graph shapes, and 64.7 s for the batched read.
[Omni metrics](../../data/tmp/c3_search_20261124/benchmark/read_omni/read.json) ·
[Streaming replay receipt](../../data/tmp/c3_search_20261124/benchmark/omni_np500.json).

### Final shared guarded comparison and decision

The common issuer uses cuts-only forward likelihood, switch joint and lossless writer PMI on all three
panels. The paired baseline is the same-formula catalogue plus the unguided K=40 writer slate. The full
arm adds both edit rounds, independent w=.60 writer proposals, and up to eight samples from a single
restricted peripheral rewrite round. The read uses the observed formula and the signed series and exact
metric-key veto. Every panel retains its full denominator after the six acquisition copies are removed.

| Panel | n | Reach@25, base → full | Reach@100, base → full | MRR@25, base → full | Paired MRR change, 95% interval |
|---|---:|---:|---:|---:|---:|
| z_np | 204 | .0539 → .0490 | .0539 → .0588 | .02680 → .02172 | −.00508 [−.01126, −.00072] |
| z_other | 534 | .1086 → .1180 | .1086 → .1442 | .03427 → .03494 | +.00067 [−.00509, +.00694] |
| np500 | 500 | .1960 → .1840 | .2140 → .2820 | .06118 → .05506 | −.00612 [−.01488, +.00332] |

The two-round beam alone yields Reach@25 .0539, .1142 and .1960, Reach@100
.0588, .1273 and .2820, and paired MRR changes −.00170, +.00104 and −.00102, respectively. Round one
raises z_other MRR by .00203 and np500 MRR by .00293, with both intervals spanning zero. The full z_np
arm adds +.00035 from its one new truth and loses −.00543 from incumbent displacement. The final slate
has 12 exact z_np truths out of 204. The witness audit found 68 before proposal pruning, including direct
writing. All 46 one-edit witnesses had a qualifying parent; only two survived the per-parent nomination
cap and neither survived the global first-round cap. This is the binding loss for this implementation.
The .30 Reach@25 and positive net MRR gate fails.

Job 25108 scored the common 315,916-row table with 950k-pair batches. Its lease took 587.1 s, used
1,353 CPU-s, and peaked at 3.85 GiB VRAM and 2.68 GiB anon. The 144.2 s of memory-full stalls and
6.6% GPU busy identify the cold graph streaming and collation as remaining performance costs. Future
replays of this shape can declare 5 GiB VRAM. Across the successful GPU leases, GPU busy was 2.3–36.9%.
The 75% gate fails. T4 end-to-end latency remains unverified. CPU-only generation and inverse packing
ran through `cpujob`; final forward batch collation remained inside its lease.

The focused tests passed on 60 distinct cases. Retain the input and per-query result tables and the inverse
pack digests. The four transient native inverse packs can be regenerated from the bound round tables.
[Common metrics](../../data/tmp/c3_search_20261124/benchmark/read/read.json) ·
[Per-query common ranks](../../data/tmp/c3_search_20261124/benchmark/read/per_query.parquet) ·
[Forward replay](../../data/tmp/c3_search_20261124/benchmark/forward.json) ·
[GPU scope and CPU pack receipts](../../data/tmp/c3_search_20261124/benchmark/receipts/).
