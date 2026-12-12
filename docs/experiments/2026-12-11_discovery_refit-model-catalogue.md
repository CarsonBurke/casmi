---
date: 2026-12-11
line: discovery
arm: refit-model-catalogue
status: completed
result: "TRAIN family fold 0 with true formula, full native catalogue, 17,592/18,038 covered. RR@25 joint .50233 vs bits .37385, Δ+.12848 [.12220,.13477]. Nearest R2 ≥.80 on 1,032 covered owners Δ+.06627 [.04554,.08701]."
topics: inverse, retrieval-recall, eval-protocol, metric-key, shortcut-leakage
code: scripts/discovery/refit_model_catalogue*.py, tests/test_discovery_refit_model_catalogue.py
scratch: data/tmp/discovery_refit_model_catalogue_20261211
---

## 2026-12-11: refit-model-catalogue (discovery)

### 2026-12-11 · Before any catalogue grades or contact with the answer ledger

[37947](2026-12-11_discovery_refit-model.md) established a large difference on a bank
with one answer per query. Its primary .95938 versus .92407 used a median of five
possible keys and supplied the formula. Its closest Tanimoto stratum was much
less decisive. [37965](2026-12-11_discovery_refit-catalogue.md) counted a median
of 2,948 catalogue representatives for those same input formulas. The [older isomer
assay](2026-11-22_omnirow_verifier-information.md) inserted the target, capped rivals
and saw a large drop in incremental evidence on close cases. [37922](2026-12-11_discovery_refit-structure.md)
established the 9,216 physical bit inputs and owner order. No previous open
catalogue comparison found for this teacher.

The primary comparison is frozen joint minus bits, equally weighted expected
RR@25 over **all 18,038 TRAIN fold 0 owners**. Same family closure, enrollment,
measured spectra and training plan as 37947. Keep both 37936 networks and all
their parameters fixed. Use the externally supplied exact count vector to
choose a candidate group, never as a model feature. Require every one of the
20,785,817 unique isomer representatives in 8,352 groups. Score all 88,171,434
query-candidate pairs. Never add a missing answer. No surrogate standard-key
matches, cap on competitors, optimized cutoffs, private data, other evaluation
panel or reserved 992. Register the score tape before opening answers.

Forecast .88 key coverage, .24 joint vs .17 bits RR@25 overall, .54 joint
recall@25 conditional on coverage. Assign .75 probability to a positive primary
change. Expect at least half of represented answers to face a different indexed
structure with Morgan radius-two Tanimoto ≥.65. Expect joint under .20 RR in
the largest groups (≥10,000 keys). The nearest-candidate strata use the catalogue
representative as drawn for the key. Thresholds .65 and .80. Report a cold
query swap within each role-0 formula with at least two owners, preserving all
misses. Rotate by the original lexical TRAIN keys as in 37947. Include the
random-tie baseline and the subset with catalogue support. Use the same expected
tie rule and paired family-cluster intervals conditional on both fits.

The training ledger is positive-only. This role tests catalogue ordering with
known formula and coverage failures. It cannot test formula inference, query
generation, distribution transfer, unknown compounds outside the database, or a
deployment policy. Acquisition artifacts can contribute. Treat the interval as
descriptive after inspecting the earlier probe and sharing candidate banks.

### Compute declaration

Use the [catalogue projection](2026-12-11_discovery_refit-catalogue.md) once per
consumer. Profile genuine measured query projection and representative contiguous
catalogue windows. No answers, predictions or quality read on the profile. Then
freeze the score tape for a separate grade. Use mlq and gpuscope with two CPUs,
4G host and 7G VRAM, no more than 90 GPU-s combined. A distinct formula tile needs
one candidate tower encoding shared across its receivers and both models. The first
layer alone takes 98 TFLOP in total. The 23.94 GB packed read and >3 TB of working
device traffic impose a further floor. Profile forecast 5–13 s, ~2 GiB RSS and
4 GiB VRAM, floor ~3 s / 1.2 GiB host / 2 GiB device for loads and queries.
Full pass forecast 20–62 s and .0173 CPU-h, ~2.8 GiB RSS, 5 GiB VRAM,
minimum ~8 s for startup, streaming and dense scoring with the fixed FP32 rank
precision. Update from profile before admission.

Synthetic tests via cpujob 2 CPUs 3G 34s each, expected 2–7 CPU-s, .6 GiB
RSS, floor 1.5 CPU-s / .4 GiB. CPU-only reduction of fixed predictions via
cpujob 2 CPUs 4G, estimated 8–45 CPU-s, .0125 CPU-h, 1.8 GiB RSS, floor ~4 s
and .8 GiB for streamed paired counts, compact orders and bit operations.
Keep signed aggregate and retrieval proof. Release large transient derivatives
only after all readers finish. Catalogue preparation is budgeted separately.

### 2026-12-11 · Before full issue

37987 passed seven CPU tests of the ragged query axis, empty or invalid groups,
split windows across a large formula, complete assignment and equivalent scores
under independent versus shared projection on both frozen architectures. 37989
profiled the three fixed windows at 262,144 representatives each. Times .2324,
.1208 and .1343 s including both arms with 1.20M, 3.98M and 2.35M underlying
rectangle pairs. No predictions retained. Total 4.04 wall s, 3.87 CPU-s,
1.77 GiB RSS, 3.28 GiB allocated, 4.30 GiB reserved. Pins 7ba25b15 catalogue,
5795aef6 fit and 57e3ac09 issuer. The [independent count](2026-12-11_discovery_refit-catalogue.md)
after registration is 17,592 matches, 446 misses and zero unresolved. Grading
will open those addresses only after issuance.

All 20,785,817 rows at observed rates give 9.6–18.5 s of GPU streaming, ~4 s
for startup, validation and tape release. Expect 14–23 s plus possible cold
page reads. Floor ~10 s, 2.5 GiB RSS including the final host score array,
3.3 GiB live VRAM. mlq + gpuscope 2 CPUs, 4G/7G, priority 2, 42s for measured
variance and I/O, ~.0064 CPU-h. Command module
`scripts.discovery.refit_model_catalogue issue --catalogue 7ba25b150e2454d89ab73dd2e59dd47599ba664841ff5b32e6f7bdb547cda902`.
No parameters change. Preserve the compact top-25 physical ordinal order in
addition to the registered tie-aware comparison. Use an exact-score descending
sort and physical ordinal ascending for this raw retrieval proof.

### 2026-12-11 · Cold stream correction before first successful release

37992 hit the 42 s cap. No candidate scores published. 10.4 CPU-s, 1.15 GiB
peak resident against 3.8 GiB including file cache, 334 MemoryHigh events.
The window profile did not measure sustained cold throughput. Unmapping alone
does not retire the pages charged to that job. Keep tile layout, model, role,
query set and output identical. Read the same immutable file directly into the
two pinned buffers, advising the kernel to retire completed 128 MiB spans.
Check the stream in a fixture and sustained 3 × 1,572,864 rows at beginning,
middle and end on CPU. Forecast 3–10 CPU-s (.0028 CPU-h), .7 GiB RSS vs
2 CPU-s/.4 GiB import and transfer floor. cpujob 2 CPUs 3G 30s. Lead
authorizes 85 additional GPU-s after cost reassessment.

### 2026-12-11 · Streaming read cost

38003 passed eight tests including seek, reuse and truncated-file rejection.
38004 read 5,435,817,984 bytes through that transport. The three 1.81 GB
windows took .414/.427/.421 s, 2.14 CPU-s overall, .73 GiB RSS, .55 GiB
including charged file cache in the cgroup. At these rates the 23.945 GB
transfer takes 5.56 s, partly hidden under 9.6–18.5 s for the matched projection.
Keep the same GPU invocation and 4G/7G bounds under a 69s limit for long
tail variation beyond the earlier failed 42s. Forecast 14–29s, .0081 CPU-h,
2.5 GiB peak RSS and 4.3 GiB reserved VRAM, ~10s minimum. No model selection
or change to scoring semantics. Log measured sustained read time separately.

### 2026-12-11 · Frozen before outcome lookup

38008 sealed `scores.json` SHA256
`2d499ee448aec86b5764f79460997f333eedd10acf9d33106bce34a9f74e4aaa`,
issuer 930f34bb, 705,371,472-byte `scores.f32` SHA256
`ed506c33c805c3a22c9c7210e23dba32e9c07143cc02b2ad50a11f7614882d64`.
All 88,171,434 pairs in both models finite. 2,540 tiles took 7.52 s including
5.03 s of file reads. No MemoryHigh events. 12.09 s overall, 11.57 CPU-s,
2.39 GiB RSS, 2.99 GiB allocated, 3.64 GiB reserved. Total GPU job wall
including the failed attempt about 59 s. Rectangular work touched 234,695,464
pairs per arm. The extras are small matrix products coalescing many formulas
around a more expensive shared structure encoding. Only within-formula cells
enter the sealed tape.

Before grading, [37991/37998](2026-12-11_discovery_refit-catalogue.md)
found 1,272 same-key differences in the candidate's feature vector relative
to the original TRAIN drawing. Include descriptive grades on those and the
unchanged rows, split by disagreement outside torsion. Preserve the all-owner
primary, close-pair thresholds, controls and cutoffs. The shifted placebo
reassigns sources across target families and is descriptive only. Keep one
CPU scan for both drift and nearest Tanimoto at 120,000 buffered rows. Use
the declared CPU grade allowance with a 72s timeout for I/O variation,
including 5–10s reading the pack. Run the shelf of small fixtures again.

Also evaluate the exact expected grade under uniform permutation of all
fold-0 owners within formula, including fixed points and missing answers.
Use the same tolerance and the 12,750-owner repeated-formula population. A
high value would indicate that both models can rank plausible library
members from the catalogue even without preferring a specific pairing.
Report the change in the null separately from the extra change under aligned
pairing. This is supplementary and conditioned on TRAIN formula membership,
not a way to measure what part of a spectrum supplied information.

### 2026-12-11 · 38015 primary read

The frozen joint encoder improved ranking on this conditional task. The
18,038-owner mean includes 446 zeros in both arms. Conditional on a match,
joint recall@25 is .85184. Wider groups were much easier than forecast.
Narrow neighborhoods remain difficult despite favorable retrieval. Only
6,343 of 17,592 covered owners had a rival at ≥.65, fewer than predicted.
Nearest-similarity p10/50/90 are .375/.591/.767. The nearest computation
assigns zero with no rival. Eight full slates have width one. Twenty-two
answers have a different representative with identical Morgan-2 bits.

| TRAIN owners | n | Bits RR@25 | Joint RR@25 | Joint less bits, paired 95% | Bits R@25 | Joint R@25 |
|---|---:|---:|---:|---|---:|---:|
| All | 18,038 | .37385 | .50233 | +.12848 [.12220, .13477] | .70656 | .83077 |
| Covered | 17,592 | .38333 | .51507 | +.13174 [.12527, .13820] | .72448 | .85184 |
| Same population as 37947 isomer read | 12,750 | .36403 | .50565 | +.14162 [.13437, .14888] | .69678 | .83557 |
| Nearest ≥.65 | 6,343 | .32763 | .42806 | +.10043 [.09086, .10999] | .72631 | .83911 |
| Nearest ≥.80 | 1,032 | .26636 | .33264 | +.06627 [.04554, .08701] | .68508 | .78585 |
| K <128 | 848 | .53172 | .58761 | +.05589 [.03292, .07885] | .91745 | .92453 |
| K 128–2,047 | 6,583 | .41304 | .52480 | +.11176 [.10276, .12076] | .74905 | .85159 |
| K 2,048–9,999 | 7,726 | .34999 | .48963 | +.13964 [.13027, .14902] | .67952 | .81407 |
| K ≥10,000 | 2,881 | .30182 | .45995 | +.15812 [.14367, .17258] | .61992 | .80042 |

10,668 families for the primary sandwich interval, fixed fits. Joint gained
on 8,014 and lost on 3,146. First-place .37770 vs .26416, Δ+.11354
[.10571,.12137]. Random tie RR .00862. Target-tolerance ties on 54 joint,
73 bits. The raw compact exact-order proof is distinct from expected tie
credit. No promotion test or comparison to served models.

On the matched 12,750-owner subset, median full K=4,856. A forced next-key
rotation within each formula leaves .01745 joint vs .01770 bits. The exact
mean over uniform within-formula permutations, including fixed points and
missing keys, is .13210 vs .10102. That +.03108 delta leaves +.11054
additional gain under correct pairing. This supports a dependence on the
query within a given formula. It does not identify whether the relevant
information is in peaks, acquisition, their normalization or other
correlated observations. List composition alone and the larger representation
also differ from 37947. The latter used a median of five guaranteed keys.

At unchanged target bits (16,320), RR .51808 vs .38616. Changed (1,272)
.47640 vs .34707. Of those, 323 torsion-only .59764 vs .42000, remaining
949 .43513 vs .32225. No same-owner causal effect follows from comparing
these groups. The fixed catalogue uses native isomer identity representatives.
Exact-key coverage audited every potential truth witness. The experiment
did not independently recanonicalize every distant decoy. Missing-key
singletons in the source can still occupy ranks. Training positives may
also appear among catalogue negatives.

38012 and 38014 passed all 12 synthetic tests before grade, including strict
tape rejection, raw top-25 cutoff ties, exact permutation and missing owners.
38015 used 11.85 CPU-s, 1.41 GiB peak RSS, .66 GiB peak anonymous. Run
`python -m scripts.discovery.refit_model_catalogue_grade --pin 2d499ee448aec86b5764f79460997f333eedd10acf9d33106bce34a9f74e4aaa`
under cpujob. Grader 06130e01. Signed `grade.json`
`e95af1691c567670add7111c323e18442baad93a1dc02ac6c3381eec220bdf3e`.
`order.i32` SHA256 `48968050758ff2a8ebb44c9b6b0d85d4e410dcc056494ca8a4cab5692938378f`,
little-endian [bits/joint, signed owner, rank 1–25] physical isomer ordinals,
−1 after exhaustion.

### 2026-12-11 · Before exploratory direct-rival analysis

The close strata in 38015 include distant alternative structures. As in
[the nearest-rival assay](2026-11-22_omnirow_verifier-information.md), a
loss on slates with at least one close rival can arise elsewhere in the list.
Use the same sealed scores and membership. No new fitting or queries. For
each covered query with any other representative at ≥.65, and separately
≥.80, estimate the probability of beating a uniformly chosen closest Morgan-2
rival with half credit on target-tolerance ties. Also regrade after retaining
only the near rivals plus truth, and after retaining only the far rivals plus
truth. Allocate RR loss to the two sets by averaging marginal loss over both
orders of addition. For near rivals this gives
`(1 − RR_near + RR_far − RR_all) / 2`. Near and far losses sum to
`1 − RR_all`. Compare the reduction in each component under joint. This is a
descriptive attribution to the candidate list. Using the answer to define the
two subsets precludes treating either restricted rank as attainable accuracy.

Forecast joint vs bits pair win .66 vs .63 at ≥.65. I expect a <.05 gain
in nearest pair win and <.04 gain in near-only RR at both thresholds, with
at least half the aggregate RR improvement in each stratum associated with
distant decoys. The more useful failure mode to locate is large remaining
near-decoy loss combined with little change there.

Retain the existing tests budget for the independent enumeration fixtures.
One CPU pass over signed 23.945 GB and 705 MB under cpujob 2 CPUs 4G 57s.
Based on 38004 and 38015 expect 9–24 CPU-s (.0067 CPU-h), 1.4 GiB RSS.
Floor 5 s and .8 GiB for transport, authenticated reads and paired ranks.
No GPU. Require exact agreement with the original nearest hash and all
matched full-list scores before interpreting any component.

### 2026-12-11 · 38028 direct rival read

38027 passed all 13 checks, including nearest ties and additive loss.
38028 reproduced the complete nearest similarity digest and original full
RR exactly at both thresholds. 9.80 CPU-s, 1.45 GiB RSS, .52 GiB peak
anonymous. `near.json` SHA256
`b909b1c51400c3f12f614224a0adbe58e6b899f7ced57289b1fc3a7143a971d8`.

| Nearest Tanimoto | Rival count median / p90 | Nearest win joint / bits | Δ nearest [95%] | Δ near-only RR [95%] | Δ far-only RR |
|---|---|---|---|---|---|
| ≥.65, n=6,343 | 1 / 4 | .64864 / .62003 | +.02861 [.01531, .04191] | +.01885 [.01161, .02609] | +.10824 |
| ≥.80, n=1,032 | 1 / 1 | .57703 / .58430 | −.00727 [−.04084, .02630] | −.00279 [−.01968, .01409] | +.07457 |

The forecast pair delta +.03 at ≥.65 missed by −.00139. As expected,
the change in complete RR is concentrated on distant alternatives. At ≥.65
joint reduces loss by .09491 against the far set and .00552 against the
near set. At ≥.80 its far improvement is .07182 and near loss increases by
.00554 [−.00537, .01646]. This leaves the closest isomer discrimination
unresolved even though the full retrieval comparison is favorable. The
observed near differences describe this feature geometry and these fits,
with the threshold chosen before full grade but the attribution after it.

Keep `scores.f32` while the matched historical-method and close-isomer
consumers are using it. Partial reports and orders total 3,637,362 bytes.

### 2026-12-11 · Before retirement

Following completion of the final reader 38138, verify the 38008 tape and
its signed score receipt, 38015 grade and top-25 order, and 38028 report.
Only the 705,371,472-byte `scores.f32` may be retired. Check its file
identity, size and SHA256 before removal and recheck all compact products
afterward. Based on 38098 allow one CPU, 2G and 16s under cpujob. Expect
.3–1.5 CPU-s (.00042 CPU-h) and .03 GiB RSS versus .2 CPU-s and .01 GiB
minimum for a bounded sequential SHA256 scan.

### 2026-12-11 · 38140 retention outcome

38140 verified the complete 38008 SHA256 `ed506c33…`, unchanged file
identity and no open readers. It retired only `scores.f32` (705,371,472
bytes). The exact hashes of `scores.json`, `grade.json`, `order.i32` and
`near.json` matched the published pins before and after removal. Their
owner, grade, order and receipt references agree. **3,637,362 bytes remain.**
cpujob reported 1 s and .01 GiB sampled resident. The job ended between
resource samples, so its sampled CPU counter is incomplete.
