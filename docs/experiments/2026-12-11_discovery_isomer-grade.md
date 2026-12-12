---
date: 2026-12-11
line: discovery
arm: isomer-grade
status: completed
result: "TRAIN fold 0, true formula, all 18,038. RR@25 catalogue .52845 vs joint .50233, Δ+.02612 [.02164,.03062]. Contrast .51133. Nearest ≥.80 catalogue Δ+.01163 [−.01826,.03923] on 1,032."
topics: inverse, retrieval-recall, eval-protocol, metric-key, shortcut-leakage
code: scripts/discovery/isomer_grade*.py
scratch: data/tmp/discovery_isomer_grade_20261211/
---

## 2026-12-11 · Matched full-catalogue test of two spectrum-to-isomer fits

### Predictions and scope before issuing scores

[37947](2026-12-11_discovery_refit-model.md) compared family-held keys against other
held answers. [38015 and 38028](2026-12-11_discovery_refit-model-catalogue.md)
tested all 18,038 TRAIN fold 0 queries against their supplied formula in the
[fixed catalogue](2026-12-11_discovery_refit-catalogue.md). The 37936 joint
fit scored .50233 RR@25, +.12848 against a fingerprint-only control, yet
on the 1,032 with a different representative of Morgan-2 Tanimoto ≥.80,
the probability of beating a closest rival was .57703 vs .58430. Better
ranking of distant negatives accounts for the full improvement there.

Compare the new catalogue and contrast fits on those exact observations,
20,785,817 catalogue representatives in 8,352 groups and 88,171,434 paired
scores. Baseline is the original 37936 joint model, using its issued tape.
No held identities enter the score issuer. Only measured spectra reach the
encoder. No change to truth-formula condition, candidate ordering or support,
including all 446 misses scored zero. No re-ranking or fit selection. The
panel's previous outcomes are exposed for design. No other data or reserve.

Primary comparison is contrast minus joint mean RR@25 over 18,038 queries.
Report catalogue minus joint and contrast minus catalogue, the first and
top-25 credit, and the paired near-rival decomposition at ≥.65 and ≥.80.
Use the original competition-tolerance scorer. Reproduce the 38015 old order,
counts and within-formula permutation null, the 38028 old neighborhood
definition and all nearest and restricted-list means before scoring new
models. Keep prior descriptive family sandwich intervals and add paired
family bootstrap on primary, closest-rival and near-only comparisons,
conditional on the shared bank and fitted models.

Forecast contrast .526 and catalogue .523 RR@25. Expect both to gain more
against far candidates than against near ones. At ≥.80 predict .589 vs .578
closest-rival wins, .588 vs .584 near-only RR, and contrast winning on
all-candidate RR there by .009 vs catalogue. A .01 improvement on direct
near-rival wins with positive lower bound would support local discrimination.
Otherwise interpret any aggregate change separately. The result cannot
establish superiority over unrelated published inverse methods or the board.

### Compute declaration

CPU fixtures via cpujob, 2 CPUs 3G 33s, 1.5–6 CPU-s (.0017 CPU-h), .6 GiB RSS,
minimum 1.3 CPU-s and .38 GiB for imports and numerical kernels. A prior-only
control reproduction via cpujob 2 CPUs 4G 53s, predicted 9–24 CPU-s (.0067 CPU-h)
and 1.5 GiB RSS, minimum ~6 s and .8 GiB given 38015, 38028 and 23.94 GB
sequential traffic. Keep only compact interactions for the prior ≥.65
neighborhoods to avoid any further grade pass over the packed structures.
Score after explicit authorization on the authenticated trainer through mlq
and gpuscope. Budget 100 GPU-s total. Profile the same three contiguous
windows as 37989 without issuing any prediction. Expect 5–14s
(.004 CPU-h), 2 GiB host RSS and 4.8 GiB device, minimum 3s, 1.2 GiB
host and 2 GiB device to bind manifests, encode queries, transport a
representative slice and compute two candidate towers. Full scoring
estimate 17–36s (.010 CPU-h), 2.7 GiB RSS and 5 GiB reserved VRAM.
Minimum ~11s, 2 GiB host and 3.5 GiB device given the 38008 12s result,
~196 TFLOP over two distinct structure encoders, 23.94 GB of compact bits
and a two-row 705 MB dense score array. Reassess using the profile.

The label-facing grade requires a separate lead GO after authenticated
issuance. CPUjob 2 CPUs 4G 49s, estimate 6–22 CPU-s (.0061 CPU-h), 1.55 GiB
RSS, minimum ~4 CPU-s/.8 GiB for signed score reads, ordered lists, tie-aware
comparisons, family resampling and near-vs-far allocations. No GPU for grades.

### 2026-12-11 · Before the new fits, reconstitute prior scores

[38015/38028](2026-12-11_discovery_refit-model-catalogue.md) use the same
physical group and question ordering. CPUjob 38040 passed six synthetic
checks on near ledgers. 38041 independently reproduced all 18,038 counts,
top-25 order hashes, uniform permutation grades, nearest similarities by
owner, and the old pair-win and near/far attribution means to 1e−14. The
[control reader](../../scripts/discovery/isomer_grade_control.py) 29a04c8b
signed the derived ledger with [receipt](../../data/tmp/discovery_isomer_grade_20261211/control/receipt.json)
SHA256 7bfbe387fa3e9ddbecec24baf5aced6ffded44faa4043138974da9f5acd15651.
11,794 edges to rivals at ≥.65 remain after a single pass through ordered
catalogue candidates. This prior-only cache costs 2,692,341 bytes and is
reused by the independent older-method comparison. Scope 9.77 CPU-s, .528
GiB anonymous, 10.77 process CPU-s, 1.438 GiB peak RSS.

38045 passed eight tests including odd-width comparisons and family resampling.
38051 passed all 11 tests including exact checkpoint guards, streamed model
equivalence on a small synthetic candidate bank, tape replacement failure and
paired null. [Issuer](../../scripts/discovery/isomer_grade_issue.py) a14c66f0,
[judge](../../scripts/discovery/isomer_grade.py) f68ef17a, [encoder](../../src/casmi/inverse/isomer.py)
2c36e167. Each extra rank tape is re-indexed by the archived rank helper.
The drawn-family bootstrap uses 4,096 whole-family draws for overall and
near strata. The separate [mechanistic read](2026-12-11_discovery_isomer-mechanism.md)
will use the two historical score tapes only after grade.

### 2026-12-11 · Issuer profile declaration

Use two fixed arm-specific candidate projections with common unpacked bits.
Run after weights freeze via mlq priority 2, gpuscope 4G host, 7G device,
two CPUs. 21s profile cap on the 5–14s forecast above. Explicitly set
XDG_RUNTIME_DIR and DBUS_SESSION_BUS_ADDRESS as on 38008. Module
`scripts.discovery.isomer_grade_issue profile --fit <fit.json sha256>`.
The same process count, FP32 inference and windows as on the frozen reference
prevent precision or role changes from being mistaken for a model difference.

### 2026-12-11 · Frozen fit and measured profile before issue

[38057](2026-12-11_discovery_isomer-fit.md) fit
`562a17e0bb62d6205f2d82cabbc74d66d275b031cde732ae318f74182cf40b9b`,
plan 5096d991, support 051f5810. Authenticated all 70,902 training owners,
424,020 fit pairs, two encoders, original model, trainer, signed streams and
new negative population. 38061 passed all three genuinely streamed measurement
windows without opening answers or publishing predictions. .200/.152/.150 s
per 262,144 rows, loaded in .053/.048/.057 s. 4.15 CPU-s, 1.805 GiB RSS,
1.185 GiB anonymous, 3.287 GiB allocated/4.068 reserved. Two-tower paired
scoring uses a single 23.94 GB cold stream and a packed shared destination.
Predicted total 15–25 GPU-s (.007 CPU-h), minimum ~11 s, peak 2.6 GiB RSS
and 4.1 GiB reserved VRAM. Same command as profile with `issue`, same
resources, 43s cap for cold stream variability. No identity ledger opened
by this command. Grade is separately issued only after production hash.

### 2026-12-11 · Throughput correction during issue

38064 overlapped the large history fit and a separate integration job.
At +24s the reader had crossed 8,388,608 of 20,785,817, below the
isolated window rate, projecting ~50–60s with contention. Keep the
same job, arrays and controls. Increase measured wall cap to 65s inside
the 100 GPU-s total allocation rather than repeat the full stream.

### 2026-12-11 · Score freeze

The remaining rows finished immediately when the competing fit completed.
The scheduler therefore rejected the limit change, and 38064 completed
under its original 43s cap. Score receipt
`e97d8dd20dd4fd9cef40f4d599a4d2d3da78880e0e7a16dd9737e8fd0aa1c1cb`,
fit 562a17e0, 88,171,434 comparisons per arm, all finite. No answers
or grades were supplied to the issuer. Proceed to the separate grade.

### 2026-12-11 · Matched results

[38066](../../data/tmp/discovery_isomer_grade_20261211/grade/grade.json),
SHA256 d2df5e3798642d4b6be823bfaa7a940ef6b832fddf7d7bb71ad09a372196cd14.
The 10,668 families contain 18,038 receiver owners. There are 17,592
covered answers and 446 zeros. The 4,096 paired family bootstrap intervals
condition on this catalogue and these fits.

| Model | RR@25 | First | Recall@25 | Nearest win ≥.65 | Nearest win ≥.80 |
|---|---:|---:|---:|---:|---:|
| 37936 bits | .37385 | .26416 | .70656 | .62003 | .58430 |
| 37936 joint | .50233 | .37770 | .83077 | .64864 | .57703 |
| 38057 catalogue | .52845 | .40204 | .84671 | .64854 | .58866 |
| 38057 contrast | .51133 | .38574 | .83546 | .64423 | .57025 |

Primary contrast minus joint +.00899 [.00403,.01400], below the +.02367
forecast. Catalogue minus joint +.02612 [.02164,.03062], 5,216 owners
improved and 4,034 harmed. Contrast minus catalogue −.01713
[−.02099,−.01332]. The new scoring form surrendered much of the
catalogue training improvement.

Close discrimination remains unresolved. Catalogue minus joint nearest
win was −.00011 [−.01275,.01147] at ≥.65 (6,343 owners, 3,921 families)
and +.01163 [−.01826,.03923] at ≥.80 (1,032 owners, 765 families).
Contrast minus joint was −.00678 [−.03935,.02369] at ≥.80. Among those
1,032, all-candidate RR@25 was .33264/.34541/.34510 for
joint/catalogue/contrast. Keeping only close rivals gave
.77378/.77674/.77054 and retaining only distant rivals gave
.38214/.40261/.40252. My .588/.584 close-list prediction confused
pair accuracy and reciprocal rank. Even with a single rival, a loss
earns half credit on that restricted list. The prior .77378 was
already available before the prediction. The expected advantage for
contrast did not appear on either measure.

On the 12,750 owners sharing their formula with another owner, the
catalogue gain was +.02266 and the uniform within-formula permutation
control improved +.00824. Excess over control increased +.01442,
family sandwich [.01018,.01866]. Contrast's excess increased +.00043
[−.00431,.00517]. The control tests correct spectrum assignment within
formula, conditional on that subset. It cannot identify the source of
any residual structure preferences or predict the public board.

38064 took 28s in the scope, 23.28 process CPU-s, peak 2.464 GiB RSS,
1.841 GiB anonymous and 3.001/3.410 GiB device allocated/reserved.
The 22.51s scoring path included 6.95s summed reads and 2,540 tiles.
The fixed grouping computed 234,695,464 rectangular positions per arm
for 88,171,434 scored entries. Retaining this kernel kept the same
accumulation order as the control. The two-row 705,371,472-byte tape has
SHA256 a7429658d2ab455301cae29e2d96c290d65324fefd21a1133e84bd1bcf39ef89.
38066 needed 3.275 process CPU-s, 1.469 GiB RSS, .424 GiB anonymous.
The [paired mechanism assay](2026-12-11_discovery_isomer-mechanism.md)
and subsequent matched controls read the published evidence. All outcomes
are conditional TRAIN diagnostics with true formula provided.

### 2026-12-11 · Retention after the final dependent grade

After 38138 and release by readers, verified the SHA-256 of the entire
38064 score payload against receipt e97d8dd2. Checked fit, arm order,
dimensions, control links, grade, both top-25 order hashes, sparse
control ledger and diagnostic reports. No active users. Retired only
`issue/scores.f32` (705,371,472 bytes) for this issue. The signed
receipt, 38066 grade and order proof 6691df55 remain. Replaying raw
score comparisons requires regenerating the dense scores.

The [38111 retention](2026-12-11_discovery_isomer-hard-grade.md)
ran in the same operation. Streamed hash verification and both removals
used .672 process CPU-s and .020 GiB RSS. All nine compact files under
the grade root were checked again after removal, totaling 10,126,507
bytes, plus the independently verified 121,734-byte exchange report.
