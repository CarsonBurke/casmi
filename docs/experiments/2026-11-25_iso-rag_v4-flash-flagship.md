---
date: 2026-11-25
line: iso-rag
arm: v4-flash-flagship
status: completed
result: "V4 R25 passes NP500 true-perm (.1022 ≤ .11) and beats matched v3 on W1 +.0449, NP500-K128 +.0165 and H1 +.0208; held present −.0045, joint NLL −.0152."
topics: library-matching, analogs, shortcut-leakage, eval-protocol
---

## 2026-11-25

How much pure-analog ranking can wide guarded retrieval add with the
terminal clean Omni V4 likelihood? Fit one fresh 9,576-update model on
main `6bc32fe5` with the signed V4 ordinary S2 co-training plan and
the projected R25 Flash fit view. Enable separate alignments,
LibraryDonorReadout, raw Flash, candidate-own-key analog withholding
and AxialPeakAtomRefresh. Use 0.5 donor-centred S2 r-only, zero S3
r-only, 0.20 gauge and 0.25 truth gauge, with 0.20 library dropout.
Measure the single flagship package against prior signed panel
receipts. This comparison varies the backbone, analog width, peak
refresh and loss together. The native internal validation plan is
diagnostic because the backbone previously saw those owners. Keep
held selection and calibration roles separate.

Predict MRR@25 above the Stage 3 v3 R4 read on the common W1 and
NP500 structures, with a larger gain on no-exact-donor C2 than on
exact-donor C1. H1-heavy and held-native selection test transfer.
The hard falsifier is NP500 true-permuted MRR@25 at most .11 on
the frozen no-library matched K64 right/permutation tables. Report
the four panels even if the falsifier fails and hold promotion.
Do not infer a width-only effect from the comparison.

Bind backbone SHA `7660bfeccb70370476c9bdc0d5981cc9cd834995916d6bdedb14e337aa93f691`
and layout SHA `038c366c9b9682616b0e0160c96f9aab26f07249ef9bf5f614d7dc953c27e45e`.
The plan seals native S2/S3 geometry and fit R25 SHA
`e5b2bd389185b7beb77caa01db851bdbbf52949f0d70594d5128c45302cab1ec`.
[Counted plan](2026-11-25_iso-rag_v4-counted-donor-plan.md)
[Omni V4 gate](2026-11-25_omni-np_v4-two-stage.md)
[Stage 3 v3 and permutation diagnosis](2026-11-25_gemini_isoformer-stage3-libv2.md)

Register a fixed-budget fit across up to four resumable leases,
each capped at 29m with a 1,490 s cooperative checkpoint. Axial
profile 25998 used 9.7 GiB device, 4.2 GiB anon and 335 ms warm-step
minimum. Predict 3,600–5,100 useful GPU-s and 1.1–2.7 CPU-h for
the full fit. Analytic floors are about 3,208 GPU-s for 9,576 paired
updates at the measured warm latency and 0.8 CPU-h for native
collation and buffer transfer. The native V4 ordinary geometry and
larger Flash pack put the expected peak at 10.0–10.8 GiB device and
4.4–5.1 GiB anon (working-set floors 8.6 and 3.0 GiB).
Declare 13G device, 6.5G host and four CPU slots, priority 2.
The final continuation must prove all 9,576 steps and the terminal
EMA before releasing evaluators.

### Frozen evaluation jobs

Evaluate the R25 checkpoint on the signed W1 union 128, NP500 K128,
H1 K128 and 358-owner held-native selection lane. W1 reports use
the signed wide fit copy quarantine and count absent truths as
zero RR. H1 reports include the heavy and minor-adduct slices.
Independently score both frozen no-library K64 NP500 tables and
apply the hard .11 true-permutation ceiling after the fits. The
four panel metrics remain readable even if the gate fails.

Previous 25996/25997 measured 3.0 GiB anon, 9.4 GiB device on
W1 and 16.9 GiB max on the bundled table-permutation read. For
single-pass W1 estimate 105–220 GPU-s, minimum 80, and 0.06 CPU-h,
minimum .035. For NP500, H1 and held combined estimate 85–195 GPU-s,
minimum 62, and 0.05 CPU-h, minimum .030. Both use 5G host, 13G
device, and four CPU slots. Estimated 3.6–4.0 GiB anon and 9–10.4
GiB device have resident floors of 2.2 and 7.5 GiB. The matched
K64 right/permutation read gets 5G host and 22G device on four
slots against predicted 3.6–4.0 GiB anon and 16–17.6 GiB device,
minima 2.2 and 14 GiB. Estimate 110–230 GPU-s, minimum 85, and
0.06 CPU-h, minimum .03. Caps are 8m, 8m and 9m respectively.

Post-read metrics and the permutation gate use one CPU dependency
after the three model reads. Predict 15–40 CPU-s (minimum 8) and
1.2–2.5 GiB anon (minimum 0.8); declare 4G, two threads, zero VRAM
and a 100s cap.

### Submission

The clean snapshot is `a87a88207b32` at `6bc32fe5`. The fit
chain is 26137 → 26138 → 26139 → 26140. The continuation after the
fixed terminal checkpoint fans out to W1 26142, NP500/H1/held-native
selection 26143, and NP500 right/permutation 26144. CPU 26154 waits
for all three evals, writes the guarded four-panel report and
enforces the .11 ceiling. The scorer inputs were checked against
the historical v3 signed score identities and finite coverage on
351,632 W1, 38,540 H1 and 83,678 NP500 rows. Use the 2,736-query
quarantine for the W1 comparison. The GPU fit is admitted by the
shared queue. No R4 control job was submitted.

[MLQ dependency receipt](../../data/tmp/iso_rag_20261125/v4-flash-flagship/jobs.json)
[Fit driver](../../data/tmp/iso_rag_20261125/v4-flash-flagship/fit.sh)
[Score driver](../../data/tmp/iso_rag_20261125/v4-flash-flagship/score.sh)
[CPU scoring and gate](../../data/tmp/iso_rag_20261125/v4-flash-flagship/read.sh)
[Panel summaries](../../data/tmp/iso_rag_20261125/v4-flash-flagship/read.py)

The driver SHA-256 digests at submission were
`6660768936f866f8e72b81caff5ceed84d063ec90b6d75b4c4fc3b4d1b8b2ea3` (fit),
`22887cb2bb7b5266793d3fea69159551e169b6fb2b917f7b8287640f55084538` (score),
`cf005901e943bc404594f68aed57b41e3119e2fb8055095d91adf159a58a211b` (CPU wrapper) and
`6a37c2f27f2cf1662ed6e0e1043e348ae9eedbb30e0ed298ea3ecacb7c53ed5d` (panel report).
The fixed checkpoint will be `runs/isoformer/stage3-v4-omni-v4-flash-r25/ema_fixed.pt`.

The frozen evaluation candidate labels live in the separate signed eval
ledgers. Before execution the CPU reporter was corrected to join those
labels by bag, query, candidate identity and corrected key. An exact
identity check passed on all 473,850 rows across the three open panels.
Revised panel report SHA-256 `81503316e499f2f16b8186d4b5c7fa6533db7a8e1f35a9cd47b0625732584454`. All GPU inputs and jobs are unchanged.

### Counted fit continuation

Slice 26137 stopped as planned at update 2,937 and exited 0.
It used 2,008 CPU-s, peaked at 4.3 GiB anon and 13.3 GiB VRAM,
and was attributed 36% GPU busy during co-runs. The measured VRAM
was 0.3 GiB above the original declaration. Slice 26138 already
resumed the signed checkpoint at step 2,937. Set the two queued
fit continuations to 16.75 GiB device each from the measured peak
times 1.25. Their working set, step budget and loss are unchanged.

Slice 26138 saved at update 6,026 and exited 0. It used 1,895
CPU-s with 4.4 GiB peak anon, 13.8 GiB peak VRAM and 39% GPU
busy. Slice 26139 started on the revised 16.75 GiB declaration.
Raise the optional final continuation to 17.25 GiB from the
updated observed peak; it checks for the finished EMA before
starting the optimizer.

Slice 26139 saved at step 7,796, using 1,225 CPU-s, 4.2 GiB
peak anon and 12.6 GiB peak VRAM. Slice 26140 resumed at that
position. The host sustained memory and I/O pressure during it.
At update 8,150, the attempt had charged 4.12 GiB anon and
1.73 GiB file pages, with 440,766 MemoryHigh events and
412,818 major faults. If the fourth slice stops before the
fixed budget, resume its signed checkpoint under the exact
snapshot with an 8G host cap, 17.25 GiB VRAM, four CPU slots,
a 1,490 s cooperative checkpoint and a 29m lease. The larger
host declaration allows the observed file-backed reads to remain
resident. Budget the remaining updates at 0.34–0.75 useful GPU-s
and 0.43–0.65 CPU-s per update, with minima of 0.28 and 0.37,
respectively. Expected peak is 4.2–4.6 GiB anon and 6.2–7.4 GiB
inclusive. Reattach score jobs only after a verified fixed EMA.

Slice 26140 saved at update 9,164 after 925 CPU-s, 4.2 GiB
peak anon, 13.1 GiB peak VRAM and 17% GPU attribution. Its
fixed-EMA guard exited 1, so the original dependent reads
were skipped. Exactly 412 updates remain. The resumed lease
executes only those updates and verifies the fixed EMA. Its
forecast is 140–309 useful GPU-s and 177–268 CPU-s plus startup,
with floors 115 and 152. Reuse the previously registered 8G
host, 17.25 GiB device and four CPU slots. Requeue the identical
score and report jobs behind the replacement fixed-EMA guard.

The replacement chain is 26253 for the signed continuation,
26254 for W1, 26255 for NP500/H1/held-native selection, 26256
for the matched right and true-permutation read, and 26257 for
the four-panel report and permutation gate.
[Replacement queue receipt](../../data/tmp/iso_rag_20261125/v4-flash-flagship/recovery-jobs.json)

Continuation 26253 restored the 9,164-step checkpoint and then
failed before an optimizer update. CUDA reported 19.57 GiB held
by another process and only 165 MiB free while the continuation
used 9.73 GiB. The 9,164 checkpoint remained intact. Retry the
same registered continuation with bounded queue retries for
transient co-resident CUDA pressure, keeping the measured VRAM
declaration and all model inputs. The remaining update and compute
budget is unchanged. Restart blocked evaluators only after that
continuation writes the fixed EMA.

The bounded-retry chain is continuation 26266, W1 26267,
NP500/H1/held selection 26268, NP500 right/true-perm 26269,
and final CPU report 26270.
[CUDA recovery queue receipt](../../data/tmp/iso_rag_20261125/v4-flash-flagship/oom-recovery-jobs.json)

### Fixed terminal checkpoint

Job 26266 completed 9,576 updates and wrote
`runs/isoformer/stage3-v4-omni-v4-flash-r25/ema_fixed.pt`, SHA-256
`a3842eae5214f2957a5c1836e4bbc833a3bfe56f2c61b7a5e6bd828dd53a6d09`.
It used 348 CPU-s, peaked at 4.1 GiB anon and 12.4 GiB VRAM,
and was attributed 39% GPU busy. The saved train configuration
matches the preregistered V4 backbone, projected Flash R25 view,
both r-only weights and both gauge weights.

### Four-panel verdict

Job 26270 verified the matched right and true-permutation score
coverage and passed the hard permutation gate. On the fixed
500-query K64 tables, true-permuted MRR@25 was .1022 against the
.11 limit and v3's .1208. Unpermuted MRR@25 was .6280, up .0279
over Kin2 .6002 (paired 90% CI [+.0054, +.0527]). The matched
K64 comparison uses the same frozen candidate and acquisition
protocol for the right and permuted sides with library evidence
disabled.

| Released panel | N | V3 R4 | V4 R25 | Difference |
| --- | ---: | ---: | ---: | ---: |
| W1 common copy-qualified MRR@25 | 2,736 | .4135 | .4584 | +.0449 |
| W1 no exact donor MRR@25 | 2,017 | .3316 | .3841 | +.0524 |
| NP500 K128 MRR@25 | 500 | .6160 | .6325 | +.0165 |
| H1 K128 MRR@25 | 154 | .1709 | .1917 | +.0208 |
| H1 at least 550 Da MRR@25 | 49 | .1007 | .1053 | +.0046 |
| H1 minor-adduct MRR@25 | 75 | .1178 | .1183 | +.0005 |
| Held-native paired present MRR@25 | 354 | .8603 | .8558 | −.0045 |
| Held-native paired joint NLL | 354 | 1.1145 | 1.0993 | −.0152 |

The no-exact-donor W1 C2 differences were +.0053 on NP
(n=40), +.0395 on public (n=522) and +.1202 on Enveda-180
(n=524). The wide flagship package improves these common
W1 and transfer reads while leaving the narrow NP C2 and H1
minor-adduct gains small. The fit changes backbone, retrieval
width, score objective and axial model together. These reads
leave the individual contributions unresolved. Held-native
selection covers 358 owners, with 354 eligible complete
present/absent pairs. The separate calibration lane remains
unused.

W1 GPU 26267 used 393 CPU-s, 3.1 GiB peak anon and 9.4 GiB peak
VRAM. Transfer GPU 26268 used 247 CPU-s, 3.0 GiB anon and
16.7 GiB peak VRAM, exceeding its 13 GiB declaration. A repeat of
that bundled reader should declare 20.9 GiB from the observed
peak times 1.25. Matched NP500 GPU 26269 used 82 CPU-s, 3.0 GiB
anon and 15.3 GiB peak VRAM. CPU 26270 peaked at 1.2 GiB anon.
The evaluators were attributed 37%, 42% and 50% GPU busy.

[Four-panel report](../../data/tmp/iso_rag_20261125/v4-flash-flagship/four-panels.json)
[Matched NP500 and true-permutation gate](../../data/tmp/iso_rag_20261125/v4-flash-flagship/np500-true-perm.json)
[Held-native selection receipt](../../data/tmp/iso_rag_20261125/v4-flash-flagship/held-selection.json)
