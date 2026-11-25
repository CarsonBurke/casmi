---
date: 2026-11-24
line: omni-np
arm: v2-continuation
status: completed
result: "Fixed-stream replay to 9,627 updates loses .03884 NP500 [−.06197, −.01491] and .02434 H1 vs V1, with +.00333 [−.00689, +.01307] on the 2,741 unimplicated W1 queries."
topics: omni, np-chemistry, eval-protocol, metric-key, speed
---

## 2026-11-24 · Additional updates on the exact V1 training stream

Start from the audited V1 live step-3,209 checkpoint. Keep its native optimizer, EMA and fitted gauge state. Replay the verified 3,209-stage input sequence twice for 6,418 additional updates. This holds the true/rival roster, spectra, view augmentations, exposure distribution, objective and order fixed. Use constant AdamW .0001 and NorMuon .00125 (one quarter of the original plateau), beginning after V1's completed decay. This compares additional optimization under one declared rate restart, which differs from extending the finished terminal floor. Publish both cumulative step 6,418 and 9,627 EMAs, without outer scores selecting either. No legacy weights or external learned targets. [Diagnosis](2026-11-24_omni-np_v2-diagnosis.md)

**Prediction.** Additional optimization should raise NP500 and W1 versus the original sealed EMA if budget contributes to the gap. Expect a stronger gain in W1 e180 and public/common-adduct cells than the heavy/minor H1 cell, where the unchanged draw remains thin and the observed failure is in the spectral readout. At the fixed final 9,627 checkpoint expect NP500 .589–.625, H1 .175–.231 and z_np .49–.56. A gain of at least .015 on NP500 or .02 on standalone W1 with concordant middle and final trends supports extra optimization as a contributor. Promotion has separate bars .64 NP500, .25 H1 and .55 z_np, with heavy mass and nomination checked on their fixed populations. Use the installed Kin2 and V1 score artifacts as matched controls.

**Resource prediction.** The preflight revalidates the archived plan, native shape ladder, step-offset identities and live parent SHA against the signed fit and reviewed source differences. Forecast 3–10 CPU-s, minimum 2 CPU-s, ~1.0 GiB anon (minimum .6), 3 GiB cap and two slots, 0 GPU-s. The two replay passes use the same 8.54 GB mmap store with no new shard writes or molecule gathers. Project 450 GPU-s arithmetic minimum, 465–575 GPU-s under low contention and ~470–840 s full process wall when warm. The first lease measured 214 s with cold compilation, so allow 19m30 including cache misses and observed shared-card contention. Project .09–.20 CPU-h, minimum .035 for decompression and replay, with 4.8 GiB peak anon (minimum 1.8), 10.4 GiB device (minimum 9.3), 6.5 GiB host, 11.5 GiB VRAM and four CPUs at priority 2, no exclusive reservation. Compare steady and whole-lease GPU activity.

CPU preflight `25320` accepted the 3,209-step staged archive, unchanged packed identities, the live checkpoint and its exact fit binding. It took 7 s wall at .69 GiB peak anon. Reviewed archive source differences are reader slot output, an IsoFormer validity tensor, and forward-inference batch sizing. The immutable GPU replay is job `25321` with snapshot `91c3c5a54d75`.

The GPU replay warmed the three native training graphs in about 157 s. The current shared-card windows take up to 214 ms per update at >99% GPU-event busy with negligible input wait. Warm-step elapsed upper bound from these observed windows is about 1,375 s, plus cold prep and fixed publication. Extend this already-running lease to 28m45, within the per-run cap, to preserve optimizer state through the registered 6,418 updates. No schedule, inputs, resources, or checkpoint selection change.

**Fixed score registration.** Evaluate cumulative steps 6,418 and 9,627 together on both existing NP500 views and H1. All three tables have exact geometry, with 4,355,352 native instances per checkpoint. Reuse the single graph family and score the two weight sets under fp16. Based on V1's NP500 read (52.7 s) and H1 (20.7 s), forecast 130–165 read GPU-s for the two checkpoints, minimum 109 GPU-s. Allow one cold reader compile, .06–.12 CPU-h (minimum .025), an 8m bound and 6.5 GiB host/11.5 GiB device with four slots at priority 2, based on the measured 3.55–4.18 GiB anon and 9.24–9.32 GiB VRAM. Use the final 9,627 checkpoint additionally on all three W1 sources plus z_np, again geometries complete. Forecast 105–135 GPU-s of inference (minimum 86), .04–.10 CPU-h (minimum .02), 7m, 6 GiB host/10.5 GiB VRAM and four slots. Record measured warmup and peak bounds. Use native CPU preflight for every group. The paired CPU reports forecast 5–20 CPU-s (minimum 2 CPU-s) per panel, 3 GiB cap on NP500/H1, 4 GiB on W1/z_np, with two CPU slots except four for the canonical-key z_np read. Nomination uses a separate guarded AnalogCtx control on exact frozen W1 keys. Both arms use plans fixed before any result.

### 2026-11-24 · Completed unchanged-stream fit

Job `25321` completed the archived 6,418 additions and published cumulative EMAs 6,418 and 9,627. The final window had CE .2010 and NLL −.2187 with no matching overflows. Process time was 1,034.2 s. Scope time was 1,045.3 s and 567.3 CPU-s, with 4.62 GiB anon (6.18 GiB inclusive) and 10.04 GiB VRAM. Process-attributed busy across the shared lease was 41.2%. Initial two-job contention slowed windows to about 210 ms, whereas subsequent windows without that load often took 65–85 ms. There were no diagnostics used to pick steps. [Replay receipt](../../runs/omni/omni-np/v2-continuation/replay.json) · [Fit result](../../runs/omni/omni-np/v2-continuation/result.json)

The native preflight admitted `25386` for NP500 right/perm + H1 and `25387` for W1 + z_np. The W1 score covers the full fixed rows. The CPU read also reports the 2,741 unimplicated W1 query sources under the signed component flags, and labels the full-panel values as diagnostic for the inherited fit. The matched NP500/H1 read pairs both new checkpoints with V1 and the archived Kin2 baseline. The CPU W1/z_np/nomination group uses a single 5 GiB cap and four slots, forecast 13–65 CPU-s (minimum 9) with no GPU, peak anon 2.5 GiB (minimum 1.4). Prior V1 score files are reused.

### 2026-11-25 · NP500 and H1 held-out result

| Frozen panel | n | Kin2 | V1 3,209 | Replay 6,418 | Replay 9,627 | Final vs V1 [paired 95%] |
|---|---:|---:|---:|---:|---:|---:|
| NP500 DB | 500 | .60017 | .57716 | .56510 | .53832 | −.03884 [−.06197, −.01491] |
| NP500 ≥550 Da | 166 | .61671 | .58570 | .57477 | .53804 | −.04767 [−.08571, −.01065] |
| NP500 one or two scans | 236 | .57923 | .55653 | .53669 | .50773 | −.04880 [−.08517, −.01358] |
| NP500 at least three scans | 264 | .61889 | .59561 | .59050 | .56568 | −.02993 [−.06029, −.00053] |
| H1 | 154 | .16450 | .19299 | .15859 | .16864 | −.02434 [−.06053, +.01186] |
| H1 ≥550 Da | 49 | .07292 | .04842 | .06889 | .06482 | +.01640 [−.00228, +.04301] |
| H1 ≥550 Da, minor adduct | 34 | .09263 | .04831 | .06717 | .07800 | +.02970 [+.00355, +.06710] |

NP500 declines at both fixed endpoints and in both scan-count strata while training CE falls to .2010. The result rejects the prediction that this fixed-stream constant-quarter-rate continuation recovers the NP500 gap. It does not identify what a different learning-rate schedule or new epochs would do. H1 loses most of the V1 aggregate gain, concentrated among the light and protonated/deprotonated cells. Its heavy/minor point estimate moves in the opposite direction even with the original sparse draw roster, so training budget interacts with the acquisition regime. H1 ≥550 Da minor-adduct truth-formula MRR rose .04904→.07996, below Kin2 .09466. The NP500 shuffled spectra remain near .084–.087 MRR and median right/perm rank rho reaches .0814.

GPU `25386` took 298.0 s, 340.1 CPU-s, 3.19 GiB anon, 5.1 GiB inclusive and 9.08 GiB VRAM. It used 34.9 s for graph warmup and the process-attributed share across its shared lease was 46.2%. [NP500 6,418](../../data/tmp/omni_np_v2_20261124/base-mid-np500.json) · [NP500 9,627](../../data/tmp/omni_np_v2_20261124/base-np500.json) · [H1 6,418](../../data/tmp/omni_np_v2_20261124/base-mid-h1.json) · [H1 9,627](../../data/tmp/omni_np_v2_20261124/base-h1.json)

### 2026-11-25 · W1 and z_np result

On the 2,741 unimplicated W1 query sources, the fixed replay changes MRR@25 from .27772 to .28105, +.00333 [−.00689, +.01307]. Kin2 is .34664 on the same rows. The full 2,750-query diagnostic is .28053 versus .27732 V1 and .34624 Kin2. Full-panel e180 moves .37120→.36582, NP .26563→.27585 and public .21667→.22445. The guarded Stage 3 union reaches 2,000 of 2,218 available truths, versus 2,030 V1 and 2,032 Kin2, with 56 rescues and 88 losses against Kin2. The verified 171-query z_np falls .49891→.40611. The additional optimization fails the registered undertraining prediction on NP500 and W1 clearly enough to rule out this replay as a recovery path. The H1 heavy/minor improvement remains a narrow diagnostic.

GPU `25387` took 205.0 s, 242.2 CPU-s, 3.16 GiB anon (5.70 inclusive), 7.55 GiB VRAM and 53.5% process-attributed busy with 12.7 s graph warmup. CPU `25608` produced the signed W1, z_np and nomination reads. [W1](../../data/tmp/omni_np_v2_20261124/base-w1.json) · [z_np](../../data/tmp/omni_np_v2_20261124/base-z-np.json) · [Nomination](../../data/tmp/omni_np_v2_20261124/nomination-base.json)
