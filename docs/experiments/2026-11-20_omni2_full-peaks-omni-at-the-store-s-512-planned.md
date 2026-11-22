---
date: 2026-11-20
line: omni2
arm: full-peaks-omni-at-the-store-s-512-planned
status: legacy
result: pre-registration only: omni at the store's 512 peaks (31% of spectra exceed 128; timsTOF 66%, 2.35x peaks); read in omni2_omni-p512-against-omni-kin2-512-against-128-peaks-gpu.md (W1 +.0002 [-.007,+.007], null)
topics: spectrum-density, omni, instrument-shift
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 21459 at b2b89c7b
---
### 2026-11-20 · omni2: full peaks, omni at the store's 512 · planned

**Why.** Every pack keeps each spectrum's 128 strongest peaks, fwd-v2's
`max_peaks`, inherited by kin, kin2 and omni. The corpus store keeps up
to 512.
- Overall: 31% of corpus spectra exceed 128 peaks, and the cap drops 51%
  of all peaks.
- timsTOF, the hidden test's instrument: 66% of spectra exceed 128, and
  512 holds 2.35x the peaks.
- The Enveda panel: 71% exceed 128, and 512 holds 2.44x the peaks.
- On a 4,000-spectrum sample, the peaks past the top 128 carry 20% of the
  normalised sqrt weight in spectra over 128 peaks (p90 36%).

**The artifacts, from a survey of what omni reads.** Nothing in the network
or the shapes assumes 128 peaks or fewer. The cut flag compares the raw
count with the kept count, and capacities are fitted at plan time. So the
trainer is pointed at a parallel artifact set through existing flags:
- `--groups data/e2s/kgroups512 --sel data/e2s/ksel512`, written by
  `casmi.e2s.repack` with the streaming `PackedSpectra.write`. ksel512 has
  9,626 spectra at 2.22x the peaks. Built on CPU.
- `--edges-dir runs/e2s/ktrain/kin2_counts512`, from the new `count`
  stage: rung2k's `count_isotopes` on the compiled count, 4.0M instances.
- `--edges data/e2s/omni512/edges_kinetics.npz` and ksel_query, from
  `prepare`: 37M instances.
- Evaluation: `w1-512` and `enveda-s1-512`, repacked. Their edges are
  counted inside the first score.

**Price.**
- count: about 3-4 GPU-min.
- prepare: 8-10.
- omni512: one unit epoch at an estimated 150-160 ms/step (range
  1.25-1.75x of 108 ms; Q measured 2.17x at 512). That is 7.3 min of steps
  plus compile and reads: 11-16 GPU-min, over two resumed slices (it
  checkpoints every quarter epoch).
- Scores: kin2@512 (zero-shot, which separates the cap from training) and
  omni512 on W1 and the panel, about 8.
- Total about 40. omni-inv512 (about 16 more) runs only if J beats the late
  fusion at 128.

**Analytic minimum.** The counts are about 5 min at the measured
290k instances/s on the GPU side. The arm is 2,822 x 150 ms = 7 min. Scores
are about 2.

**Reads and confounds.**
- NLL is not comparable across caps, since the likelihood changes with
  the weights. omni512 runs `--no-cull`, because the NLL guard against
  kin2's 128 base read would fire.
- Selection pairs stay valid, because the index holds no peak content.
- The decisive reads are omni512 against omni-kin2 on W1 same-formula
  rows, and on the panel against kin2. Both are guard-clean.
- kin2@512 against kin2@128 gives the zero-shot effect of the cap. kin2's
  gate features (rank/n, log n) leave their trained range there; omni
  drops that gate.
- The warm start's emission floor was fitted with 34% of spectra cut; at
  512 the share is 8.7%. E re-fits at the warm start's learning rate.
- Serving must pack at 512 too, or a gain does not reach the test.

**Built on CPU** (`casmi.e2s.repack`, nice 10, 4 GB cap, no swap). The store
and power checks passed on all four.

| pack | spectra | peaks at 512 | factor over 128 |
|---|---|---|---|
| kgroups512 | 1,895,548 | 260.8M | 2.06 |
| ksel512 | 9,626 | 1.79M | 2.22 |
| w1-512 | 5,236 | 0.82M | 2.13 |
| enveda-s1-512 | 550 | 0.14M | 2.40 |

**Queued** on snapshot bd6885f7e22a:
- count 22357 (10 min limit);
- prepare 22358 (15);
- omni-p512 slice a 22359 (15) and slice b 22360 (`--resume` after any
  outcome of a; it exits at once if a finished the run);
- kin2@512 on W1 22361 and on the panel 22363;
- omni-p512 on W1 22362 and on the panel 22364.

