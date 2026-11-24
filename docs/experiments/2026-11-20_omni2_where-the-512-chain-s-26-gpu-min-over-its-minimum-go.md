---
date: 2026-11-20
line: omni2
arm: where-the-512-chain-s-26-gpu-min-over-its-minimum-go
status: legacy
result: pre-registration only: omni-p512 predicts +.010 to +.030 on W1, placebo, dose and floor shift; read in omni2_omni-p512-against-omni-kin2-512-against-128-peaks-gpu.md (W1 +.0002, all missed); 26 of 40 GPU-min overhead is cold compile, resumes, reads
topics: omni, spectrum-density, compute-infra
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 21534 at b2b89c7b
---
### 2026-11-20 · omni2: where the 512 chain's 26 GPU-min over its minimum go, and what omni-p512 must show that a graft did not · planned

**The overhead, measured where it was measured.** The price was about 40 against an analytic minimum of about 14.
The 26 between them, as measured on omni-kin2's two slices at 128 and scaled where noted:
- *Cold compile, once: about 10.* Slice a at 128: plan 128 s, prewarm 612 s (compile 453: trace 56, AOT and
  inductor about 388, kernels 83). The 512 shapes miss every inductor cache entry, so the first slice pays this
  again. Later slices on the same snapshot hit the cache: omni-kin2's resumed slice took plan 51 s and prewarm 78 s
  (33 fx-graph hits, 30 autograd hits, compile 57 s). All three p512 slices run on snapshot bd6885f7e22a, so only
  slice a is cold.
- *Resumes: about 3 each, about 6 for two.* Each is a warm plan (51 s), a warm prewarm (78 s), and the steps since
  the last checkpoint. omni checkpoints at every read, which is a quarter epoch: 706 steps, 1.9 min at 160 ms/step.
  A time-limit kill loses up to that much.
- *Reads inside the lease: about 2.* Fast reads took 7 to 17 s each at 128; four reads, about doubled at 512.
- *count and prepare: about 3 over their counting.* Each loads the groups and builds its universe on the host
  inside the lease. prepare's universe build was estimated at 2 to 3 min.
- *Scores: about 5 over their 2 minutes of compute.* Each score job starts up, loads a checkpoint and compiles
  alone.
- *Padding at 512.* omni-kin2's plan padded the chunk axis to 1.19x what the batches needed (1,452 against 1,219
  mean chunks). The 150 to 160 ms/step estimate already includes that, so it is inside the 7-minute minimum and
  adds nothing more.

**Removed:**
- count and prepare now run in one lease (22400), not two. count cannot move to the CPU: it counts with gpumatch,
  which is CUDA. The two together are estimated at 11 to 14 min against a 15-min limit. So the job skips count when
  count.json exists, and skips everything when `prepared.ok` does. A fallback lease with the same command (22401)
  runs after any outcome of the first, and costs a few seconds when the first finished.
- The three train slices (22402, 22403, 22405) share one snapshot, so the cold compile is paid once.
- The four score jobs run three wide (`--max-parallel-runs 3`, about 4 GB each), so their startups overlap instead
  of queuing one behind another. They also now check that the run's result.json says "done" before scoring (next
  item).

**A guard that was not enough.** omni-kin2's resumed slice b (22365) was killed for GPU idle at step 1900; its last
checkpoint was 1412. The job still exited 0, so mlq marked it succeeded, and the score jobs queued after its
success would have scored the step-1412 EMA. Its loader had kept the GPU fed (GPU idle under 6%) until step 1400.
From step 1500 to 1900, with the machine at a load average of 77 to 88 from other work, the GPU was idle 22% to 46%
per window. That passed the 20% `kill_wait`. The resume (22388) and omni-inv-kin2's slice b (22389) now run at
`--kill-wait 0.5`: at 30% idle, finishing costs less than a kill plus a resume, and a true stall still trips 0.5.
Every score job checks for status "done" first.

**Why omni-p512 should differ from the +.001 graft: registered before any read.** omni's kinetics emission already
censors predicted ions that are absent. Each spectrum gets a detection floor: the log weight of its weakest kept
peak, shifted by a learned `floor[domain, cut]` (`forward/kinetics.py`, `_row_logits`). A predicted ion's mass
counts as detected through `det = log q + log sigmoid((log q - log_floor) / exp(log_detect))`. The detected mass
enters the likelihood's item normaliser, so ions predicted above the floor but absent from the spectrum lower a
candidate's likelihood. Ions predicted below the floor cost nothing.

At 128 the floor is the 128th peak. For the 34% of training spectra that are cut, that floor is high, and absence
says little. The cut column of the floor exists to discount it. At 512 only 8.7% are cut, and the floor drops to
the spectrum's real weakest peak. A predicted ion between the old floor and the new one becomes evidence: present,
it explains a peak; absent, it counts against the candidate. A graft runs a model fitted under the high floor on
more peaks, so it can only gain from extra matches. Weak peaks match many candidates alike, which fits +.001. A
model trained at 512 also fits the absence term to the lower floor.

Predictions, on identical rows, guard-clean:
1. *Graft control.* kin2@512 zero-shot against kin2@128 (22378 and 22379 against kin2's 128 scores), W1 same-formula
   rows: between -.015 and +.005. Its floor shift was fitted at 128, so the lower floor at 512 charges it for
   absences it never learned to weigh. This is the analogue of the cited +.001, run on our own models.
2. *Trained at 512.* omni-p512 against omni-kin2, W1 same-formula rows: +.010 to +.030. Falsified below +.005.
3. *Placebo stratum.* A query whose spectra all have 128 peaks or fewer gets identical inputs in both packs. On
   those queries omni-p512 minus omni-kin2 should be within +-.005. The per-query gain on queries with a cut
   spectrum should be at least twice that. If the uncut queries gain as much, the gain comes from training at 512
   on other spectra, not from reading more peaks.
4. *Dose.* Across the cut queries, the per-query gain should rise with the share of the sqrt weight past the 128th
   peak (Spearman > 0, 90% bootstrap interval above 0).
5. *Panel.* Enveda's spectra are 71% cut. omni-p512's gain over kin2 there should exceed omni-kin2's, on the formula
   and shortlist scopes.
6. *The fitted floor.* At 512 the gap between the cut and uncut floor shifts (`floor[:, 1] - floor[:, 0]`) should
   shrink relative to omni-kin2's: fewer spectra are cut, and the remaining cut spectra are cut much deeper, at 512.
   Read on the CPU from the two checkpoints.

How the read separates the explanations:
- 1 near 0 and 2 to 4 hit: peaks matter, for a model trained to use the censoring.
- 1 and 2 both near 0, and 3 flat: these peaks carry nothing this emission can use. The next test is then an
  emission without the floor's sigmoid (hard censoring at the floor), not more peaks.
- 2 hits but 3 is flat: the gain is training, not peaks. Train omni-kin2 longer at 128 before crediting the cap.

**Queued** (snapshot bd6885f7e22a): count and prepare 22400, fallback 22401; omni-p512 slices 22402, 22403 and 22405;
its scores 22406 (W1) and 22407 (panel); kin2@512 22378 (W1) and 22379 (panel). At 128: the omni-kin2 resume 22388
and its scores 22394 and 22396; omni-inv-kin2's slice b 22389 and its scores 22395 and 22397 (each with the noJ read).

