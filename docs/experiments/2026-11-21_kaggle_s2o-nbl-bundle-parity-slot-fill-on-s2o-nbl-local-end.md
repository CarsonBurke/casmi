---
date: 2026-11-21
line: kaggle
arm: s2o-nbl-bundle-parity-slot-fill-on-s2o-nbl-local-end
status: completed
result: S2o-nbL bundle serves bit-exact (1.37M analog rows, 199,903 ranker rows); slot_fill +.0098 [+.0055,+.0142]; local e2e 22546 ok in 614 s; omni128 fp16 gate misses mrr25 (-.0093 vs reference); 5.1% self-analog rows keep self-match
topics: kaggle-serving, writer, metric-key
parent: 2026-11-20 — Write gate: one distribution over catalogue rows, writes and neither (proposed, predictions)
moved_from: ABLATIONS.md line 24522 at b2b89c7b
---
### 2026-11-21 · kaggle: S2o-nbL bundle parity, slot_fill on S2o-nbL, local end-to-end runs · CPU + 4 short GPU slices

**S2o-nbL serve parity.** The overlay `casmi-overlay-s2o-nbl` (built from 1b2afba's patch: `build_assets --overlay
casmi-overlay-s2o-nbl --base data/kaggle/assets --frozen-w1 data/kaggle/casmi-overlay-v10-guided --s2o
data/models/ranker_s2o_nbl_omnikin2 --omni 982efda`, 240 MB) serves omni-full's S2o-nbL (04e57c4).
- Analog features (`scripts/kaggle/nbl_parity.py analogs`, 1b2afba): bit-exact against the served ana_* and omni-full's
  anb_* on all 1,371,319 readout rows.
- Ranker (`nbl_parity.py ranker`, `data/tmp/kaggle_20261121/nbl_parity/ranker.json`): the staged overlay's `casmi.rank`
  scores 400 whole dev queries (199,903 rows) bit-exactly against omni-full's `score_served`, both from the managed
  boosters and from the overlay's own `data/models/ranker_s2` (fold files byte-identical). 15 s CPU.
- Red-team of the serve path (subagent, read-only): no train/serve divergence. The kernel corpus `structures.parquet`
  (sha 48773320…, verified by the assets receipt) is the first 274,194 rows of the library file the training table used,
  and no analog can reach the 146 appended rows. Both passes of `stage1_evidence` (base and guided pools) call
  `withhold_own=True`; ana_* and stage 1 are unchanged.
- Shared semantic gap (identical in training and serving, so not a parity defect): withholding compares the
  candidate's standard ik14 with the corpus `key`, which is the metric key. 57 of 1,117 self-analog rows (5.1%, 8 of
  them truths) keep their self-match. Closing it needs a refit; sent to omni-full. The docstring at
  `kaggle/overlay_s2o/src/casmi/analogs.py:247` calls the key "its ik14"; fix at the next restage.

**slot_fill on S2o-nbL (writer's read, writer ABLATIONS b637844, P27-P30).** place_v3 (`weights_indep.json`
89f1e233…) as shipped, fed S2o-nbL's served score and release rank: +.0098 [+.0055, +.0142] panel held out. A refit on
S2o-nbL OOF gives −.0006 [−.0015, +.0002] against as-is. Carrying W1's frozen s and rank (option b) gives .0023 less
than as-is. Decision: ship place_v3 unchanged; no new writer release.

**Local end-to-end runs** (`data/tmp/kaggle_20261121/e2e/run.sh`: the real `casmi_w1_writer.py` against the staged
datasets mounted as Kaggle mounts them, fresh tree, `taskset` 4 CPUs, 16 GB cap, a throwaway venv).
- 22524, S2o overlay, 25 visible molecules (94 spectra): succeeded, 783 s; cgroup memory.peak 11.2 GiB (including page
  cache); 25 rows, none empty. RR on the 25: .877, equal to the 2026-11-16 T4 commit run's W1 plain (`rr_w1_plain_t4full`) on them (visible
  molecules are training data, so this checks wiring, not quality). Only wiring defect: the T4 qualification was
  skipped because 181 `__pycache__` files, written into the staged `casmi-t4-qualification` by a local test at 10:52,
  failed its release check. They would have shipped and made the qualification skip on Kaggle too. Removed; all four
  datasets now verify; the harness sets `PYTHONDONTWRITEBYTECODE=1`.
- 22529: never started (mlq passed no user-bus env to `systemd-run`). 22531 and 22535 (S2o-nbL, 25 molecules): killed at
  the 15-min limit under host load 120-180 from other projects. The harness also ran the GPU lease at `CPUWeight=idle`,
  against the brief; fixed for later runs. 22535 got through W1, omni and S2o-nbL's stage 2 (`rank.predict` asserts all
  184 features present) and died in the writer stage, whose `metric_keys` took 61 s against 4 s in 22524.
- 22540 (S2o-nbL, 16 molecules covering every path once: `select.py`, 63 spectra): killed at 15 min (W1 stage 1 alone
  548 s). Pinning the kernel to cores 0-3 with `taskset` starves it when those cores are contested.
- **22546 (deciding run; S2o-nbL bundle, 16 molecules): succeeded, 614 s.** cgroup memory.peak 13 GiB (including page
  cache). The harness now caps CPU with `CPUQuota=400%` instead of `taskset`, so the kernel sees 24 CPUs and uses 8
  workers, not Kaggle's 4, and the peak reads high. Stages: W1 stage 1 326 s; F0 forward/readout 19 s; omni read 85 s
  (8 of 8,000 rows unscored); S2o-nbL stage 2 done at 122 s of the rerank step; writer stage 139 s (slot_fill: 4,132
  hypotheses, rows moved in all 16 queries, F0 coverage 1.0, A' .934); 16 rows, none empty; unknown-adduct spectra 0.
  - RR on the 16 (visible = training data, exact library copies): S2o-nbL final .827, plain .788. S2o (22524) on the
    12 molecules shared with its 25: final .922, plain .888. The differences come from 5 molecules (m_517c87 1.0 -> .2).
    Candidate mechanism, not established: every visible spectrum copies a library record, so each truth's own reference
    is its query's top analog, and S2o-nbL withholds exactly that. Dev C1 has no exact copies (pub C1 −.009). Expect the
    commit run's visible score to fall below S2o's for this reason; it is not a parity signal.
  - Qualification skipped again: `arms/omni{128,512}/pack/count.json` no longer matched the receipt. Cause, from the
    isolated arm runs' strace: the runner (8188e0d) links the pack's files into its panel. The staged count.json
    predates `evaluate.count`'s basis field (982efda), so the arm recounts and writes count.json and edges.npz
    (`O_TRUNC`) through the links into the mounted dataset. On Kaggle's read-only input both omni arms would fail.
    Fix: `kaggle-qualfix` 76d7475 copies those two files into the panel. casmi-t4-qualification is restaged from it
    (old staging kept as `casmi-t4-qualification.previous-8188e0d`); it verifies, and its only change is the runner.
    No other arm writes through a link; direct writes into the bundle are only `__pycache__`.
- 22555 (omni128 arm of the restaged bundle, runner 76d7475, bundle bind-mounted read-only via `unshare -rm`,
  strace): ran to completion, 76.6 s wall, 4.6 GB memory peak, 3.1 GB reserved VRAM. The only EROFS is `__pycache__`.
  The recount lands in the panel's own copies: edges.npz is byte-identical to the staged one, and count.json differs
  only in the added `basis` and in `seconds`. So the fix holds on a read-only mount.
  - Its gate fails on `mrr25_loss_le_0_005`. fp16 read on the 5090 against the arm's reference
    (`data/e2s/omni/enveda-s1/scores/omni-kin2_channels.parquet`): labelled mrr25 .7854 vs .7947, delta −.0093
    (paired se .0056; 6 worse, 0 improved); top1 −.0156; 3 winner changes; score max_abs .24.
  - gpufast's `parity-preflight.json` shows delta 0 for this arm, but it compares the reference with itself (2 CPU-s,
    no GPU read), so this is the first real fp16 read checked against this reference.
  - On 2,215 queries, gpufast's fp16-vs-bf16 gate (`omni-w1-labelled-loss-gate.json`) reads +.0011, so fp16 does not
    cost RR in general. The 128-query panel's 6-0 split is the open question: reference made at another omni commit,
    or a real fp16 effect on this panel. Not established; handed to gpufast.
  - The qualification is a report and non-fatal to the submission, and its gates are meant for a T4.
- omni-full's answer on the ik14 vs metric-key gap: ship S2o-nbL as fit. 49 rival rows plus 8 truths keep their
  self-match, out of 1.37M rows, and for the truths that helps C1. The docstring and the serve-spec wording are fixed
  upstream, in the commit after dda7696; behaviour is unchanged. The semantic fix (metric_key(candidate) vs key) comes
  with the next refit, S2o-nbL + C2Q if it passes its decision rule, together with a fresh hand-off and new parity.
  Our overlay's copy of the docstring picks up the new wording at the next restage.
- Serving check for writer's read A, on the staged bundles:
  - The overlay's `casmi.submit` hands `top_answers` the score above_shortlist(stage 1, top, S2o-nbL booster mean).
    It applies no critic fusion, since the overlay has no `data/models/critic.pt`, and no 2q.
  - `w1.py` passes that score to the stage as `--ranked`, together with the four FLAGS columns, and the stage fuses 2q
    itself.
  - 22546's ranked.parquet has all four FLAGS columns (253,660 rows).
  - So the kernel serves read A as writer specified, with no code change.

