---
date: 2026-11-25
line: c3-iterate
arm: neural-formula-writer
status: running
result: "Sealed 3,816 distinct blind formula prompts on 737 readable bags using the V3 copy-closed donor context. Shares 28,200 draws. Writer outcome pending the 12k release."
topics: formula-adduct, writer, c3-absent-truth, eval-protocol
code: scripts/editsearch/c3_neural_writer.py
scratch: data/tmp/c3_neural_portfolio_20261125
---

## 2026-11-25 · Equal-budget blind writer formula conditioning

The [blind retrieval slate](2026-11-25_c3-iterate_neural-formula-catalogue.md)
fixes the fitted formula producer across both clean-z pools. The
[matched rounds](2026-11-25_c3-iterate_matched-rounds.md) use the correct
corpus formula in the prompt. Their reach estimates conversion with a correct
formula supplied. Compare 250 actual draws per issued query against 250
under the precursor-only formula. Give each of five formula ranks 50 draws,
round-robin any spare quanta among shorter menus, and share identical
formula draws between arms. Keep missing menus and unreadable queries in
the full denominator. Record all requested draws, including failures.
Use the same V3 copy-closed measured donor slots and peak vectors in both
arms, with no catalogue or issued C3 structures in measured context.
Recompute candidate-conditioned subformula, residual and isotope evidence
with the writer's native lossless annotator for each requested formula.

First seal CPU prompt input, even while the writer is queued. One exact
annotation per distinct query and formula is the floor. Expect 3,500–4,400
annotations, 15–90 CPU-s including cold kernel load (floor 6 CPU-s on the
existing cached acquisition rows), and 0.8–1.5 GiB anonymous memory (floor
0.52 GiB) with four CPUs and 2.8 GiB reserved. Save one annotation per
unique prompt, keeping contact geometry shared at decode between the arms.

For GPU scoring, require the writer's fully admitted 12k release and
identical V3 copy proof. Batch six distinct formula prompts at width 50,
with compact cross-attention KV and one fixed decoder CUDA graph shape.
Approximately 320,000 possible draws bound token work to 51.52 million
positions. Expect 52–210 useful GPU-s and 3–5.8 GiB peak VRAM from the
earlier width-256 single-bag read. The resource floor is measured token
throughput times the actual generated positions plus one encoder read per
prompt. Predict the shared prompts remove at least 20,000 duplicate
draws and device busy at steady state reaches 80%. Budget graph capture
separately and require the real-path profile before enabling a serve
policy. Count raw unique exact keys, hits outside the frozen direct
mass-window union, and captures on queries where the old formula was
wrong. Append up to 24 writer nominees to an identical K104 direct
prefix in both arms, then run the same comparative scorer on each
complete bag. Predict +3 to +12 exact raw keys over precursor-only
conditioning. Require at least +3 exact top-25 keys after the common
verifier to claim positive structure conversion.


### 2026-11-25 · Prompt tape and dependent launch

CPU 26313 completed the annotation and copy-closed context pack in
9.51 scoped CPU-s and .83 GiB peak anonymous. The sealed schedule has
3,816 distinct prompts and 330,800 attempts, of which 28,200 serve
both arms. The two arms can each issue on 700 of the same bags
(185 z_np and 515 z_other). An additional 36 bags have a fitted menu
and lack a precursor-only formula. Report both the full intervention
and the 700-bag paired intersection. The 133 MB lossless prompt pack
uses a shared decode shape of 300 concurrent samples.
[Prompt receipt](../../data/tmp/c3_neural_portfolio_20261125/prompts/prompts.json).

The release-triggered runner waits without a compute lease until job
25966 succeeds and the writer owner signs the release. It verifies the
identical V3 closure in the admitted fit and measured context before
loading any writer weights. Reserve 4.3 GiB host and 7.25 GiB VRAM for
the 13-minute decode bound. CPU certification has up to 330,800
attempts and one chemistry check per distinct spelling and formula
request. Forecast 120–550 CPU-s (floor 80) and 1.1–2.2 GiB anonymous
(floor .8), with four CPUs, 3.5 GiB cap and six-minute limit. The late
raw read needs one pass over the two ledgers, 5–30 CPU-s (floor 3),
less than 1.2 GiB anon and four CPUs at 2.4 GiB cap.

The user service `c3-neural-writer-after-25966.service` is active with
snapshot `b7af46797d02`. It dispatches the matched raw conversion read.
The native scorer accepts its exact mixed candidate ledger once the
writer output is available.

### 2026-11-25 · Signed 12,000-step release admitted

Writer job 25966 completed and the producer selected its step-12,000
checkpoint. CPU 26383 admitted the signed release. The existing
controller launched GPU 26384 on the unchanged 3,816 prompt and 330,800
attempt schedule. The raw draw verdict remains pending.
[Writer release](../../data/tmp/writer_analog_20261124/runs/analog_v2_clean/writer_release.json).
