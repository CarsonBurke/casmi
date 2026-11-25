---
date: 2026-11-25
line: iso-kaggle
arm: kaggle-beam-shadow-adapter
status: completed
result: "Kaggle beam shadow adapter exactly replays W1's 137 requests, 2,878 replaced drawings/IDs and 17,152 ranked rows in 134 mixed bags. Sealed run used 21 wall s, 27.77 CPU-s and 1.09 GiB peak RSS with two workers."
topics: kaggle-serving, c3-absent-truth, generation, eval-protocol
code: src/casmi/absent/kaggle_beam.py, tests/test_kaggle_beam.py
scratch: data/tmp/iso_kaggle_20261125/kaggle-beam-shadow-adapter
---

## 2026-11-25: kaggle-beam-shadow-adapter (iso-kaggle)

Compare the Kaggle-side shadow adapter with the independently sealed [W1 top-5% gate](2026-11-25_c3-iterate_w1-kaggle-budget.md). Use the original sidecar-free Stage 3 v2 probability tape, ordered physical incumbent K128 rows, archived incumbent formula, exact raw spectrum rows and the same guarded K8/K8/K4 founder ranks. Keep the signed upstream packs read-only. Re-express the tape as the live adapter's input contract and require identical query cutoff, nominee drawings, keys, retained graph-row prefix and final ranks for the 137 requested bags. Predict 134 changed bags and 2,878 replacements. Every score read is upstream of injection, and no late labels are needed. This qualifies the CPU handoff and slot ledger. Live Spec2FP founder production, new graph/count materialization, fresh mixed-bag library evidence and a physical T4 score remain separate dependencies.

Run the existing two-worker, 16-bag beam waves via the standalone shadow module. Minimum is one projected scan of the signed ordered lists, one raw observation assembly per request and existing branch cost of about 27 nomination CPU-s, with about 1.2 GiB anon floor. Forecast 24–65 wall s, 35–85 CPU-s, 1.5–3.0 GiB peak RSS, zero VRAM and GPU busy. Use two CPUs, 4.75 GiB host memory and a 100 s attempt limit via cpujob. The first focused fixture run 26012 exposed a missing alias in the probability-change fixture. Corrected job 26013 passed the 12 adapter and beam tests.

CPU 26017 reproduced 137 requests, 134 changed bags, 2,878 ordered new drawings and keys, and 17,152 total mixed rows. Every retained graph row and final rank matched. It used 20 attempt wall s, 27.76 in-scope CPU-s, 1.12 GiB RSS and 1.73 GiB inclusive peak with zero VRAM. Review identified the command's original trust boundary as too narrow because it externally pinned only the founder file. Require one trusted manifest for the probability, drawing, order, formula, scan and founder inputs. Use projected reads and the original generated ID convention. Repeat the same signed replay and require exact generated IDs too. Forecast 15–40 wall s, 24–55 CPU-s, 1.0–2.4 GiB RSS and zero VRAM or GPU work. The same two CPUs and work floor apply. Use a 3.5 GiB host cap and 70 s.

CPU 26021 passed all 13 focused tests, including rejection of same-path changed score bytes and consistent omission of a bag without an ABSENT prediction. CPU 26022 ran the complete manifest-bound CLI. Gate order, formula and physical scans matched all 137 reference requests. All 2,878 generated SMILES, keys, physical IDs and ranks matched, as did every retained incumbent row. It used 21 attempt wall s, 27.77 in-scope CPU-s, 1.09 GiB peak RSS and 2.94 GiB inclusive peak with zero VRAM and GPU busy. Its output is a changed-bag slate with existing graph row IDs preserved and generated rows marked for count preparation. [Sealed replay and input/output binding](../../data/tmp/iso_kaggle_20261125/kaggle-beam-shadow-adapter/sealed/replay.json) · [Replay driver](../../data/tmp/iso_kaggle_20261125/kaggle-beam-shadow-adapter/replay_sealed_w1_shadow.py)
