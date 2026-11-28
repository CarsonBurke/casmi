---
date: 2026-11-27
line: specworld
arm: substructure-v7-frozen
status: completed
result: Frozen V6 candidate L2 increases matched NP500 K64 rho .25449 to .28407 (paired delta 95% CI [.00005,.05012]) while reducing archive perm .09336 to .09152.
topics: shortcut-leakage, retrieval-recall
code: scripts/specworld/substructure_v7_frozen.py
scratch: data/tmp/specworld_substructure_v7_20261127/frozen/
---

## 2026-11-27 · Frozen candidate fingerprint L2 normalization

[V6 native retrieval](2026-11-27_specworld_substructure-v6.md) achieved right NP500 K64 MRR .34350, archived perm .093356 and matched rho .25449. [V6 light projection](2026-11-27_specworld_substructure-v6-projection.md) left matched rho above .28 in all four V5 projection arms. The records search found no prior frozen candidate L2 test on V6.

Compare each frozen V6 dot product to the same score divided by sqrt of the candidate's active-bit count across all 8,192 fingerprint bits. Use the same archived right, archived permutation and permuted-acquisition-on-right-slate inputs and metric keys as V6. Join scores to cached fingerprint rows by exact physical identity. Reproduce native MRR and matched rho as an integrity check. Also measure within-slate Spearman between candidate bit count and absolute null score to test the score-magnitude explanation of shared order. Predict lower magnitude-density association with matched rho improving if bit density accounts for meaningful shared rank. Report all 500 queries per MRR and the finite matched-rho denominator. H2 remains sealed. No PubChem SID counts enter either score.

### Compute

The minimum new input is two 25 MiB cached fingerprint arrays, read once with one popcount reduction per physical row. Reuse the three frozen score tapes and rank both laws in the same archive pass. Estimate 8–20 CPU-s (0.002–0.006 CPU-hours), 0 GPU-s, and below 0.9 GiB anon including imported archive scorers. Use two CPUs, a 1.5G host cap and a 45 s limit. Persist one digest-bound JSON result. This fixed-slate diagnostic does not choose held settings for full V7 training.

### Paired uncertainty

The first pass produced the prespecified point estimates. Append paired 95% query-bootstrap intervals for MRR changes and the change in matched median rho, using the 500 distinct frozen NP500 formulas as independent query units. This adds under 1 CPU-s and 25 MiB working memory to the same frozen replay and leaves the treatment unchanged.

## 2026-11-27 · Frozen read

| NP500 outcome | Native V6 dot product | Candidate L2 | Paired delta, 95% CI |
|---|---:|---:|---:|
| Right K64 MRR | .34350 | .34082 | −.00268 [−.01127,.00511] |
| Archive perm MRR | .09336 | .09152 | −.00184 [−.00591,.00109] |
| Fixed-right null MRR | .13224 | .13286 | +.00061 [−.00458,.00634] |
| Matched median Spearman rho | .25449 | .28407 | +.02958 [.00005,.05012] |
| Median Spearman of nnz versus absolute fixed-right null score | .18158 | .07049 | — |

All MRR rows used 500 queries and 24,787 scored drawings under the archived tie and tail policy. The Spearman rows each had 495 finite query pairs. Raw V6 MRRs and matched rho were reproduced within 1e-12.

Normalization reduced the association between bit count and null score magnitude, but increased shared right/null rank. This fixed checkpoint rejects the predicted rho benefit from post-hoc L2 scaling. It leaves end-to-end training with normalized candidate geometry untested. The perm change interval spans zero, and the point estimate still exceeds .090.

CPU job 28429 completed the point read in 7 s scoped (1.36 s measured in process), with .89 GiB peak anon. Job 28431 reproduced the point estimates and computed intervals in 8 s scoped (1.61 s in process) at .77 GiB peak anon. No GPU ran. H2 stayed sealed.

[Digest-bound readout](../../data/tmp/specworld_substructure_v7_20261127/frozen/report.json) · [Report checksum](../../data/tmp/specworld_substructure_v7_20261127/frozen/artifact-digests.sha256)
