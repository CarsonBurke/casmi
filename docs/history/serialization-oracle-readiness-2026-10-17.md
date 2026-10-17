# Serialization-balanced U/C panel: reviewed CPU readiness, October 17

The next discriminator is now executable and source-bound on CPU. It asks whether a privileged
query-truth structure embedding makes the target's **fixed finite serialization support** competitive
against the existing wrong identities. It does not repeat the completed 13934 experiment or adopt A.
No new model, GPU, training, sampling, rescoring or full-chain job was submitted. B1 and all holds
remain unchanged. The new request grants no execution authority.

## Frozen panel and source ownership

| Item | Fixed value |
|---|---:|
| Queries / inspected misses | 24 / 7 (5 NP, 2 Pub) |
| Truth / wrong query-identity records | 24 / 212 |
| Unique spellings per graph, canonical included | 4 |
| Strings / U,C sequence scores | 944 / 1,888 |
| Active / padded predictions | 98,924 / 102,976 |
| Empty-context memories / encoder batches at 64 | 48 / 1 |
| Decoder batches at 64 | 30 |

`serialization_oracle_panel.py prepare` reconstructs rather than trusting a generated registry. It
checks the consumed 13934 parent/manifest/checkpoint chain and the original C preparation manifest,
NPZ, query-table row indexing, inverse checkpoint and preparer. Each C vector is the saved float32
512-vector for the query's true structure. Its original row, metric key, full formula and stereo-free
graph must match the supplied query. U retains the original measured vector bytes. C is held
identical across every truth and wrong candidate of that query; candidate self-conditioning is rejected.

All original wrong metric identities remain, once each. One graph per key is selected from the
lexicographically first original saved spelling; source graph canonicalization fixes atom order
before deterministic root enumeration. Canonical plus the first three distinct legal spellings are
reproduced, not chosen by new scores or observed success. Graph, full formula, metric identity,
vocabulary, heavy-mask/EOS schedule and max length 162 are checked. Duplicate truth, metric/graph
aliases, repeated strings/token sequences, identity/query weights and selected positive-control
origins are rejected. The four previously generated identities are a descriptive group only.

## Estimands and prospective decisions

For each identity, compute stable logmeanexp of four **sum** constrained log probabilities through
first EOS. Primary margin: target finite score minus the largest wrong-identity finite score. Report
C−U paired margin, absolute margins, canonical-only margins and serialization gains in each arm.
Decompose C−U into target-support change minus wrong-maximum change; expose wrong winners and ties.
Neither finite logmeanexp nor token-length normalization is complete identity probability.

| Outcome on a query | Definition / interpretation |
|---|---|
| C-only competitive | C margin ≥2 nats, U <0; conditional interface headroom |
| U-only competitive | U margin ≥2, C <0; retain the contrary result |
| Both competitive | Both finite margins ≥2 |
| Neither positive | Both margins <0; does not prove decoder failure |
| Borderline | All other cases, including margins between 0 and 2 |
| Sensitivity without rescue | C−U ≥2 while C remains negative |

The new subjective forecast is C−U ≥2 nats on at least four of seven misses. This is separate from
actual rescue. At least four C-only misses prioritize the spectral-interface family, without
localizing spectrum content versus compression/calibration or demonstrating a deployable repair.
At least four misses with canonical <0 and finite margin ≥2 **in both arms** prioritize serialization
and proposal-objective work. Finite logmeanexp need not improve on canonical alone. Mixed and
neither-rescue outcomes retain the corresponding alternatives rather than forcing a universal cause.

All 24 rows, seven misses, NP/Pub cells, threshold distances, means, medians and ranges are reported.
The independent unit is the query, not 1,888 independent scores. This fixed inspected development
panel supplies no population-level power or significance claim: count resolution is 1/7 on misses,
1/5 on NP misses and 1/2 on Pub misses. Four success-selected identities cannot calibrate missing
truth spelling mass. Wrong-identity counts vary 1–12 and remain fixed between arms. Available
serialization support varies 8–87; equal K does not equalize its fraction or quality.

## Important limits and compute

Wrong identities came from earlier U/A/F proposals, not C; unseen C-favored competitors are absent.
C-only fixed-panel rescue can therefore include suppression of those selected wrong candidates.
Historical clean versus measured generation already showed 30 versus 8 hits among 83 retained
development identities, same selected EMA 12288, without relatives and with 256 draws/beam 32.
This new panel localizes a finite matched contrast; it is not independent confirmation or a fair
comparison of complete generators. Shared decoder/initializer exposure remains.

Scoring is native CUDA BF16 compiled factorized teacher forcing, constrained FP32 log-softmax,
without eager/precision/CPU fallback. Full-forward/factorized/cached equivalence stays explicitly
INDETERMINATE. The 2-nat decision threshold is operational, not a numerical-error bound; the selected
13934 cached-score discrepancies do not bound unseen targets.

The previous full panel took 41.953 seconds. The prospective 30–90 second total estimate uses that
single measurement, 30 decoder batches and fewer empty-only memories; compilation/workspace and
new shapes remain uncertain. The proposed total cap is 120 seconds, one normal-priority shared
lease and one attempt. The manifest contains an **unsubmitted** independent 110-second group-kill
template with ten seconds' margin. Future actual authorization, job ID and scheduler/group-guard
admission are still required. No future authorization file or score directory exists.

## Verification and exact receipts

The frozen CLI preflight completed in 6.69 seconds, with no neural imports/model calls. It freshly
reconstructs parent identities, C vectors and every graph/spelling, and reports the complete grid.
The code also implements future score consumption and source-bound bundle replay; neither was run
on a model. A coherently resealed substituted C vector fails original-row reconstruction.

Tests cover stable arithmetic/underflow, rescue versus sensitivity, rival winner changes, duplicated
truth/spellings/weights, wrong-query vectors, metadata and grid substitutions, consumed authority
before neural imports, and formula-feature composition. The latter caught a real string-versus-
parsed-formula bug before execution. Root's combined run passed 52 CPU tests; Ruff passed. Some
full-grid/source tests require the preserved local packets; portable mathematical controls remain.
Independent native scientific and implementation reviews approved the exact frozen request and
closed their findings. All 60 unrelated mixed-main files retain their original hashes.

Local immutable packet: `data/tmp/serialization_oracle_readiness_20261017_v1/`.
Request file SHA: `72a3fe662980102a83925d4b5f956eef00081cf5252c7e1eeb2a4f9ab467dafb`.
It contains `protocol.json`, `request.json`, `source/`, `preflight.json`, `manifest.json`,
`review-method.json` and `review-implementation.json`. The adjacent JSON receipt binds those files.

```bash
.venv/bin/python -B data/tmp/serialization_oracle_readiness_20261017_v1/source/serialization_oracle_panel.py preflight \
  --source-root /home/marvin/Documents/repositories/casmi \
  --request data/tmp/serialization_oracle_readiness_20261017_v1/request.json \
  --request-sha256 72a3fe662980102a83925d4b5f956eef00081cf5252c7e1eeb2a4f9ab467dafb
```

This closes the C request/consumer/readout implementation gap. The next scientific decision awaits
separate execution authority, not another unchanged A fit or more unchanged draws. NP weighting,
RL lens, attention alternatives and clean DiffMS retain their original evidence, coverage gates
and falsifiers; this diagnostic supplies no new MRR or leaderboard claim.
