---
date: 2026-12-11
line: discovery
arm: direct-issue
status: completed
topics: writer, metric-key, eval-protocol, kaggle-serving, shortcut-leakage
result: "Direct issuer exactly matched 34,615 retained key orders and four inverse terms on 845. Max logit discrepancy 1.78e−15, .78721 panel and .77812 leave-library. Zero changed RR across eight replays."
---

## 2026-12-11: direct-issue (discovery)

### 2026-12-11 · Preregistered portability check

The [choice comparison](2026-12-11_discovery_choice.md) registered Direct at .78721 on 845 keys. The [previous portable issuer](2026-12-11_discovery_arbiter-issue.md) covered Global and Gate only. Reproduce Direct and the matched Global on the actual signed raw V5 offers and archived v32 primary search. Work only on existing numerical evidence. No refitting, answers or per-owner metadata inside the issuer. Keep the external fold selector separate. Export sixteen key score coefficients for Direct and six for Global per fold, omitting the outside parameters. Verify five-fold and held-library assignments for the 845-owner full and 839-owner refit variants. The average across the five fitted logits for a new question is untested and must never score the archive. Test duplicate keys, shared tails, ties, empty sources, partial scores, mislabeled or malformed weight packets and unsupported depths on small synthetic fixtures. The empty-writer case retains search scores and the empty-search case preserves V5 order as an unmeasured fallback.

Derive the compact shortlist from the original lists. Take the maximum primary score per key and the first distinct V5 rank. Include the best 25 search-exclusive scores with cutoff ties and every writer key, including overlap far below the initial 25. Use per-key direct observations and the physical fields of the best search drawing. For equal primary scores choose the least raw key, as in choice_inputs. Verify independently that cached encoded observations plus packed Morgan bits reproduce the retained inverse scores. Do not fit new encoders or create a second persistent fingerprint store. Predict max absolute logit discrepancy below 1e−11, identical sorted keys, and archive expected-tie scores within 1e−12 on all eight contrasts. Compare deterministic key ordering to the same grades. No score selection or promotion. The [historical exposure audit](2026-12-11_discovery_historical-exposure.md) still applies.

Run python -m scripts.discovery.direct_issue_verify via cpujob 4G, 2 CPUs, 54s. Minimum one 429,665-key census, 34,615 retained feature reads, four matrix pairs and a streamed 156 MB existing fingerprint archive. Estimate 6–17 CPU-s (~.005 CPU-h), .9–1.9 GiB RSS, minimum ~3 CPU-s and .6 GiB. Fixtures 3G, 2 CPUs, 38s, estimated 4–10 CPU-s and .9 GiB RSS vs ~2 CPU-s and .3 GiB imports. Zero GPU. Output portable coefficients under data/tmp/discovery_20261211/direct_issue/ and one verification report. No reserved inputs.

### 2026-12-11 · Portable ranking and independent replay

36485 ran [the external verifier](../../scripts/discovery/direct_issue_verify.py) against [choice](../../data/tmp/discovery_20261211/choice.json), digest 476ae63b. [Receipt](../../data/tmp/discovery_20261211/direct_issue/report.json) binds inference digest bfa6092f, observations bff0a7d0 and four numeric packets by digest. All key orders matched. Direct max absolute difference 1.78e−15, Global 0. Four Spec2FP terms agreed exactly for every candidate using existing packed fingerprints on the 19,039 Stage-1, 5,191 other search and 10,385 writer-exclusive rows. Zero chemistry cache extensions. CPU 5.34s, 1.14 GiB peak RSS, .55 GB anonymous. For 845 questions, .408 CPU-s building shortlists, .754s gathering and projecting already packed inputs, then .080s for one Direct score and sort per question, .006s for Global. These totals exclude upstream neural encoders, molecular generation and retrieval. 36499 passed 12 tests across [the portable contract](../../tests/test_discovery_direct_issue.py) and the original choice controls with .12 GB peak anon. No GPU use.

| Packet | Questions | Retained keys | Direct exact | Global exact | Changed RR |
|---|---:|---:|---:|---:|---:|
| full_panel | 845 | 34,615 | .78721 | .78374 | 0 |
| full_libraries | 845 | 34,615 | .77812 | .78043 | 0 |
| refit_panel | 839 | 34,369 | .78786 | .78677 | 0 |
| refit_libraries | 839 | 34,369 | .78118 | .78380 | 0 |

All 12 recorded view means plus the .85/.15 mixture reproduce within 1e−12. Deterministic score then canonical key issuance agreed with expected-tie RR for all owners in all eight replays to 2.23e−16. These are the earlier fits restored in a new implementation. No new statistical or physical evidence for the model. A held-library loss against Global remains on both populations. Refit removes three flagged families in the final fit and grade only.

The [issuer](../../scripts/discovery/direct_issue.py) imports NumPy and the standard library only. No checkpoint, input file, owner ID, class flag, proposal label, library, answer, mask or history lookup enters this stage. Given a frozen weight packet, its sole scoring inputs are a proposal union and numeric measurements. The verifier alone aligns the externally selected coefficient row and joins answers after comparing ordered outputs. The weight packages are rank coefficients in fixed feature order. Only the verifier receipt carries the row-label maps. A caller must verify the packet digest against the intended experiment before use.

For a genuinely new acquisition, create one projector from the frozen Spec2FP-v4 molecule projection and one issuer from the desired panel-fit packet. This example uses the ungraded average of five numerical logits. For archive replay specify the externally assigned fold instead.

```python
from scripts.discovery.direct_issue import DirectIssuer, InverseProjection, shortlist

projection = InverseProjection(mol_m2_weight_t, mol_bias, tau_joint, nb_coeff)
ranker = DirectIssuer(verified_packet_bytes)
slots = shortlist(primary_key_score_pairs, ordered_v5_keys)
obs = projection.evidence(
    slots, fingerprint_by_retained_key, physics_by_retained_search_key,
    z_spec=z_spec, z_rank=z_rank,
)
ordered_top25 = ranker.rank(slots, obs)
```

The search adapter still needs the raw primary v32 scores after removing alternate hypotheses, per-key winning primary drawings and their log_p_ppm, log_p_iso and log_L_E triples. New V5 offers require native ordering and their actual drawings. Both paths must supply cached Morgan radius-2 2048-bit fingerprints and the calibrated query vectors and final projection of the signed Spec2FP-v4 model. A v33 score substituted for log_L_E or search score changes the contract. The caller must map the output keys back to valid drawings. Dropping any candidates before complete primary rank construction changes features, particularly for shared tails. No live joint execution, bundle staging, independent board forecast or release approval is implied.
