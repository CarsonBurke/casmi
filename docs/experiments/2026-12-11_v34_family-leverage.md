---
date: 2026-12-11
line: v34
arm: family-leverage
status: completed
topics: dev-panels, eval-protocol, instrument-shift
result: "845 development owners, strict pool minus Direct historical −.018008, corrected −.014456 (581 single-family deletions −.016489 to −.012480, jackknife SE .005082). Corrected absolute movement spans 63 families, effective 32.32."
---

## 2026-12-11: family-leverage (v34)

### 2026-12-11 · Prediction before the family read

[Slate judge 37032](2026-12-11_v34_slate-judge.md) reported strict/all pool minus Direct −.018008 on 845 development owners, 27 gains and 49 losses. [Slate response](2026-12-11_v34_slate-response.md) identifies 738 scans assigned the target instrument in that historical grade. [Selection](2026-12-11_v34_slate-inputs.md) found missing positive energy excluded some potential gains. No prior exact deletion result for this pair surfaced. Predict both versions remain negative after any one family deletion, fewer than 50 effective families of absolute movement, and a negative contribution from owners lost entirely under the earlier scan rule.

Freeze combined 597861ab and combined_domains 9234b78e separately, same projection 7bf65f43, strict ancestry c9e8e164 and incumbent slots. Verify historical result against d94f68c6. Use expected RR@25 including misses, .85 mean over 607 members plus .15 over 238 masked. Sum weights, gross gains, losses and absolute movement separately by merged family. Report reciprocal squared normalized shares and largest shares. Subtract each family's class totals and counts before recomputing the two means. Report extrema, largest shift and delete-family jackknife SE. Cross-check all deletions by literal masks on the same signed outcomes.

For paired sensitivity keep Direct on owners with no older qualifying acquisition, then on owners with any omitted acquisition. Keep all owners and report the differences from full intervention using the same deletions, plus corrected minus historical. This bounds interpretation to selection on frozen all-scan scores. No scan rescoring, fitting, promotion, or protected panel. No new model choice.

Run `.venv/bin/python -m scripts.v34.family_leverage` once via scripts/host/cpujob, priority 2, 1 CPU, 2G cap, 26s limit including cold imports. Minimum ~1.4 CPU-s and .65 GiB RSS for signed geometry (36909), two slot passes and family sums. Predict 2–8 CPU-s (.0023 CPU-h), .7–1.1 GiB peak RSS, GPU 0 s. Retain only aggregate results here.

### 2026-12-11 · Signed read 37108

[Code](../../scripts/v34/family_leverage.py) verified [historical](../../data/tmp/v34_slate_20261211/combined/receipt.json) and [corrected](../../data/tmp/v34_slate_20261211/combined_domains/receipt.json) receipts and parents, the [37032](../../data/tmp/v34_slate_judge_20261211/combined.json) net and unchanged timsTOF pool slots. All 581 deletions across 11 contrasts matched direct owner slicing within 1e−13. Process 1.512 CPU-s (.00042 CPU-h), .581 GiB peak RSS, sampled scope .401 GiB peak anonymous, GPU 0. Prior geometry RSS estimate was high. No new data files.

Direct .787209. Of 581 merged families, the largest carries 10.45% of owner weight, effective count 72.67. Effective counts describe concentration, not independent sample sizes. Each deletion removes the entire family across both classes. Ranges are sensitivity extrema, not confidence intervals.

| Strict all-formula contrast | Mixed Δ | Delete-one range | Jackknife SE | Largest shift (family ID) |
|---|---:|---:|---:|---:|
| Historical pool − Direct | −.018008 | −.020512 to −.016044 | .005522 | −.002504 (8) |
| Corrected pool − Direct | −.014456 | −.016489 to −.012480 | .005082 | −.002034 (8) |
| Corrected − historical | +.003552 | +.002623 to +.004023 | .001641 | −.000929 (1189) |

Family 8 has 79 owners. Deleting it deepens both losses. The historical gross gains, losses and absolute movement had respectively 27, 44, 66 active families, effective counts 14.42, 27.02, 35.77 and largest shares 15.04%, 8.80%, 7.49%. Corrected gains .007655, losses .022111 and movement .029766 had 29, 39, 63 active, effective 15.14, 23.17, 32.32 and largest shares 14.63%, 10.13%, 8.28%. The correction mostly reduced damage. Neither deficit depends on one family.

| Owners restored to Direct | Version | Remaining Δ vs Direct | Full minus fallback | Paired SE | Paired deletion range |
|---|---|---:|---:|---:|---:|
| No qualifying scan (225) | Historical | −.014377 | −.003630 | .002844 | −.004759 to −.002527 |
| No qualifying scan (225) | Corrected | −.012506 | −.001949 | .002653 | −.003075 to −.000900 |
| Any excluded scan (238) | Historical | −.014111 | −.003897 | .002859 | −.005025 to −.002793 |
| Any excluded scan (238) | Corrected | −.012240 | −.002216 | .002668 | −.003341 to −.001167 |

The extra 13 partial owners contribute −.000267 in each version. The paired omission terms are small relative to their SE. These sensitivities preserve the original 845 denominators and frozen scores. They cannot identify the effect of dropping individual scans before scoring. The 238 acquisition exclusions are defined separately from masked status. Reused development evidence only, conditional on these fits, masks and support.
