# Inspect V34 and V35 against Direct · 2026-12-11

**Start with the [slate judge](../experiments/2026-12-11_v34_slate-judge.md), sections “Instrument replay results” and “Neural transfer result”.** Both use 845 reused development owners. Direct scores .787209. Neither corrected V34 pooling nor V35 full improved on it.

## Read existing reports

From the repository root with the published aggregates available, run these independently. Both print JSON without fitting, issuing or grading.

```sh
.venv/bin/python -B -m scripts.v35.evidence_card
.venv/bin/python -B -m scripts.v34.resource_report
```

The [card](../../scripts/v35/evidence_card.py) checks pinned reports and a prefix of the family disclosure. Inspect `sources` for paths and SHA-256, `lineage.receipts` for score inputs and `comparisons` for paired effects. The [resource report](../../scripts/v34/resource_report.py) reads receipt fields for cost and padding only. Missing timings stay null.

| Report under `data/tmp/` | What to check |
|---|---|
| `v34_slate_judge_20261211/domains.json` · 37110 · `a9fda4e9` | Original 776 contrasts. `strict/all/combined_domains/pool - direct` gave .772753 vs .787209, Δ−.014456, pointwise 95% [−.025268,−.005589], simultaneous [−.034542,+.005631]. |
| `v34_slate_judge_20261211/v35.json` · 37249 · `c0e925d6` | Cumulative 1,080 contrasts. Strict V35 full .580353 vs raw .565309, Δ+.015045, pointwise [.003136,.028297], simultaneous [−.011303,+.041392]. Full minus V34 conditional −.005880, minus Direct −.206856. |
| `v35_held_20261211/grade.json` · 37246 · `a2ff922e` | [Local choices](../experiments/2026-12-11_v35_hold.md), 2,998 multiway scans with answers present. `local_37246` on the card gives full MRR .993218 and Δ−.000022 vs matched uniform complete. |

The default card reads V34 and neural intervals from `v34_slate_judge_20261211/hard.json` (37341, `735d5a45`, 1,256 contrasts). To inspect the original interval separately, use the same pinned reader on just 37110.

```sh
.venv/bin/python -B - <<'PY'
from scripts.v35 import evidence_card as card
path, sha = card.REPORTS["37110"]
report = card.read(card.ROOT / path, sha)
name, trial, control, row = card.comparison(report, card.POOL, "direct")
print(name, trial, control, row["exact"])
PY
```

Read `exact.ci95` as pointwise and `exact.simultaneous95` against that report's menu. The [development-only metric](../validation.md) is expected RR@25, .85 × 607-member mean + .15 × 238-masked mean, misses zero, 8,192 paired draws over 581 families. Strict limits slot movement while retaining every owner. Only 247 slates are fully eligible. The 132 partial slates can retain exposed rivals in context. Under `technical/all`, V34 conditional .420765 beat raw .385115. V35 full .409979 trailed unary .410234. Keep these all-slot scores separate from strict decisions.

## Trace producers without rerunning them

* [V34 inventory](v34-artifacts-2026-12-11.md) and [registered menus](../../scripts/v34/slate_judge_tapes.py) bind 34,615 slots over 2,053 scans. Follow `physics_domains` (738 corrected scans, `22df6343`) → `model_domains` (`bd417cfa`) → `combined_domains` (`9234b78e`). [slate_model_domains](../../scripts/v34/slate_model_domains.py) takes `--physics-sha`. Bare [slate_response](../../scripts/v34/slate_response.py) defaults to historical `model` → `combined`. Corrected pooling requires its Python `issue(model_path, model_sha, output)` with all three overridden.
* [V35 inventory](v35-artifacts-2026-12-11.md) traces `scripts.v35.train --grid-sha` from uniform fit grid `01677907` to fit `a30278f8`. [scripts.v35.issue](../../scripts/v35/issue.py) uses CUDA and writes both local `7f73562f` and Direct `b4e813c1` scores. [scripts.v35.slates](../../scripts/v35/slates.py) alone reads arrays to check raw alignment only.
* [scripts.v34.slate_judge](../../scripts/v34/slate_judge.py) with `--menu domains` or `--menu v35` writes the corresponding Direct grade. [scripts.v35.hold_judge](../../scripts/v35/hold_judge.py) takes `HELD_SHA --controls CONTROLS_SHA` for the uniform local grade. Both refuse existing outputs. Keep originals for paired checks. Never overwrite, repin to local bytes or feed grades and ancestry to predictors. On mismatch recover the published version. Prefixes above are lookup aids only.

The [same-formula loss](../experiments/2026-12-11_board_loss-atlas.md) of .13562 is an error decomposition. The [190-duel override](../experiments/2026-12-11_v33_response-transfer.md) lost .02567 under a separate policy. Neither estimates a deployable gain. [Preflight](../experiments/2026-12-11_v34_release-preflight.md) still lacks a deployable runtime, eligible raw ranks and bound serving replay. These reports provide no independent confirmation, leaderboard forecast or release authority.

## How far replay has reached

[Relation transfer](../experiments/2026-12-11_v35_relation-transfer.md) extends the 1,256 comparisons on the card to 1,360. [37585 live replay](../experiments/2026-12-11_v35_live-replay.md) preserved all seven controls and each top-25 order across 845 owners and 34,615 slots from cached evidence. [The staged build](../experiments/2026-12-11_v35_live-stage.md) loaded 120 modules and 286 Forward tensors in isolation. [Held comparison reproduction](hold-replay-2026-12-11.md) covers the separate local experiment.

The [scoring bridge](../experiments/2026-12-11_v35_live-bridge.md), [roster validation](../experiments/2026-12-11_v35_live-roster.md), [wider ties](../experiments/2026-12-11_v35_live-wide.md) and [isolated bundle](../experiments/2026-12-11_v35_live-bundle.md) have synthetic checks through CSV. Independent raw retrieval and its full served order remain unverified.

[Live search replay](../experiments/2026-12-11_discovery_live-replay.md#consuming-the-calibrated-scorer-on-a-fresh-group) uses [aligned_search](../../scripts/discovery/live_evidence.py) for the archived Direct comparator. It restores the fitted mean shift before clipping and rejects missing Forward evidence. The replay used supplied candidates and stored Forward predictions. The [likelihood reconstruction](../experiments/2026-12-11_v35_likelihood-proxy.md) kept just 41 of 328 hidden leading likelihoods under the physical control. Obtain the original evidence on all alternative keys for first-place comparisons.

## Layer contracts from a supplied roster to a deployable ranker

**Reuse the Forward block, before aggregation.** The staged [raw reader](../../scripts/v34/raw_reader.py) ends at three physical scores per supplied slot. Those means discard the rival and ion inputs V35 needs. Job 37032 (`combined.json`) and the original model used a target-domain placeholder on 738 scans. Keep them as historical controls only.

| Work item | Existing boundary and required handoff |
|---|---|
| 1. Build the roster | Start at [retrieve_bag_templates_v33](../../src/casmi/v33/serve_pipeline.py). Supply the search and writer union, precursor filtering, winning drawing per metric key, formula, origin, channel and incumbent order. Bind scan and slate digests with `ServeSlateCapture` and verify the drawing and key sequence separately. A supplied `molecule_id,smiles` table alone cannot recreate these decisions. |
| 2. Share measured evidence | [stage](../../scripts/v34/raw_reader_stage.py) binds FoldA EMA, config and conditional coefficients. Use isolated `RawReader.pack` and `score_packed` with measured instruments, uncapped accepted scans and cached graph rows. Keep [plan → Block.write](../../src/casmi/v34/serving.py) for raw, conditional and shared controls. Branch at the returned `score_unique` grid before `del grid`. Keep owners intact across blocks. |
| 3. Adapt V35 | Convert unique graph-major pairs to scan-major order, dense local scan IDs and ascending rows. Move each entire ion slice with its pair and rebuild offsets. Validate with [boundaries](../../scripts/v35/slates.py). Pass only `start, ion_off, obs, global` (16 and 4 columns) to [prepare(training=False)](../../scripts/v35/train.py) via [issue.score](../../scripts/v35/issue.py). Package `weights.pt` (`cd980dbf`), fit/source digests and [PeakCompetition](../../src/casmi/v35/choice.py) with the strict double-precision load from `issue.load`. Replace its fixed training directory and the archive-only `transfer/assignment` with runtime bindings. For scan-major permutation `p` of the grid, use `order = argsort(p)[restore(grid, block.ids, block.rows, stride)]` with `block.off` in `slates.means`. Scatter to `block.slots`. Keep zero-ion scans as global votes. Handle zero-scan slots separately. |
| 4. Restore the comparator | [slate_prior_inputs.issue](../../scripts/v34/slate_prior_inputs.py) uses archive fold selectors, proposal features, fallback and Direct weights. Supply an independently bound new-owner Direct scorer. [PriorIssuer.score](../../scripts/v35/prior_packet.py) provides six prior controls only. [combine](../../scripts/v34/slate_response.py) needs Direct, cleared and library logits. Compare pool to Direct, clear_pool to direct_clear and library_pool to direct_library. V35 full has no fitted Direct fusion in this comparison. |
| 5. Emit ranks | Extract [Slots.build/apply](../../scripts/v34/slate_judge.py) without the judge. Reassign incumbent scores on supported keys, retaining unsupported positions and resolving challenger ties by incumbent order then key. Never route by strict ancestry. Declare the handling of missing rosters and fewer than 25 distinct keys. The V33 `rank_joint_predictions_top_k` uses a secondary physical score before key, so bind the final tie policy explicitly before `write_submission_csv_atomic`. |

### Parity checks for the integration

* **Same slate, changed arithmetic.** Align by owner, key and drawing. Compare support, scan counts, nulls and each unrounded vector using [check_scores/compare](../../scripts/v35/raw_equivalence.py). The historical synthetic check covers V34 physical columns only. Apply [issue.verify](../../scripts/v35/issue.py) after restoring rival permutations, then again by owner after aggregation. It checks absolute error ≤1e−11 and adjacent difference signs in reference order, including ties. Repeat the order check after any cast or serialization and after slot exchange. Compare ordered top-25 keys including the 25/26 boundary. Log reversals, ties created or broken and first differing rank. Set overlap alone misses permutations.
* **Rounding sensitivity.** [rank_bounds](../../scripts/v34/numeric_rank.py) and [sensitivity](../../scripts/v34/numeric_read.py) are judge-only. The [3e−5 stress](../experiments/2026-12-11_v34_numeric-read.md) bounded strict pool recovery at .000233 with fixed Direct slots. This is neither a tolerance for serving nor a V35 bound.
* **Changed rivals.** Separate reordering the same candidates from adding, dropping or changing drawings. For the latter, compare frozen full-context scores restricted to retained keys against recomputation on the reduced slate. Rebuild scan centering, rival projection and formula normalization. Use [restricted_variants](../../scripts/v34/slate_contract_exposure.py) to isolate the two V34 steps. The [audit](../experiments/2026-12-11_v34_slate-contract.md) found 534 retained pooled pair reversals on 67 partial owners. Report support changes separately from common-key order. Recompute V35 on complete changed scans.

### Release artifacts still required

[preflight.check_runtime](../../scripts/v34/preflight.py) expects a separate `runtime/` inventory and `runtime_manifest.json` binding runner, builder, projection, ranker, kernel and environment. Its `full` denotes the V34 response reader. Add an explicit V35 identity and check its weights and dependencies before claiming V35 coverage. Bind the same runtime digest to both remaining reports.

* `eligible_ranks.json` must bind `issued.csv`, `roster.json` and `oof.json`, with complete exclusions and zero fallback. The issuer must verify chemical uniqueness beyond the checker's distinct strings.
* `gate2_summary.json` must cover semantic inputs, raw and common-slate mean top-25 overlap ≥.99 in each of three ten-owner groups, heavy stress, complete execution without fallback or skipped queries and the conservative runtime budget. These checks supplement ordered parity. No release evidence was generated in this [source review](../experiments/2026-12-11_v35_deploy-trace.md).
