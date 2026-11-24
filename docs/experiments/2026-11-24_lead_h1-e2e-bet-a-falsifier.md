---
date: 2026-11-24
line: lead
arm: h1-e2e-bet-a-falsifier
status: completed
topics: eval-protocol, catalogue-prior, popularity, omni, likelihood-q, kaggle-serving, dev-panels
result: "Bet A falsifier fails on H1 (n=154 CASMI-2022 standards, 1,997 spectra, 145/154=94.2% shortlist recall, 0 in library): omni+2q .3154 vs stage2_plain .5272 (-.2118 [-.2644,-.1576], P(>=+.03)=.000) and vs stage2+2q .5025 (-.1871 [-.2305,-.1450]); +2q hurts stage2_plain (-.0247 [-.0571,+.0082]). Diagnosis: (1) H1 is NOT provenance-free despite median pc_literature=0 — purchasable standards carry strong pc_synonyms (median 6 vs rival 0; standalone within-formula RR .3091) and pc_sids (median 7 vs 0; .2482); (2) pure spectral readers without provenance are very weak on H1: omni_total .1645, fwd_readout .1634, fwd_ll .1625, writer_pmi .1013, inv_mean .0565, unweighted 5-reader spectral ensemble .2245 (vs stage2_plain .5272)"
---

# 2026-11-24 · H1 end-to-end through v7-fix and Bet A's falsifier (lead)

## Registration

Registered before the run in `data/tmp/lead/h1e2e/PREDICTION.md`:
- Run: `local_e2e.sh` on H1 (154 CASMI-2022 catalogue-present targets, Orbitrap, 1,997 spectra, 13.0 spectra/molecule) in competition format with `v7-fix`'s board kernel and datasets (`DUMP=1`).
- Predictions:
  - Completes in 30-min lease: p = .7.
  - `v7-fix` RR on H1: .38 [.30, .46] (previous W1 read on H1 was .370).
  - Bet A's falsifier (`omni + 2q` alone on the same stage-2 shortlist vs full pipeline): `omni + 2q` .34 [.25, .43]; `P(omni + 2q >= full + .03)` = .25.

## Execution and resource accounting

- Cold run (`mlq 24696`, 12G mem / 13G VRAM declared, 30m limit): completed Stage 1 (`1590 s`, 2.29M candidates, populating all 6 molecule caches + Inductor/Triton) and timed out at 1800.5 s (`anon peak 6.72 GiB`, `VRAM peak 13.62 GiB`, `GPU busy 9.4%`).
- Warm run (`mlq 24763`, `WARM=1 DUMP=1 NO_RECEIPT=1`, 10G mem / 15G VRAM declared, 30m limit): completed Stage 1, Stage 2 `omni` (`76,619` rows, `170.6 s`), dumped `data/tmp/lead/h1e2e/run/stage2/3308800-0.parquet`, wrote W1 `work/submission.csv` (`154/154` rows, 0 empty), and scored all `75,873` spellable top-500 rows with the `c2` writer (`tree/writer/work/rows.parquet`) before timing out at `1801 s` during final `c2` write draws (`64/154` queries written; `anon peak 9.2 GiB`, `VRAM peak 13.6 GiB`, `GPU busy 17%`).
- Scoring (`data/tmp/lead/h1e2e/score.py`, `mlq 24777`/`24778`, strict `casmi.chem.metric_keys` over submission top-25 + union of top-50 per query across all 12 scored arms, `casmi.metric.grouped_rr` with tie handling and `max_rank=25`; peak `0.52 GiB` anon, `35 s` first pass caching 10,706 new `metric_keys`, `4 s` warm).

## Measured results (`data/tmp/lead/h1e2e/score.json`)

Shortlist recall (`metric_key`): **145 / 154 (94.16%)** (137 / 154 by raw `ik14`; 0 / 137 in reference library, 137 / 137 in PubChem, 17 / 137 in COCONUT; 52.1% of shortlist rows are generated).

| Arm (all on identical 76,619-row Stage-2 shortlist) | H1 MRR@25 (n=154) | Notes |
|---|---:|---|
| `stage2_plain` (`full_submission` pre-inserts) | **.5272** | top1 .4221, r2-5 .2338, r6-25 .1623, miss .1818 |
| `stage2_2q_shortlist` (`stage2 + 2q` exact within-formula) | **.5025** | `-.0247 [-.0571, +.0082]` vs `stage2_plain` (29 better / 30 worse) |
| `omni_2q` (Bet A falsifier arm) | **.3154** | `-.2118 [-.2644, -.1576]` vs `stage2_plain`; `-.1871 [-.2305, -.1450]` vs `stage2_2q` |
| `writer_q` (`c2` log-prob, includes prior) | .1776 | |
| `omni_total` | .1645 | |
| `fwd_readout` | .1634 | |
| `fwd_ll` | .1625 | |
| `omni_r_cell` | .1579 | |
| `omni_ll` | .1568 | |
| `omni_2pmi` (`omni + 2 * (writer - prior)`) | .1498 | worse than `omni_total` alone |
| `writer_pmi` (`writer - prior`) | .1013 | |
| `inv_mean` | .0565 | |

Paired bootstrap contrasts (4,000 resamples, 90% / 95% CI):
- `omni_2q - full_sub`: `-.2118`, 90% CI `[-.2644, -.1576]`, 95% CI `[-.2748, -.1488]`, `P(>= +.03) = .0000` (19 better, 78 worse).
- `omni_2q - stage2_2q`: `-.1871`, 90% CI `[-.2305, -.1450]`, 95% CI `[-.2393, -.1372]`, `P(>= +.03) = .0000` (9 better, 77 worse).
- `omni_total - stage2_plain`: `-.3627`, 90% CI `[-.4176, -.3087]` (11 better, 104 worse).
- `stage2_2q - stage2_plain`: `-.0247`, 90% CI `[-.0571, +.0082]` (29 better, 30 worse).

## Diagnosis: why `stage2_plain` scored .5272 while every spectral reader scored .06-.16

Single-feature within-truth-formula RR@25 on H1 (over `ik14` truths, 137/154 present; total denominator 154):
- `stage2_score`: **.4946**
- `score` (stage 1): .3744
- **`pc_synonyms` alone: .3091** (truth median **6.0**, rival median **0.0**)
- **`pc_sids` alone: .2482** (truth median **7.0**, rival median **0.0**)
- **`in_pubchem` alone: .1900**
- **`pc_n_cids` alone: .1631**
- `fwd_readout`: .1555; `omni_r_cell`: .1528; `omni_total`: .1527; `fwd_ll`: .1524; `joint_max`: .1175; `xe_mean`: .1141; `pc_literature`: .1120 (truth median 0.0, rival 0.0); `anb_wmean`: .0967.

Over the full shortlist (`ik14` truth, denominator 154):
- Unweighted z-sum of **all 5 spectral channels** (`omni_total + fwd_readout + xe_mean + writer_pmi + anb_wmean`, zero provenance): **.2245**.
- Unweighted z-sum of 4 PubChem provenance columns (`pc_synonyms + pc_sids + pc_n_cids + in_pubchem`): **.1478** (within formula `pc_synonyms` alone is **.3091**).
- Combined unweighted `spec_plus_prov`: **.3867** (vs `stage2_score` **.4929**).

## Interpretation and decisions

1. **Bet A falsifier fails cleanly**, and our prediction on H1 (`v7-fix .38`) was far too low (`.5272`, pre-writer inserts; `.5025` with `+2q`).
2. **H1 is NOT a provenance-free benchmark.** Even though CASMI-2022 truths have median `pc_literature = 0` and only 12% COCONUT membership, they are purchasable analytical standards with `pc_synonyms` (median 6 vs 0) and `pc_sids` (median 7 vs 0) that alone score `.309` / `.248` within formula against generated/obscure rivals. Do not use `stage2_score` on H1 as a provenance-free read; use standalone spectral / `noprov` reads on H1 (and `np500` / `clean_z`) instead.
3. **Massive spectral headroom exposed:** on 145 present real Orbitrap truths with ~13 spectra per molecule, **every standalone spectral reader sits at `.06-.16` MRR** and all 5 combined reach only **`.2245`**. Closing the gap to ~1.00 on truly obscure / uncatalogued molecules requires step-change provenance-free spectral readers (`IsoFormer`, `npneg`, in-context analog peak-shift reading, NP-regime forward simulation + simulated-spectrum data engine) and guided C3 search (`writer-lossless` + iterative edit search), not more stack/prior tuning.
4. **Hardware defect confirmed:** `local_e2e.sh` held a 15 GiB VRAM GPU lease for 30 min at **17% GPU busy** (and `24696` cold at **9.4%**), blocking `24750` via protected VRAM drain. Splitting CPU phases out of the GPU lease is now assigned to the `hwopt` line.
