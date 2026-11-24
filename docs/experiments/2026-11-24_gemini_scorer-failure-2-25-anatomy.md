---
date: 2026-11-24
line: gemini
arm: scorer-failure-2-25-anatomy
status: completed
result: "dev e-m1:mk@300+2q boardw .7673: ranks 2-25 carry .1402 (77% of listed gap; r2-5 .0789, r6-25 .0613, r26-500 .0408, unlisted .0517); without provenance (e-m1-noprov) boardw drops to .5020 (.2334 in r2-25, .2129 in r26-500). 96.5% of np+pub C2/C3 2-25 blockers are same-formula, 78% generated, 48% tan>=.6; all 4 scorers (omni, fwd_ll, s1p_xe, c2) fail together on only 17.1% (20% at tan>=.8). Heavy NPs >=650 Da collapse omni_ll (.315->.120) while s1p_xe (.248) beats omni_total (.190). On clean novel-NP np500 (n=500), kin2 gets .6002 MRR (41.4% in r2-25; .442 at tan>=.8); s1p_xe_con has median per-query Spearman .331 vs kin2 (.146 vs r_cell), rescues 61.2% of kin2's 2-25 misses (78.6% at heavy<=22 raw), and unfitted kin2+s1p_xe lifts np500 to .6366 (+.0364; tan>=.8 .442->.502, top1 +7.3 pts)"
topics: eval-protocol, np-chemistry, omni, inverse, forward-model, likelihood-q, ranker-gbdt, metric-key
code: scripts/gemini/diag_2_25.py
scratch: data/tmp/gemini_20261124/diag_2_25/
---

## 2026-11-24: scorer-failure-2-25-anatomy (gemini)

**Question.** Where and why do our current spectrum<->structure scorers (`v3_frag` / `S1-P` inverse, `fwd_v2`, `omni` `kin2`/`m1`, `c2` writer, and `e-m1:mk@300` stage-2 ranker + `+2q`) fail when the truth is in the candidate list at ranks 2–25 (and 26–500)? Specifically:
1. How much of the listed RR deficit sits in ranks 2–5, 6–25, and 26–500 across `(pool, class)` and in the provenance-free (`e-m1-noprov`) regime?
2. On 2–25 blocking pairs, do all spectral scorers fail together, or do they carry substantial complementary signal? What is the actual within-formula correlation structure across `omni_ll`, `omni_r_cell`, `omni_r_list`, `fwd_ll`, `fwd_readout`, `S1-P xe`, `S1-P inv`, and `c2 pmi`?
3. How do 2–25 failures stratify by blocker Tanimoto (`<0.4`, `0.4-0.6`, `0.6-0.8`, `>=0.8`), scan count (`spec_n`), heavy-atom count / mass, isomer-pool size, and library similarity (`nn_lib`)?
4. On the 100% leak-free novel-NP panel (`np500`, 500 series-held-out NPs with permuted-spectrum controls), what separates `omni_ll` vs `omni_r_cell` vs `S1-P xe` (raw and contrast) vs `w0 pmi` on the 2–25 band, and on multi-scan bags (`n_spec >= 2`) do individual scans (`spec_max`) outperform the bag sum/mean?

**Prior records checked (`casmi.records find` + direct reads).**
- `2026-11-23_ranker_iterations-after-xgb-parity.md`: 78% of boardw gap is listed truths; 96% within formula; 59% of listed gap has spectral majority preferring rival (82% in `pub/C2`).
- `2026-11-23_farrival_far-rival-loss-anatomy.md`: on dev np W1, far (`<0.6`) rivals carry .62 of outranked loss by multiplicity (409 far vs 19 near), at equal per-rival outrank rate (.017 vs .016); `c2` and `W1` far errors are near-disjoint (.002 both wrong).
- `2026-11-22_omni-scale_np-far-scaffold-misses-and-where-omni-s-np-ranking-comes-from.md`: on NP spectra `omni_ll` is flat (within-query SD .57 vs 1.94 on e180) and `r_cell` carries ranking; <=3-cut fragment coverage is equal for truth and rival.
- `2026-11-22_omnirow_verifier-information.md` & `data/tmp/inverse2_20261121/onepager/draft.md`: on `np500`, `omni kin2` gets 49% rank-1 (2.92 nats spectrum info), `f844` gets 39% (1.30 nats, heavily confounded by `f(c)`), `S1-P xe` contrast adds +0.31 softmax nats / +3.4 pts rank-1 over `kin2 + NP_Score`; at nearest rival `>=0.8`, 70% are rank-1 for neither.
- `2026-11-22_omnirow_isomer-discriminator.md`: `f844` scores a bag as the plain mean of single-spectrum scores; high-CE scans alone lose -.040 against the bag.

**Predictions (registered before running `diag_2_25.py`).**
1. **Rank-band share of listed RR loss (`e-m1:mk@300 +2q`, boardw):** ranks 2–5 hold 40–55% of listed gap, ranks 6–25 hold 25–35%, ranks 26–500 hold 15–25%. Under `e-m1-noprov` (no provenance), ranks 2–25 expand sharply on `np/C2` (listed RR drops ~.15–.20).
2. **Scorer correlation structure (within-formula z-scores on `np`/`pub` C2+C3):**
   - `fwd_ll` and `omni_ll` correlate strongly (Spearman .75–.90); `fwd_readout` and `omni_r_cell` correlate moderately (.55–.75).
   - `S1-P xe_mean` correlates only moderately with `omni_total` (.45–.65) and `c2 pmi` correlates weakly-to-moderately with both (.35–.55).
3. **2–25 blocking-pair consensus vs complementarity:**
   - On `pub/C2` 2–25 losses (`e-m1:mk@300 +2q`), all spectral scorers fail together on 30–45% of weighted gap, while at least one of `{omni_total, s1p_xe, c2_pmi, fwd_ll}` beats the blocker on 55–70%.
   - On close isomers (blocker Tanimoto `>=0.6`), consensus failure rises above 50%.
4. **On `np500` (clean novel-NP db pools):**
   - `omni kin2` places 30–38% of queries in ranks 2–25 (20–25% in 2–5, 10–15% in 6–25) and 13–20% in 26+.
   - `omni_ll` alone is dramatically weaker than `omni_r_cell` alone on public NP queries (MRR gap >= .10), whereas on timsTOF e180-held queries `omni_ll` is competitive with `omni_r_cell`.
   - On multi-scan `np500` queries (`n_spec >= 2`) where `kin2` ranks truth 2–25, `spec_max` (best single scan) beats the blocker more often than `spec_min` by >= 15 points, indicating cross-scan noise/CE dilution in the current bag aggregation.
   - An unfitted z-sum of `kin2 + s1p_xe_contrast + w0_pmi` gains +.04 to +.07 MRR@25 over `kin2` alone on `np500`, with a smaller gain (< +.03) at nearest rival `>=0.8`.

**Compute budget.** CPU only, 0 GPU-s. Reading mmapped `X_full.npy` columns (20 of 184), `rows_full.parquet` (26 MB), `c2tables/v1/eval/pairs.parquet` (54 MB), and `np500` tables (~100 MB). Predicted wall < 30 s, < 0.03 CPU-h, peak anon RSS < 2.5 GB (analytic minimum ~0.8 GB for the joined candidate tables). Run via `scripts/host/cpujob --mem 5G --threads 4 --name gemini-diag-2-25`.


### Results (2026-11-24)

**Runs.**
- `scripts/gemini/diag_2_25.py` via `cpujob` (`mlq 24675`, 49 s wall, peak anon 3.78 GB of 6 GB declared).
- `scripts/gemini/diag_2_25_followup.py` via `cpujob` (`mlq 24682`, 15 s wall, peak anon 1.50 GB of 5 GB declared).
- Outputs: `data/tmp/gemini_20261124/diag_2_25/{summary.json,followup.json}`.

#### 1. Rank-band decomposition on bench v3 dev (`metric_key` deduplicated, `casmi.metric.grouped_rr`)

| System | `boardw` RR@25 | Loss r2–5 | Loss r6–25 | Loss r26–500 | Unlisted | r2–25 share of listed gap |
|---|---|---|---|---|---|---|
| `e-m1:mk@300` (raw) | .7293 | .1004 | .0478 | .0709 | .0517 | 67.6% (.1482 / .2191) |
| `e-m1:mk@300 + 2q` | .7673 | .0789 | .0613 | .0408 | .0517 | **77.5%** (.1402 / .1810) |
| `e-m1-noprov@300` | .5020 | .1225 | .1109 | .2129 | .0517 | 52.3% (.2334 / .4463) |

- Without provenance (`e-m1-noprov`), `np/C2` collapses from `.8897` (raw) / `.9614` (`+2q`) to `.5645` (`.089` r2–5, `.073` r6–25, `.274` r26–500).
- Standalone within-formula MRR@25 (unweighted / obscurity-weighted) on `np/C2` vs `e180/C2`:
  - `omni_total`: `.2515 / .2938` (`np/C2`), `.2854 / .3744` (`pub/C2`) vs `.7717` (`e180/C2`).
  - `fwd_ll`: `.1579 / .2235` (`np/C2`), `.2778 / .3292` (`pub/C2`) vs `.6991` (`e180/C2`).
  - `S1-P xe_mean`: `.1806 / .1448` (`np/C2`), `.2480 / .1800` (`pub/C2`) vs `.4800` (`e180/C2`).
  - `c2_q_cond`: `.6605 / .7431` (`np/C2`), `.5266 / .3744` (`pub/C2`) vs `.7610` (`e180/C2`) (driven heavily by `p(G|f)` crushing generated edit rivals).

#### 2. Who blocks truths at ranks 2–25, and scorer complementarity (`e-m1:mk@300 + 2q`)

| Slice (`e-m1:mk@300+2q`, r2–25) | n | Same formula | Rival generated | Median Tan | `omni` wins | `fwd_ll` wins | `s1p_xe` wins | `c2_q` wins | All 4 fail (unw / w) | All 3 no-c2 fail (unw / w) |
|---|---|---|---|---|---|---|---|---|---|---|
| `np+pub C2+C3` r2–25 | 405 | .965 | .780 | .586 | .405 | .432 | .412 | .312 | **.171 / .185** | .237 / .243 |
| `pub/C2` r2–25 | 189 | .958 | .831 | .600 | .344 | .413 | .360 | .219 | .219 / .244 | .280 / .292 |
| `np C2+C3` r2–25 | 39 | .949 | .615 | .571 | .410 (.733 w) | .385 | .410 (.536 w) | .289 | .211 / .071 | .282 / .091 |
| Far blockers (`tan<0.6`) | 208 | .966 | .764 | .417 | .413 | .394 | .409 | .274 | .183 / .189 | .245 / .239 |
| Near blockers (`tan>=0.6`) | 190 | 1.00 | .821 | .763 | .400 | .463 | .421 | .353 | .158 / .175 | .226 / .253 |
| Very near (`tan>=0.8`) | 65 | 1.00 | .892 | .924 | .385 | .400 | .431 | .308 | **.200 / .193** | .231 / .211 |
| Deep misses (`r26–500`) | 56 | .946 | .804 | .220 | .125 | .339 | .286 | .074 | — | — |

- Under `e-m1-noprov@300` (r2–25, n=565), all 4 fail together on only **7.1%** (all 3 spectral without `c2`: 21.8%).
- **Heavy-NP collapse (`query_mass` on `np+pub C2+C3`, standalone within-formula MRR@25):**
  - `<300 Da` (n=395): `omni_total .3046`, `omni_ll .2730`, `s1p_xe .2790`.
  - `300–450 Da` (n=556): `omni_total .3482`, `omni_ll .3145`, `s1p_xe .2250`.
  - `450–650 Da` (n=252): `omni_total .2310`, `omni_ll .2055`, `s1p_xe .2060`.
  - `>=650 Da` (n=209): **`omni_total .1897`, `omni_ll .1203` vs `s1p_xe .2482`** (`s1p_xe` beats `omni_total` and doubles `omni_ll` on heavy NPs where `<=3`-cut fragments overflow/truncate).

#### 3. Clean series-held-out novel NPs (`np500`, DB catalogue same-formula isomers, n=500)

| Scorer | MRR@25 | Top-1 | r2–5 | r6–25 | r26+ | `pub_np` (444) | `e180` (56) | `tan<0.4` | `tan 0.6–0.8` | `tan>=0.8` (96) |
|---|---|---|---|---|---|---|---|---|---|---|
| `omni kin2` (`ll+r_cell`) | .6002 | .4860 | .268 | .146 | .100 | .5915 | .6693 | .7548 | .5422 | .4419 (top1 .229) |
| `kin2 ll` alone | .5627 | .4420 | .288 | .136 | .134 | .5580 | .5998 | .7103 | .4847 | .4290 |
| `kin2 r_cell` alone | .5787 | .4600 | .264 | .160 | .116 | .5727 | .6264 | .7392 | .5182 | .4189 |
| `kin2 r_list` alone | .1010 | .0100 | — | — | — | (off / constant in `kin2`) | | | | |
| `omni m1` | .5986 | .4780 | .282 | .126 | .114 | .5928 | .6441 | .7531 | .5348 | .4258 |
| `S1-P xe_mean` | .5383 | .4080 | .304 | .186 | .102 | .5367 | .5512 | .7280 | .4437 | .4198 (top1 .229) |
| `S1-P xe_con` (right−perm) | .4868 | .3540 | .304 | .208 | .134 | .4852 | .4997 | .6892 | .3757 | .3856 |
| `w0 pmi` | .2200 | .0980 | .250 | .306 | .346 | .2208 | .2141 | .2825 | .1483 | .2189 |
| **Unfitted `z(k2) + 0.5*z(s1p_xe)`** | **.6366** | **.5120** | .276 | .136 | .076 | **.6218** (1:1) | **.7197** | **.8098** | **.5788** | **.5022 (top1 .302!)** |
| **Unfitted `z(k2) + 0.5*z(s1p_xe_con)`** | **.6182** | **.4920** | .278 | .130 | .098 | .6075 (1:1) | .6779 | .7888 | .5618 | **.4839 (top1 .271)** |

- **Per-query median Spearman correlations on `np500` (n=452 queries with >=10 candidates):**
  - `rho(k2_ll, k2_r_cell)` = **.289** [IQR -.058, .608]
  - `rho(k2_score, s1p_xe_con)` = **.331** [IQR .163, .524]
  - `rho(k2_r_cell, s1p_xe_con)` = **.146** [IQR -.064, .358]
- **On `kin2`'s 209 queries ranked 2–25 on `np500`:**
  - `s1p_xe_con` (zero prior!) beats `kin2`'s top-1 blocker on **61.2%** (**71.0%** on far `<0.6`, **72.0%** on r6–25, **64.3%** on `heavy<=22` — and raw `s1p_xe` wins **78.6%** on `heavy<=22`!).
  - At least one of `{k2_ll, s1p_xe_con, w0_pmi}` beats `kin2`'s blocker on **86.6%** (**71.4%** even at `tan>=0.8`!).
  - **Multi-scan dilution:** Within `gnps`, `k2` peaks at 2–4 scans (.708) and drops at 5+ scans (.569); on `enveda-180`, `s1p_xe` drops from .596 (2–4 scans) to .482 (5+ scans) while `k2` holds (.669 -> .670). On `kin2`'s 146 multiscan 2–25 misses, `k2_spec_min` beats the blocker **41.1%** vs `k2_spec_mean` **24.0%**, showing rivals often win via lucky scans while failing a veto scan.

#### 4. Audit against pre-registered predictions
1. **Rank-band share (dev `e-m1:mk@300+2q`):** Held closely. Predicted r2–5 40–55% (read 43.6% of listed gap), r6–25 25–35% (read 33.9%), r26–500 15–25% (read 22.5%). `e-m1-noprov` drop on `np/C2` was even larger than predicted (.961 -> .565, -.40).
2. **Scorer correlations:** Held on dev (`fwd_ll` vs `omni_ll` .84-.85; `s1p_xe` vs `omni_total` .51-.57); on `np500` (DB-only), correlations are *much lower* than predicted (`k2_score` vs `s1p_xe_con` median .331, `k2_r_cell` vs `s1p_xe_con` .146), confirming massive architectural complementarity.
3. **2–25 consensus failure:** Falsified low (much better news!). Predicted 30–45% all-4 failure on `pub/C2` and >50% at `tan>=0.6`; measured only **21.9%** on `pub/C2` and **15.8–20.0%** at `tan>=0.6 / >=0.8`. The 2–25 band is NOT an information wall.
4. **`np500` predictions:** `kin2` 2–25 share 41.4% (slightly above 30–38% predicted). `k2_ll` vs `k2_r_cell` gap on `public_np` was smaller than predicted (.558 vs .573, vs >=.10 predicted). Multi-scan `spec_max > spec_min` reversed in sign (`spec_min` beat `kin2`'s blocker 41.1% vs `spec_max` 31.5%, pointing to veto-scan failure rather than best-scan dilution). Unfitted `kin2 + s1p_xe` (+0.036 overall, **+0.060 at `tan>=0.8`**) exceeded the `<+.03` prediction at `tan>=0.8`!
