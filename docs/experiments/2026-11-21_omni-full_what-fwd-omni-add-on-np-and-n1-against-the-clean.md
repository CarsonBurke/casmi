---
date: 2026-11-21
line: omni-full
arm: what-fwd-omni-add-on-np-and-n1-against-the-clean
status: legacy
result: pre-registration only: why fwd/omni carry e180 but not NP (sparsity/rivals/domain) and N1 .67 vs clean inverse .51; read in 2026-11-21_omni-full_what-fwd-omni-add-on-np-and-n1-against-the-clean-2.md
topics: omni, shortcut-leakage, inverse
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 26153 at b2b89c7b
---
### 2026-11-21 · omni-full: what fwd/omni add on NP, and N1 against the clean inverse · pre-registration

Regime: strict HELD_EXCLUDE, bench v3 dev, stage 2's shortlist (W1's top 500 of stage 1, every formula), out of fold over the truth-formula folds, unless a read says otherwise. The lead's two follow-ups to the nested bound, CPU only, registered before any of the quantities below is computed.

**Known going in** (roster `read6.log`, nested-bound entry; C2, raw):
- omni's own score, untrained: e180 .744, np .276, pub .286.
- fwd-v2's: e180 .681, np .217.
- N1 (INV + FORM): e180 .597, np .672, pub .444.
- fwd/omni over N1 (N2 - N1): e180 +.233, np +.001.
- NP spectra are sparser: median peaks 142 (solved) and 95 (failed), against e180's 232.
- The inverse reads NP *better* than e180, while omni reads it far worse. So the question is less why fwd/omni add nothing over the inverse on NP, and more why omni alone collapses there (.744 → .276).

**Code change.** guided generation's five features (`guided`, `guided_kind`, `guided_sim`, `guided_routes`, `log_guided_seed_literature`) leave INV for a family of their own, GUID. Every arm that read INV now reads INV + GUID; their stored feature lists are reproduced exactly (S2, S2o, N1, N2, A3 checked). New arms:
- N1-g = INV + FORM.
- N2-g = INV + FWD + FWDR + OMNI + FORM.

**(1) Why fwd/omni carry e180 but not NP.** Population: C1/C2 queries with the truth on the shortlist. Score: omni_total untrained, unless named. Three candidate causes:
- Sparsity.
  - Omni's RR by the query's median peaks per spectrum (raw store, as in the anatomy), per pool.
  - e180 reweighted to NP's and to pub's peak distribution (quartile bins of the pooled peaks).
  - Prediction: within NP, the top peak bin beats the bottom by at least +.10. Reweighting closes under a quarter of the NP-e180 gap: e180 at NP's peaks stays at or above .62.
- Rivals.
  - Omni's top-scored non-truth row on its failed C2 queries: catalogued NP or not (COCONUT or LOTUS), Morgan r2/2048 Tanimoto to the truth, same formula or not.
  - Prediction: catalogued NP in at least 70% on NP, against at most 50% on e180. Median Tanimoto within .05 across pools: omni loses to rivals it should separate, not to near-isomers.
- Chemistry and acquisition (the forward models' training domain).
  - Omni's RR by the query's best-analogue similarity (`ana_s1`, terciles), per pool.
  - e180 reweighted to NP's ana_s1 distribution, then jointly with peaks.
  - Prediction: within NP, the top tercile beats the bottom by at least +.10. e180 jointly reweighted to NP's peaks and ana_s1 stays at least .30 above NP.
- Reading rule:
  - If peak reweighting closes half of the gap or more, the cause is sparsity.
  - If NP's rivals are closer by .10 Tanimoto or more, the cause is the rivals.
  - If neither, and the joint reweighting leaves at least .30, the cause is the forward models' domain: NP chemistry and public acquisition are outside what omni and fwd-v2 learned. My lean is the last.
- fwd/omni's contribution split: N2 - N1 and N2-g - N1-g (raw and + 2q), per pool C2, by peak tercile and by whether N1's top rival is catalogued NP. Prediction: no NP bin above +.05; every e180 bin positive.

**(2) N1's .67 against the clean inverse's .51** (np C2; np C1, pub C2 and e180 C2 alongside):
- a. The inverse channels untrained (inv_max, xe_max, joint_max) over W1's whole served pool (`eval_v2g/scores/inv_v3_frag.parquet`, 41.5M rows, about 15k per query). RR = 1 / (1 + distinct ik14 scored above the truth's best row).
  - Prediction: the best channel at .40-.55 on np C2. I expect it to reproduce the lead's .51; the lead's exact definition is asked alongside.
- b. The same channels over the shortlist only. Shortlist effect = b - a; prediction +.05 to +.15.
- c. N1-g, trained. Readout effect = N1-g - the best channel in b; prediction +.00 to +.08.
- d. N1. Guided effect = N1 - N1-g; prediction +.03 to +.12 on np C2, at most +.03 on e180 C2.
- Leak status of GUID.
  - Guided references are the query's own stage-1 out-of-fold top candidates, not the truth, and C3 drops truth-only seeds. So GUID is not a structure leak by construction.
  - Stage 1 reads the prior, though, so GUID is a back door for the prior.
  - Measured: the rate at which the truth is a guided product against its rivals' rate, per pool × class. Prediction: at least 2× on np/pub C1/C2.
- If N1-g reads np C2 at .60 or below, every INV-built number on np carries the guided prior route, and the INV arms need -g twins in the leakage bound.

**Price.** CPU only:
- Two arm fits, about 1,000 CPU-s and 4 GB each.
- One script: the full-pool inverse scan streamed (41.5M rows, about 1.3 GB on disk), peaks from the spectrum store, fingerprints for about 3k rival pairs.

