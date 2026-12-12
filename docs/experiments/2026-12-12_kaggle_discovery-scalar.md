---
date: 2026-12-12
line: kaggle
arm: discovery-scalar
status: completed
result: "59755626 COMPLETE .335 public vs .515 forecast [.418,.612], −.194 vs v13 .529. No generator or reference."
topics: kaggle-serving, release, inverse, dev-panels
code: scripts/discovery/observed_product_stage.py, scripts/discovery/conditional_innovation_fit.py
scratch: data/tmp/discovery_observed_product_20261212/
---

## 2026-12-12 · First calibrated complete transfer

Search on discovery-scalar found no entry. Relevant [candidate](2026-12-12_kaggle_discovery-balanced.md), [40482/83](2026-12-12_discovery_deployment-regate-reader.md), [40503/04](2026-12-12_discovery_prospective-regate.md) and [40515/16](2026-12-12_discovery_observed-conditional-innovation.md). Purpose is to get one actual blind observation for the new physical family with restored precursor competition, the 40125 balanced inverse weights, composition increment D and the stronger calibrated like chemistry in 40469. Use the same sensor at both ends, calibrated once after restoring all offers. Weighted native U from the early model, multiplied by .44367075 in isomer contrasts. Preserve each composition's total evidence computed with .61246368 U. No postfit use of evaluation labels. One fitted physical reader. Contamination risk on exposed diagnostics from supplemental training. No generator or exact reference augmentation in this entry, which limits recovery when the structure is missing. Consider a writer-enabled entry separately.

Subjective forecast **.515 public** with approximate 80% range .418–.612. Increment +.019 vs the .496 balanced like estimate. About .012 from the attenuated retrieval and .007 from training and optimization. The two tims comparisons with earlier fixed attenuation are near zero but the 40469 trained vs angular sign is positive in both. This forecast assumes .628 conditional score on represented structures with .18 unrepresented at zero. Other possibilities .565 at .10 missing or .440 at .30. No access to the mixture. Visible 400 used solely to verify computation. Weaker 39151 and 39845 entries remain registered before their results but do not warrant consuming two additional daily slots given the evidence above. Best actual public remains .529. This entry would be informative even if weaker.

[Private preparation](2026-12-12_kaggle_discovery-path.md) without competition content and [balanced inverse](2026-12-12_kaggle_discovery-balanced.md) unchanged. Private 40469 reader archived in a new source and separate kernel. Require visible exact parity including T4 sensitivity, kernel metadata review and hosted output shape before competition entry. Expected local CPU verification .006 CPU-h vs .002 independent checks, 2.7 vs 1.8GiB RSS. New host upload <6MB 0 GPU .001 CPU-h ≤.1GiB. Hosted competition scoring 240–540 GPU-s for 400 as in 40378 model inventory, vs compute floor 94s on T4, host 3–7GiB device 2–5GiB. No access to hidden assignment count.

### 2026-12-12 · Calibrated input check before first hosted inference

[40569/70](2026-12-12_discovery_regate-innovation.md) exact composed deployment diagnostic .573834/.762887, incremental .01363/.00747 over 40205 like with native within-half. Paired intervals [.00210,.02711] / [.00107,.01412] and simultaneous [−.00857,.03583] / [−.00360,.01854]. The physically observed tims subsets .4183 and .8396 moved up slightly, 99 and 38 NP subsets slightly down. Forecast unchanged. Current entry an offline diagnostic using supplemental data, with an actual competition submission intended.

[40579/88/95/40600](2026-12-12_discovery_observed-scalar.md) release 5185362cc5615f459dbaf05c10e921d1d27dd44a591d2e0ab5f52440b025daf3, visible 1b0bf635b692f53b891578da06c71fce653197039caea20a068bd246920f5f4e. 51,200/51,200 scores, 10,000/10,000 strings, zero fallbacks. CSV SHA 28fd7173936fc5da6d6764fe3747b5c9b216b1051f794a58f57e3427e16a1686. Turing emulation .01533 maximum, no position changes. Reader.tar 56b56cc2f3c9ff5c798d269b08aee0c04e75de70a423872db4e70591614c89f6 and manifest ce21f77e5551147e1b5a3bf4ec80eb17e94dbfc4f8209e73aa8f4154b871d663. Uploaded as private marvintmb/casmi-discovery-overlap. Kaggle ready, seven payloads verified by size. Offline CPU [physical v1](https://www.kaggle.com/code/marvintmb/casmi-discovery-physical) completed in 418.27s, 12 exact sizes totaling 4,044,298,022. Verified hosted log 74b0eb2362b566775f79f968d2605d95d4d72cf323bb1676b8abb96c63e53825. Notebook file list sizes appear to be metadata, so check file sizes from the signed preparation program and again from the serving process. Source 4f5b0dbbc2ae0d213b635a2b9551337058948a260d3a944de9f8db80d02dec56, metadata 085fa508cdceb21073fabebf9db063e108d49911f8747d4cc2dc3a58f898c583.

### 2026-12-12 · Hosted raw inference v1

[Kaggle presence preparation](https://www.kaggle.com/code/marvintmb/casmi-discovery-presence) v1 finished with 18,186,593,327 bytes across three signed products, against all three expected sizes in presence.json. CPU 1,667.64s. Log 3e606f5d2af78d2dc6eea312cbcf2d5d5e48ae46363b3e983138e32f7d7c2fb4. Rechecked inference source and metadata pins above, private and internet-disabled, competition plus two preparation outputs and three private assets. Pushed [discovery-scalar v1](https://www.kaggle.com/code/marvintmb/casmi-discovery-scalar) at 12:20:38 UTC, T4. Forecast unchanged pending outputs. No use of known visible 400 as a population sample.

### 2026-12-12 · Hosted parity and submission

Downloaded the exact [v1 program and hosted outputs](../../data/tmp/discovery_scalar_check_20261212/) from the completed Kaggle T4 run. Private offline image sha256 37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461. Source and submission CSV match both SHA-256 pins above. The log 69051bad96d54f46850f02c6836e80872a8f707871001a130367056dd85d419a reports 28,115,968 physical rows, 556 profiles, zero fallback positions and 354.59s to the inference report. Verified 400 distinct IDs and 25 nonempty distinct strings each. Submitted v1 at 13:24 UTC, ID 59755626, original forecast unchanged. Three submissions remaining per CLI.

### 2026-12-12 · Blind observation

Kaggle submissions CLI at 13:59 UTC, ID 59755626 COMPLETE, **.335**. Public .180 below forecast. If the assumed .18 absent fraction were right, represented credit would be .409. If .628 conditional credit were right, absence would have to be .467. Neither is identified. The .194 deficit against v13 is similar to the .207 difference on exposed weighted history, where the v13 ranker had access to outcome labels. This observation does not identify a deployment failure or establish transfer of that panel. Keep the writer forecast as registered, pause additional entries to audit transfer and prioritize v13-relative changes.
