---
date: 2026-12-12
line: discovery
arm: observed-cross
status: completed
result: "39867–68 products cross .724350 vs .719207 prospective, .500675 vs .487240 historical. Matched cross−restricted +.021513 [.004161,.038866] historical, retained formula NLL .8281→.2931."
topics: inverse, architecture, eval-protocol, dev-panels, formula-adduct, training-recipe
code: scripts/discovery/observed_event_direct.py, scripts/discovery/observed_cross*.py
scratch: data/tmp/discovery_observed_event_20261212/cross_formula_issue/
---

## 2026-12-12 · Does learning between formulas fix raw discrimination?

Search for cross-formula, observed-acquisition and path-marginal found [39687/88](2026-12-12_discovery_observed-acquisition.md), [39614](2026-12-12_discovery_path-marginal.md), the [cross-formula training protocol](2026-12-12_discovery_cross-formula.md) and earlier [comparative centering](2026-12-02_ortho-v2_treecross-v2-10x-zeroce.md). The same precursor may admit alternative neutral compositions. A reader trained only within the correct formula has no supervision on the score common to all its isomers. In 39687, better within-formula likelihood coincided with worse formula likelihood on historical. Evaluate the new FIT training on the existing raw public joint full and products bases. Primary products cross vs repeat. Secondary full cross vs repeat and cross vs restricted on both policies. Repeat still uses the earlier FIT sampler. Restricted uses identical new support, isolating the change in the training denominator.

Issue raw corrections for restricted, blind, cross, outside, separated, integrated and repeat. Check the paired joint response channels bitwise at issuance. Construct hierarchy on each physical owner after restoring every candidate, using signed base, formula IDs, nominal delta d and activity-marginal increment a. Supply [d,a−d] to the portable conditional pricing operator. Verify ordinary conditional odds, integrated group probabilities and unchanged nominal owner normalization. Keep both unmodified separated and integrated controls. All four raw panels must close and all repeat tensors must match the signed 39322 measurements before grading. Never open protected roles or competition outcomes.

Plan simultaneous family contrasts over both policies with paired and hazard controls, hierarchy vs separated, integrated, cross and repeat, and cross vs every other arm. Include 8,192 draws per development role, historical 845 weighted 85% member and 15% masked, prospective 1,438. Charge all omitted structures zero in RR@25. Decompose NLL into group and within-group terms on retained answers, keeping heavy550, natural products, single/multi acquisition and cross-formula losses separate. Quantify conditional changes on owners where multiple formulas are actually available. Repeated study of these panels constrains inference.

Prediction before issuance. Cross vs repeat .725 vs .719207 prospective and .498 vs .487240 historical. Restricted .718 and .485. Blind .723/.500. Outside .725/.498. Hierarchy .727/.507 with historical formula NLL .51 vs .70 and conditional structure NLL 1.81 vs 1.855. Historical heavy550 .53. The high-resolution FIT selection can favor overly precise precursor offsets, limiting transfer to heavy mixtures.

Use 39666 as the real profile with four identical supports. Priority 2 GPU with gpuscope, 2 CPUs, 4 GiB host, 5 GiB VRAM and 35s. Forecast 15–24 GPU-s and .006 CPU-h, 3.4 GiB RSS / 2.5 anonymous / 2.1 reserved vs 39666's 14.52 CPU-s / 3.27 RSS / 2.29 anonymous / 1.77 reserved. Single physical read and six useful network passes per support with one reused likelihood, about 6s imports and 7s scoring. CPU fixtures 2 CPUs 3 GiB 32s, .002 CPU-h .7 anonymous vs imports 2s .45 GiB. Two grades 2 CPUs 5 GiB 50s each, .006 CPU-h each, 3.2 GiB RSS 1.6 anonymous vs 39687/88 13.43–15.06 CPU-s, 3.04 RSS and 1.42 anonymous. No changes to signed scores, prefilters or production parameters.

### 2026-12-12 · Preflight

39852 five tests passed including sparse group spacing, repeated positions, empty owners, wrong precision and address rejection, conditional odds and owner partition identities, the complete contrast family and an unsupported owner. .55 GiB anonymous. Lock 62 RR contrasts per role, simultaneous over policies. Extend retained NLL component reporting to 24 simultaneous intervals per policy, over eight predefined comparisons and three losses. Use 8,192 family draws on the unweighted retained population. Add a cluster fixture and rerun under the previous CPU fixture budget. Both stored FP32 responses are widened separately before subtracting to reconstruct the integration adjustment.

### 2026-12-12 · Raw outcomes

[39862](../../data/tmp/discovery_observed_event_20261212/cross_formula_issue/issue/receipt.json) 74bbc4e5e32483a196d05f5e141e7ceb2807decf4398b4da8446b1c396ed87cd from 39845 c3980ac332dbd057a8b6e09cf2a4adae3b60419fb7ad9d55ee28149f5ed3ca25. 18.45 CPU-s, 3.12 GiB RSS, 2.16 anonymous, 1.63 reserved GPU. Worker 16s after imports. Shared placements across policies, 88,947 historical and 146,790 prospective, maximum absolute score error 7.63e−6. 39863 all five fixtures passed, .57 GiB anonymous.

[39867 historical](../../data/tmp/discovery_observed_event_20261212/cross_formula_issue/history_grade.json) 09f6e4c0 and [39868 prospective](../../data/tmp/discovery_observed_event_20261212/cross_formula_issue/prospective_grade.json) bbeb46ae. 15.92/14.54 CPU-s, 2.98/2.99 GiB RSS, 1.32/1.40 anonymous. Cache filled 4.75 GiB under the 5 GiB cap. Repeat tensors equal bitwise on all four populations. Existing paired, hazard and repeat grades reproduced. Owner, group and conditional normalizations checked across every position. NLL identities hold within 1e−10 on every retained answer. Retain 17,720,529 bytes including reports.

|RR@25|Repeat|Restricted|Cross|Blind|Outside|Separated|Integrated|Hierarchy|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Prospective full|.715067|.712226|.719433|.718745|.717896|.719689|.718789|.718975|
|Prospective products|.719207|.717743|.724350|.723440|.722929|.723927|.723825|.724454|
|Historical full|.486433|.478543|.500637|.502449|.504064|.500375|.503796|.500999|
|Historical products|.487240|.479162|.500675|.500515|.503098|.501313|.504404|.503021|

Cross vs repeat products +.005143 prospective [−.003194,.013480] and +.013435 historical [−.006121,.032991]. Against restricted the corresponding changes are +.006608 [−.001083,.014298] and +.021513 [.004161,.038866]. Historical full +.022095 [.003221,.040968] vs restricted. Evidence is stronger for the matched training-denominator effect than for the change vs repeat, which also changes inputs and prior supervision. Hierarchy vs cross +.000104 [−.005431,.005639] prospective and +.002346 [−.007767,.012460] historical. Hierarchy vs separated +.000527 [−.002507,.003562] and +.001708 [−.006772,.010187]. Intervals simultaneous over the registered 62 contrasts per role. Every one of 238 masked historical targets still receives zero in this catalogue reader.

### 2026-12-12 · The absolute likelihood effect

Products conditional NLL below, unweighted among 1,233 prospective and 519 historical hits.

|Term|Repeat|Restricted|Cross|Blind|Outside|Separated|Integrated|Hierarchy|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Prospective formula|.1454|.1625|.0698|.0637|.0645|.0900|.0632|.0632|
|Prospective structure|.8161|.8328|.8244|.8218|.8118|.8241|.8187|.8241|
|Historical formula|.6995|.8281|.2931|.3118|.2587|.3099|.2486|.2486|
|Historical structure|1.8548|1.8310|1.7250|1.7719|1.7014|1.7636|1.6458|1.7636|

Cross vs restricted formula loss decreased by .09266 [.00306,.18226] prospective and .53509 [.22172,.84846] historical. Historical conditional isomer NLL also fell by .10602 [.00202,.21001]. These intervals are simultaneous over 24 conditional losses per policy and role. Integrated vs separated historical total change −.17909 [−.35667,−.00151]. The hierarchical readout keeps the less favorable nominal structure term. Fully integrated training merits a matched contrast.

Cross vs restricted made 24 historical first-choice rescues vs nine losses, 16 vs two across formulas. Versus repeat there were 14 vs three across formulas but seven vs eleven within. The 79 heavy historical cases have repeat/cross/hierarchy RR .4898/.5699/.5759 and retained formula NLL 1.8323/.6852/.5650. Corresponding RR on historical C2 natural products .4970/.5099/.5098, low-literature subset .4226/.4154/.4256, Enveda NP examples .6612/.6738/.6834. The large heavy effect did not accompany a general improvement on every natural products stratum. The mechanism unresolved here is whether the new training denominator primarily reduces chemical evidence magnitude or alters which candidates it favors. Test on the same signed prices [without fitting a score](2026-12-12_discovery_observed-cross-scale.md).
