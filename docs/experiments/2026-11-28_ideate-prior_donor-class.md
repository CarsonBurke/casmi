---
date: 2026-11-28
line: ideate-prior
arm: donor-class
status: completed
result: "Copy-closed donor class stable partition loses W1 −.00330 [−.00676,−.00048], NP500 native −.00367 and is flat H1. W1 true-class top-eight oracle +.00495 [.00277,.00758], only +.00126 with donor-class coverage."
topics: catalogue-prior, dev-panels, library-matching
---

## 2026-11-28 · Spectrum-selected classes without a registry label

The [lineage assay](2026-11-28_ideate-prior_occurrence-lineage.md) leaves little matched-source headroom. The [prior2 and historical class fits](2026-11-23_ranker_iterations-after-xgb-parity.md) price selection priors and list-only classes. The [chemistry rules](2026-11-28_ideate-chem_diagnostic-pairs.md) lose coverage when a specific peak must identify a motif. This test uses a distinct signal: the class distribution of spectra retrieved before seeing any candidate, from the [V4 held Writer's copy-closed measured donor ledger](2026-11-28_writer-analog_writer-v5-v4.md). The candidate labels derive only from a shared graph descriptor. Catalogue membership and compound identity play no part in this class label.

On W1, H1 and NP500 native v7-fix freeze the first eight distinct keys, formula positions and incumbent ordering within each class. Require the top two distinct admitted donors with mean archived per-scan similarity at least .35 to agree on their graph class. Skip donors whose metric key is present on the recipient's full incumbent shelf. Collapse the class labels to glycoside, peptide, lipid, flavonoid or phenylpropanoid-like, nitrogen heteroaromatic, steroid, other aromatic, other ring, and other acyclic using the existing cache. Place a matching candidate earlier only in the same formula and where at least two classes are represented. The frozen arm moves the first matching key to the first slot of its formula within the eight positions. Require class evidence to beat the same action using another query's donors. Choose the closest distinct query with the same archived predicted first formula and ion bin, by recorded precursor mass for W1/NP500 and H1. Require the same donor thresholds and transformation on both views for the paired gate. Read the deterministic exact-formula control first. If support is too sparse, read a separate exploratory matched ion/mass control within 2 Da across predicted formulas. Use no raw library acquisition outside the admitted V4 donor roster.

**Prediction before scoring.** Across W1, H1 and NP500, truth-aware class placement within the eight keys may clear .02 on at least one panel, but the frozen class-consensus arm will fail net +.01 on W1 and will be uncertain or negative for held transfer. I put 65% on this joint outcome. The matched real-minus-foreign contrast must be positive with a paired lower interval above zero to advance the class mechanism. A scarcity of exact-formula controls limits adjudication of duplication. To aim above .02, require the W1 oracle after the .20–.27 absence sensitivity to exceed .02, and a measurable large fraction of that opportunity to support the same direction in NP500 or H1. Avoid shipping from a panel where legacy analogs could already encode the same spectrum family signal.

Estimated 15–90 scoped CPU-s, floor ~8 s to bind and project the three shelves and to gather only the first eight exact drawings and admitted donor records. Existing annotated structures reduce RDKit work. Keep .7–1.5 GiB anon, floor .35 GiB, 2.5 GiB cap and two CPUs through cpujob. No H2, new fits or GPU.

### Before the class-wide capacity check

The first promotion acts on one key. A genuine class prior may move every key of that class past outside keys while retaining within-class order. The original coverage oracle therefore bounds only the first-key promotion. Freeze a second arm using a stable partition of all eight formula slots with the preferred class first. Measure the corresponding truth-aware class oracle even when several higher keys already share the truth's class. Keep the same donor predictions, eligibility and controls, and record the first-key result separately. I predict W1 oracle .008–.025 before the absence sensitivity and frozen-class delta below +.005. A class-wide oracle smaller than +.02 after absence bounds prioritizes the untested richer class or graph cues over this taxonomy. Cached repeat expected 6–20 CPU-s, floor near 5 s, with roughly 1.6 GB anon in two CPUs and the same cap.

### 2026-11-28 · Read

All 2,367 archived donor acquisitions match the native owners' scan sets. Recipient blocking uses the incumbent shelf's metric keys and the established held identity guard. Each selected donor also belongs to the signed clean reference bank. W1 has 739 reached top-eight owners with an eligible two-donor consensus under the recorded .35 threshold. H1 has 28 and NP500 160. Correct and foreign consensus are available under exact predicted-formula and ion matching on three W1 owners and zero H1/NP500 owners. Neither exact matched action changes their RR. The weaker ion and 2 Da control covers 499 W1, one H1 and 67 NP500 owners.

| Panel | First-key policy Δ MRR | Class-wide policy Δ MRR [95%] | Class-wide truth class oracle [95%] |
| --- | ---: | ---: | ---: |
| W1 class mix | −.00235 | −.00330 [−.00676, −.00048] | +.00495 [+.00277, +.00758] |
| H1 exact native | .00000 | .00000 | +.00427 [+.00015, +.01192] |
| NP500 native key projection | −.00300 | −.00367 [−.00874, .00000] | +.00308 [.00000, +.00807] |

The W1 class-wide oracle comes from 27 owners. After zeroing .20–.27 absolute C3 weight it gives +.00389–.00417. With available two-donor class coverage it is only +.00126 before shrinkage. The class-wide effective cue preserves relative order within the predicted class and cannot resolve two keys assigned the same class. W1 mass-matched real minus foreign moves +.00082 [−.00095,+.00273], and NP500 −.00050 [−.00500,+.00301]. Most class consensus affects no formula dispute near the top, even with the true class known. The low-gain forecast held, while I overestimated the prevalence of class-discordant rivals. The archived exact-formula placebo is underpowered. This result parks the coarse taxonomy and two-donor rule, leaving finer motifs, novel source-level prior evidence and graph-specific likelihood outside the tested class definition.

Failure locus: inputs. This taxonomy compresses distinct candidate classes into the same broad group at the rank margin. The right-versus-foreign contrasts offer no affirmative evidence that the low-dimensional donor view fixes what remained.

Jobs 29869 and 29870 used 17.17 and 8.03 scoped CPU-s and about 1.66 GB anon. No fits or GPU.

[First-key replay](../../data/tmp/ideate_prior_20261128/donor-class.json) · [Class-wide replay](../../data/tmp/ideate_prior_20261128/donor-class-wide.json)
