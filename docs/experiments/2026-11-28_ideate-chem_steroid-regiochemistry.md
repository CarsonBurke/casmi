---
date: 2026-11-28
line: ideate-chem
arm: steroid-regiochemistry
status: completed
result: "Verified C24 bile-acid site map on cholic, deoxycholic and chenodeoxycholic standards. Candidate scaffold occurs on two NP500 physical pairs and one NP500 native loss, none with a discordant rule or qualified negative scan. W1/H1 have no scaffold-qualified pairs. Observed coverage and W1 weighted promotion oracle both zero."
topics: forward-model, np-chemistry, c3-absent-truth, eval-protocol
---

## 2026-11-28: steroid-regiochemistry (ideate-chem)

### Predictions before reading steroid evidence

The original water rule read a cyclic alcohol. It did not localize a
terpenoid ring function. Four narrower mechanisms can be tested:

1. Negative 12-hydroxy C24 bile acids can bind the carboxylate side
   chain and lose CO2 or an exact CH2O2 net composition. A joint
   ladder (CO2 with CH2O2 or CH2O2 plus water) can support 12-OH
   beyond water alone. Test this first.
2. The cholic 3,7,12-OH topology can yield two or more ring
   cleavage ions at the assigned C19H29O2−, C16H27O2− and
   C14H21O− compositions. These place parts of the fused core,
   assuming the appropriate stereochemistry. The metric key and
   available graph omit that stereochemistry, which weakens a
   correct topological assignment. Measure this alongside #1.
3. High-threshold unspecific water reactivity can mimic the
   site rule. Count the same precursor's double water loss as
   a weaker candidate-direction placebo for 6-hydroxylation,
   without grouping epimers as competing exact keys.
4. If a motif fires, a neutral ester or polyol can still share
   a nominal CO2 or CH2O2 loss. Exact negative ion mode,
   candidate carboxyl, mapped ring and two complementary
   fragments are needed before proposing an exact local edit.

First map the neutral saturated 6/6/6/5 fused carbon skeleton,
two angular methyl groups and C24 carboxylate chain from the
cached draw graph. Require C12 site parity on cholic and
deoxycholic acids and absence of C12 OH on chenodeoxycholic acid.
Use only CHO C24 formula pairs. Sites are assigned by connectivity.
Do not train or use identifying source metadata. On the fixed
W1/H1/NP500 pair rosters and matched foreign acquisitions,
test exact graph profile and observed right-minus-wrong support
as in the previous assays. Add the normal signed NP500 swap.
Read the exact Forward-v4-plus-prior intersections and native-loss
coverage. Abstain when no set is observed. Split site-versus-site
from matched formula pairs in which one graph lacks the scaffold.
Predict fewer than five W1 loss pairs qualify for a 12-OH
site contrast and <+.01 perfect W1 weighted promotion.
Expect a positive direction where two correctly acquired negative
mode ring cleavage ions exist. A structural oracle below .02 or
an indistinguishable matched wrong signal kills the plate rule for
the hidden-board decision.

The 12-OH mechanism and ring ions derive from standards and
isotope tracing. The prior broad water and added neutral-loss
studies did not gate on position and C24 carboxyl connectivity.
[12-hydroxy mechanism](https://doi.org/10.1021/acs.analchem.6b00573) ·
[Negative ring fragments](https://doi.org/10.1038/s41598-022-06692-9) ·
[Generic water control](2026-11-28_ideate-chem_diagnostic-pairs.md)

Forecast 3–20 CPU-s, .2–.7 GiB peak anon. Floor one controlled
scan projection and cached graph lookup for the requested C24
formulas (about 2 CPU-s). Zero fits and GPU. Keep H2 sealed.

### Ring-ion assignment correction

The 2022 paper prints C14H21O− alongside m/z 195.17, but the
stated composition gives m/z 205.159789. Exclude this ambiguous
third channel. Require both composition-consistent ions at
289.217304 and 251.201654. Keep the steroid, OH position and
acquisition gates. The first pass found zero eligible negative
acquisitions, so this correction cannot change its outcome.

### Outcome

The atom map reproduces C3/C7/C12 hydroxylation of cholic acid,
C3/C12 of deoxycholic acid and C3/C7 of chenodeoxycholic acid
from cached connectivity. The cut proxy uses the two
composition-consistent cholic ring ions. The graph test holds
C24, a saturated four-ring steroid core, a side-chain acid
and the angular methyl positions fixed. Individual ring
stereochemistry, conjugated acids and other terpene families
fall outside this graph grammar.
[Cholic connectivity](https://pubchem.ncbi.nlm.nih.gov/compound/221493) ·
[Deoxycholic connectivity](https://pubchem.ncbi.nlm.nih.gov/compound/222528) ·
[Chenodeoxycholic connectivity](https://pubchem.ncbi.nlm.nih.gov/compound/10133)

Two physical NP500 pairs and one native NP500 loss have at
least one graph in this family. One physical pair has two
supported graphs. All three pairs have identical hypotheses
for the registered site-specific targets and no qualified
negative scans. NP500 supplies signed wrong spectra for all
three, and one pair has a matched foreign bag. There are no
W1 or H1 scaffold-qualified pairs. Every rule abstains.
No exact Forward-v4 or prior contrast can be attributed to
this rule. The observed W1 oracle is zero. The two coverage
predictions hit, including the stronger no-eligible-pair case.
The directed ring effect is unresolved because the measured
condition is absent.

A blind reach rule could recognize C12 hydroxylation only
conditional on supplying the correct saturated core, side
chain and compatible negative acquisition. Nothing in this
read shows that set is board-relevant. The rule's +.02
probability is below 1%. It has no case to advance as a
catalogue edit on the observed shelves.

The corrected MLQ 29894 took .88 scoped CPU-s and .191 GB
peak anon. The first equivalent-coverage read took .85
CPU-s. No fit or GPU. [Reducer](../../data/tmp/ideate_chem_20261128/steroid.py) ·
[Site parity and coverage](../../data/tmp/ideate_chem_20261128/steroid.log)

Failure locus: data. No discordant C24 steroid pair has
an eligible negative acquisition. The assay cannot test
the primary paper's mechanistic differences.
