---
date: 2026-11-28
line: ideate-chem
arm: iminium-partition
status: completed
result: "Iminium joint route has zero native loss rescues and +.00395 W1 coverage oracle. Single-ion W1 physical matched Δ .000 [−.133,+.133] on 30 discordant pairs; NP500 signed .038 [−.059,+.137] on 52. Clean z_np V5 K48 misses: 7/193 valid paired geometry, 1/193 observed single iminium, 0/193 observed paired route."
topics: forward-model, np-chemistry, c3-absent-truth, eval-protocol
---

## 2026-11-28: iminium-partition (ideate-chem)

### Predictions before examining iminium scores

The glyco/ring specialist lost on coverage. Four hypotheses worth
distinguishing:

1. **Position of the charge anchor.** An amine can turn a single
   C-alpha–C-beta cut into an exact iminium ion. Separate events
   can leave positive charge on a resonance-stabilized C-beta
   counterpart. The pair points to one bond even if each mass alone
   is frequent. Test this first because the W1 absent proxy is
   nitrogen-ring rich and an independent exact graph prediction
   costs one bridge projection. Predict that truth-direction exceeds
   its matched wrong-spectrum control, with more one-ion than
   two-ion votes. Predict that the verified joint evidence has at
   most +.01 W1 weighted promotion headroom.
2. **Persistent precursors.** A permanent cation ought to retain its
   charged fragment through conditions where a proton is mobile.
   Compare indistinguishable precursor/adduct records only if their
   charge assignment is certified. The rare subset is unlikely to
   carry a standalone +.02.
3. **Within-scan charge competition.** The less abundant member of a
   candidate's complementary pair can help when a standalone beam
   of iminium ions is generic. Use the same atom partition and
   same ion-ratio window on both structures. Treat an adverse
   Forward-v4-plus-synonym comparator as especially informative.
4. **Generate from charge-partition formulas.** For an absent
   candidate, a directly observed exact iminium and its paired
   counterpart can constrain two linked pieces without choosing a
   full catalogue seed. Oracle probe the clean z_np truth only to
   estimate necessary observable coverage on V5 misses. Predict
   fewer than 8% of that population has a directly observed
   benzylic/allylic counterpart plus exact iminium at 2.5% of base
   intensity on a protonated high-resolution scan.

Freeze the relative intensity cutoff at 2.5% on both ions, windows
of 8 ppm with 1 mDa floor and 4 mDa ceiling, and two competing
exact candidate keys. Accept a closed-shell iminium under
single-bond alpha cleavage only when the starting amine is neutral
and nonaromatic, each of its neighbors is singly bonded carbon,
and it is not conjugated to carbonyl. Require an independently
stabilized partner for the two-ion route. Formula-count closure
gives an independent implementation check. Count false switches
on the physical roster and potential rescues on the incumbent loss
roster. Use existing matched foreign bags and the signed NP500
wrong-spectrum view. Candidate-exclusive absolute m/z must clear
both unshifted and precursor-aligned comparisons on a foreign bag.
A no-signal or <+.02 coverage bound kills the specific route as a
board priority. No claim about a wider learned reader from failure
on this alpha-cleavage grammar.

Use the existing draw and spectrum stores, the signed z_np owner
roles, and the V5 K48 miss label from the clean reach census.
No additional database or weights. Forecast 8–40 CPU-s and
.25–.9 GiB anon, floor about 4 CPU-s for projections and spectrum
gathers. Two CPUs and 2 GiB cap. No fit, GPU, H2 or new exposure.

### Readout

The closed-shell iminium formula subtracts one electron from the
N-side atom composition. The independently stabilized benzylic or
allylic side uses its own composition and charge. Both formulas
close to the precursor through the two separate events. A graph-
specific route can share one of its ion masses with the rival,
and the joint rule requires at least one unique ion. No graph can
gain from a rule on a missing candidate. Scan count stays matched
where the foreign owner was available. The NP500 signed comparison
also preserves its archive's available scans, with only the
candidate identities and its right precursor coordinates fixed.

| Panel | Physical profile-discordant | Native loss profile-discordant | Physical iminium truth:rival | Physical joint truth:rival | Native loss iminium truth:rival |
| --- | ---: | ---: | ---: | ---: | ---: |
| W1 | 57 | 14 | 5:3 | 0:0 | 1:2 |
| H1 | 0 | 1 | — | — | 0:0 |
| NP500 | 52 | 1 | 5:3 | 1:0 | 0:0 |

No jointly observed native loss votes. The W1 matched foreign
read has two truth and two rival iminium votes on right and none
on wrong, Δ .000 [−.133,+.133] within 30 W1 physical pairs.
Nine W1 matched native losses give Δ −.111 [−.333,.000].
The NP500 signed physical read gives Δ +.0385 [−.0588,+.1375]
in the 52 discordant profiles. Its one joint win gives +.0192
[.000,+.0588]. The threshold has the same direction versus the
matched foreign comparator but still only one right joint
witness. The 15 W1 pairs with both Forward-v4 and prior margins
contain three adverse cases and zero truth-directed votes there.
H1 and NP500 give zero exact-comparator overlap on the differing
profiles.

The W1 perfect promotion budget with any differing route is
+.00699, or +.00569–.00603 with genuine absence zero-transfer.
The 6/349 native losses eligible for the joint route give a
+.00395 gross coverage oracle, adjusted to +.00361–.00370.
The single iminium right witness has +.00040 weighted promotion
headroom before harms. Even a perfect fallback in the tested
route cannot justify a broader standalone ranking workstream.

The clean V5 K48 z_np roster has 193 misses with cached truth
drawings. Seven have a legal joint graph partition, one shows the
iminium and zero show both ions. The graph-only ceiling is
7/193 × .20–.27 = +.00725–.00979. Even taking the Wilson
upper bound for 0/193 observed paired routes (1.95%) and an
increment of one RR per hit gives +.0053 at .27 absent weight.
This labelled audit bounds access to the necessary observed signal.
It measures no recovered structures or blind edits.

Preflight calls. The number of individual-ion votes exceeds joint
votes, as predicted. W1 matched net truth direction stays at zero,
missing the positive prediction. The joint +.01 upper forecast
and the z_np sub-8% observable-coverage forecast hold.
Shared-geometry co-occurrences had zero directional votes.
Permanent-cation comparisons remain untested here.

MLQ 29867 used 2.84 scoped CPU-s and .227 GB peak anon,
under the estimate. The total peak was 1.88 GB with page cache.
No fit or GPU. [Reducer](../../data/tmp/ideate_chem_20261128/iminium.py) ·
[Paired counts](../../data/tmp/ideate_chem_20261128/iminium-summary.log)

Failure locus: inputs. The paired products that the
alpha-cleavage grammar requires were absent on the observed missed
owners. Other class-specific products, calibrated weak peaks and
alternative charge pathways lie outside the rule.
