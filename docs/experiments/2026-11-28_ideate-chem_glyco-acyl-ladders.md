---
date: 2026-11-28
line: ideate-chem
arm: glyco-acyl-ladders
status: completed
result: "Different same-total glyco/acyl ladders cover 9 W1, 7 H1 and 6 NP500 native losses. Right truth:rival votes 0:0, 1:0 and 0:2. W1 perfect promotion +.00675 gross or +.00473–.00525 with zero absence transfer. NP500 physical signed Δ −.111 [−.375,.000] on nine eligible pairs. H1 positive owner already favored by Forward-v4 and synonyms on the physical comparison."
topics: forward-model, np-chemistry, c3-absent-truth, eval-protocol
---

## 2026-11-28: glyco-acyl-ladders (ideate-chem)

### Predictions before reading the ladder scores

1. **Same aglycone mass, different intermediate.** The static
   O-sugar rule missed decorated sugars. Map single graph cuts at
   neutral glycosidic and acyl linkages. Two linked losses can
   share an end product with the rival while giving a different
   intermediate. Test this first. It addresses a site/branch
   difference even when final aglycone mass is conserved.
2. **Acyl inside or outside the departing sugar.** An ester
   attached to the departing sugar can be lost before it. A
   candidate with independent attachments can sometimes give the
   exact same series of product masses, and remains tied. The
   direct evidence constrains the order of optional regions,
   independent of the graph prior.
3. **Dependence on charge carrier.** A neutral loss has the
   same exact mass after carrier retention. Its relative
   abundance depends on the acquisition. Report protonated,
   deprotonated and sodiated trigger support before interpreting
   equal weights as comparable.
4. **Generation via legal decorated blocks.** The two mass
   differences can constrain an ordered residue plus acceptor
   region in an absent structure, but still leave its actual
   topology open. Count the licensed mechanisms only if the
   same final mass cannot already be explained with the
   competing graph. Recent core-pair and generic edit work
   do not show a blind exact-key cast from the same final
   aglycone mass.

Keep exact intact product offsets and use graph connectivity to
require both cuts be realizable in sequence. Enumerate only a
borescope of two exits, with at least one glycosidic bond. For
acyl loss use an ester alpha-H ketene route and require a neutral
connected side. Check that cached rutin maps 146.0579 Da to
308.1107 Da (loss of rhamnose followed by loss of glucose).
At least one correctly assigned precursor and products above
2.5% of base intensity are needed for a vote. Charge carriers
are exact [M+H]+, [M−H]− or [M+Na]+ at this gate. Count final-only
support as a control and restrict the primary vote to equal final
loss offsets with a different intermediate mass. Co-observation
does not prove that one product directly yielded the other.

On W1/H1/NP500 right, freeze both candidate identities, their
published Forward-v4/prior comparisons where available, and
the paired foreign or signed wrong views. Forecast fewer than
15 W1 native losses eligible for different same-total ladders,
a positive physical NP500 right-minus-signed-wrong direction
if ≥5 such cases have observable product support, and a W1
weighted coverage oracle <.02. Kill the bounded same-total
rule when the coverage oracle alone cannot reach .02, or
when the right spectrum repeats the wrong-direction behavior.
Do not fit thresholds or invoke GPU.
Earlier single loss edits gained at most .0016 at perfection.
[Neutral-loss edit control](2026-11-12_legacy_november-6-p7-spectrum-consistent-edit-admission-null-its.md) ·
[Diglycoside standards](https://pubmed.ncbi.nlm.nih.gov/11705020/)

One gather per drawing and scan. Forecast 5–25 CPU-s and
.2–.7 GiB peak anon, analytic floor ~2 CPU-s and .12 GiB.
Bound to two CPUs and 2 GiB. No fit, GPU or new structure
or spectra sources. H2 remains sealed.

### Outcome

The graph reducer recovers exactly 146.057909 → 308.110732 Da
cumulative loss on cached rutin, a mass-consistent rhamnose
followed by glucose path. It treats the two corresponding
product peaks as co-observations. A candidate may produce
either peak by another pathway. The rule gives zero primary
vote when its rival can produce both loss offsets in the same
order, including when independent attachments accidentally
produce the same ladder. The CHO connected-cut implementation
includes nested acylated sugar exits and disjoint glyco and
acyl exits. It does not assume that adduct observation alone
supports structure. [Rutin structure](https://pubchem.ncbi.nlm.nih.gov/compound/5280805)

| Panel | Physical different / same-final eligible | Native loss different / same-final eligible | Right truth:rival, primary physical | Right truth:rival, primary loss |
| --- | ---: | ---: | ---: | ---: |
| W1 | 26 / 17 | 18 / 9 | 0:2 | 0:0 |
| H1 | 19 / 14 | 11 / 7 | 1:0 | 1:0 |
| NP500 | 46 / 9 | 7 / 6 | 0:1 | 0:2 |

The physical and native H1 positives are the same owner. Its
deprotonated right spectrum supplies an acyl-before-sugar
witness under this graph grammar, absent on the matched foreign
view. Forward-v4 and the synonym prior already favor the truth
on the physical pair. The exact native rival has no archived
Forward-v4 score. At perfect promotion the one H1 native hit
adds +.00433 before harms. The actual policy would need to
beat each intervening key as well.

For NP500 physical, holding the final offset fixed yields
−.111 [−.375,.000] directional change versus the signed wrong
spectrum, with one rival vote and zero truth votes on nine
profile-discordant owners. Native NP500 gives −.333
[−.667,.000] on six, with two rival votes and zero truth votes.
All measured NP500 and W1 primary votes are on protonated
scans, in the rival direction. No matched W1 foreign spectrum
is available for the primary equal-end native or physical rows.
H1 matched coverage is two native and three physical
primary profiles. Its sole positive contributes Δ +.5
[.0,1.0] and +.333 [.0,1.0] in those two populations.
Reusing that owner across roles provides no independent
replication.

All 18 differing W1 native ladder profiles give +.01045
perfect-conversion class-weighted RR. Fixing the final mass
leaves nine and +.00675. Zero transfer to .20–.27 genuine
absence weight lowers this to +.00473–.00525. W1 actual
truth-directed rescue headroom is zero. Both W1 coverage
predictions hit. The conditioned NP500 positive hypothesis was
not activated because observable support is below five
owners, and the lone physical vote points in the opposite
direction. The adverse V4/prior test has one W1 native
intersection and no H1/NP500. It gives zero positive votes.

No distinct signal across sparse acquisitions supports blind
generation on this ladder. The available observation may fix
an ordered composition pair when validated, while interchangeable
attachment sites remain separate structural hypotheses.

MLQ 29900 used 3.01 scoped CPU-s and .190 GB peak anon.
No new stores, fits or GPU. [Reducer](../../data/tmp/ideate_chem_20261128/loss_ladders.py) ·
[Paired counts](../../data/tmp/ideate_chem_20261128/ladder-summary.log)

Failure locus: inputs. Equal-end ladders are uncommon on the
signed loss shelves, and observed intermediate products do not
prefer truth on W1 or NP500. More permissive glycosidic chemistry
might admit additional paths and would require the same controls.
