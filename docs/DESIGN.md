# Problem

Identify one unknown molecule from its spectrum set. Return ≤25 SMILES; optimize MRR@25 under
finite training compute and offline inference cost. Matching uses tautomer-canonical connectivity,
ignoring stereo. Metric equivalence can merge chemical states with different fragmentation behavior.

## Ontology

| Symbol / entity | Meaning |
|---|---|
| M | Molecular connectivity; possibly absent from known databases |
| S | Query's measured spectra: m/z peaks, relative intensities, acquisition metadata |
| A | Adduct/polarity, collision energy, instrument and measurement conditions |
| F | Inferred formula; several can fit precursor/adduct uncertainty |
| Z | Ionization states, fragment assignments and fragmentation pathways |
| U | Acquisition/detection nuisance variables |
| Candidate pool | Finite proposals from retrieval and construction |
| Prior | Structure prevalence/plausibility before this query's spectral evidence |
| Metric key | Target answer equivalence; distinct from database identity and physical ion state |

Formula/mass does not identify atom connectivity. Equal fragment compositions can arise from distinct
atom subsets. Peaks can mix explanations; missing ions can reflect formation or detection. Related
spectra share chemistry but can also share noise or duplicate acquisitions. Generated status and
source membership describe proposal provenance.

## Inference

```text
p(M | S, A, context) ∝ p(S | M, A, context) p(M | context)
```

A useful model may integrate Z and U. Current scores approximate this unevenly: inverse compatibility,
forward weighted peak density, empirical reference evidence and learned ordering. Their shared
information prevents treating them as independent posterior factors.

Candidate absence and within-pool ranking are separate failure modes. Normalizing over proposed
candidates cannot estimate missing-truth probability without a coverage model.

## Populations

C1: reference spectra exist. C2: database structure exists, spectra unavailable. C3: structure absent
from the specified database universe. Class mixture is hidden; these regimes are not observed labels.
The visible test is a recorded training-data placeholder. Its chemistry/counts do not describe hidden
queries. Calibration's residual "unreachable" share is relative to tested systems.

Withheld known molecules often retain close relatives. Track distance from training structures and
allowed database structures separately, alongside instrument, coverage, popularity and NP membership.
They represent different shifts.

## Open questions

- Which useful evidence is discarded by formula collapse, bounded cuts, tied-mask unions and peak marginals?
- How much uncertainty is chemical ambiguity versus acquisition shift, label error or missing support?
- Can shared action learning preserve specialized evidence while improving inference and construction?
- Can spectral constraints recover new skeletons without optimizing scorer mistakes?

Weak mass-reach features do not settle relational/intensity evidence; failed shared-head recipes do
not settle shared chemical representations. The data's identification limits remain unmeasured.
[Implementation](data_model.md), [research](research.md), [evidence](history/README.md).
