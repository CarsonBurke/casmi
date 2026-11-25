# Bundled spectra

`caffeine.tsv`: every MassSpecGym 1.5 row for caffeine (InChIKey-14 RYYVLZVUVIJVGH, C8H10N4O2), copied from
`data/raw/massspecgym/MassSpecGym1.5.tsv` (allowed data). The columns are MassSpecGym's.

Caffeine [M+H]+ (precursor m/z 195.0877) on one Orbitrap at increasing collision energy (`CAFFEINE_CE_SERIES`),
with the top peaks as (m/z, relative intensity). The 15-90 ladder is Orbitrap HCD *normalized* collision energy
(%), not eV: other Orbitrap caffeine rows store the same ladder converted, NCE × 195.09/500 (5.85, 11.71, ... 35.12 eV), so
NCE 30 is about 12 eV:

| NCE | peaks | top peaks |
|---|---|---|
| 15 | 3 | 195.0878 (1.00), 138.0663 (0.06) |
| 30 | 5 | 195.0879 (1.00), 138.0663 (0.14) |
| 45 | 19 | 138.0663 (1.00), 195.0878 (0.85), 110.0713 (0.10) |
| 60 | 12 | 138.0662 (1.00), 110.0713 (0.29), 195.0877 (0.19), 69.0447 (0.09) |
| 75 | 27 | 138.0662 (1.00), 110.0712 (0.59), 69.0446 (0.32), 83.0603 (0.32) |
| 90 | 23 | 83.0604 (1.00), 69.0447 (0.84), 138.0662 (0.81), 110.0713 (0.79) |

- The same "30" differs by instrument (and unit: Orbitrap NCE % vs QTOF eV). On a QTOF (MassSpecGymID0026638), 138.0663 is the base peak
  and the precursor is at 0.39. On the Orbitrap above, the precursor still dominates at 30.
- An [M+Na]+ spectrum is MassSpecGymID0026779 (precursor 217.07, no collision energy recorded).
  Caveat: its base peak is 217.1040, not caffeine + Na (217.0696, present at 0.02), so it is a messy example;
  quote the computed 217.0696 rather than showing this spectrum.
- 195.0877 − 138.0662 = 57.0215 Da = C2H3NO, the neutral loss of methyl isocyanate (CH3–N=C=O). In
  `Molecule(CAFFEINE)` those are atoms 0 (CH3), 1 (N), 12 (C) and 13 (O).
- 138.0662 − 110.0713 = 27.9949 Da = CO.

Pull more rows from the 261 MB source by InChIKey-14 with awk on column 5, and keep bundles small.

## N-feruloyltyramine (`feruloyltyramine.tsv`, episode 6)

Every MassSpecGym 1.5 row for N-feruloyltyramine (InChIKey-14 NPNNKDMSXVRADT, C18H19NO4, a plant natural product), 56
spectra (some with the same SMILES written without stereo). Episode 6 uses `MassSpecGymID0096341` ([M+H]+, Orbitrap, 45 eV), whose three big peaks are 121.0651
(C8H9O+, the hydroxyphenethyl cation from cutting N-CH2; 1.00), 145.0285 (0.96) and 177.0547
(C10H9O3+, the feruloyl acylium; 0.94). 145 = 177 - CH3OH; 149.0598 (C9H9O2+) is small (0.05).
