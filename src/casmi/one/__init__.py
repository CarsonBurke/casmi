"""The one model: one molecular-graph network, read as structure encoder, writer and chemistry prior.

Modules and contracts (other packages build on these; change them only with their owners):
  graphs     the representation (heavy atoms of the formula; node class = hydrogens 0..4 x charge -1..+1; bond class
             none/single/double/triple/aromatic, the drawn graph) and where graphs come from: the SMILES-keyed
             `e2s_graphs_drawn_max96` cache, indexed for the writer pack's molecules and prior rows (`PackGraphs`,
             data/one/graphs); DB rows by sid read `casmi.structure.graph` with the same values. `GraphSource.dense`
             gives padded arrays.
  trunk      `Trunk(graph, t, cond) -> TrunkOut(atoms, pairs, molecule)`; `Graph`, `Condition`; `Evidence` makes a
             spectrum condition. t = 0 with cond None is the query-free structure encoder T(G).
  diffusion  `Denoiser` (trunk + writer heads): `loss` (the any-order bound, nats per labelled graph), `sample`,
             `chunk_log_prob` (exact under a fixed schedule), `elbo` (per-draw estimates).
  data       the training stream (the SMILES writer's populations and evidence, graphs as targets) and fixed reads.
  train      one run, one optimiser; model selection on the series-held-out read.
  reach      the first test's read: reach@k and the truth's rank among the writer's own samples.

Decisions and why (agents/one/DESIGN.md has the full record):
  - Aromatic bonds are a class, not a Kekule form: one graph per molecule, so T(G) does not depend on a Kekule
    choice and the database's drawn graphs feed it as stored.
  - Masked (absorbing) diffusion trained on the exact any-order bound: mass-covering, with an exact zero-variance
    likelihood under any fixed schedule for ranking, which uniform-noise diffusion (DiGress, DiffMS) lacks.
  - A labelled graph's bound cannot fall below log(prod_e n_e! / |Aut(G)|): an exchangeable model spreads its mass
    over the labellings. Probabilities of structures add that back (constant within a formula but for |Aut|).
  - The condition is a token set behind a null token: spectra now; retrieved structures' T(G) states later (the
    memory arm), with no change to the trunk.
"""
