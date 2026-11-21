# CASMI

## Goal

Kaggle competition "Enveda CASMI 2026 molecule ID from mass spectra"
(slug `enveda-CASMI26-molecule-id-mass-spectra`): identify molecular structures from MS/MS spectra and
maximise the leaderboard score.

What is served today (W1 stack plus c2 and inserts, best public .510; the top of the board is about .54):

1. Candidate retrieval/generation: a structure DB (PubChem, COCONUT, LOTUS) plus structural edits of seeds.
2. Scoring: an inverse model (spectrum/structure compatibility), a forward model (structure -> spectrum
   likelihood, fragment-based), and spectral analogs.
3. A learned ranker over those features.

That pipeline is the baseline to beat, not the frame to work inside. The target is one model that replaces
its parts: it reads a spectrum, has the whole structure database and spectral library available to its
attention as cached latents, judges candidates and writes structures the database lacks
(`docs/history/e2s-design-2026-11-11.md`; `docs/ideas.md`).

Read `docs/README.md`: maintained ontology, implementation and research context. Frozen protocols
and snapshots belong in `docs/history/`; experiments/results in `ABLATIONS.md`. Read
`docs/validation.md` plus the exact experiment protocol before judging results. Update the log when
running/concluding experiments. Write compact agent context: precise facts, hypotheses, predictions,
unresolved questions and evidence links. Preserve measurement scope; keep interpretations revisable.

## Data rules

* Disallowed: NIST (and NIST-derived private spectra) and proprietary/closed vendor libraries. Never use them.
* Allowed: PubChem, COCONUT, LOTUS, ChEBI, LIPID MAPS, MassSpecGym (v1/v1.5 and models like GLACIER/ICEBERG/DreaMS), Enveda-180, GNPS-NIST14-MATCHES, open-source non-commercial datasets (NPAtlas, HMDB per Oct 17 host clarification), and competition data.

# Thinking and approach

- Don't think about seeds. This is a very deterministic training loop what doesn't warrant multiple
- Keep a reasonable epistemology. You should maintain uncertainty about what runs, diagnostics and architecture say about broader truths. Don't over-rely on ablation results. Things are often much more complicated than "X works or it doesn't", not to mention there are so many implementation details. There are no simple answers or easy conclusions without a good mental model (and those are often wrong as well).
- Objective: leaderboard score of the final model at the deadline (2026-12-14). Gains to the served pipeline and intermediate submissions count only as steps toward it.
- Aim for the ceiling, not the next increment. Reference spectra show the spectra support about .9, and some truths
  are in no catalogue. Choose research directions by how close a design could get to that ceiling. Expected gain on
  the next submission, and offline-to-board transfer arithmetic, are for choosing what to submit, not what to research.
- A recorded loss is a fact about one implementation, one comparison and one panel. It is not a verdict on the idea.
  Before treating an idea as tried, state what specifically failed and why: the objective, the inputs, the training
  signal, or the comparison itself. Until that is explained, the idea stays open. (In one audit, three of four recorded
  losses turned out to be comparison errors.)
- Explain why winning components win before building on them or arguing against them. A result you cannot explain
  means your model of the problem has a gap.
- If a principled design loses to a stacked incumbent, something is not understood yet. Either the incumbent reads
  evidence the design cannot, or the comparison favours the incumbent. Find out which. Then don't settle for the
  principled design either: ask what different framing would make it a special case of something better.
- Question the frame regularly, not only the current step. Ask whether the decomposition (formula -> retrieval ->
  ranking -> writing) and the training objectives fit the aim. Ask what a strong team would build from scratch with
  this data and compute, and which assumptions nobody has tested. Get this from reviewers with little stake in the
  current design.
- No timelines. Don't estimate how long work will take in calendar time, write schedules ("in ~4 days", "N days left"), or value and rank ideas by what seems achievable "by the deadline". Model time estimates are unreliable and far more can be done before the deadline than they suggest. Rank work by expected final-score gain, the read that decides it, and compute cost (GPU/CPU-hours); the deadline only says when the final model is scored.
- Choose direction by analysis: what a spectrum determines about a structure, what each component can learn from its inputs under its loss, where hidden-set weight is lost. Runs answer what analysis leaves open.
- Assume published methods are in competing submissions. Adapting one is baseline work. Prefer designs that follow from properties of this problem and its data.
- Pick the design with the highest expected final score, then reduce its cost (caching, shared computation, exact indexes, different factorisation). Cost and uncertainty are not grounds for picking a weaker design.
- Evaluate a component standalone against what it is meant to replace. Its gain when fused with existing scores is a diagnostic.
- The served pipeline, earlier designs, and proposals from the user or other agents are inputs. Replace instead of extending when analysis no longer supports them. State disagreement with the reason.
- Subagent briefs carry the goal, the reasons and what is undecided. The agent chooses the method.

# Compute and data

The machine (24 cores, one GPU, ~380 GB free disk) is shared with other projects. Waste here is a correctness
problem, not a style problem.

- Per-structure and per-spectrum values (parses, graph arrays, certificates, skeletons, keys, fingerprints,
  fragments) are computed once ever and read thereafter: `casmi.cache` and the stores listed in
  `docs/data.md`. Check `docs/data.md` before deriving anything; extend an existing store rather than writing a
  parallel one; register every new persistent artefact there (path, row set, builder, consumers, size).
- Hot paths do not parse SMILES or call RDKit per row or per product. They read arrays. RDKit runs once per
  distinct structure: in a store build when every structure needs the value, or lazily into a persistent cache keyed
  by structure when only the structures a path touches do (cost the precompute against the lazy total).
- Before queueing: write the job's estimated CPU-h / GPU-s and its analytic minimum (the work the answer
  requires on this hardware) in the experiment's predictions. There is no acceptable gap: any GPU time not spent on
  that work (padding, launch overhead, optimiser fixed cost, recompiles, loader stalls, reads inside training
  slices) is a defect to measure and remove. A job ships as close to the minimum as the code can get.
- Measure the answer, not by brute force: count, index or difference instead of enumerating and materialising.
- CPU jobs over 0.5 CPU-h: at most 8 workers unless the lead approves more. Bound memory, record peak RSS.
- Memory is held to the same standard as GPU time. Before running, predict the job's peak RSS and its minimum (the
  bytes the answer needs resident). Any excess is a defect to remove, not a limit to raise: workers share read-only
  stores through mmap or receive only their slice, never a whole copy each; data streams in chunks instead of being
  materialised; scripts that start a pool keep all work under `if __name__ == "__main__":` (forkserver children
  re-import them). A memory cap does not make a wasteful program acceptable. Record measured peak against the
  prediction; a gap is a bug to diagnose.
- Measure with `casmi.usage`, never `RUSAGE_CHILDREN` (blind to forkserver workers): `Scope` for the job's totals
  (CPU, anon peak apart from page cache) under `systemd-run --scope`; `process()` returned from each worker task,
  summed by `Workers`.
- A job wrapped in `systemd-run --user --scope` needs the user bus, which mlq does not capture by default: submit
  with `--env XDG_RUNTIME_DIR=/run/user/$(id -u) --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus`
  (`scripts/e2s/submit.sh` does).
- Set the mlq `--time-limit` from the predicted wall time plus its measured variance (warm compile, I/O), not a
  round default: a job past its prediction is a bug to diagnose, not to wait out. Schedule work items dynamically
  (one task each), so one slow item cannot serialise a parallel run.
- A redesign that makes a queued or running job's path obsolete stops that job at once.
- No smoke runs: correctness via unit tests on small fixtures; cost via a profile of the real path on a
  representative sample.
- Scratch lives in the experiment's `data/tmp/<topic>_<date>/`; delete it when the experiment's entry is
  written, keeping only what the entry cites.

# Lead

The rules above are only as good as their enforcement. The lead enforces them every cycle, without being asked.
These duties don't lapse with compaction or a new lead session.
- Run `python scripts/host/lead_audit.py` at the start of each lead cycle and after any burst of approvals. It shows
  host CPU by worktree and job, and each branch's commits not in main and main commits it lacks.
- Every casmi job above about a core is one whose price you have seen against its analytic minimum. If you haven't
  seen it, ask the owner. If the job is far past its price, stop it.
- A price is a claim to check, not a fact to relay. Before approving budget above about 10 GPU-min or 2k CPU-s,
  require the profile (where the time goes), the analytic minimum, and why the gap can't close. Recurring offenders
  to check for: per-arm rebuilds of data that depends only on the dataset; CPU loaders that stall when the host is
  busy; random reads from stores larger than free RAM; padding; recomputing per-structure chemistry that a store
  should serve; cold compiles from shapes that aren't size-classed.
- An established speedup, bug fix or accuracy gain that sits on a branch is a defect. Merge it, or record why not,
  within the cycle it's established. Worktrees far behind main get main merged in when main carries fixes that
  matter for their work. Once a branch is fully merged or dead, delete it and its worktree.
