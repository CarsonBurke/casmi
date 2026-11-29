"""Score a frozen V4 rival slate with the clean Writer V5 canonical q."""

from __future__ import annotations

import argparse
import json
import os
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.cache import locked
from casmi.compile_cache import grant
from casmi.specworld.data import check_unsealed
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.frag_physics.roster import Inputs
from scripts.kaggle.stage_clean_v5 import CONTEXT_FILES, CONTEXT_SHA256, DECODE_SHA256, FIT_SHA256
from scripts.specworld.fragment_reader_roster import FORMAT as FOLD_FORMAT
from scripts.specworld.specreader_edit_negatives import CORPUS, CORPUS_SHA, DRAWINGS, _open_fold
from scripts.specworld.specreader_writer_negatives import MODEL, open_json, open_sources, owner_roster
from scripts.specworld.union_family_routes import FOLDS

FORMAT = "casmi-c2-next-writer-v5-q-v1"
TOKEN_FORMAT = "casmi-c2-next-writer-v5-token-admission-v1"
KEYS = ("qid", "metric_key")
SLATE = (*KEYS, "smiles", "formula")
TOKEN_FILES = ("cands.parquet", "vocab.json", "sp_tok.npy", "sp_off.npy", "c_sp.npy")
ADMISSION_FILES = ("admitted.parquet", "unsupported.parquet")
ROSTER = Path("tmp/ranker_union_20261128/specreader-hard-negatives/packed")
ROSTER_SHA256 = "5ca2e6ab882f144d214c5eb04fe20c93d76c0363a3e73db43d74cf3ceaaf1c63"
RECIPIENTS = Path("tmp/ranker_union_20261128/formula-recipients/manifest.json")
RECIPIENTS_SHA256 = "4da759de861514938e123c421aca790f0ab146787bd37c7c115197206a4e33e7"
RAW_ADDUCT_SHA256 = "154a3879e57401fd0c7229edbfcfa232cbde5903c299003a767072d74b0eadb6"
CORPUS_STRUCTURES_SHA256 = "487733202f37cf89ad7abd87a7c412099667f231774ea04e5d59abd653775aab"
ACQUISITIONS = ("peak_off", "p_mz", "p_w", "s_adduct", "s_ce", "s_pmz", "s_mol")
BANK = ("adduct_carrier", "cc_off", "cc_mz", "cc_w", "clean_lib", "m_mass", "train_nb", "train_sim")


def admit_rows(rows: pl.DataFrame, truth: pl.DataFrame, owners: pl.DataFrame, negatives: pl.LazyFrame) -> pl.DataFrame:
    """Require each owner truth and exactly certified literal rows from the frozen slate."""
    if (rows.is_empty() or not rows.schema["qid"].is_integer() or rows.schema["metric_key"] != pl.String
            or rows.schema["smiles"] != pl.String or rows.schema["formula"] != pl.String
            or any(rows.null_count().row(0)) or rows.select(KEYS).is_duplicated().any()
            or rows.filter((pl.col("qid") < 0) | ~pl.col("metric_key").str.contains(r"^[A-Z]{14}$")
                           | (pl.col("smiles") == "") | (pl.col("formula") == "")).height):
        raise ValueError("invalid Writer teacher slate")
    rows = rows.with_columns(pl.col("qid").cast(pl.Int64))
    if owners.select(KEYS).join(rows, on=KEYS, how="anti").height:
        raise ValueError("Writer teacher slate misses a signed V4 truth")
    allowed = pl.concat([truth.select(SLATE).lazy(), negatives.select(SLATE)])
    if rows.lazy().join(allowed, on=SLATE, how="anti").limit(1).collect().height:
        raise ValueError("Writer teacher slate has an unsigned drawing, formula or owner")
    return rows.sort(KEYS)


def open_slate(data: Path, fold: int, path: Path, sha: str, inputs: Inputs) -> tuple[pl.DataFrame, pl.DataFrame]:
    path = inputs.bind(check_unsealed(path), sha)
    root = open_json(inputs, data / ROSTER / "manifest.json", ROSTER_SHA256)
    part = root["parts"][fold]
    if part["fold"] != fold or part["path"] != f"fold-{fold}":
        raise ValueError("unknown signed V4 fold")
    source = data / ROSTER / part["path"]
    manifest = open_json(inputs, source / "manifest.json", part["manifest"])
    if manifest["format"] != FOLD_FORMAT or manifest["fold"] != fold:
        raise ValueError("unexpected packed slate lineage")
    negative_path = inputs.bind(check_unsealed(source / "negatives.parquet"), manifest["outputs"]["negatives.parquet"])
    for name in (DRAWINGS, CORPUS / "members.parquet"):
        check_unsealed(data / name)
    truth, _, bindings = _open_fold(data, fold)
    inputs.digests.update(bindings)
    truth = truth.rename({"truth_key": "metric_key"})
    structures = inputs.bind(check_unsealed(data / "corpus/structures.parquet"), CORPUS_STRUCTURES_SHA256)
    originals = pl.scan_parquet(structures).select(pl.col("mol_id").cast(pl.Int64).alias("qid"), "smiles").collect()
    aliases = truth.drop("smiles").join(originals, on="qid", validate="1:1")
    allowed_truth = pl.concat([truth, aliases.select(truth.columns)]).unique(SLATE)
    rows = pl.read_parquet(path, columns=SLATE)
    return admit_rows(rows, allowed_truth, truth, pl.scan_parquet(negative_path)), truth.select(KEYS)


def partition_support(rows: pl.DataFrame, truth: pl.DataFrame, literals: pl.DataFrame,
                      spellable: np.ndarray, formulas: np.ndarray) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Record exactly which paths the native vocabulary and candidate buckets can read."""
    tagged = (rows.with_columns(formula_supported=pl.Series(formulas))
              .join(literals.with_columns(canonical=pl.Series(spellable)), on="smiles", how="left",
                    validate="m:1", maintain_order="left")
              .join(truth.with_columns(is_truth=pl.lit(True)), on=KEYS, how="left",
                    validate="m:1", maintain_order="left")
              .with_columns(pl.col("is_truth").fill_null(False)))
    if tagged["canonical"].null_count():
        raise ValueError("canonical token indices do not cover the signed literal rows")
    accepted = pl.col("canonical") & pl.col("formula_supported")
    admitted = tagged.filter(accepted).select(*SLATE, "ik14")
    rejected = tagged.filter(~accepted).select(
        *SLATE, "is_truth", "canonical", "formula_supported",
        reason=pl.when(pl.col("formula_supported")).then(pl.lit("canonical_spelling"))
        .otherwise(pl.lit("formula_vocabulary")),
    )
    return admitted, rejected


@contextmanager
def token_stage(out: Path, resume: Path | None):
    """Finish a partially written native token store without repeating completed parts."""
    if resume is None:
        with _sealed_directory(out) as stage:
            yield stage
        return
    resume = check_unsealed(resume)
    if (resume.parent.parent != out.parent or resume.name != "payload"
            or not resume.parent.name.startswith(f".{out.name}-") or not (resume / "parts/inputs.json").exists()):
        raise ValueError("resume requires an interrupted token payload for the same output")
    with locked(resume.parent / "resume.lock"):
        if out.exists():
            raise FileExistsError(out)
        yield resume
        resume.rename(out)


def prepare(data: Path, fold: int, slate: Path, slate_sha256: str, out: Path, *, resume: Path | None = None) -> dict:
    """Seal canonical token coordinates and explicit unsupported rows before any GPU reservation."""
    from casmi.aligned.score import BUCKETS, Candidates, write_candidates
    from casmi.denovo.tokens import Vocab
    from casmi.inverse.annotate import formula_counts

    data, out = map(check_unsealed, (data, out))
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    started = perf_counter()
    with usage.Scope() as scope, token_stage(out, resume) as stage:
        rows, truth = open_slate(data, fold, slate, slate_sha256, inputs)
        fit = data / MODEL / "fit"
        spec = open_json(inputs, fit / "fit.json", FIT_SHA256)
        checkpoint = spec["outputs"]["generator_checkpoint"]
        decode = open_json(inputs, data / MODEL / "outer-decode/decode.json", DECODE_SHA256)
        if decode["checkpoint"] != checkpoint:
            raise ValueError("the canonical vocabulary must bind the selected clean checkpoint")
        vocab_file = inputs.bind(check_unsealed(data / MODEL / "roles-fit/pack/vocab.json"),
                                 decode["inputs"][decode["vocab"]])
        vocab = Vocab(tuple(json.loads(vocab_file.read_text())["tokens"]))
        literals = (rows.select("smiles").unique(maintain_order=True).with_row_index("ik14")
                    .with_columns(pl.col("ik14").cast(pl.String)))
        spelling = write_candidates(stage, literals, vocab.tokens, random=0, workers=min(4, grant()), drawing=True)
        store = Candidates(stage)
        sizes = np.diff(store.off)
        starts = store.sp[:-1]
        spelled = store.canonical.copy()
        spelled[spelled] &= sizes[starts[spelled]] <= BUCKETS[-1].length
        admissions, unsupported = partition_support(
            rows, truth, literals, spelled, formula_counts(rows["formula"].to_list()).sum(axis=-1) > 0,
        )
        admissions.write_parquet(stage / "admitted.parquet")
        unsupported.write_parquet(stage / "unsupported.parquet")
        unsupported_truths = unsupported.filter("is_truth").height
        manifest = {
            "format": TOKEN_FORMAT, "fold": fold, "inputs": inputs.digests,
            "slate": inputs.digests[str(check_unsealed(slate))], "checkpoint": checkpoint,
            "owners": truth.height, "candidates": rows.height, "admitted": admissions.height,
            "unsupported": unsupported.height, "unsupported_truths": unsupported_truths,
            "unsupported_rivals": unsupported.height - unsupported_truths,
            "owners_with_unsupported": unsupported["qid"].n_unique(), "spelling": spelling,
            "wall_s": perf_counter() - started, "usage": scope.report(),
            "source": receipt.file_digest(Path(__file__)),
            "outputs": {name: receipt.file_digest(stage / name) for name in (*TOKEN_FILES, *ADMISSION_FILES)},
        }
        receipt.write(stage / "manifest.json", manifest)
    return manifest


def open_admission(root: Path, sha256: str, fold: int, slate: Path, slate_sha256: str, inputs: Inputs):
    """Verify the sealed CPU outputs in the CUDA process without retokenizing the slate."""
    root = check_unsealed(root)
    stamp = open_json(inputs, root / "manifest.json", sha256)
    selected = inputs.bind(check_unsealed(slate), slate_sha256)
    if (stamp["format"] != TOKEN_FORMAT or stamp["fold"] != fold
            or stamp["slate"] != inputs.digests[str(selected)]
            or set(stamp["outputs"]) != set((*TOKEN_FILES, *ADMISSION_FILES))):
        raise ValueError("the canonical token admission belongs to another signed slate")
    for name, expected in stamp["outputs"].items():
        inputs.bind(check_unsealed(root / name), expected)
    admitted, unsupported = (pl.read_parquet(root / name) for name in ADMISSION_FILES)
    complete = pl.concat([admitted.select(SLATE), unsupported.select(SLATE)]).sort(KEYS)
    declared = pl.read_parquet(selected, columns=SLATE).cast({"qid": pl.Int64}).sort(KEYS)
    if (not complete.equals(declared) or admitted.height != stamp["admitted"]
            or unsupported.height != stamp["unsupported"] or complete.height != stamp["candidates"]
            or complete["qid"].n_unique() != stamp["owners"] or admitted.is_empty()):
        raise ValueError("the CPU token coverage does not partition the complete signed slate")
    return stamp, admitted.sort(KEYS), unsupported


def open_teacher_inputs(data: Path, fold: int, inputs: Inputs):
    role_root, fit, checkpoint, analog, _ = open_sources(data, inputs)
    inputs.bind(fit, FIT_SHA256)
    pack = role_root / "pack"
    roles = open_json(inputs, role_root / "roles.json")
    decode = open_json(inputs, data / MODEL / "outer-decode/decode.json", DECODE_SHA256)
    for name in CONTEXT_FILES:
        expected = CONTEXT_SHA256.get(name) or decode["inputs"][decode["vocab"]]
        inputs.bind(check_unsealed(pack / name), expected)
    for name in ACQUISITIONS:
        filename = f"{name}.npy"
        if not receipt.matches_file_identity(check_unsealed(pack / filename), roles["pack"][filename]):
            raise ValueError(f"Writer acquisition pack changed: {filename}")
    for name in BANK:
        filename = f"{name}.npy"
        inputs.bind(check_unsealed(role_root / "analog" / filename), analog["outputs"][filename])
    owners = owner_roster(data, fold, pack, inputs).select("qid", "writer_owner", "spectra")
    return role_root, checkpoint, owners


def open_raw(data: Path, inputs: Inputs):
    from casmi.spectra import SpectrumStore

    spec = open_json(inputs, data / RECIPIENTS, RECIPIENTS_SHA256)
    path = check_unsealed(data / "corpus/spectra_store")
    if path != Path(spec["raw"]):
        raise ValueError("Writer raw fallback must use the same signed physical corpus")
    for name, identity in spec["physical"].items():
        field = check_unsealed(path / name)
        if name == "adducts.txt":
            inputs.bind(field, RAW_ADDUCT_SHA256)
        elif not receipt.matches_file_identity(field, identity):
            raise ValueError(f"raw Writer fallback changed: {name}")
    return SpectrumStore(path)


def raw_bags(data: Path, qids: pl.Series, raw, pack, peaks: int, inputs: Inputs):
    """Use only physical member acquisitions for owners without a Writer pack bag."""
    from casmi.aligned.pack import Acquired

    root = data / CORPUS
    spec = open_json(inputs, root / "manifest.json", CORPUS_SHA)
    path = inputs.bind(check_unsealed(root / "members.parquet"), spec["outputs"]["members.parquet"])
    owners = qids.to_frame().join(
        pl.scan_parquet(path).select(qid="mol_id", scans="spectra").collect(),
        on="qid", how="left", maintain_order="left", validate="1:1",
    )
    if owners["scans"].null_count() or owners["scans"].list.len().min() == 0:
        raise ValueError("Writer fallback lost a signed acquisition bag")
    physical = owners["scans"].explode().to_numpy()
    if (not np.array_equal(raw.mol_id[physical], np.repeat(qids.to_numpy(), owners["scans"].list.len().to_numpy()))
            or len(physical) != len(np.unique(physical))):
        raise ValueError("Writer raw fallback does not match physical ownership")
    usable = ((raw.adduct_id[physical] >= 0) & np.isfinite(raw.precursor_mz[physical])
              & (raw.precursor_mz[physical] > 0))
    rows = np.sort(physical[usable])
    present = np.zeros(len(raw), bool)
    present[rows] = True
    coordinates = [np.searchsorted(rows, np.asarray(bag)[present[bag]]) for bag in owners["scans"].to_list()]
    if not all(len(bag) for bag in coordinates):
        raise ValueError("a signed Writer teacher owner has no supported physical acquisition")
    acquired = Acquired.of(raw, rows, pack.vocab, peaks=peaks)
    if not np.array_equal(acquired.adduct_deltas, pack.adduct_deltas, equal_nan=True):
        raise ValueError("signed raw and packed Writer adduct vocabularies differ")
    return acquired, coordinates


def contexts(pack, bank, owners: pl.Series):
    """Indexed signed training neighbors, or the native empty context if unavailable."""
    slots = bank.train_nb.shape[1]
    ids = np.full((len(owners), slots), -1, np.int64)
    sim = np.zeros((len(owners), slots, 2), np.float32)
    valid = owners.is_not_null().to_numpy()
    indices = owners.drop_nulls().to_numpy()
    ids[valid], sim[valid] = bank.train_nb[indices], bank.train_sim[indices]
    active = ids >= 0
    if ((ids < -1).any() or (ids[active] >= len(bank.clean_lib)).any()
            or not bank.clean_lib[ids[active]].all() or not np.isfinite(sim[active]).all()
            or np.any(ids[valid] == indices[:, None])
            or len(pack.molecules) != len(bank.clean_lib)):
        raise ValueError("Writer neighbor slots cross the signed copy-safe context bank")
    return list(zip(ids, sim, strict=True))


def canonical_scores(values: np.ndarray, expected: int) -> pl.Series:
    if values.shape != (expected,) or not np.isfinite(values).all():
        raise ValueError(f"Writer q coverage is incomplete ({np.isfinite(values).sum()}/{expected})")
    return pl.Series("score", values)


def score(data: Path, fold: int, slate: Path, slate_sha256: str, out: Path, *, tokens: Path, tokens_sha256: str) -> dict:
    import torch

    from casmi.aligned.analog_store import AnalogStore
    from casmi.aligned.pack import WriterPack
    from casmi.aligned.score import Candidates, ListReader, _cuda, plan
    from casmi.cuda_graph import use_blocking_sync
    from casmi.inverse.annotate import formula_counts

    if not os.environ.get("MLQ_JOB_ID"):
        raise RuntimeError("Writer teacher scoring requires mlq and gpuscope")
    data, out = map(check_unsealed, (data, out))
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    started = perf_counter()
    with usage.Scope() as scope, _sealed_directory(out) as stage:
        admission, rows, unsupported = open_admission(tokens, tokens_sha256, fold, slate, slate_sha256, inputs)
        role_root, checkpoint, owners = open_teacher_inputs(data, fold, inputs)
        checkpoint_id = inputs.digests[str(checkpoint)]
        if checkpoint_id != admission["checkpoint"] or len(owners) != admission["owners"]:
            raise ValueError("the CPU token admission differs from the signed teacher model or owners")
        pack = WriterPack(role_root / "pack")
        bank = AnalogStore(role_root / "analog")
        vocabulary = pack.vocab.tokens
        store = Candidates(check_unsealed(tokens))
        workers = min(4, grant())
        rows = rows.with_row_index("cell").join(owners, on="qid", validate="m:1", maintain_order="left")
        native_count = rows.filter(pl.col("spectra").is_not_null())["qid"].n_unique()
        fallback_qids = rows.filter(pl.col("spectra").is_null())["qid"].unique().sort()
        raw = open_raw(data, inputs) if len(fallback_qids) else None
        use_blocking_sync()
        model, state, device = _cuda(checkpoint.parent)
        cfg = model.config
        if (not cfg.lossless or not cfg.context_v2 or cfg.context != 4
                or state["holdout"] != pack.guard["cohort_sha256"] or tuple(state["vocab"]) != vocabulary):
            raise ValueError("Writer q model and corpus ABI differ")
        del state
        pool = torch.cuda.graph_pool_handle()
        reader = ListReader(model, device, lambda: pool, prior=False, overlap=workers > 1)
        result = np.full(len(rows), np.nan)
        count = 0
        next_log = 0.0

        def report(message):
            nonlocal next_log
            now = perf_counter()
            if now >= next_log:
                print(f"fold {fold}: {message}", flush=True)
                next_log = now + 120

        for native in (True, False):
            portion = rows.filter(pl.col("spectra").is_not_null() == native)
            if portion.is_empty():
                continue
            qids = portion["qid"].to_numpy()
            bounds = np.flatnonzero(np.r_[True, qids[1:] != qids[:-1], True])
            group = portion[bounds[:-1]]
            if native:
                source = pack
                bags = [np.asarray(bag, np.int64) for bag in group["spectra"].to_list()]
                if not np.array_equal(pack.s_mol[np.concatenate(bags)],
                                      np.repeat(group["writer_owner"].to_numpy(), [len(bag) for bag in bags])):
                    raise ValueError("Writer packed scan does not belong to the signed owner")
            else:
                source, bags = raw_bags(data, group["qid"], raw, pack, cfg.peaks, inputs)
            formula = formula_counts(portion["formula"].to_list())
            if not formula.sum(axis=-1).all():
                raise ValueError("a signed Writer prompt formula exceeds its element vocabulary")
            plan_q = plan(source, cfg, store, store.rows(portion["ik14"]), bounds, bags, formula, random=False,
                          analogs=(bank, contexts(pack, bank, group["writer_owner"]), pack))
            def track(batches, *, label="packed" if native else "raw"):
                for step, batch in enumerate(batches):
                    report(f"prepared {step + 1:,} {label} batches")
                    yield batch

            with torch.inference_mode():
                values = reader.read(replace(plan_q, batches=track(plan_q.batches)))["writer_canon"]
            result[portion["cell"].to_numpy()] = values
            count += sum(min(cfg.spectra, len(bag)) for bag in bags)
        tape = stage / "c2.parquet"
        rejected = stage / "unsupported.parquet"
        unsupported.write_parquet(rejected)
        rows.select(KEYS).with_columns(canonical_scores(result, len(rows))).write_parquet(tape)
        manifest = {
            "format": FORMAT, "scope": "clean Writer V5 canonical likelihood on a signed V4 slate",
            "fold": fold, "inputs": inputs.digests, "checkpoint": checkpoint_id, "token_admission": tokens_sha256,
            "owners": admission["owners"], "candidates": admission["candidates"], "scored": len(rows),
            "unsupported": unsupported.height, "unsupported_truths": admission["unsupported_truths"],
            "unsupported_rivals": admission["unsupported_rivals"], "writer_pack_owners": native_count,
            "raw_fallback_owners": len(fallback_qids), "acquisition_slots": count,
            "batches": reader.batches, "read_including_sync_s": reader.gpu_s,
            "wall_s": perf_counter() - started, "peak_vram_gib": torch.cuda.max_memory_reserved() / 2**30,
            "usage": scope.report(), "source": receipt.file_digest(Path(__file__)),
            "outputs": {p.name: receipt.file_digest(p) for p in (tape, rejected)},
        }
        receipt.write(stage / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--fold", choices=range(FOLDS), type=int, required=True)
    parser.add_argument("--slate", type=Path, required=True)
    parser.add_argument("--slate-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume-token-payload", type=Path)
    parser.add_argument("--tokens", type=Path)
    parser.add_argument("--tokens-sha256")
    args = parser.parse_args()
    call = (args.data, args.fold, args.slate, args.slate_sha256, args.out)
    if args.prepare_only:
        if args.tokens is not None or args.tokens_sha256 is not None:
            parser.error("token admission creates its own output and takes no input token files")
        result = prepare(*call, resume=args.resume_token_payload)
    else:
        if args.resume_token_payload is not None or args.tokens is None or args.tokens_sha256 is None:
            parser.error("scoring requires --tokens and --tokens-sha256 from --prepare-only")
        result = score(*call, tokens=args.tokens, tokens_sha256=args.tokens_sha256)
    fields = ("fold", "owners", "candidates", "unsupported", "unsupported_truths", "unsupported_rivals", "wall_s")
    print(json.dumps({key: result[key] for key in fields}), flush=True)


if __name__ == "__main__":
    main()
