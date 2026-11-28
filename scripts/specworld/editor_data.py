"""Prepare signed one-shot action menus and encode them using the unified SpecWorld fit."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from dataclasses import replace as dataclass_replace
from functools import lru_cache
from itertools import repeat
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch

from casmi import receipt, usage
from casmi.aligned.specrefine.admission import ANALOG, PACK, assert_bank
from casmi.chem import ELEMENTS, formula_vector, parse_formula
from casmi.compile_cache import pool_size
from casmi.e2s.kpack import PackedStore
from casmi.forward.refit import signed
from casmi.specworld.contracts import SpecWorldConfig
from casmi.specworld.data import (
    AnalogIndex,
    PadCaps,
    SpecWorldMolCollator,
    SpecWorldSpecCollator,
    make_physics_chemistry,
    move_dataclass,
)
from casmi.specworld.editor_graph import ACTION_DIM, EditorAction, build_editor_actions
from scripts.path_ion_full.audit import V4_CORPUS
from scripts.specworld.physics_data import SignedFit, bag_rows, open_signed_fit
from scripts.specworld.train_editor import (
    FIT_SCHEMA,
    PANELS,
    PLAN_FORMAT,
    EditorFrontier,
    EditorInputs,
    EditorQuery,
    blind_panel,
    unsealed,
    verified_fit,
)

FORMAT = "casmi-specworld-generator-data-v1"
JOINT_FORMAT = "casmi-specworld-e2e-v1"
SEED_LIMIT = 4
QUERY_PEAKS = 64
FRONTIER_LIMIT = 15
TRAIN_ORDER = 2603
ANALOG_TABLES = {"w1": "eval", "np500": "np500", "z_np": "clean_z"}
SPECTRUM_FILES = ("meta.parquet", "adducts.txt", "mz.npy", "intensity.npy", "peak_off.npy", "ce.npy")

_ACTION_SCHEMA = pl.Struct({
    "seed_index": pl.Int16, "atom_index": pl.Int16, "formula_id": pl.Int16, "smiles": pl.String,
    "key": pl.String, "features": pl.Array(pl.Float32, ACTION_DIM),
})
MENU_SCHEMA = {
    "panel": pl.String,
    "qid": pl.Int64,
    "scans": pl.List(pl.Int64),
    "formulas": pl.List(pl.String),
    "seed_owners": pl.List(pl.Int64),
    "seed_rows": pl.List(pl.Int64),
    "seed_scans": pl.List(pl.List(pl.Int64)),
    "seed_formulas": pl.List(pl.String),
    "seed_keys": pl.List(pl.String),
    "frontier_rows": pl.List(pl.Int64),
    "frontier_keys": pl.List(pl.String),
    "actions": pl.List(_ACTION_SCHEMA),
}


def bound(path: Path) -> dict:
    path = unsealed(path)
    return {"path": str(path), "digest": receipt.file_digest(path)}


def checked_file(entry: dict) -> Path:
    path = unsealed(Path(entry["path"]))
    if receipt.file_digest(path) != entry["digest"]:
        raise ValueError(f"generator input changed: {path}")
    return path


def _formula(formula: str) -> bool:
    try:
        counts = parse_formula(formula)
    except ValueError:
        return False
    return bool(counts) and set(counts).issubset(ELEMENTS)


def _writer_members(source: SignedFit):
    """Map the exact archived writer indices to the signed SpecWorld V4 owner roster."""
    guard_path, analog_path = PACK / "fit_guard.json", ANALOG / "meta.json"
    assert_bank(json.loads(unsealed(guard_path).read_text()), json.loads(unsealed(analog_path).read_text()))
    paths = {
        "writer_guard": guard_path, "analog_guard": analog_path, "writer_molecules": PACK / "molecules.parquet",
        "clean_lib": ANALOG / "clean_lib.npy", "train_neighbors": ANALOG / "train_nb.npy",
        "drawings": source.packed.parent / "smiles.parquet",
    }
    physical = source.members.join(
        pl.read_parquet(unsealed(paths["drawings"]), columns=["row", "smiles"]).cast(
            {"row": source.members.schema["row"]},
        ),
        on="row", how="left", validate="1:1",
    )
    indexed = pl.read_parquet(unsealed(paths["writer_molecules"]), columns=["mol_id", "key", "train"]).with_row_index("writer")
    rows = indexed.join(
        physical.select("mol_id", "key", "row", "formula", "spectra", "smiles").cast(
            {"mol_id": indexed.schema["mol_id"]},
        ),
        on=["mol_id", "key"], how="inner", validate="1:1",
    ).filter(pl.col("smiles").is_not_null())
    clean = np.load(unsealed(paths["clean_lib"]), mmap_mode="r", allow_pickle=False)
    neighbors = np.load(unsealed(paths["train_neighbors"]), mmap_mode="r", allow_pickle=False)
    if len(indexed) != len(clean) or len(indexed) != len(neighbors):
        raise ValueError("writer neighbor bank has changed ownership")
    return rows, clean, neighbors, paths


def _neighbors(candidates, donors, *, exclude_owner=None, exclude_key=None):
    matches = []
    seen = {exclude_key}
    for i in candidates:
        donor = donors.get(int(i))
        if donor is None:
            continue
        owner, row, formula, scans, smiles, key = donor
        if key in seen or owner == exclude_owner:
            continue
        matches.append((owner, row, formula, scans, smiles, key))
        seen.add(key)
        if len(matches) == SEED_LIMIT:
            break
    return matches


def _fit_items(source, members, donors, neighbors, limit, atom_off):
    candidates = source.candidates
    owner_to_group = dict(source.members.select("mol_id", "group").iter_rows())
    # Only materialize competing V4 formula rows for the deterministic fit sample.
    supported = members.filter("train")
    order = np.random.default_rng(TRAIN_ORDER).permutation(len(supported))
    ordered = supported[order.tolist()]
    episodes = []
    for idx, owner, row, formula, scans, key in ordered.select(
        "writer", "mol_id", "row", "formula", "spectra", "key",
    ).iter_rows():
        if not _formula(formula):
            continue
        seed = _neighbors(neighbors[idx], donors, exclude_owner=owner, exclude_key=key)
        if seed:
            episodes.append((owner, row, formula, scans[:9], key, seed))
        if len(episodes) == limit:
            break
    groups = {owner_to_group[owner] for owner, *_ in episodes}
    rival_index = {}
    nearest = {}
    narrowed = candidates.filter(pl.col("group").is_in(list(groups)))
    idx = narrowed["row"].to_numpy()
    safe = idx.clip(0, len(atom_off) - 2)
    keep = (safe == idx) & (atom_off[safe + 1] > atom_off[safe])
    rows = narrowed.filter(keep).sort(
        ["near_proxy", "measured", "row"], descending=[True, True, False],
    )
    for group, formula, row, key, near in rows.select("group", "formula", "row", "key", "near").iter_rows():
        rival_index.setdefault((group, formula), []).append((row, key))
        if near >= 0:
            nearest.setdefault((group, formula, near), []).append((row, key))
    fit_rows, menu_rows = [], []
    for owner, row, formula, scans, key, seed in episodes:
        group = owner_to_group[owner]
        frontier = bag_rows(row, key, nearest.get((group, formula, owner), ()),
                            rival_index.get((group, formula), ()), FRONTIER_LIMIT)
        fit_rows.append({
            "qid": owner, "owner": owner, "scans": scans, "seed_owners": [s[0] for s in seed],
            "seed_scans": [s[3] for s in seed],
        })
        menu_rows.append(("fit", owner, scans, [formula], seed, list(frontier.values()), list(frontier)))
    return fit_rows, menu_rows


def _held_items(donors):
    from casmi.e2s.evaluate import SPLIT_QUERIES
    from casmi.queries import read_queries

    paths = {}
    rows = []
    for panel, name in ANALOG_TABLES.items():
        queries, _, _, inputs = blind_panel(panel)
        paths.update({f"{panel}_{k}": v for k, v in inputs.items()})
        analog_path = ANALOG / f"eval_analogs/{name}.parquet"
        paths[f"{panel}_neighbors"] = analog_path
        lookup = {int(qid): ids for qid, ids in pl.read_parquet(
            unsealed(analog_path), columns=["qid", "nb_mol"],
        ).iter_rows()}
        if panel == "w1":
            original = read_queries(unsealed(SPLIT_QUERIES)).select("qid", "mol_id").filter(
                pl.col("qid").is_in([q.qid for q in queries]),
            )
            writer_path = PACK / "queries.parquet"
            internal = pl.read_parquet(unsealed(writer_path), columns=["set", "mol_id", "qid"]).filter(set="eval")
            internal = internal.select("mol_id", writer_qid="qid").cast({"mol_id": original.schema["mol_id"]})
            id_map = dict(original.join(internal, on="mol_id", validate="1:1").select("qid", "writer_qid").iter_rows())
            paths["writer_queries"] = writer_path
        else:
            id_map = {q.qid: q.qid for q in queries}
        for q in queries:
            seed = _neighbors(lookup.get(id_map.get(q.qid), ()), donors)
            # A held query has no training target or held label at preparation.
            rows.append((panel, q.qid, list(q.scans), list(q.formulas), seed, [], []))
    return rows, paths


_NATIVE = None
_BLOCKED_KEYS = frozenset()


def _init_worker(path: Path, blocked: frozenset[str]):
    global _NATIVE, _BLOCKED_KEYS
    _NATIVE = PackedStore(path)
    _BLOCKED_KEYS = blocked


@lru_cache(maxsize=512)
def _assert_native(smiles, row):
    from casmi.molstore import atom_features, bond_features
    from casmi.specworld.editor_graph import _native_seed, _pair_matrix

    parsed = _native_seed(smiles)
    if parsed is None:
        raise ValueError(f"signed pack seed row {row} is not an editable drawing")
    mol, _, _ = parsed
    atoms = atom_features(mol)
    bonds, features = bond_features(mol)
    start, stop = _NATIVE.code_off[row:row + 2]
    pair = _pair_matrix(atoms, bonds, features[:, 0])
    if not np.array_equal(atoms, _NATIVE.atoms(row)) or not np.array_equal(pair.ravel(), _NATIVE.code[start:stop]):
        raise ValueError(f"signed packed atom order does not match editable drawing at row {row}")


def _menu_task(item, cap):
    panel, qid, scans, formulas, seed, frontier, keys = item
    # Preserve blinded formula IDs even when a formula is unsupported by the graph alphabet.
    valid_ids = [i for i, f in enumerate(formulas) if _formula(f)]
    for donor in seed:
        _assert_native(donor[4], donor[1])
    actions = build_editor_actions(
        [[s[4] for s in seed]], [[formulas[i] for i in valid_ids]], max_actions_per_query=cap,
    )[0] if seed and valid_ids else []
    admitted = [a for a in actions if a.key not in _BLOCKED_KEYS] if panel == "fit" else actions
    return {
        "panel": panel, "qid": qid, "scans": scans, "formulas": formulas,
        "seed_owners": [s[0] for s in seed], "seed_rows": [s[1] for s in seed], "seed_scans": [s[3] for s in seed],
        "seed_formulas": [s[2] for s in seed], "seed_keys": [s[5] for s in seed],
        "frontier_rows": frontier, "frontier_keys": keys,
        "blocked": len(actions) - len(admitted),
        "actions": [asdict(a) | {"formula_id": valid_ids[a.formula_id]} for a in admitted],
    }


def prepare(out: Path, *, limit: int, cap: int, workers: int) -> dict:
    out = unsealed(out)
    out.mkdir(parents=True, exist_ok=False)
    with usage.Scope() as scope:
        source = open_signed_fit()
        members, clean, neighbors, paths = _writer_members(source)
        corpus_manifest = signed(V4_CORPUS / "manifest.json", source.binding["corpus"])
        corpus = json.loads(corpus_manifest.read_text())
        blocked_path = signed(V4_CORPUS / "blocked-keys.parquet", corpus["outputs"]["blocked-keys.parquet"])
        blocked = frozenset(pl.read_parquet(blocked_path, columns=["metric_key"])["metric_key"])
        paths.update({"corpus_manifest": corpus_manifest, "blocked_keys": blocked_path})
        packed = unsealed(source.packed)
        atom_off = np.load(packed / "atom_off.npy", mmap_mode="r", allow_pickle=False)
        donors = {
            idx: (owner, row, formula, scans[:1], smiles, key)
            for idx, owner, row, formula, scans, smiles, key in members.select(
                "writer", "mol_id", "row", "formula", "spectra", "smiles", "key",
            ).iter_rows()
            if clean[idx] and 0 <= row < len(atom_off) - 1
            and 0 < atom_off[row + 1] - atom_off[row] <= 128 and _formula(formula)
        }
        fit_rows, menus = _fit_items(source, members, donors, neighbors, limit, atom_off)
        held_rows, held_paths = _held_items(donors)
        fit_file = out / "fit.parquet"
        pl.DataFrame(fit_rows, schema=FIT_SCHEMA).write_parquet(fit_file)
        fit = verified_fit(fit_file, source.members)
        fit_keys = {q.qid: key for q, key in fit}
        plans = [*menus, *held_rows]
        n_rows = dict.fromkeys(("fit", *PANELS), 0)
        seeded, valid_actions = n_rows.copy(), n_rows.copy()
        covered = blocked_actions = 0
        menu_file = out / "menus.parquet"
        schema = pl.DataFrame(schema=MENU_SCHEMA).to_arrow().schema
        with (ProcessPoolExecutor(workers, mp_context=mp.get_context("forkserver"),
                                  initializer=_init_worker, initargs=(packed, blocked)) as pool,
              pq.ParquetWriter(menu_file, schema, compression="zstd") as sink):
            chunk = []
            for i, row in enumerate(pool.map(_menu_task, plans, repeat(cap), chunksize=1)):
                panel = row["panel"]
                n_rows[panel] += 1
                seeded[panel] += bool(row["seed_owners"])
                valid_actions[panel] += len(row["actions"])
                blocked_actions += row.pop("blocked")
                if panel == "fit":
                    covered += any(a["key"] == fit_keys[row["qid"]] for a in row["actions"])
                chunk.append(row)
                if len(chunk) == 32:
                    sink.write_table(pl.DataFrame(chunk, schema=MENU_SCHEMA, strict=False).to_arrow())
                    chunk.clear()
                if (i + 1) % 200 == 0:
                    print(f"prepared {i + 1}/{len(plans)} action menus", flush=True)
            if chunk:
                sink.write_table(pl.DataFrame(chunk, schema=MENU_SCHEMA, strict=False).to_arrow())
        header = {
            "format": FORMAT, "fit_binding": source.binding, "fit_queries": len(fit), "fit_covered": covered,
            "rows": n_rows, "seeded": seeded, "valid_actions": valid_actions, "blocked_actions": blocked_actions,
            "cap": cap, "workers": workers, "seed_limit": SEED_LIMIT, "usage": scope.report(),
            "inputs": {key: bound(path) for key, path in (paths | held_paths).items()},
            "outputs": {"fit": bound(fit_file), "menus": bound(menu_file)},
            "source": receipt.source_digests(),
        }
        receipt.write(out / "prepare.json", header)
    return {k: header[k] for k in ("format", "fit_queries", "fit_covered", "rows", "seeded", "valid_actions", "usage")}


def load_joint(checkpoint: Path, device: torch.device):
    from casmi.specworld.model import SpecWorld

    checkpoint = unsealed(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("format") != JOINT_FORMAT or int(payload.get("step", 0)) < 1:
        raise ValueError("generator requires a trained unified SpecWorld checkpoint")
    cfg = SpecWorldConfig(**payload["config"])
    state = payload["model"]
    model = SpecWorld(
        cfg, atom_dim=payload["atom_dim"], n_adducts=payload["n_adducts"], physics_width=payload["physics_width"],
        use_fidelity_head=any(key.startswith("fidelity_head.") for key in state),
        use_judge_confidence="judge.confidence.weight" in state,
    )
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False), payload


def _np500_files() -> dict[str, Path]:
    from scripts.aligned.score_analog_panels import NP500_SPECTRA

    return {f"np500:{filename}": unsealed(NP500_SPECTRA / filename) for filename in SPECTRUM_FILES}


def write_plan(checkpoint: Path, prepared: Path, out: Path) -> dict:
    checkpoint, prepared, out = map(unsealed, (checkpoint, prepared, out))
    prep_path = prepared / "prepare.json"
    prepared_data = json.loads(unsealed(prep_path).read_text())
    fit = checked_file(prepared_data["outputs"]["fit"])
    menus = checked_file(prepared_data["outputs"]["menus"])
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (payload.get("format") != JOINT_FORMAT or int(payload.get("step", 0)) < 1
            or prepared_data.get("format") != FORMAT or payload.get("fit_binding") != prepared_data["fit_binding"]):
        raise ValueError("joint checkpoint does not address the prepared signed fit")
    plan = {
        "format": PLAN_FORMAT,
        "upstream": {"joint": bound(checkpoint)},
        "fit": bound(fit),
        "provider": bound(Path(__file__)) | {"module": "scripts.specworld.editor_data"},
        "data": {
            "preparation": bound(prep_path), "menus": bound(menus),
            **{role: bound(path) for role, path in _np500_files().items()},
        },
        "config": payload["config"],
    }
    receipt.write(out, plan)
    return plan


def _padded(rows, *, dtype, fill=0):
    width = max(1, max(map(len, rows), default=0))
    result = np.full((len(rows), width), fill, dtype=dtype)
    for i, row in enumerate(rows):
        result[i, :len(row)] = row
    return result


def _action_tensors(action_rows, formulas, seed_formulas, device):
    """Batch the signed, formula-verified action ledger without opening structures."""
    from casmi.specworld.editor import EditorActions

    rows = tuple(tuple(EditorAction(**a) for a in row) for row in action_rows)
    n = len(rows)
    width = max(1, max(map(len, rows)))
    coords = np.full((n, width, 3), -1, dtype=np.int64)
    products = np.zeros((n, width, len(ELEMENTS)), dtype=np.int16)
    features = np.zeros((n, width, ACTION_DIM), dtype=np.float32)
    key_index = np.zeros((n, width), dtype=np.int64)
    for i, row in enumerate(rows):
        if not row:
            continue
        targets = {a.formula_id: formula_vector(parse_formula(formulas[i][a.formula_id])) for a in row}
        coords[i, :len(row)] = [(a.seed_index, a.atom_index, a.formula_id) for a in row]
        products[i, :len(row)] = [targets[a.formula_id] for a in row]
        features[i, :len(row)] = [a.features for a in row]
        key_ids = {key: j for j, key in enumerate(dict.fromkeys(a.key for a in row))}
        key_index[i, :len(row)] = [key_ids[a.key] for a in row]
    ids, sites, formula_ids = (torch.from_numpy(coords[..., i]) for i in range(3))
    return EditorActions(
        rows, ids, sites, formula_ids, torch.from_numpy(features), ids.ge(0),
        torch.from_numpy(seed_formulas), torch.from_numpy(products), torch.from_numpy(key_index),
    ).to(device)


class SignedEditorData:
    """Encode prepared fit or blind held inputs with the frozen shared trunk and physics."""

    def __init__(self, model, payload, source, menus_path, device):
        from scripts.aligned.score_analog_panels import NP500_SPECTRA

        self.model = model
        self.device = device
        self.mol_trunk = model.mol_trunk
        self.spec_trunk = model.spec_trunk
        self.frag_physics = model.physics
        self.judge = model.judge
        self.raw = source.raw
        self._np_path = unsealed(NP500_SPECTRA)
        self._np = None
        self.mol = SpecWorldMolCollator(
            PackedStore(unsealed(source.packed)), wl_radii=model.cfg.wl_radii, cache_size=2048,
        )
        self.adduct_vocab = payload["adduct_vocab"]
        self._query_spec = {}
        self.menus = pl.read_parquet(unsealed(menus_path))
        if self.menus.schema != pl.Schema(MENU_SCHEMA):
            raise ValueError("prepared menu schema changed")
        self._indices = {(str(p), int(q)): i for i, (p, q) in enumerate(self.menus.select("panel", "qid").iter_rows())}
        if len(self._indices) != len(self.menus):
            raise ValueError("duplicate prepared query")

    def _query_collator(self, panel):
        from casmi.spectra import SpectrumStore

        if panel not in ("fit", *PANELS):
            raise ValueError(f"unsupported generator panel: {panel}")
        key = "np500" if panel == "np500" else "corpus"
        if key not in self._query_spec:
            if key == "np500" and self._np is None:
                self._np = SpectrumStore(self._np_path)
            self._query_spec[key] = SpecWorldSpecCollator(
                self._np if key == "np500" else self.raw, adduct_vocab=self.adduct_vocab,
                max_scans=9, max_peaks_per_scan=QUERY_PEAKS,
                max_analogs=min(self.model.cfg.max_analogs, SEED_LIMIT),
            )
        return self._query_spec[key]

    def _lookup(self, queries: Sequence[EditorQuery], *, key_only: bool = False):
        if not queries or any(q.panel != queries[0].panel for q in queries):
            raise ValueError("a generator batch must address a single supported panel")
        indices = []
        for q in queries:
            slot = self._indices.get((q.panel, q.qid))
            if slot is None:
                raise ValueError(f"no signed action menu for {q.panel}/{q.qid}")
            indices.append(slot)
        source = self.menus
        if key_only:
            source = source.select(
                "scans", "formulas", "seed_owners", "seed_scans",
                action_keys=pl.col("actions").list.eval(pl.element().struct.field("key")),
            )
        rows = source[indices].to_dicts()
        for q, row in zip(queries, rows, strict=True):
            if tuple(row["scans"]) != q.scans or tuple(row["formulas"]) != q.formulas:
                raise ValueError(f"generator acquisition or blind targets changed for {q.panel}/{q.qid}")
            if q.panel == "fit" and (q.owner != q.qid or tuple(row["seed_owners"]) != q.seed_owners
                                     or tuple(map(tuple, row["seed_scans"])) != q.seed_scans):
                raise ValueError(f"generator seed roles changed for fit owner {q.qid}")
            if q.panel != "np500" and any(s[0] in q.scans for s in row["seed_scans"]):
                raise ValueError(f"generator seed scan overlaps query evidence for {q.panel}/{q.qid}")
        return rows

    def supervised_support(self, episodes: Sequence[tuple[EditorQuery, str]]) -> list[bool]:
        """Determine exact supervised support from the signed fit action keys alone."""
        if not episodes:
            return []
        queries, truths = zip(*episodes, strict=True)
        if any(query.panel != "fit" for query in queries):
            raise ValueError("supervised support requires signed fit queries")
        rows = self._lookup(queries, key_only=True)
        return [truth in row["action_keys"] for truth, row in zip(truths, rows, strict=True)]

    def _encode(self, queries, *, frontier):
        rows = self._lookup(queries)
        caps = PadCaps(wl_radii=self.model.cfg.wl_radii)
        col = self._query_collator(queries[0].panel)
        seed_rows = _padded([r["seed_rows"] for r in rows], dtype=np.int64, fill=-1)
        valid = seed_rows >= 0
        if seed_rows.shape[1] > col.max_analogs:
            raise ValueError("joint checkpoint permits fewer analog slots than the prepared menus use")
        seed, counts = self.mol.collate(
            seed_rows, np.where(valid, 0, -1), valid, caps=caps,
        )
        donors = [
            (i, s[0], key, (len(row["seed_scans"]) - rank) / SEED_LIMIT)
            for i, row in enumerate(rows)
            for rank, (s, key) in enumerate(zip(row["seed_scans"], row["seed_keys"], strict=True))
        ]
        analog_table = pl.DataFrame(
            donors, schema={"bag_id": pl.Int64, "lib_row": pl.Int64, "key": pl.String, "sim": pl.Float64},
            orient="row",
        )
        donor_index = AnalogIndex(analog_table, self.raw, max_analogs=seed_rows.shape[1])
        spec, delta, charge = col.collate(
            [list(q.scans) for q in queries], query_ids=list(range(len(rows))), analog_index=donor_index, caps=caps,
        )
        seed = move_dataclass(seed, self.device)
        spec = move_dataclass(spec, self.device)
        chem = move_dataclass(make_physics_chemistry(counts, spec, delta, charge), self.device)
        # Shared generator graph and analog topology use the same certified packed atom order.
        state = self.mol_trunk(seed)
        spec = self.spec_trunk(
            dataclass_replace(spec, analog_h_atom=state.h_atom, analog_atom_mask=state.atom_mask),
        )
        physics = self.frag_physics(state, spec, seed.frag_mass, seed.frag_mask, seed.frag_valid, chemistry=chem)
        counts = np.zeros((*seed_rows.shape, len(ELEMENTS)), dtype=np.int16)
        for i, row in enumerate(rows):
            for j, formula in enumerate(row["seed_formulas"]):
                counts[i, j] = formula_vector(parse_formula(formula))
        actions = _action_tensors([r["actions"] for r in rows], [r["formulas"] for r in rows], counts, self.device)
        seed_analog = torch.from_numpy(np.where(valid, np.arange(seed_rows.shape[1]), -1)).to(self.device)
        db = self.frontier(rows, chem, caps) if frontier else None
        return EditorInputs(tuple(q.qid for q in queries), spec, state, physics, actions, seed_analog, frontier=db)

    def frontier(self, rows, chem, caps):
        if any(r["panel"] != "fit" for r in rows):
            raise ValueError("confidence fit requires the signed V4 frontier")
        db_rows = _padded([r["frontier_rows"] for r in rows], dtype=np.int64, fill=-1)
        keys = tuple(tuple(r["frontier_keys"]) + ("",) * (db_rows.shape[1] - len(r["frontier_keys"])) for r in rows)
        support = db_rows >= 0
        from_db = np.zeros((*support.shape, 3), dtype=np.float32)
        from_db[..., 0] = support
        batch, counts = self.mol.collate(db_rows, np.where(support, 0, -1), support, source_feat=from_db, caps=caps)
        batch = move_dataclass(batch, self.device)
        state = self.mol_trunk(batch)
        return EditorFrontier(batch, state, dataclass_replace(chem, frag_counts=counts.to(self.device)), keys)

    def encode(self, queries):
        return self._encode(queries, frontier=False)

    def encode_with_frontier(self, queries):
        return self._encode(queries, frontier=True)


def open_editor_data(upstream, config, device, *, data=None):
    np500 = _np500_files()
    if set(upstream) != {"joint"} or data is None or set(data) != {"preparation", "menus", *np500}:
        raise ValueError("generator requires a unified checkpoint and signed, precomputed action menus")
    if any(unsealed(Path(data[role])) != path for role, path in np500.items()):
        raise ValueError("NP500 spectra differ from the frozen blind acquisition store")
    prepared = json.loads(unsealed(Path(data["preparation"])).read_text())
    menu = checked_file(prepared["outputs"]["menus"])
    if prepared.get("format") != FORMAT or menu != unsealed(Path(data["menus"])):
        raise ValueError("generator action menu does not address the prepared receipt")
    model, payload = load_joint(Path(upstream["joint"]), device)
    source = open_signed_fit()
    if model.cfg != config or prepared["fit_binding"] != source.binding or payload["fit_binding"] != source.binding:
        raise ValueError("generator inputs and shared checkpoint require the current identical signed fit")
    for entry in prepared["inputs"].values():
        checked_file(entry)
    return SignedEditorData(model, payload, source, menu, device)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)
    build = sub.add_parser("prepare")
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--limit", type=int, default=2048)
    build.add_argument("--action-cap", type=int, default=256)
    build.add_argument("--workers", type=int, default=4)
    plan = sub.add_parser("plan")
    plan.add_argument("--joint", type=Path, required=True)
    plan.add_argument("--prepared", type=Path, required=True)
    plan.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.mode == "prepare":
        if min(args.limit, args.action_cap, args.workers) < 1:
            ap.error("prepare requires positive fit, action and worker limits")
        result = prepare(args.out, limit=args.limit, cap=args.action_cap, workers=pool_size(args.workers))
        print(json.dumps(result), flush=True)
    else:
        write_plan(args.joint, args.prepared, args.out)


if __name__ == "__main__":
    main()
