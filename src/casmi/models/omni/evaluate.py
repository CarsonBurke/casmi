from __future__ import annotations

import argparse
import copy
import hashlib
import json
import resource
import time
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.core import compile_cache
from casmi.core.device import require_fp32_matmul
from casmi.models.e2s.kpack import PackedSpectra, PackedStore, rows_id
from casmi.models.e2s.ktrain import CostTables, count_universe, keys_of
from casmi.core.eval.report import NON_NP_SHARE, TIES
from casmi.core.eval.report import report as cell_report
from casmi.models.forward.model import ForwardConfig
from casmi.pipeline.fusion import reordered
from casmi.models.omni import data as odata
from casmi.models.omni import shapes as oshapes
from casmi.models.omni import train as otrain
from casmi.models.omni.model import OmniConfig, OmniModel
from casmi.core.queries import read_queries
from casmi.pipeline.rank import KEYS, shortlist_view, stage2_shortlist

OUT = otrain.ROOT / "data/e2s/omni/w1"
KIN_NETWORK = "omni-control"
COUNT_HITS = 32
GROUP = ["qid", "formula"]
RANKS = ("rank_score", "rank_score_non_np")
PRECISIONS = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
UNSCORED = 2


def table(all_formulas: bool = False) -> pl.DataFrame:
    if all_formulas:
        t = pl.read_parquet(e2s_eval.W1_SHORT, columns=[*KEYS, "formula", "smiles"])
        truth = (pl.scan_parquet(e2s_eval.SERVED).select(*KEYS, "is_true")
                 .join(t.lazy().select(KEYS), on=KEYS, how="semi").collect(engine="streaming"))
        t = t.join(truth, on=KEYS, how="left", validate="1:1", maintain_order="left")
        for name, path in e2s_eval.W1_FORWARD.items():
            t = t.join(pl.read_parquet(path, columns=[*KEYS, name]), on=KEYS, how="left", maintain_order="left")
        assert t["is_true"].null_count() == 0, "a shortlist row W1's served table lacks"
    else:
        smiles = pl.read_parquet(e2s_eval.W1_SHORT, columns=[*KEYS, "smiles"])
        t = e2s_eval.formula_rows("W1").join(smiles, on=KEYS, how="left", maintain_order="left")
    assert t["smiles"].null_count() == 0, "a shortlist row without its SMILES"
    return t


def readable_spectra(spectra, high_res_only: bool) -> np.ndarray:
    adduct = np.maximum(spectra.adduct_id, 0)
    ok = (spectra.adduct_id >= 0) & (np.abs(spectra.adducts.charge[adduct]) == 1)
    return ok & spectra.high_res if high_res_only else ok


def query_spectra(qids: pl.Series, usable: np.ndarray) -> pl.DataFrame:
    q = read_queries(e2s_eval.SPLIT_QUERIES).filter(pl.col("qid").is_in(qids.implode()))
    keep = [sorted(int(s) for s in sp if usable[s]) for sp in q["spectra"].to_list()]
    return q.select(pl.col("qid").cast(pl.UInt32), spectra=pl.Series(keep, dtype=pl.List(pl.Int64)))


def complement(t: pl.DataFrame, q: pl.DataFrame, scored: list[Path]) -> pl.DataFrame:
    for path in scored:
        same = (pl.read_parquet(path / "queries.parquet").join(q, on="qid", suffix="_now")
                .filter(pl.col("spectra") == pl.col("spectra_now")).select("qid"))
        done = pl.read_parquet(path / "table.parquet", columns=[*KEYS, "ok"]).filter("ok").join(same, on="qid", how="semi")
        t = t.join(done, on=KEYS, how="anti", maintain_order="left")
    return t


def build(out: Path, workers: int = 8, all_formulas: bool = False, scored: tuple[Path, ...] = ()) -> None:
    from casmi.models.e2s.kgroups import FWD_V2
    from casmi.models.forward.score import load_model
    from casmi.core.spectra import SpectrumStore

    t = table(all_formulas)
    _, fwd_cfg = load_model(FWD_V2, torch.device("cpu"))
    spectra = SpectrumStore()
    q = query_spectra(t["qid"].unique(), readable_spectra(spectra, fwd_cfg.high_res_only))
    inputs = {"shortlist": e2s_eval.W1_SHORT, "served": e2s_eval.SERVED, "queries": e2s_eval.SPLIT_QUERIES}
    if scored:
        t = complement(t, q, list(scored))
        q = q.filter(pl.col("qid").is_in(t["qid"].unique().implode()))
        inputs |= {f"complement{i}": path / "table.parquet" for i, path in enumerate(scored)}
    pack(out, t, q, spectra, fwd_cfg, inputs, workers)


def panel_answers(panel: Path) -> pl.DataFrame:
    q = read_queries(panel / "input/queries.parquet").select(pl.col("qid").cast(pl.UInt32), "molecule_id", "spectra")
    a = pl.read_parquet(panel / "answers.parquet", columns=["molecule_id", "key", "formula"])
    out = q.join(a, on="molecule_id", how="left", validate="1:1", maintain_order="left")
    if out["key"].null_count():
        raise ValueError(f"{panel}: {out['key'].null_count()} input queries without an answer")
    return out


def panel_rows(shortlist: Path, answers: pl.DataFrame, workers: int = 8) -> pl.DataFrame:
    from casmi.core.eval.candidates import metric_keys

    t = pl.read_parquet(shortlist, columns=["qid", "ik14", "formula", "smiles"])
    t = t.join(metric_keys(t["smiles"].unique().to_list(), workers), on="smiles", how="left", validate="m:1",
               maintain_order="left")
    t = t.join(answers.select("qid", truth="key"), on="qid", how="left", validate="m:1", maintain_order="left")
    if t["truth"].null_count():
        raise ValueError(f"{shortlist}: a query the panel's input does not hold")
    return t.with_columns(is_true=(pl.col("key") == pl.col("truth")).fill_null(False)).drop("truth")


def build_panel(out: Path, shortlist: Path, panel: Path, workers: int = 8) -> None:
    answers = panel_answers(panel)
    pack_panel(out, panel_rows(shortlist, answers, workers), answers, panel, {"shortlist": shortlist}, workers)


def pack_panel(out: Path, t: pl.DataFrame, answers: pl.DataFrame, panel: Path, inputs: dict[str, Path],
               workers: int = 8) -> None:
    from casmi.models.e2s.kgroups import FWD_V2
    from casmi.models.forward.score import load_model
    from casmi.core.spectra import SpectrumStore

    _, fwd_cfg = load_model(FWD_V2, torch.device("cpu"))
    spectra = SpectrumStore(panel / "input/spectra_store")
    usable = readable_spectra(spectra, fwd_cfg.high_res_only)
    q = answers.filter(pl.col("qid").is_in(t["qid"].unique().implode()))
    q = q.select("qid", spectra=pl.Series([sorted(int(s) for s in sp if usable[s]) for sp in q["spectra"].to_list()],
                                          dtype=pl.List(pl.Int64)))
    pack(out, t, q, spectra, fwd_cfg, inputs | {"queries": panel / "input/queries.parquet",
                                                "answers": panel / "answers.parquet",
                                                "store": spectra.path / "meta.parquet"}, workers)


def roster_rows(roster, pop: str, answers: pl.DataFrame, sample: int, seed: int = 0) -> pl.DataFrame:
    store = roster.store
    parts = []
    for rq, formula in roster.queries(pop).sort("qid").select("qid", "formula").iter_rows():
        c = roster.catalogue(rq, "formula")
        if c.is_truth.sum() != 1:
            raise ValueError(f"roster query {rq}: {int(c.is_truth.sum())} truth rows in its formula's catalogue")
        rest = c.rows[~c.is_truth]
        if len(rest) > sample:
            rest = np.sort(np.random.default_rng([seed, rq]).choice(rest, sample, replace=False))
        rows = np.concatenate([c.rows[c.is_truth], rest])
        parts.append(pl.DataFrame({"roster_qid": np.full(len(rows), rq, np.uint32), "isomer_row": rows,
                                   "is_true": np.arange(len(rows)) == 0, "formula": formula,
                                   "n_formula": len(c.rows)}))
    t = pl.concat(parts)
    rows = t["isomer_row"].to_numpy()
    t = t.with_columns(ik14=pl.Series(store.ik14[rows].astype(str)), key=pl.Series(store.metric_keys(rows).astype(str)),
                       smiles=pl.Series(store.smiles(rows)))
    inputs = answers.select("key", qid=pl.col("qid").cast(pl.UInt32))
    if inputs["key"].is_duplicated().any():
        raise ValueError("the panel's answers repeat a key: a roster truth cannot name its input")
    truth = t.filter("is_true").select("roster_qid", "key").join(inputs, on="key", how="full", validate="1:1")
    if (bad := truth.filter(pl.col("qid").is_null() | pl.col("roster_qid").is_null())).height:
        raise ValueError(f"{bad.height} roster truths and panel answers do not pair by key "
                         f"(first: {bad.row(0, named=True)})")
    t = t.join(truth.select("roster_qid", "qid"), on="roster_qid", how="left", maintain_order="left")
    if t.select("qid", "ik14").is_duplicated().any():
        raise ValueError("a query's sampled rows repeat an ik14: the scores' (qid, ik14) key would not be unique")
    return t.select("qid", pl.exclude("qid"))


def build_roster_panel(out: Path, pop: str, panel: Path, sample: int, workers: int = 8) -> None:
    from casmi.pipeline.roster import ROSTER, Roster

    answers = panel_answers(panel)
    t = roster_rows(Roster.open(), pop, answers, sample)
    pack_panel(out, t, answers, panel, {"roster": ROSTER / "queries.parquet", "roster_manifest": ROSTER / "manifest.json"},
               workers)


@dataclass
class Prepared:
    t: pl.DataFrame
    q: pl.DataFrame
    mols: object
    rows: np.ndarray
    spectra: PackedSpectra
    summary: dict


def prepare(t: pl.DataFrame, q: pl.DataFrame, spectra, fwd_cfg, workers: int = 8, log=print) -> Prepared:
    from casmi.models.e2s.kgroups import records
    from casmi.core.molstore import MolStore, mol_cache

    log(f"{t.height} rows of {t['qid'].n_unique()} queries; {q.filter(pl.col('spectra').list.len() == 0).height} "
        "queries without a usable spectrum")
    smiles = t["smiles"].unique(maintain_order=True)
    order = smiles.to_frame().with_row_index("row").with_columns(pl.col("row").cast(pl.Int64))
    located = order.join(records(smiles, workers, log), on="smiles", how="left", maintain_order="left")
    mols = MolStore(mol_cache())
    rows = located["idx"].to_numpy().astype(np.int64)
    has_record = np.asarray(mols.status)[rows] != UNSCORED
    t = t.join(order, on="smiles", how="left", maintain_order="left").drop("smiles")
    n_spectra = t.select("qid").join(q.select("qid", n=pl.col("spectra").list.len()), on="qid", how="left",
                                     maintain_order="left")["n"].fill_null(0).to_numpy()
    scored = has_record[t["row"].to_numpy()] & (n_spectra > 0)
    t = t.with_columns(ok=pl.Series(scored))
    ids = np.unique(np.concatenate([np.asarray(s, np.int64) for s in q["spectra"].to_list()]))
    packed = PackedSpectra.build(spectra, ids, max_peaks=fwd_cfg.max_peaks, power=fwd_cfg.intensity_power)
    summary = {"rows": t.height, "queries": t["qid"].n_unique(),
               "truths": int(t["is_true"].sum()) if "is_true" in t.columns else None,
               "scored_rows": int(t["ok"].sum()), "records": len(smiles), "records_missing": int((~has_record).sum()),
               "queries_without_spectra": q.filter(pl.col("spectra").list.len() == 0)["qid"].to_list(),
               "spectra": len(ids), "spectra_per_query": float(q["spectra"].list.len().mean()),
               "instances": int(n_spectra[scored].sum()), "store": str(spectra.path)}
    return Prepared(t, q, mols, rows, packed, summary)


def pack(out: Path, t: pl.DataFrame, q: pl.DataFrame, spectra, fwd_cfg, inputs: dict[str, Path], workers: int = 8) -> None:
    from casmi.models.e2s.kpack import pack_store
    from casmi.core.receipt import file_digest

    t0 = time.monotonic()
    log = lambda m: print(f"[{time.monotonic() - t0:7.0f}s] {m}", flush=True)  # noqa: E731
    out.mkdir(parents=True, exist_ok=True)
    p = prepare(t, q, spectra, fwd_cfg, workers, log)
    pack_store([(p.mols, int(i)) for i in p.rows], out / "packed")
    log("packed")
    p.t.write_parquet(out / "table.parquet")
    p.q.write_parquet(out / "queries.parquet")
    p.spectra.save(out / "spectra")
    summary = p.summary | {"inputs": {k: file_digest(f) for k, f in inputs.items()}, "seconds": time.monotonic() - t0}
    (out / "build.json").write_text(json.dumps(summary, indent=1) + "\n")
    log(json.dumps(summary))


class DegradedSpectra:
    def __init__(self, store, floor: float | None = None, cap: int | None = None):
        if floor is not None and not 0 < floor < 1:
            raise ValueError(f"floor {floor}: a fraction of the base peak in (0, 1)")
        if cap is not None and cap < 1:
            raise ValueError(f"cap {cap}: at least one peak")
        self.store, self.floor, self.cap = store, floor, cap

    def __getattr__(self, name):
        return getattr(self.store, name)

    def peaks(self, s: int) -> tuple[np.ndarray, np.ndarray]:
        mz, it = self.store.peaks(int(s))
        keep = np.ones(len(it), bool)
        if self.floor is not None and len(it):
            keep &= it >= self.floor * it.max()
        if self.cap is not None and keep.sum() > self.cap:
            idx = np.flatnonzero(keep)
            keep[:] = False
            keep[idx[np.argsort(-it[idx], kind="stable")[: self.cap]]] = True
        return mz[keep], it[keep]

    def raw_peaks(self, ids: np.ndarray) -> np.ndarray:
        from casmi.core.data.corpus import MAX_PEAKS

        n = np.diff(np.asarray(self.store.peak_off)).astype(np.int32)
        clipped = n == MAX_PEAKS
        for s in ids:
            n[s] = len(self.peaks(int(s))[0])
        return np.where(clipped & (n == MAX_PEAKS), MAX_PEAKS + 1, n).astype(np.int32)


def degrade(src: Path, out: Path, floor: float | None = None, cap: int | None = None) -> dict:
    from casmi.models.e2s.kgroups import FWD_V2
    from casmi.models.forward.score import load_model
    from casmi.core.spectra import CORPUS, SpectrumStore

    if floor is None and cap is None:
        raise ValueError("a degraded build takes a floor, a cap or both")
    if out.exists():
        raise FileExistsError(f"{out}: a degraded build is written once")
    built = json.loads((src / "build.json").read_text())
    _, fwd_cfg = load_model(FWD_V2, torch.device("cpu"))
    store = SpectrumStore(Path(built["store"]) if built.get("store") else CORPUS / "spectra_store")
    source = PackedSpectra.load(src / "spectra")
    ids = np.flatnonzero(np.asarray(source.kept))
    view = DegradedSpectra(store, floor, cap)
    out.mkdir(parents=True)
    for name in ("table.parquet", "queries.parquet", "packed"):
        (out / name).symlink_to((src / name).resolve())
    PackedSpectra.build(view, ids, max_peaks=fwd_cfg.max_peaks, power=fwd_cfg.intensity_power).save(out / "spectra")
    raw = view.raw_peaks(ids)
    np.save(out / "raw_peaks.npy", raw)
    before, after = np.diff(np.asarray(source.off))[ids], np.diff(np.load(out / "spectra/off.npy"))[ids]
    summary = built | {"degraded": {"source": str(src.resolve()), "floor": floor, "cap": cap,
                                    "peaks_read": {"before": float(before.mean()), "after": float(after.mean())},
                                    "spectra_thinned": int((after < before).sum()), "spectra": len(ids),
                                    "spectra_emptied": int((after == 0).sum())}}
    (out / "build.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary["degraded"]


def read_cells(t: pl.DataFrame, q: pl.DataFrame) -> odata.QueryCells:
    terms = (t.with_row_index("cell").filter("ok").select("cell", "qid", "row")
             .join(q.with_row_index("query"), on="qid").explode("spectra", empty_as_null=False))
    return odata.QueryCells.of_terms(terms["cell"].to_numpy(), terms["query"].to_numpy(), terms["row"].to_numpy(),
                                     terms["spectra"].to_numpy())


class TableReader(otrain.QueryLayout):
    def __init__(self, cfg: otrain.OConfig, hits: int, device,
                 tables: dict[str, tuple[odata.QueryReadSet, Path, np.ndarray | None]],
                 family: oshapes.ShapeFamily | None = None):
        self.cfg, self.device = cfg, device
        self.retable(tables, hits, family)

    def retable(self, tables: dict[str, tuple[odata.QueryReadSet, Path, np.ndarray | None]], hits: int,
                family: oshapes.ShapeFamily | None = None) -> None:
        self.hits = max(oshapes.read_hits(hits), 0 if family is None else family.hits)
        carry = self.cfg.emission == "kinetics" or self.cfg.query
        self.raw_peaks = {n: raw for n, (_, _, raw) in tables.items()} if carry else None
        self.qsets = {n: rs for n, (rs, _, _) in tables.items()}
        self.cts = {n: CostTables(rs.store, rs.spectra, edges) for n, (rs, edges, _) in tables.items()}
        self._fit(self.cfg, family)
        self.family = replace(self.family, hits=self.hits)
        self.amp = self.fp32 = self.qcollate = None

    def release(self) -> None:
        self.qsets, self.cts, self.raw_peaks = {}, {}, None
        self.amp = self.fp32 = self.qcollate = None

    def raw_peaks_of(self, name: str) -> np.ndarray | None:
        return None if self.raw_peaks is None else self.raw_peaks[name]

    def graphs(self, net: OmniModel, pool, amp: torch.dtype) -> None:
        self.amp_dtype = amp
        super().graphs(net, pool)

    @torch.no_grad()
    def __call__(self, name: str) -> dict:
        return self._run_q(name, self.amp)


def channels(t: pl.DataFrame, i_cell: np.ndarray, r: dict) -> pl.DataFrame:
    n = t.height
    pad = lambda x: np.concatenate([x, np.full(n - len(x), np.nan)])  # noqa: E731  (ids past the last read cell)
    score, r_cell, r_list = pad(r["score"]), pad(r["r_cell"]), pad(r["r_list"])
    per = (pl.DataFrame({"cell": i_cell[: len(r["ll"])], "x": r["ll"].astype(np.float64)})
           .group_by("cell").agg(spec_max=pl.col("x").max(), spec_mean=pl.col("x").mean(), spec_min=pl.col("x").min(),
                                 n_spec=pl.len()))
    prior = pl.DataFrame({"row": np.fromiter(r["prior"], np.int64, len(r["prior"])),
                          "prior": np.fromiter(r["prior"].values(), np.float64, len(r["prior"]))})
    out = (t.select(*KEYS, "row", "ok").with_row_index("cell")
           .with_columns(score=score, ll=score - r_cell - r_list, r_cell=r_cell, r_list=r_list)
           .join(per.with_columns(pl.col("cell").cast(pl.UInt32)), on="cell", how="left", maintain_order="left")
           .join(prior, on="row", how="left", maintain_order="left"))
    return (out.with_columns(pl.when("ok").then(pl.col("prior")).alias("prior"))
            .select(*KEYS, "score", "ll", "r_cell", "r_list", "prior", "spec_max", "spec_mean", "spec_min", "n_spec")
            .with_columns(pl.selectors.float().fill_nan(None)))


def in_tree(path: str) -> str:
    p = Path(path)
    if not p.is_absolute():
        return path
    if ".snap" in p.parts:
        snap = len(p.parts) - 1 - p.parts[::-1].index(".snap")
        p = otrain.ROOT.joinpath(*p.parts[snap + 2 :])
    return str(p.resolve())


def run_config(recorded: dict) -> otrain.OConfig:
    out = {}
    for f in fields(otrain.OConfig):
        if f.name in recorded:
            v = recorded[f.name]
            out[f.name] = tuple(v) if isinstance(v, list) else in_tree(v) if isinstance(v, str) else v
    try:
        return otrain.OConfig(**out)
    except ValueError as e:
        raise ValueError(f"run {recorded.get('ladder')!r}: a configuration this tree does not train ({e}); read it with "
                         "its snapshot's code") from e


def kinetics_config(kin: Path) -> otrain.OConfig:
    saved = torch.load(kin, map_location="cpu", mmap=True, weights_only=False)
    neutral = saved.get("config", {}).get("neutral_domain", False)
    if not isinstance(neutral, bool):
        raise ValueError(f"{kin}: invalid kinetic precursor acquisition route")
    model = saved["model_config"]
    defaults = ForwardConfig()
    sizes = {k: model[k] for k in ("d_model", "n_layers", "n_heads", "d_pair", "attn_pool_heads")
             if k in model and model[k] != getattr(defaults, k)}
    return otrain.OConfig(**otrain.LADDER[KIN_NETWORK] | {"ladder": KIN_NETWORK, "init": str(kin),
                                                         "neutral_domain": neutral} | sizes)


def network_config(ckpt: Path | None, kin: Path | None) -> otrain.OConfig:
    if (ckpt is None) == (kin is None):
        raise ValueError("an omni checkpoint or a rung 2 one")
    if ckpt is not None:
        return run_config(torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)["config"])
    return kinetics_config(kin)


def network(ckpt: Path | None, kin: Path | None) -> tuple[otrain.OConfig, OmniModel, dict]:
    if (ckpt is None) == (kin is None):
        raise ValueError("an omni checkpoint or a rung 2 one")
    if ckpt is not None:
        ck = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)
        if ck.get("weights") != "ema" or "ladder" not in ck.get("config", {}):
            raise ValueError(f"{ckpt}: not an omni run's averaged weights (`train`'s ema_<step>.pt)")
        cfg = run_config(ck["config"])
        tuples = lambda d: {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}  # noqa: E731 (JSON lists)
        net = OmniModel(OmniConfig(model=ForwardConfig(**tuples(ck["model_config"])), **tuples(ck["omni"])))
        net.load_state_dict(ck["model"])
        return cfg, net, {"ckpt": str(ckpt), "step": ck["step"], "ladder": cfg.ladder}
    from casmi.models.forward.score import load_model

    cfg = kinetics_config(kin)
    _, tcfg = load_model(Path(cfg.fwd), torch.device("cpu"))
    model_cfg = cfg.model(tcfg.model)
    net = OmniModel(cfg.omni(model_cfg, otrain.kinetics_adducts(cfg, model_cfg)))
    return cfg, net, otrain.load_kinetics(net, kin) | {"read_as": KIN_NETWORK}


def count(out: Path, cfg: otrain.OConfig, adducts: tuple[str, ...], keys: np.ndarray, log,
          base: Path | None = None, family: list | None = None) -> dict:
    plan = count_plan(out, cfg, adducts, keys, base)
    if plan.reuse:
        return json.loads((out / "count.json").read_text())
    edges, widest, res = plan.edges, plan.widest, {"instances": len(keys)}
    if plan.from_base:
        res |= {"base": str(base), "from_base": plan.from_base}
        log(f"{plan.from_base} of {len(keys)} instances from {base}")
    missing = plan.missing
    if missing.any():
        part = out / "edges_new.npz"
        fit = None
        if family is not None:
            def fit(costs):
                family[0], shape = oshapes.fit_count(family[0], costs, cfg)
                return shape
        res["count"] = count_universe(PackedStore(out / "packed"), PackedSpectra.load(out / "spectra"),
                                      keys[missing], replace(cfg, count_hits=COUNT_HITS), part, log,
                                      otrain.isotope_counter(torch.device("cuda"), adducts), fit,
                                      allow_wider_hits=True)
        new = np.load(part)
        edges[missing] = new["edges"]
        widest = max(widest, int(new["widest"]))
    eff_hits = max(int(COUNT_HITS), int(widest))
    np.savez(out / "edges.npz", keys=keys, edges=edges, widest=np.int64(widest), hits=np.int64(eff_hits))
    if missing.any():
        part.unlink()
    (out / "count.json").write_text(json.dumps(res | {"widest": widest, "basis": count_basis(out, adducts)}, indent=1) + "\n")
    return json.loads((out / "count.json").read_text())


def load_table(out: Path, *, raw_spectra_store: Path | None = None) -> tuple | pl.DataFrame:
    t, queries = pl.read_parquet(out / "table.parquet"), pl.read_parquet(out / "queries.parquet")
    build = json.loads((out / "build.json").read_text())
    if build.get("rows_id") != rows_id(out / "packed"):
        raise ValueError(f"{out} was built over other row ids of its store: re-row it (`mine reorder --tables`) "
                         "or rebuild it")
    cells = read_cells(t, queries)
    if not len(cells.cell):
        return t
    store, spectra = PackedStore(out / "packed"), PackedSpectra.load(out / "spectra")
    source = build.get("store")
    if raw_spectra_store is None and source:
        raw_spectra_store = Path(source)
    degraded = out / "raw_peaks.npy"
    raw = np.load(degraded) if degraded.exists() else odata.store_peak_counts(spectra, raw_spectra_store)
    base = build.get("edges_base")
    return t, cells, queries, store, spectra, raw, Path(base) if base else None


@dataclass
class CountPlan:
    reuse: bool
    instances: int
    missing: np.ndarray | None = None
    edges: np.ndarray | None = None
    widest: int = 0
    from_base: int = 0

    def summary(self) -> dict:
        return {"instances": self.instances, "reuse": self.reuse} | (
            {} if self.reuse else {"from_base": self.from_base, "to_count": int(self.missing.sum())})


def count_plan(out: Path, cfg: otrain.OConfig, adducts: tuple[str, ...], keys: np.ndarray,
               base: Path | None = None) -> CountPlan:
    if cfg.emission != "kinetics":
        raise ValueError("the table's edges are counted under the kinetics emission's rows")
    done = out / "count.json"
    if done.exists() and json.loads(done.read_text()).get("basis") == count_basis(out, adducts):
        check_counted(out, keys)
        return CountPlan(True, len(keys))
    edges, widest, missing = np.zeros(len(keys), np.int64), 0, np.ones(len(keys), bool)
    if base is not None and tuple(adducts) == tuple(otrain.corpus_adducts()):
        have = np.load(base)
        assert int(have["hits"]) == COUNT_HITS, f"{base} was counted at another window cap"
        pos = np.minimum(np.searchsorted(have["keys"], keys), len(have["keys"]) - 1)
        missing = have["keys"][pos] != keys
        edges[~missing] = have["edges"][pos[~missing]]
        widest = int(have["widest"])
    return CountPlan(False, len(keys), missing, edges, widest, int((~missing).sum()))


def check_counted(out: Path, keys: np.ndarray) -> None:
    path = out / "edges.npz"
    assert np.array_equal(np.load(path)["keys"], keys), f"{path} counts other instances than the table's: rebuild it"


def count_basis(out: Path, adducts: tuple[str, ...]) -> dict:
    return {"build": hashlib.sha256((out / "build.json").read_bytes()).hexdigest(), "adducts": list(adducts),
            "count_hits": COUNT_HITS}


@dataclass(frozen=True)
class Read:
    name: str
    path: Path
    kin: bool = False
    amp: torch.dtype = torch.float16

    @classmethod
    def parse(cls, spec: str) -> Read:
        name, sep, rest = spec.partition("=")
        if not sep or not name:
            raise ValueError(f"a read is NAME=PATH or NAME=kin:PATH, optionally @PRECISION: not {spec!r}")
        head, at, precision = rest.rpartition("@")
        amp = PRECISIONS.get(precision) if at else None
        if amp is not None:
            rest = head
        else:
            amp = torch.float16
        if not rest:
            raise ValueError(f"{spec!r}: no checkpoint path")
        kin = rest.startswith("kin:")
        return cls(name, Path(rest.removeprefix("kin:")), kin, amp)


UNREAD = frozenset({
    "steps", "nll_pairs", "rank_pairs", "phase_b", "read_every", "full_read_every", "diag_every", "log_every", "seed",
    "lambdas", "kill_wait", "kill_wait_steps", "kill_nll", "kill_nll_after", "kill_donor", "nll_tol", "run_dir",
    "resume", "ladder", "checkpoint_every", "stop_after", "qce_weight", "gauge_weight", "gauge_share", "cond_dropout", "drop_domain",
    "init", "warm_lr_mult", "warm_lr_warmup", "fast_params", "fast_lr_mult", "schedule", "decay_share", "cull",
    "cull_after", "cull_se", "cull_gain", "cull_trend_se", "cull_reads", "kg_reads", "unit_epochs", "read_epochs",
    "cull_epochs", "unit_donors", "donor_readout_weight", "blocker_readout_weight"})


def graph_key(cfg: otrain.OConfig, net: OmniModel) -> str:
    run = {f.name: getattr(cfg, f.name) for f in fields(cfg) if f.name not in UNREAD}
    own = {f.name: getattr(net.cfg, f.name) for f in fields(net.cfg)}
    return json.dumps({"run": run, "net": own}, sort_keys=True, default=str)


def load_in_place(net: OmniModel, other: OmniModel) -> None:
    if net.cfg != other.cfg:
        raise ValueError("another network structure: it reads under graphs of its own")
    with torch.no_grad():
        net.load_state_dict(other.state_dict())


def read_order(family: list[tuple], reads: list[Read]) -> list[tuple[tuple, Read, bool]]:
    todo = sorted(((m, r) for m in family for r in reads if (r.path, r.kin) == m[:2]), key=lambda mr: str(mr[1].amp))
    return [(m, r, i == 0 or r.amp != todo[i - 1][1].amp) for i, (m, r) in enumerate(todo)]


def score(outs: list[Path], reads: list[Read], without_inverse: bool = False, check: bool = False,
          shapes: Path | bool = False) -> dict | None:
    t0 = time.monotonic()
    log = lambda m: print(f"[{time.monotonic() - t0:7.0f}s] {m}", flush=True)  # noqa: E731
    device = torch.device("cuda")
    names = [n for r in reads for n in (r.name, *((f"{r.name}-noJ",) if without_inverse else ()))]
    if len(set(names)) < len(names):
        raise ValueError(f"two reads share a name (with --without-inverse, -noJ included): {names}")
    if any(r.amp == torch.float32 for r in reads) and not check:
        require_fp32_matmul(device)
    if not check:
        otrain._Bypasses.installed()
    tables, unread = {}, {}
    for out in outs:
        got = load_table(out)
        if isinstance(got, pl.DataFrame):
            print(f"warning: {out} has no cell to read ({int(got['ok'].sum())} of {got.height} rows ok): its reads are "
                  "written unscored", flush=True)
            unread[out] = got
        else:
            tables[out] = got
    networks = list(dict.fromkeys((r.path, r.kin) for r in reads))
    partial = [o for o in outs if any(k.startswith("complement") for k in json.loads((o / "build.json").read_text()).get("inputs", {}))]
    listed = [p for p, k in networks if network_config(None if k else p, p if k else None).readout_list]
    if partial and listed:
        raise ValueError(f"{partial} complete other tables' rows: R's list term of {listed} would read partial lists")
    families: dict[str, list] = {}
    built = {}
    for path, kin in networks:
        b0 = time.monotonic()
        cfg, net, record = network(None if kin else path, path if kin else None)
        built[path, kin] = time.monotonic() - b0
        if without_inverse and net.inverse is None:
            raise ValueError(f"{path}: its network has no J to drop")
        families.setdefault(graph_key(cfg, net), []).append((path, kin, cfg, net, record))
    if check:
        plan, keys = {}, {}
        for family in families.values():
            first, _, cfg, net, _ = family[0]
            for out, (_, cells, _, store, spectra, _, base) in tables.items():
                if out not in keys:
                    rs = odata.QueryReadSet(str(out), store, spectra, cells, cfg.cands)
                    keys[out] = np.unique(keys_of(rs.i_mol, rs.i_spec))
                plan[f"{first} | {out}"] = count_plan(out, cfg, net.cfg.adducts, keys[out], base).summary()
        plan |= {f"unread | {out}": "no cell to read: written unscored" for out in unread}
        log(f"check passed: {len(networks)} networks under {len(families)} compiles, {len(tables)} tables to read")
        for k, v in plan.items():
            log(f"  {k}: {v}")
        return plan
    together = [str(o) for o in outs]
    members = {m[:2]: m for f in families.values() for m in f}
    for read in reads:
        _, _, cfg, _, record = members[read.path, read.kin]
        for out, t in unread.items():
            for drop in (False, True) if without_inverse else (False,):
                name = f"{read.name}-noJ" if drop else read.name
                write_unscored(out, name, t, cfg, record | ({"inverse_dropped": True} if drop else {}), read.amp,
                               together, log)
    if not tables:
        return
    log(f"{len(networks)} networks under {len(families)} compiles")
    handle = torch.cuda.graph_pool_handle()
    for family in families.values():
        n0 = time.monotonic()
        first, _, cfg, net, _ = family[0]
        net = copy.deepcopy(net).to(device)
        sets, counted = {}, {}
        file = None if shapes is True else shapes
        held = [oshapes.load(cfg, file)] if shapes is not False else None
        loaded = None if held is None else held[0]
        for out, (_, cells, _, store, spectra, raw, base) in tables.items():
            rs = odata.QueryReadSet(str(out), store, spectra, cells, cfg.cands)
            counted[out] = count(out, cfg, net.cfg.adducts, np.unique(keys_of(rs.i_mol, rs.i_spec)), log, base, held)
            sets[str(out)] = (rs, out / "edges.npz", raw)
        hits = max(c["widest"] for c in counted.values())
        reader = TableReader(cfg, hits, device, sets, None if held is None else held[0])
        if held is not None and reader.family != loaded:
            oshapes.save(reader.family, file)
            log(f"shape family grown: {file or oshapes.path(reader.family.key)}")
        log(f"{first}: {sum(len(rs.cell) for rs, _, _ in sets.values())} cells in {len(sets)} tables; "
            f"layout {reader.layout}; {len(family)} networks")
        setup = time.monotonic() - n0
        for (path, kin, own_cfg, own, record), read, capture in read_order(family, reads):
            torch.cuda.reset_peak_memory_stats(device)
            graphs, compiled = 0.0, {}
            setup += built.pop((path, kin), 0.0)
            if capture:
                g0, c0 = time.monotonic(), otrain.compile_record()
                reader.graphs(net, lambda: handle, read.amp)
                otrain.prewarm(reader.warm_inputs())
                graphs, compiled = time.monotonic() - g0, otrain.compile_record(c0)
                log(f"{read.name}: graphs {graphs:.1f} s, compile {json.dumps(compiled)}")
            load_in_place(net, own)
            if path != first:
                record = record | {"graphs_of": str(first)}
            for drop in (False, True) if without_inverse else (False,):
                kept = None
                if drop:
                    kept = [p.detach().clone() for p in (net.inverse.out.weight, net.inverse.out.bias)]
                    with torch.no_grad():
                        net.inverse.out.weight.zero_()
                        net.inverse.out.bias.zero_()
                for out, (t, _, queries, *_) in tables.items():
                    r0 = time.monotonic()
                    r = reader(str(out))
                    seconds = {"setup": setup, "graphs": graphs, "read": time.monotonic() - r0,
                               "loader_wait": r["loader_wait_s"]}
                    name = f"{read.name}-noJ" if drop else read.name
                    write_read(out, name, t, queries, sets[str(out)][0], r, reader, own_cfg,
                               record | {"compile": compiled} | ({"inverse_dropped": True} if drop else {}),
                               counted[out], seconds, together, log)
                    graphs = setup = 0.0
                    compiled = {}
                if kept is not None:
                    with torch.no_grad():
                        net.inverse.out.weight.copy_(kept[0])
                        net.inverse.out.bias.copy_(kept[1])
        del reader, net
        torch.cuda.empty_cache()


def write_read(out: Path, name: str, t: pl.DataFrame, queries: pl.DataFrame, rs: odata.QueryReadSet, r: dict,
               reader: TableReader, cfg: otrain.OConfig, record: dict, counted: dict, seconds: dict,
               together: list[str], log) -> None:
    assert r["over"] == 0, "a read batch overflowed"
    lists = r["lists"]
    s = _write_scores(out, name, t, rs.i_cell, r)
    res = _read_record(record, cfg, reader.amp_dtype, together) | {
        "cells": len(rs.cell), "scored": int(np.isfinite(s).sum()), "hits": counted["widest"],
        "reader_hits": reader.hits, "layout": reader.layout, "batches": len(rs.ends), "seconds": seconds,
        "peak_vram_gib": torch.cuda.max_memory_reserved(reader.device) / 2**30}
    if lists is not None:
        res["lists"] = otrain.list_summary(lists)
        pl.DataFrame({"qid": queries["qid"].gather(lists[:, 0].astype(np.int64)), "cells": lists[:, 1].astype(np.int64),
                      "sd": lists[:, 2], "sd_shuffled": lists[:, 3]}).write_parquet(out / "scores" / f"{name}_lists.parquet")
    (out / "scores" / f"{name}.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    log(f"{out} {name}: {json.dumps(res['seconds'], default=float)}")


def write_unscored(out: Path, name: str, t: pl.DataFrame, cfg: otrain.OConfig, record: dict, amp: torch.dtype,
                   together: list[str], log) -> None:
    _write_scores(out, name, t, np.zeros(0, np.int64), nothing_read())
    res = _read_record(record, cfg, amp, together) | {
        "cells": 0, "scored": 0, "batches": 0, "unread": "no ok row with a spectrum to read",
        "seconds": {"setup": 0.0, "graphs": 0.0, "read": 0.0, "loader_wait": 0.0}}
    (out / "scores" / f"{name}.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    log(f"{out} {name}: unscored, no cell to read")


def nothing_read() -> dict:
    nothing = np.zeros(0)
    return {"score": nothing, "r_cell": nothing, "r_list": nothing, "ll": nothing, "prior": {}}


def _write_scores(out: Path, name: str, t: pl.DataFrame, i_cell: np.ndarray, r: dict) -> np.ndarray:
    (out / "scores").mkdir(exist_ok=True)
    s = np.full(t.height, np.nan)
    s[: len(r["score"])] = r["score"]
    t.select(*KEYS).with_columns(score=pl.Series(s).fill_nan(None)).write_parquet(out / "scores" / f"{name}.parquet")
    channels(t, i_cell, r).write_parquet(out / "scores" / f"{name}_channels.parquet")
    return s


def _read_record(record: dict, cfg: otrain.OConfig, amp: torch.dtype, together: list[str]) -> dict:
    return {"network": record, "config": {"ladder": cfg.ladder, "query": cfg.query, "readout": cfg.readout,
                                          "readout_list": cfg.readout_list, "inverse": cfg.inverse,
                                          "emission": cfg.emission, "cands": cfg.cands, "eval_pairs": cfg.eval_pairs},
            "precision": str(amp).removeprefix("torch."), "tables_read_together": together}


def within_formula(t: pl.DataFrame, scores: tuple[str, str] = ("score", "score_non_np")) -> pl.DataFrame:
    return reordered(t, RANKS, scores, GROUP)


def w1_view(cache: Path = OUT / "w1_view.parquet") -> tuple[pl.DataFrame, pl.DataFrame]:
    from casmi.core.receipt import file_digest

    queries = read_queries(e2s_eval.SPLIT_QUERIES)
    inputs = {n: getattr(e2s_eval, n) for n in ("POOL", "STAGE1", "SERVED", "W1_SHORT")}
    digests = {n: file_digest(p) for n, p in inputs.items()} | {"top": e2s_eval.TOP}
    record = cache.with_suffix(".json")
    if cache.exists() and record.exists() and json.loads(record.read_text()) == digests:
        return pl.read_parquet(cache), queries
    w1 = _w1_view()
    tmp = cache.with_suffix(".tmp.parquet")
    w1.write_parquet(tmp)
    tmp.replace(cache)
    record.write_text(json.dumps(digests, indent=1) + "\n")
    return w1, queries


def _w1_view() -> pl.DataFrame:
    view, short, _ = shortlist_view(*stage2_shortlist(e2s_eval.POOL, e2s_eval.STAGE1, e2s_eval.TOP))
    served = pl.scan_parquet(e2s_eval.SERVED).select(*KEYS, *RANKS).join(view.lazy().select(KEYS), on=KEYS,
                                                                         how="semi").collect()
    w1 = e2s_eval.attach(view.drop(*RANKS), served)
    formula = pl.read_parquet(e2s_eval.W1_SHORT, columns=[*KEYS, "formula"])
    w1 = w1.join(formula, on=KEYS, how="left", maintain_order="left").with_columns(short=pl.Series(short))
    assert w1.filter("short")["formula"].null_count() == 0, "a shortlist row without its formula"
    return w1


def headline(w1: pl.DataFrame, queries: pl.DataFrame, scores: dict[str, pl.DataFrame], reference: str | None,
             context: dict[str, pl.DataFrame] | None = None) -> dict:
    systems, cover = {"W1": w1}, {}
    short = w1.filter("short")
    for name, s in (scores | (context or {})).items():
        moved = e2s_eval.attach(short.select(*KEYS, "formula", "is_true", *RANKS), s.select(*KEYS, "score", "score_non_np"))
        cover[name] = e2s_eval.coverage(moved)
        systems[name] = w1.update(within_formula(moved).select(*KEYS, *RANKS), on=KEYS)
    tables = {n: cell_report(c, queries, "rank_score", 1.0, "midrank")[0] for n, c in systems.items()}
    meta = queries.select(pl.col("qid").cast(pl.UInt32), "pool", "cls")
    rr = {n: meta.join(e2s_eval.expected_rr(c), on="qid", how="left").with_columns(pl.col("rr").fill_null(0.0))
          for n, c in systems.items()}
    rng = np.random.default_rng(0)
    pairs = {(n, "W1") for n in systems if n != "W1"} | {(n, r) for n in scores for r in rivals(scores, reference, context)
                                                          if r != n}
    return {
        "coverage": cover,
        "headline": {e2s_eval.HEADLINE.format(share=NON_NP_SHARE, ties=ties):
                     {n: cell_report(c, queries, "rank_score", 1.0, ties)[1] for n, c in systems.items()} for ties in TIES},
        "cells": {n: tab.select("pool", "cls", "n", "recall", "mrr", "mrr_w", "top1").to_dicts() for n, tab in tables.items()},
        "paired": {f"{a} - {b}": e2s_eval.paired(rr[a].join(rr[b].select("qid", rr_ref="rr"), on="qid"), rng)
                   for a, b in sorted(pairs)},
    }


def rivals(scores: dict, reference: str | None, context: dict | None) -> list[str]:
    return [*([reference] if reference else []), *(context or {})]


def same_formula(t: pl.DataFrame, scores: dict[str, pl.DataFrame], reference: str | None,
                 context: dict[str, pl.DataFrame]) -> dict:
    meta = pl.read_parquet(QUERIES, columns=["qid", "pool", "cls"])
    rows = t.select(*KEYS, "formula", "is_true", *e2s_eval.REFERENCES["W1"])
    out = {n: e2s_eval.same_formula(rows, s, e2s_eval.REFERENCES["W1"], meta) for n, s in scores.items()}
    per = {n: per_query(e2s_eval.attach(rows, s.select(*KEYS, "score"))
                        .with_columns(e2s_eval.last("score")), "score").join(meta, on="qid")
           for n, s in (scores | context).items()}
    rng = np.random.default_rng(0)
    out["paired"] = {f"{n} - {r}": e2s_eval.paired(per[n].join(per[r].select("qid", rr_ref="rr"), on="qid"), rng)
                     for n in scores for r in rivals(scores, reference, context) if r != n}
    return out


def report(out: Path, names: list[str], reference: str | None, subset: pl.Series | None = None,
           with_headline: bool = True) -> dict:
    t = pl.read_parquet(out / "table.parquet")
    if subset is not None:
        t = t.filter(pl.col("qid").is_in(subset.cast(pl.UInt32).implode()))
    scores = {n: e2s_eval.read_scores(out / "scores" / f"{n}.parquet") for n in names}
    context = {c: t.select(*KEYS, score=pl.col(c).cast(pl.Float64), score_non_np=pl.col(c).cast(pl.Float64))
               for c in e2s_eval.REFERENCES["W1"]}
    result = {"same_formula": same_formula(t, scores, reference, context)}
    if not with_headline:
        return result
    w1, queries = w1_view()
    if subset is not None:
        queries = queries.filter(pl.col("qid").cast(pl.UInt32).is_in(subset.cast(pl.UInt32).implode()))
    return result | {"headline": headline(w1, queries, scores, reference, context)}


def self_check() -> dict:
    w1, queries = w1_view()
    own = w1.filter("short").select(*KEYS, score="rank_score", score_non_np="rank_score_non_np")
    r = headline(w1, queries, {"W1 by itself": own}, None)
    value = r["headline"][e2s_eval.HEADLINE.format(share=NON_NP_SHARE, ties="midrank")]["W1 by itself"]
    return {"headline": value, "expected": e2s_eval.W1_HEADLINE, "ok": round(value, 4) == e2s_eval.W1_HEADLINE,
            "paired_max_abs": max(abs(c["diff"]) for c in r["paired"]["W1 by itself - W1"].values())}


def show(result: dict) -> None:
    h = result.get("headline", {"headline": {}, "paired": {}})
    for definition, by in h["headline"].items():
        print(f"{definition}: " + "  ".join(f"{n} {v:.4f}" for n, v in by.items()))
    for pair, cells in h["paired"].items():
        print(f"\nheadline, paired per query ({e2s_eval.PER_QUERY}): {pair}")
        e2s_eval.show_paired(cells)
    for name, by in result["same_formula"].items():
        if name == "paired":
            continue
        print(f"\nsame formula, {name}: {e2s_eval.SAME_FORMULA}")
        cells = by["all"]["cells"]
        keys = [k for k in cells["score"] if k != "all"] + ["all"]
        print(" " * 14 + " ".join(f"{k:>10}" for k in keys))
        for col, row in cells.items():
            print(f"  {col:<12}" + " ".join(f"{row[k]['rr25'] if row[k]['rr25'] is not None else float('nan'):10.4f}"
                                           for k in keys))
    for pair, cells in result["same_formula"].get("paired", {}).items():
        print(f"\nsame formula, paired per query: {pair}")
        e2s_eval.show_paired(cells)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("build", "degrade", "score", "report"))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shortlist", type=Path, help="build: a bench series panel's issued shortlist (with --panel)")
    ap.add_argument("--panel", type=Path, help="build: the panel's input directory (input-v1: answers, input/)")
    ap.add_argument("--roster", choices=("enveda", "np"), help="build: the panel population's served-roster rows "
                    "(with --panel, instead of --shortlist)")
    ap.add_argument("--sample", type=int, default=127, help="build --roster: the other identities per query")
    ap.add_argument("--all-formulas", action="store_true",
                    help="build: every shortlist row, all formulas (with --out elsewhere than the default)")
    ap.add_argument("--complement", type=Path, action="append", default=[],
                    help="build --all-formulas: leave out the rows this table scores through the same spectra "
                         "(repeatable; their scores complete the read)")
    ap.add_argument("--source", type=Path, help="degrade: the build whose spectra --out reads degraded")
    ap.add_argument("--floor", type=float, help="degrade: drop peaks under this fraction of the base peak")
    ap.add_argument("--cap", type=int, help="degrade: keep each spectrum's strongest peaks, at most this many")
    ap.add_argument("--read", action="append", default=[], type=Read.parse,
                    help="score: NAME=PATH (an omni run's ema_<step>.pt) or NAME=kin:PATH (a rung 2 kinetics "
                         f"checkpoint, read as {KIN_NETWORK}), optionally @bf16, @fp16 or @fp32 (default the "
                         "device's autocast: bf16 where native, else fp16; fp32 a reference read); repeat for more")
    ap.add_argument("--table", action="append", type=Path, default=[],
                    help="score: a table to read (a build's directory; repeat for more, all read under one shape "
                         "family); default --out")
    ap.add_argument("--name", action="append", default=[], help="report: one per score")
    ap.add_argument("--without-inverse", action="store_true", help="score: also read with J zeroed, as <name>-noJ")
    ap.add_argument("--shapes", type=Path, nargs="?", const=True, default=False,
                    help="score: read under a shape family (`casmi.models.omni.shapes`): this file, or bare its default path "
                         "under the cache; default none, every read's shapes fitted to its tables alone")
    ap.add_argument("--check", action="store_true",
                    help="score: make every check the read makes before reading, on the host (no GPU, nothing "
                         "written), and exit: what `scripts/omni/snap_submit.py` runs before it queues a score")
    ap.add_argument("--reference", help="report: the name every other score is paired against")
    ap.add_argument("--self-check", action="store_true", help="report: W1 reordered by its own scores is W1")
    ap.add_argument("--queries", type=Path, help="report: a parquet whose qid column is the queries to read")
    ap.add_argument("--headline", action=argparse.BooleanOptionalAction, default=True,
                    help="report: also the headline (W1's view: about 9 GB resident to build when its cache is stale)")
    args = ap.parse_args()
    args.workers = compile_cache.pool_size(args.workers)
    start = time.monotonic()
    if args.stage == "build":
        if args.panel is not None and (args.shortlist is None) == (args.roster is None):
            ap.error("a panel build takes --shortlist or --roster")
        if args.panel is None and (args.shortlist is not None or args.roster is not None):
            ap.error("--shortlist and --roster build a panel: they take --panel")
        if args.panel is not None and args.out == OUT:
            ap.error("a panel build goes elsewhere than W1's table (--out)")
        if args.roster is not None:
            build_roster_panel(args.out, args.roster, args.panel, args.sample, args.workers)
        elif args.panel is not None:
            build_panel(args.out, args.shortlist, args.panel, args.workers)
        else:
            if args.all_formulas and args.out == OUT:
                ap.error("an all-formula table goes elsewhere than the truth-formula one (--out)")
            if args.complement and not args.all_formulas:
                ap.error("--complement completes an --all-formulas table")
            build(args.out, args.workers, args.all_formulas, tuple(args.complement))
    elif args.stage == "degrade":
        if args.source is None or args.out == OUT:
            ap.error("degrade reads --source into a new --out")
        print(json.dumps(degrade(args.source, args.out, args.floor, args.cap)))
    elif args.stage == "score":
        if not args.read:
            ap.error("score takes at least one --read")
        score(list(dict.fromkeys(args.table or [args.out])), args.read, args.without_inverse, args.check,
              args.shapes)
    elif args.self_check:
        result = self_check()
        print(json.dumps(result))
        (args.out / "self_check.json").write_text(json.dumps(result, indent=1) + "\n")
        if not result["ok"] or result["paired_max_abs"]:
            raise SystemExit("self-check failed")
    else:
        names = list(dict.fromkeys([*args.name, *([args.reference] if args.reference else [])]))
        subset = pl.read_parquet(args.queries, columns=["qid"])["qid"] if args.queries else None
        result = report(args.out, names, args.reference, subset, args.headline)
        show(result)
        result |= {"queries": str(args.queries) if args.queries else None, "seconds": time.monotonic() - start,
                   "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}
        tag = (f"_{args.queries.stem}" if args.queries else "") + ("" if args.headline else "_same_formula")
        (args.out / f"report_{'_'.join(names)}{tag}.json").write_text(json.dumps(result, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
