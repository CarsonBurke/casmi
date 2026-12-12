"""Render a single v13 evidence module with the actual signed Duplex front end."""

import inspect

from scripts.discovery import (
    inverse_live,
    observed_search,
    observed_writer_score,
    panel_spectra,
    refit_spectra_features,
    retrieval_overlay,
    retrieval_v13_bits,
)
from scripts.discovery.refit_model_data import require

EXTRA = """
import mmap
import polars as pl
from functools import lru_cache
from heapq import heappush, heapreplace
from itertools import groupby
from numba import njit
from casmi import cache, chem
from casmi.chem import parse_adduct
from casmi.inverse import fingerprint
from casmi.queries import read_queries
from casmi.spectra import AdductVocab, MAX_CE_VALUES
"""

MAIN = """
def resolve(root):
    paths = []
    for pattern in ("casmi-discovery-inverse/*/duplex/1",
                    "models/casmi-discovery-inverse/*/duplex/1",
                    "models/*/casmi-discovery-inverse/*/duplex/1"):
        for p in Path(root).glob(pattern):
            if (p / "inverse.json").is_file() and hashlib.sha256((p / "inverse.json").read_bytes()).hexdigest() == MARKER:
                paths.append(p / "inverse.pt")
    require(len(paths) == 1, "expected one pinned Duplex")
    return paths[0]


def inputs(raw_test, queries_path):
    ids, observed, _, batch = read(raw_test, VOCAB)
    queries = read_queries(queries_path).select(pl.col("qid").cast(pl.Int64), "molecule_id")
    mapping = queries.join(pl.DataFrame({"molecule_id":ids}).with_row_index("owner"),
                           on="molecule_id",how="left",validate="1:1")
    require(not mapping["owner"].null_count(), "missing raw test acquisition")
    counts = np.zeros(len(ids), np.int64)
    if batch is None:
        idx, weights = np.empty(0, np.int32), np.empty(0, np.float32)
    else:
        ptr, idx, weights = spectral_features(batch)
        counts[observed > 0] = np.diff(ptr)
    return mapping, (np.r_[0, counts.cumsum()], idx, weights)


def key_index(slots, mapping):
    data = slots.select(pl.col("qid").cast(pl.Int64), "smiles")
    unique = data["smiles"].unique(maintain_order=True)
    addresses = (data.join(mapping.select("qid","owner"), on="qid", how="left", validate="m:1", maintain_order="left")
        .join(unique.to_frame().with_row_index("drawing"),on="smiles", how="left", validate="m:1", maintain_order="left"))
    require(not any(addresses.null_count().row(0)), "unmapped v13 candidate")
    return unique, addresses["owner"].to_numpy(), addresses["drawing"].to_numpy()


@torch.inference_mode()
def prices(path, sparse, packed, owner, drawing):
    model = restore(path, WEIGHTS)
    active = np.diff(sparse[0]) > 0
    layout = SimpleNamespace(offsets=np.r_[0, np.cumsum(active)])
    q = encode(model, sparse, layout)
    engine = Structure(model, q, unpack)
    return engine(packed, owner, drawing).astype(np.float64)


def evidence(slots, scores, *, queries_path, query_store_dir, raw_test, input_root, workers):
    if not slots.height:
        return np.empty(0, np.float64), None
    path = resolve(input_root)
    mapping, sparse = inputs(raw_test, queries_path)
    names, owner, drawing = key_index(slots, mapping)
    packed, valid = pack(names, workers=max(1, min(int(workers), 4)))
    delta = prices(path, sparse, packed, owner, drawing)
    # Abstain for the entire owner if one malformed drawing has no representation.
    if not valid.all():
        delta[np.isin(owner, np.unique(owner[~valid[drawing]]))] = 0
    return delta, None
"""


def render():
    source = inspect.getsource
    writer = observed_search.live_writer
    fe = refit_spectra_features
    bits = retrieval_v13_bits
    score = observed_writer_score
    code = [
        retrieval_overlay.render().decode(),
        EXTRA,
        'MARKER = "680f4307d42ca54e9434d888c6558c87250168cc558a5d58c504f6c22ec65342"',
        'WEIGHTS = "664a488f818504f1230f168f48887a5ecf33d408c17d67519b5d7cfbd6c14de8"',
        f"VOCAB = {inverse_live.adducts()!r}",
        f"_RAW = set({sorted(writer._RAW)!r})",
        f"_OPTIONAL = set({sorted(writer._OPTIONAL)!r})",
        f"MAX_TOKENS = {fe.MAX_TOKENS}",
        f"BASE = np.array({fe.BASE.tolist()!r},np.int64)",
        f"BUDGET = np.array({fe.BUDGET.tolist()!r},np.int64)",
        source(panel_spectra.TrainingBatch).split("    @property\n    def adducts")[0],
        f"panel_spectra = SimpleNamespace(TrainingBatch=TrainingBatch, ADDUCTS_SHA={panel_spectra.ADDUCTS_SHA!r})",
        source(writer._require),
        source(writer._groups),
        source(inverse_live.acquisitions),
        source(observed_search.read)
        .replace("inverse_live.adducts()", "VOCAB")
        .replace("live_writer._RAW", "_RAW")
        .replace("inverse_live.acquisitions", "acquisitions"),
        source(fe._adducts),
        source(fe._add),
        source(fe._fine),
        source(fe._spectrum),
        source(fe._encode),
        source(fe.encode).replace("def encode(", "def spectral_features("),
        source(bits._announce),
        source(bits.gather),
        source(bits.pack),
        f"PACKED = {score.PACKED}",
        source(score._vector),
        source(score.plan),
        source(score.Structure).replace("query.size(1) == WIDTH", "query.size(1) == 10240"),
        MAIN,
    ]
    require(score.TILE == 8192 and fe.WIDTH == 65536, "wrong tile or measurement width")
    raw = "\n".join(code).encode()
    compile(raw, "discovery_provider.py", "exec")
    return raw
