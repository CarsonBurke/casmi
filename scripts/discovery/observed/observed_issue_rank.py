"""Order all proposed structures before consulting any outcome.

The entire input is a signed, query-major array of scores, one physical
representative per visible inventory entry. Formula evidence uses only
observations from observed_search. Inventory partition functions here are exact.
"""

from __future__ import annotations

import argparse
import io
import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from scripts.discovery import observed_issue as issue
from scripts.discovery import refit_catalogue_build as catalogue
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_bank_keys, rel_issue
from scripts.discovery.refit_model_data import require

POLICIES = ("native", "evidence", "conditional")
DEPTH = 128
KEY_TABLES = {
    "key_rows": "cd28c334c66aaee5fda2f214fc7b3b32fee6853fecd2b747e1bf54a097952685",
    "key": "d204ca11b00ae1a9c3cc28bc83a15c5fffaa2189909c7d75df723ce31465fbab",
}
FIELDS = dict(
    sid=np.int32,
    positions=np.int64,
    groups=np.int32,
    scores=np.float64,
    native=np.float32,
    fingerprint=np.float32,
    learned=np.float32,
)


@dataclass(frozen=True, slots=True, eq=False)
class Menu:
    role: str
    policy: str
    ids: np.ndarray
    sha256: str
    sid: np.ndarray
    positions: np.ndarray
    groups: np.ndarray
    scores: np.ndarray
    native: np.ndarray
    fingerprint: np.ndarray
    learned: np.ndarray

    @property
    def valid(self):
        return self.sid >= 0


def policies(native, size, prob):
    """Native and two exact alternatives with owner-local offsets, in fixed order."""
    require(
        native.ndim == size.ndim == prob.ndim == 1
        and len(size) == len(prob)
        and size.sum() == len(native)
        and (size > 0).all()
        and np.isfinite(native).all()
        and (prob > 0).all()
        and (not len(native) or abs(prob.sum() - 1.0) < 1e-9),
        "unusable support or probability",
    )
    x = native.astype(np.float64, copy=False)
    if not len(x):
        return x, x, x
    first = np.r_[np.int64(0), size.cumsum()[:-1]]
    maxima = np.maximum.reduceat(x, first)
    total = np.add.reduceat(np.exp(x - np.repeat(maxima, size)), first)
    log_z = maxima + np.log(total)
    log_p = np.log(prob)
    return x, x + np.repeat(log_p - np.log(size), size), x + np.repeat(log_p - log_z, size)


def prefix(row, depth, banned=()):
    """Certify the selected prefix by counting rivals at its exact final boundary."""
    require(depth > 0, "empty depth")
    if banned:
        row = row.copy()
        row[list(banned)] = -np.inf
    take = min(depth, len(row) - len(banned))
    if not take:
        return np.empty(0, np.int64)
    order = rel_issue.top(row, take)
    price = row[order]
    # Independent verification takes linear time even for the heaviest owner.
    last = order[-1]
    before = np.count_nonzero(row > price[-1]) + np.count_nonzero(row[:last] == price[-1])
    require(
        len(order) == take
        and before == take - 1
        and np.isfinite(price).all()
        and ((price[1:] < price[:-1]) | ((price[1:] == price[:-1]) & (order[1:] > order[:-1]))).all(),
        "uncertified order",
    )
    return order


def witnesses(rows):
    """Only candidate identities. Never infer a metric tie from a shared skeleton."""
    keyrows, keys = map(catalogue._read, KEY_TABLES)
    at = np.minimum(np.searchsorted(keyrows, rows), len(keyrows) - 1)
    words = keys[at]
    unknown = keyrows[at] != rows
    if unknown.any():
        exact, _, cold = catalogue._keys(rows[unknown])
        if cold:
            # A charged form may share a certificate across different formulas.
            # Only genuinely missing certificates use the persistent key store.
            from casmi.compile_cache import grant
            from casmi.e2s.isomers import IsomerStore

            missing = exact == b""
            store = IsomerStore(catalogue.ISO, unmasked=True)
            exact[missing] = store.metric_keys(rows[unknown][missing], workers=grant())
        words[unknown] = exact
    require(np.all(words != b""), "missing candidate key")
    return words


def repeats(sid, skeleton, resolve=witnesses):
    """Return the later occurrence of every repeated key in each proposal."""
    owner, rows = rel_bank_keys.ambiguous(sid, skeleton)
    if not len(rows):
        return [], 0
    physical, ix = np.unique(rows, return_inverse=True)
    keys = resolve(physical)[ix]
    require(np.all(keys != b""), "missing certificate")
    # The certificate pass returned skeleton order. Recover the issuing rank.
    rank = (sid[owner] == rows[:, None]).argmax(1)
    ordered = np.lexsort((rank, keys, owner))
    a, b = ordered[:-1], ordered[1:]
    remove = b[(owner[a] == owner[b]) & (keys[a] == keys[b])]
    return list(zip(owner[remove].tolist(), rank[remove].tolist(), strict=True)), len(rows)


def order(bank, layout, z, skeleton, *, depth=DEPTH, resolve=witnesses):
    """Pure ranking operator for either production arrays or the frozen FP32 release."""
    n = len(bank.ids)
    require(
        z.shape == (len(issue.CHANNELS), layout.offsets[-1])
        and z.dtype == np.float32
        and depth > 0
        and len(skeleton) > (int(bank.sid[-1]) if layout.rows else -1),
        "score layout or physical certificate mismatch",
    )
    outputs = {
        k: np.full((len(POLICIES), n, depth), -1 if np.issubdtype(dt, np.integer) else 0, dt)
        for k, dt in FIELDS.items()
    }
    routes = bank.search.routes
    pending = {i: list(range(len(POLICIES))) for i in range(n)}
    banned = {}
    passes = 0
    while pending:
        passes += 1
        for i, chosen in pending.items():
            a, b = layout.offsets[i : i + 2]
            selected = layout.routes[slice(*layout.route_off[i : i + 2])]
            values = policies(z[0, a:b], routes.visible[selected], routes.probability[selected])
            stops = layout.slot[slice(layout.route_off[i] + 1, layout.route_off[i + 1] + 1)]
            for j in chosen:
                excluded = banned.setdefault((j, i), set())
                p = prefix(values[j], depth, excluded)
                pos = a + p
                # Map only the prefix back to the physical bank, never a full owner x bank matrix.
                local = np.searchsorted(stops, pos, side="right")
                g = layout.route_off[i] + local
                slots = layout.starts[g] + pos - layout.slot[g]
                for key, x in (
                    ("positions", pos),
                    ("sid", bank.sid[slots]),
                    ("groups", routes.group[selected[local]]),
                    ("scores", values[j][p]),
                    *((lab, z[c, pos]) for c, lab in enumerate(issue.CHANNELS)),
                ):
                    out = outputs[key][j, i]
                    out[: len(p)] = x
                    if len(p) < depth:
                        out[len(p) :] = -1 if key in ("sid", "groups", "positions") else 0
        again, ambiguous = repeats(outputs["sid"].reshape(-1, depth), skeleton, resolve)
        pending = {}
        for ij, k in again:
            j, i = divmod(ij, n)
            missing = int(outputs["positions"][j, i, k] - layout.offsets[i])
            require(missing >= 0 and missing not in banned[j, i], "duplicate removal stalled")
            banned[j, i].add(missing)
            pending.setdefault(i, set()).add(j)
    return outputs, dict(passes=passes, ambiguous=ambiguous, removed=sum(map(len, banned.values())))


def summarize(out, layout):
    counts = np.diff(layout.offsets)
    result = dict(
        owners=len(counts),
        served=int((counts > 0).sum()),
        positions=int(counts.sum()),
        groups=len(layout.routes),
        active_quantiles=np.quantile(counts, [0, 0.5, 0.9, 1]).tolist(),
    )
    result["leader"] = {}
    result["agreement"] = {}
    for j, name in enumerate(POLICIES):
        score = out["scores"][j]
        multi = out["sid"][j, :, 1] >= 0
        result["leader"][name] = dict(
            retained=int((out["sid"][j] >= 0).sum()),
            margin_median=float(np.median(score[multi, 0] - score[multi, 1])) if multi.any() else None,
        )
    for a, b in combinations(range(len(POLICIES)), 2):
        x, y = out["sid"][[a, b], :, :25]
        xg, yg = out["groups"][[a, b], :, 0]
        live = x[:, 0] >= 0
        hits = ((x[:, :, None] == y[:, None, :]) & (x[:, :, None] >= 0)).any(2)
        result["agreement"][f"{POLICIES[a]} vs {POLICIES[b]}"] = dict(
            first=int(((x[:, 0] == y[:, 0]) & live).sum()),
            first_inventory=int(((xg == yg) & live).sum()),
            common_25=int(hits.sum()),
            issued_25=int((x >= 0).sum()),
        )
    return result


def binding(role, search, tape, bank):
    require(role in issue.ROLES and search == bank.search.sha256 and len(tape) == 64, "wrong menu authority")
    return dict(
        schema="casmi.discovery.observed-menu.v1",
        role=role,
        search=search,
        bank=bank.sha256,
        tape=tape,
        owners=data.sha(bank.ids),
        n=len(bank.ids),
        policies=list(POLICIES),
        depth=DEPTH,
        sources={m.__name__: data.digest(m.__file__) for m in (issue, catalogue, rel_bank_keys, rel_issue)},
        issuer=data.digest(__file__),
        skeleton=catalogue.PINS["skel"],
        tables=KEY_TABLES,
        allow_promotion=False,
    )


def publish(root, proof, out, report, scope):
    require(not root.exists() and not root.is_symlink(), "already issued")
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "menu"
        stage.mkdir()
        blob = stage / "menu.npz"
        np.savez(blob, **out)
        doc = dict(
            binding=proof,
            sha256=data.digest(blob),
            report=report,
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        stage.rename(root)
    return data.digest(root / "receipt.json")


def open_all(role, search, tape, pin):
    """Require all three role-specific pins, including signed scores, before returning any menu."""
    bank, layout, z = issue.tape(role, search, tape)
    root = issue.ROOT / role / "menu"
    raw = rel_issue._read(root / "receipt.json", pin, 64 * 1024)
    doc = json.loads(raw)
    require(doc["binding"] == binding(role, search, tape, bank), "different physical or score release")
    shape = (len(POLICIES), len(bank.ids), DEPTH)
    raw = rel_issue._read(root / "menu.npz", doc["sha256"], 48 * int(np.prod(shape)) + 65536)
    with np.load(io.BytesIO(raw), allow_pickle=False) as x:
        arrays = {k: x[k] for k in FIELDS}
    for k, v in arrays.items():
        require(v.dtype == FIELDS[k] and v.shape == shape, "wrong menu type or shape")
        v.flags.writeable = False
    menus = {
        policy: Menu(role, policy, bank.ids, pin, **{k: v[j] for k, v in arrays.items()})
        for j, policy in enumerate(POLICIES)
    }
    return bank, layout, z, menus


def load(role, search, tape, pin, policy="evidence"):
    require(policy in POLICIES, "unknown ordering")
    return open_all(role, search, tape, pin)[-1][policy]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=issue.ROLES)
    p.add_argument("--search", required=True)
    p.add_argument("--tape", required=True)
    args = p.parse_args()
    root = issue.ROOT / args.role / "menu"
    require(not root.exists() and not root.is_symlink(), "already issued")
    with usage.Scope() as scope:
        bank, layout, z = issue.tape(args.role, args.search, args.tape)
        proof = binding(args.role, args.search, args.tape, bank)
        for name, sha in KEY_TABLES.items():
            require(catalogue.sha(catalogue.ISO / f"{name}.npy") == sha, "changed sparse certificate index")
        out, audit = order(bank, layout, z, catalogue._read("skel"))
        report = dict(summarize(out, layout), audit=audit)
        require(proof == binding(args.role, args.search, args.tape, bank), "issuer changed")
        print("Ordered", publish(root, proof, out, report, scope), flush=True)
    print(json.dumps(report), usage.process(), scope.report())


if __name__ == "__main__":
    main()
