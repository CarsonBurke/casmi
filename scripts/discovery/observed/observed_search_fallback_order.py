"""Issue ordered prefixes for every previously missing owner before target attachment."""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import observed_bundle as bundle
from scripts.discovery import observed_early_apply as apply
from scripts.discovery import observed_early_issue as source
from scripts.discovery import observed_early_rank as ranking
from scripts.discovery import observed_early_stream as stream
from scripts.discovery import observed_search_fallback_inputs as inputs
from scripts.discovery import observed_search_fallback_score as score
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PIN = "d0c27f854756738be1e16eb9cbc167665b5b5efe34664e7ac637c46e6fa6d304"
PRODUCTS = "a0865ede1cf68a84c504eb1b13138ad5e497d3d2ec50982d031d2e2ada5df44e"


def proof():
    return dict(
        schema="casmi.discovery.charge-partition.orders.v1",
        previous=PRODUCTS,
        source=PIN,
        scoring=score.proof(),
        assets=source.PINS,
        issuer=data.digest(__file__),
        modules={
            m.__name__: data.digest(m.__file__)
            for m in (
                apply,
                source,
                stream,
                bundle,
                stream.observed_sites,
                stream.rel_sites,
                ranking,
                ranking.rank,
            )
        },
        allow_promotion=False,
    )


def order(scope):
    binding = proof()
    bank, layout, selected, z, table, correction = score.load(PIN)
    w = source.basis.load_weights()
    used = np.unique(bank.sid // stream.TILE)
    graph, public, report = apply.project(
        {inputs.ROLE: apply.Axis(bank.sid, layout, table)},
        w[-12:],
        source.ASSETS,
        source.PINS,
        workers=grant(),
        read=partial(stream.stream, selected=set(used)),
    )
    print(report, flush=True)
    identity = bundle.Certificates(source.ASSETS / "identity", source.PINS["identity"])
    arrays = {}
    audit = {}
    for i, name in enumerate(inputs.TREATMENTS):
        out, audit[name] = ranking.order(
            bank,
            layout,
            z[i : i + 1],
            graph[inputs.ROLE],
            public,
            w[0],
            identity,
            identity.resolve,
            arms=("products",),
            adjustment={"products": correction},
        )
        arrays.update({name + "_" + k: x[0] for k, x in out.items()})
    original = arrays["intact_sid"]
    revised = arrays["partition_sid"]
    report.update(
        blocks=len(used),
        top_changes=int((original[:, 0] != revised[:, 0]).sum()),
        gate_changes=int(np.any(original != revised, axis=1).sum()),
        mean_abs_price_change=float(np.abs(z[0] - z[1]).mean()),
        audit=audit,
    )
    require(binding == proof(), "producer changed")
    print(report, flush=True)
    inputs.write(
        "orders",
        dict(**arrays, selected=selected, ids=bank.ids),
        dict(proof=binding, report=report, bank=bank.sha256),
        scope,
    )


def load(pin):
    doc, path = inputs.path("orders", pin)
    require(doc["proof"] == proof(), "different prefix design")
    bank, layout, selected, *_ = score.load(PIN)
    with np.load(path, allow_pickle=False) as f:
        require(
            doc["bank"] == bank.sha256
            and np.array_equal(f["ids"], bank.ids)
            and np.array_equal(f["selected"], selected),
            "wrong physical order",
        )
        out = {}
        for name in inputs.TREATMENTS:
            m = SimpleNamespace(**{k: f[name + "_" + k] for k in ranking.FIELDS})
            require(
                np.array_equal(m.gate, m.scores)
                and np.array_equal(m.sid >= 0, m.groups >= 0)
                and np.array_equal((m.sid >= 0).any(1), np.diff(layout.offsets) > 0),
                "changed decisions",
            )
            out[name] = m
    return bank, layout, selected, out


if __name__ == "__main__":
    with usage.Scope() as job:
        order(job)
