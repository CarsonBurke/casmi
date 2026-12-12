"""Opt-in complete Direct rosters for the private V35 serving store.

Authenticate the supplied producers and model packages as for LiveStore.
Width and physical edge checks belong to WideLiveReader, where accepted
acquisitions are known. No fallback candidate participates in scoring.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from casmi.metric import MAX_RANK
from scripts.discovery.direct_issue import DirectIssuer
from scripts.v35 import live_roster, submit_contract
from scripts.v35.live_store import LiveStore
from scripts.v35.live_wide import WideLiveReader


def _offers(raw, inverse, writer, search, issuer):
    """Detach complete scalar rows before querying the next acquisition owner."""
    for (name,), group in raw.group_by("molecule_id", maintain_order=True):
        observed = inverse.query(tuple(group.iter_rows(named=True)), writer=writer, search=search)
        keys = observed.slate.keys
        distinct = set(keys)
        if (
            len(distinct) != len(keys)
            or observed.drawings.keys() != distinct
            or observed.evidence.keys() != distinct
            or not all(map(submit_contract._canonical, keys))
        ):
            raise ValueError("Incomplete or duplicate canonical slate")
        if not keys:
            continue
        # The full slate sets the relative maxima and determines the issuer's
        # source branch. Never rank, cut, or score pieces independently.
        values = issuer.score(observed.slate, observed.evidence)
        if (
            not isinstance(values, np.ndarray)
            or values.dtype != np.float64
            or values.shape != (len(keys),)
            or not np.isfinite(values).all()
        ):
            raise ValueError("Expected finite float64 Direct scores on the complete slate")
        for key, score in zip(keys, values, strict=True):
            drawing = observed.drawings[key]
            if not isinstance(drawing, str):
                raise ValueError("Expected a literal drawing")
            yield name, key, drawing, float(score)


class WideLiveStore(LiveStore):
    """Use inside a single context for scoring and local CSV issuance."""

    def score(
        self,
        observations: pl.DataFrame,
        *,
        inverse,
        writer,
        search,
        issuer: DirectIssuer,
        reader: WideLiveReader,
        challenger="full",
    ) -> live_roster.Roster:
        if not isinstance(issuer, DirectIssuer) or not isinstance(reader, WideLiveReader):
            raise ValueError("Expected DirectIssuer and WideLiveReader")
        with self._exclusive():
            key_of = self.key_of
            raw, acquired = live_roster._acquisitions(observations)
            slots = pl.DataFrame(
                _offers(raw, inverse, writer, search, issuer),
                schema={
                    "molecule_id": pl.String,
                    "key": pl.String,
                    "smiles": pl.String,
                    "direct": pl.Float64,
                },
                orient="row",
            ).with_row_index("slot")
            if slots.is_empty():
                raise ValueError("No acquisition has a retained candidate")
            view, bound = live_roster._bind(slots, self._view, self._rows_of, key_of)
            names = bound["molecule_id"]
            owners = tuple(names.unique(maintain_order=True))
            if owners != acquired:
                raw = raw.filter(pl.col("molecule_id").is_in(owners))
            result = reader.score(
                raw,
                view,
                names,
                bound["store_row"].to_numpy(),
                keys=bound["key"].to_numpy(),
                direct=bound["direct"].to_numpy(),
                challenger=challenger,
                limit=MAX_RANK,
            )
            return live_roster.Roster(acquired, owners, bound, result, challenger, key_of)
