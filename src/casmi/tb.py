"""TensorBoard tags: every tag is exactly `section/name`.

TensorBoard groups a run's charts by the part of a tag before its first "/" and shows nothing deeper, so a tag nested
further (`read/s1/all/own/rr/e180`) only buries its chart under a long name in an oversized section. `flat_tag` maps a
nested tag, the path of the value in its record, to one section and a name that joins the rest with "_"
(`read/s1_all_own_rr_e180`), and drops the bookkeeping leaves that would otherwise flood a section. The trainers write
through `SummaryWriter`, which applies it, and `rewrite` (`scripts/tb_flatten.py`) applies the same function to event
files written before it existed, so old and new runs carry the same tags.

The sections:

- outside read/, a tag already `section/name` keeps its name;
- a deeper `val/` tag goes under `val_<family>` (`val/ranking/npC2/mrr25` -> `val_ranking/npC2_mrr25`): val/ holds
  every trainer's headline numbers and stays that;
- a read (`read/`, `casmi.e2s.ktrain.read_scalars`) splits by what it measures: `read` the absolute numbers,
  `read_vs_ref` and `read_vs_base` the paired differences against the reference and base, `nll` the likelihood guards,
  `gates` the model's gate means, `probe` the probes and `read_diag` the numerical and data checks (a difference against
  anything else, such as `np_conformed/vs_own`, stays in `read`);
- any other deeper tag keeps its first component as the section (`profile/fast_v3_steady/beam/wall_seconds` ->
  `profile/fast_v3_steady_beam_wall_seconds`);
- a text summary (`<tag>/text_summary`, the suffix torch adds) keeps the suffix as its name and joins the tag into the
  section;
- a tag without a section goes under `misc`.

Dropped, from reads only: the sample counts behind a statistic (`n` of a paired difference or a gate mean, the probes'
class counts `n0`/`n1`, the guards' `n`, `clusters` and `spectra`, S2's `members`), the guards' configured tolerance
`tol`, and a paired difference's `z`, which is exactly its `mean / se` (`casmi.e2s.kread.verdict`). The counts are
flat lines or step with the read's kind, never the thing being watched, and each read's `queries` stays as its
count; reads.jsonl keeps everything.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter as _TorchWriter
from torch.utils.tensorboard.summary import scalar

TEXT = "text_summary"
READ_SECTIONS = {"nll": "nll", "gate": "gates", "probe": "probe", "e180_rule": "read_vs_ref", "fp32": "read_diag",
                 "memo": "read_diag", "poisson": "read_diag", "overflow": "read_diag", "train_overflow": "read_diag",
                 "read_seconds": "read_diag", "alpha": "read_diag"}
OWN_NAME = {"nll", "gates", "probe"}  # sections named for the read's family: its name leaves the family out
READ_DROPPED = {"n", "n0", "n1", "clusters", "spectra", "members", "tol", "z"}
REFERENCES = ("ref", "base")


def _read_tag(parts: list[str]) -> str | None:
    """A read's tag, from its path under read/."""
    if parts[-1] in READ_DROPPED:
        return None
    for i, part in enumerate(parts):
        for ref in REFERENCES:
            if part == f"vs_{ref}" or part.endswith(f"_vs_{ref}"):
                name = [*parts[:i], part.removesuffix(f"vs_{ref}").removesuffix("_"), *parts[i + 1 :]]
                return f"read_vs_{ref}/" + "_".join(p for p in name if p)
    section = READ_SECTIONS.get(parts[0], "read")
    if section in OWN_NAME and len(parts) > 1:
        parts = parts[1:]
    return f"{section}/" + "_".join(parts)


def flat_tag(tag: str) -> str | None:
    """`tag` as `section/name` (module docstring), or None for a tag left out of TensorBoard."""
    parts = [p for p in tag.split("/") if p]
    assert parts, f"empty tag {tag!r}"
    if len(parts) > 1 and parts[-1] == TEXT:
        return "_".join(parts[:-1]) + f"/{TEXT}"
    if len(parts) == 1:
        return f"misc/{parts[0]}"
    head, rest = parts[0], parts[1:]
    if head == "read":
        return _read_tag(rest)
    if head == "val" and len(rest) > 1:
        return f"val_{rest[0]}/" + "_".join(rest[1:])
    return f"{head}/" + "_".join(rest)


class SummaryWriter(_TorchWriter):
    """torch's writer with every tag through `flat_tag`: a dropped tag is not written, and two tags that would land
    on one name raise rather than interleave."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._sources: dict[str, str] = {}

    def _flat(self, tag: str) -> str | None:
        flat = flat_tag(tag)
        if flat is not None and self._sources.setdefault(flat, tag) != tag:
            raise ValueError(f"tags {self._sources[flat]!r} and {tag!r} both map to {flat!r}")
        return flat

    def add_scalar(self, tag, scalar_value, global_step=None, *args, description: str | None = None, **kwargs) -> None:
        """torch's, and with `description` the value as a tensor summary that carries it (TensorBoard shows it with
        the chart; a simple value has no metadata)."""
        if (flat := self._flat(tag)) is None:
            return
        if description is None:
            return super().add_scalar(flat, scalar_value, global_step, *args, **kwargs)
        s = scalar(flat, scalar_value, new_style=True)
        s.value[0].metadata.summary_description = description
        self._get_file_writer().add_summary(s, global_step)

    def add_histogram(self, tag, *args, **kwargs) -> None:
        if (flat := self._flat(tag)) is not None:
            super().add_histogram(flat, *args, **kwargs)

    def add_text(self, tag, *args, **kwargs) -> None:
        # torch appends /text_summary itself: the tag it gets is the section
        if (flat := self._flat(f"{tag}/{TEXT}")) is not None:
            super().add_text(flat.removesuffix(f"/{TEXT}"), *args, **kwargs)


def is_events(path: Path) -> bool:
    return "tfevents" in path.name


def rewrite(src: Path, dst: Path) -> None:
    """Writes `src`'s event files to `dst` (one per source file, same names) with every summary value's tag through
    `flat_tag`: steps, wall times, every other event and every non-tag field kept; values whose tag is dropped are left
    out, and an event left with none is too. Any other file is copied as is."""
    from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader
    from tensorboard.compat.proto import event_pb2, summary_pb2
    from tensorboard.summary.writer.record_writer import RecordWriter

    dst.mkdir(parents=True)
    sources: dict[str, str] = {}
    for path in sorted(src.iterdir()):
        assert path.is_file(), f"{path}: a tb dir holds no subdirectories here"
        if not is_events(path):  # another tool's state beside its events (retired `scripts/v13/export_metrics.py`)
            shutil.copy2(path, dst / path.name)
            continue
        with open(dst / path.name, "wb") as f:
            writer = RecordWriter(f)
            for raw in RawEventFileLoader(str(path)).Load():
                event = event_pb2.Event.FromString(raw)
                if event.HasField("summary"):
                    kept = []
                    for value in event.summary.value:
                        if (flat := flat_tag(value.tag)) is None:
                            continue
                        if sources.setdefault(flat, value.tag) != value.tag:
                            raise ValueError(f"{src}: tags {sources[flat]!r} and {value.tag!r} both map to {flat!r}")
                        kept.append(summary_pb2.Summary.Value())
                        kept[-1].CopyFrom(value)
                        kept[-1].tag = flat
                    if not kept:
                        continue
                    del event.summary.value[:]
                    event.summary.value.extend(kept)
                writer.write(event.SerializeToString())
