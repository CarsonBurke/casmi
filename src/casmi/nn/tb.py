from __future__ import annotations

import shutil
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter as _TorchWriter
from torch.utils.tensorboard.summary import scalar

TEXT = "text_summary"
READ_SECTIONS = {"nll": "nll", "gate": "gates", "probe": "probe", "e180_rule": "read_vs_ref", "fp32": "read_diag",
                 "memo": "read_diag", "poisson": "read_diag", "overflow": "read_diag", "train_overflow": "read_diag",
                 "read_seconds": "read_diag", "alpha": "read_diag"}
OWN_NAME = {"nll", "gates", "probe"}
READ_DROPPED = {"n", "n0", "n1", "clusters", "spectra", "members", "tol", "z"}
REFERENCES = ("ref", "base")


def _read_tag(parts: list[str]) -> str | None:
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
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._sources: dict[str, str] = {}

    def _flat(self, tag: str) -> str | None:
        flat = flat_tag(tag)
        if flat is not None and self._sources.setdefault(flat, tag) != tag:
            raise ValueError(f"tags {self._sources[flat]!r} and {tag!r} both map to {flat!r}")
        return flat

    def add_scalar(self, tag, scalar_value, global_step=None, *args, description: str | None = None, **kwargs) -> None:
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
        if (flat := self._flat(f"{tag}/{TEXT}")) is not None:
            super().add_text(flat.removesuffix(f"/{TEXT}"), *args, **kwargs)


def is_events(path: Path) -> bool:
    return "tfevents" in path.name


def rewrite(src: Path, dst: Path) -> None:
    from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader
    from tensorboard.compat.proto import event_pb2, summary_pb2
    from tensorboard.summary.writer.record_writer import RecordWriter

    dst.mkdir(parents=True)
    sources: dict[str, str] = {}
    for path in sorted(src.iterdir()):
        assert path.is_file(), f"{path}: a tb dir holds no subdirectories here"
        if not is_events(path):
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
