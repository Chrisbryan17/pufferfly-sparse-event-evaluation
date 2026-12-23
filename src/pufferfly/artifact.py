from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import struct
from typing import Any

import numpy as np

MAGIC = b"PFLYv001"
VERSION = 1
_HEADER = struct.Struct("<8sIIQQQQQQQQ")
# magic, version, header_bytes, n, e,
# off_neuron_ids, off_row_ptr, off_post, off_weight, off_nt_sign, off_roles


@dataclass
class GraphArrays:
    neuron_ids: np.ndarray
    row_ptr: np.ndarray
    post: np.ndarray
    weight: np.ndarray
    nt_sign: np.ndarray
    role_flags: np.ndarray

    @property
    def n(self) -> int:
        return int(len(self.neuron_ids))

    @property
    def e(self) -> int:
        return int(len(self.post))

    def validate(self) -> None:
        n, e = self.n, self.e
        if n <= 0:
            raise ValueError("graph must contain at least one neuron")
        if len(self.row_ptr) != n + 1:
            raise ValueError("row_ptr must have n + 1 entries")
        if int(self.row_ptr[0]) != 0:
            raise ValueError("row_ptr[0] must be zero")
        if int(self.row_ptr[-1]) != e:
            raise ValueError("row_ptr[-1] must equal edge count")
        if np.any(np.diff(np.asarray(self.row_ptr, dtype=np.int64)) < 0):
            raise ValueError("row_ptr must be monotone")
        if len(self.weight) != e:
            raise ValueError("weight length must equal edge count")
        if len(self.nt_sign) != n or len(self.role_flags) != n:
            raise ValueError("per-neuron arrays must have n entries")
        if e and int(np.max(self.post)) >= n:
            raise ValueError("post contains an out-of-range neuron index")
        if len(set(map(int, np.asarray(self.neuron_ids)))) != n:
            raise ValueError("neuron_ids must be unique")
        signs = np.asarray(self.nt_sign)
        if not np.isin(signs, (-1, 0, 1)).all():
            raise ValueError("nt_sign values must be -1, 0, or 1")
        weights = np.asarray(self.weight)
        if np.any(weights <= 0):
            raise ValueError("edge weights must be positive")

    def canonical(self) -> "GraphArrays":
        self.validate()
        return GraphArrays(
            neuron_ids=np.ascontiguousarray(self.neuron_ids, dtype="<u8"),
            row_ptr=np.ascontiguousarray(self.row_ptr, dtype="<u8"),
            post=np.ascontiguousarray(self.post, dtype="<u4"),
            weight=np.ascontiguousarray(self.weight, dtype="<u4"),
            nt_sign=np.ascontiguousarray(self.nt_sign, dtype="i1"),
            role_flags=np.ascontiguousarray(self.role_flags, dtype="<u4"),
        )


@dataclass
class GraphArtifact:
    path: Path
    magic: bytes
    version: int
    n: int
    e: int
    neuron_ids: np.memmap
    row_ptr: np.memmap
    post: np.memmap
    weight: np.memmap
    nt_sign: np.memmap
    role_flags: np.memmap
    metadata: dict[str, Any]

    @classmethod
    def open(cls, path: str | Path) -> "GraphArtifact":
        path = Path(path)
        with path.open("rb") as stream:
            raw = stream.read(_HEADER.size)
        if len(raw) != _HEADER.size:
            raise ValueError("truncated PufferFly artifact header")
        (
            magic,
            version,
            header_bytes,
            n,
            e,
            off_neuron_ids,
            off_row_ptr,
            off_post,
            off_weight,
            off_nt_sign,
            off_roles,
        ) = _HEADER.unpack(raw)
        if magic != MAGIC:
            raise ValueError(f"bad artifact magic: {magic!r}")
        if version != VERSION:
            raise ValueError(f"unsupported artifact version {version}")
        if header_bytes != _HEADER.size:
            raise ValueError("artifact header size does not match reader")

        def mm(dtype: str, offset: int, shape: tuple[int, ...]):
            return np.memmap(path, mode="r", dtype=np.dtype(dtype), offset=offset, shape=shape)

        meta_path = path.with_suffix(path.suffix + ".json")
        metadata = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        return cls(
            path=path,
            magic=magic,
            version=version,
            n=int(n),
            e=int(e),
            neuron_ids=mm("<u8", off_neuron_ids, (n,)),
            row_ptr=mm("<u8", off_row_ptr, (n + 1,)),
            post=mm("<u4", off_post, (e,)),
            weight=mm("<u4", off_weight, (e,)),
            nt_sign=mm("i1", off_nt_sign, (n,)),
            role_flags=mm("<u4", off_roles, (n,)),
            metadata=metadata,
        )

    def arrays(self, copy: bool = False) -> GraphArrays:
        convert = (lambda a: np.array(a, copy=True)) if copy else np.asarray
        return GraphArrays(
            neuron_ids=convert(self.neuron_ids),
            row_ptr=convert(self.row_ptr),
            post=convert(self.post),
            weight=convert(self.weight),
            nt_sign=convert(self.nt_sign),
            role_flags=convert(self.role_flags),
        )


def _align(offset: int, alignment: int = 64) -> int:
    return (offset + alignment - 1) // alignment * alignment


def write_artifact(
    path: str | Path,
    arrays: GraphArrays,
    metadata: dict[str, Any] | None = None,
    *,
    overwrite: bool = False,
) -> Path:
    path = Path(path)
    sidecar_path = path.with_suffix(path.suffix + ".json")
    if not overwrite and (path.exists() or sidecar_path.exists()):
        raise FileExistsError(f"refusing to overwrite existing PufferFly artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = arrays.canonical()
    fields = [
        (arrays.neuron_ids, "<u8"),
        (arrays.row_ptr, "<u8"),
        (arrays.post, "<u4"),
        (arrays.weight, "<u4"),
        (arrays.nt_sign, "i1"),
        (arrays.role_flags, "<u4"),
    ]
    offsets: list[int] = []
    cursor = _align(_HEADER.size)
    for values, dtype in fields:
        cursor = _align(cursor)
        offsets.append(cursor)
        cursor += np.asarray(values, dtype=np.dtype(dtype)).nbytes

    header = _HEADER.pack(
        MAGIC,
        VERSION,
        _HEADER.size,
        arrays.n,
        arrays.e,
        *offsets,
    )
    if overwrite and metadata is None and sidecar_path.exists():
        sidecar_path.unlink()
    with path.open("wb" if overwrite else "xb") as stream:
        stream.write(header)
        for (values, dtype), offset in zip(fields, offsets):
            current = stream.tell()
            if current > offset:
                raise RuntimeError("artifact layout overlap")
            stream.write(b"\0" * (offset - current))
            np.asarray(values, dtype=np.dtype(dtype)).tofile(stream)

    if metadata is not None:
        sidecar = dict(metadata)
        sidecar.update({
            "format": MAGIC.decode("ascii"),
            "version": VERSION,
            "neurons": arrays.n,
            "edges": arrays.e,
        })
        with sidecar_path.open("w" if overwrite else "x", encoding="utf-8", newline="\n") as stream:
            json.dump(sidecar, stream, indent=2, sort_keys=True)
            stream.write("\n")
    return path
