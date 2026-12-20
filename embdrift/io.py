"""Load an embedding snapshot: ids plus a 2-D float matrix.

Supported formats:
  * .npz with arrays `ids` and `vectors` (what most pipelines can dump in one line);
  * .jsonl with one {"id": ..., "vector": [...]} object per line (a vector-store export).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class SnapshotError(Exception):
    """The snapshot cannot be used (bad shape, NaNs, duplicate ids...)."""


@dataclass
class Snapshot:
    ids: list[str]
    vectors: np.ndarray  # shape (n, dim), float64

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1])

    def __len__(self) -> int:
        return len(self.ids)


def make_snapshot(ids, vectors) -> Snapshot:
    ids = [str(i) for i in ids]
    vecs = np.asarray(vectors, dtype=np.float64)
    if vecs.ndim != 2 or vecs.shape[0] == 0:
        raise SnapshotError(f"vectors must be a non-empty 2-D array, got shape {vecs.shape}")
    if len(ids) != vecs.shape[0]:
        raise SnapshotError(f"{len(ids)} ids but {vecs.shape[0]} vectors")
    if len(set(ids)) != len(ids):
        seen, dups = set(), []
        for i in ids:
            if i in seen:
                dups.append(i)
            seen.add(i)
        raise SnapshotError(f"duplicate ids, e.g. {dups[:3]}")
    bad = ~np.isfinite(vecs).all(axis=1)
    if bad.any():
        raise SnapshotError(f"{int(bad.sum())} vectors contain NaN or inf, e.g. id {ids[int(np.argmax(bad))]}")
    zero = np.linalg.norm(vecs, axis=1) == 0
    if zero.any():
        raise SnapshotError(f"{int(zero.sum())} all-zero vectors, e.g. id {ids[int(np.argmax(zero))]}")
    return Snapshot(ids, vecs)


def load(path: str | Path) -> Snapshot:
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            if "ids" not in z or "vectors" not in z:
                raise SnapshotError(f"{path}: needs arrays 'ids' and 'vectors'")
            return make_snapshot(z["ids"].tolist(), z["vectors"])
    if path.suffix in (".jsonl", ".ndjson"):
        ids, vecs = [], []
        with path.open(encoding="utf-8") as fh:
            for n, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    ids.append(row["id"])
                    vecs.append(row["vector"])
                except (json.JSONDecodeError, KeyError, TypeError) as exc:
                    raise SnapshotError(f"{path}:{n}: expected {{\"id\":..., \"vector\": [...]}}") from exc
        dims = {len(v) for v in vecs}
        if len(dims) > 1:
            raise SnapshotError(f"{path}: vectors have mixed dimensions {sorted(dims)}")
        return make_snapshot(ids, vecs)
    raise SnapshotError(f"{path}: use .npz or .jsonl")


def save_npz(path: str | Path, snap: Snapshot) -> None:
    np.savez_compressed(path, ids=np.array(snap.ids), vectors=snap.vectors)
