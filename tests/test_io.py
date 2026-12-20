import json

import numpy as np
import pytest

from embdrift import SnapshotError, load, make_snapshot, save_npz


def test_rejects_bad_snapshots():
    with pytest.raises(SnapshotError, match="duplicate"):
        make_snapshot(["a", "a"], [[1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(SnapshotError, match="NaN"):
        make_snapshot(["a", "b"], [[1.0, float("nan")], [0.0, 1.0]])
    with pytest.raises(SnapshotError, match="all-zero"):
        make_snapshot(["a", "b"], [[0.0, 0.0], [0.0, 1.0]])
    with pytest.raises(SnapshotError, match="2 ids but 1"):
        make_snapshot(["a", "b"], [[1.0, 0.0]])


def test_npz_and_jsonl_round_trip(tmp_path, corpus):
    _, ids, vecs, snap = corpus
    save_npz(tmp_path / "s.npz", snap)
    back = load(tmp_path / "s.npz")
    assert back.ids == ids and np.allclose(back.vectors, vecs)
    p = tmp_path / "s.jsonl"
    p.write_text("\n".join(json.dumps({"id": i, "vector": v.tolist()}) for i, v in zip(ids, vecs)) + "\n")
    assert load(p).ids == ids


def test_jsonl_mixed_dimensions_and_bad_lines(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_text('{"id": 1, "vector": [1, 2]}\n{"id": 2, "vector": [1, 2, 3]}\n')
    with pytest.raises(SnapshotError, match="mixed dimensions"):
        load(p)
    p.write_text('{"id": 1, "vec": [1, 2]}\n')
    with pytest.raises(SnapshotError, match=":1:"):
        load(p)
