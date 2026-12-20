import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from embdrift import Thresholds, compare, make_snapshot, save_npz, to_markdown
from embdrift.cli import main

ROOT = Path(__file__).resolve().parent.parent


def test_dimension_change_is_drift(corpus):
    _, ids, v, snap = corpus
    rep = compare(snap, make_snapshot(ids, v[:, :16]))
    assert rep.status == "drift" and rep.findings[0]["check"] == "dimension"


def test_quiet_refresh_is_ok(corpus):
    rng, ids, v, snap = corpus
    cur = make_snapshot(ids[5:] + ["x1", "x2"], np.vstack([v[5:] + 0.01 * rng.normal(size=(295, 32)), v[:2]]))
    rep = compare(snap, cur, n_perm=50)
    assert rep.status == "ok", rep.findings
    assert rep.counts == {"baseline": 300, "current": 297, "shared": 295, "added": 2, "removed": 5}


def test_normalisation_and_mass_deletion_warn(corpus):
    _, ids, v, snap = corpus
    unit = v / np.linalg.norm(v, axis=1, keepdims=True)
    rep = compare(snap, make_snapshot(ids[:200], unit[:200]), n_perm=50)
    checks = {f["check"] for f in rep.findings}
    assert {"vector_length", "removed"} <= checks
    assert rep.status == "warn"


def test_worst_ids_point_at_the_reembedded_docs(corpus):
    rng, ids, v, snap = corpus
    w = v.copy()
    w[[3, 17, 42]] += 2.0 * rng.normal(size=(3, 32))
    rep = compare(snap, make_snapshot(ids, w), n_perm=50)
    assert {x["id"] for x in rep.worst_ids[:3]} == {"d3", "d17", "d42"}
    assert "d17" in to_markdown(rep)


def test_thresholds_reject_unknown_keys():
    with pytest.raises(ValueError, match="unknown"):
        Thresholds.from_dict({"churn_wran": 0.1})
    assert Thresholds.from_dict({"churn_warn": 0.5, "norm_ratio_band": [0.8, 1.2]}).norm_ratio_band == (0.8, 1.2)


def test_cli_exit_codes(tmp_path, corpus):
    rng, ids, v, snap = corpus
    q, _ = np.linalg.qr(rng.normal(size=(32, 32)))
    save_npz(tmp_path / "a.npz", snap)
    save_npz(tmp_path / "b.npz", make_snapshot(ids, v @ q))
    assert main(["compare", str(tmp_path / "a.npz"), str(tmp_path / "a.npz")]) == 0
    assert main(["compare", str(tmp_path / "a.npz"), str(tmp_path / "b.npz"), "--json", str(tmp_path / "r.json")]) == 1
    assert json.loads((tmp_path / "r.json").read_text())["status"] == "drift"
    (tmp_path / "bad.txt").write_text("x")
    assert main(["compare", str(tmp_path / "a.npz"), str(tmp_path / "bad.txt")]) == 2


def test_demo_scenarios(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "examples" / "demo.py")], check=True, capture_output=True)
    s = json.loads((ROOT / "examples" / "out" / "summary.json").read_text())
    assert {k: v["status"] for k, v in s.items()} == {
        "nightly_refresh": "ok", "new_product_line": "warn",
        "model_upgrade": "drift", "partial_reembed": "warn"}
    assert s["model_upgrade"]["checks"] == ["self_similarity"]
    assert s["new_product_line"]["checks"] == ["content_shift"]
