"""Synthetic demo: one baseline corpus and four realistic changes to it.

The vectors are synthetic (topic centres plus noise, 64 dimensions) so the demo
runs anywhere without a model download. Each scenario imitates something that
happens to real vector stores:

  nightly_refresh   a few docs added and removed, same model         -> expect OK
  new_product_line  200 docs about a topic the corpus never had      -> content drift
  model_upgrade     everything re-embedded with a different model    -> space drift
  partial_reembed   a quarter of the index re-embedded by a changed
                    preprocessing step (e.g. a new HTML cleaner)      -> warn

Run:  python examples/demo.py   (writes examples/out/)
"""
import json
from pathlib import Path

import numpy as np

from embdrift import compare, make_snapshot, save_npz, to_markdown

OUT = Path(__file__).parent / "out"
DIM, TOPICS = 64, 8
rng = np.random.default_rng(42)
centres = rng.normal(size=(TOPICS, DIM))


def docs(n, centre_ids=None, noise=0.6):
    t = rng.choice(TOPICS, n) if centre_ids is None else centre_ids
    return centres[t] + noise * rng.normal(size=(n, DIM))


def main():
    OUT.mkdir(exist_ok=True)
    base_ids = [f"doc-{i:04d}" for i in range(800)]
    base = docs(800)
    snaps = {"baseline": make_snapshot(base_ids, base)}

    # nightly refresh: tiny numeric noise from re-embedding, 20 new docs, 15 removed
    keep = base_ids[15:]
    v = base[15:] + 0.01 * rng.normal(size=(785, DIM))
    snaps["nightly_refresh"] = make_snapshot(keep + [f"doc-{i:04d}" for i in range(800, 820)],
                                             np.vstack([v, docs(20)]))

    # new product line: 200 docs around a brand-new topic centre
    new_centre = rng.normal(size=DIM) * 1.2
    nv = new_centre + 0.6 * rng.normal(size=(200, DIM))
    snaps["new_product_line"] = make_snapshot(base_ids + [f"new-{i:04d}" for i in range(200)],
                                              np.vstack([base + 0.01 * rng.normal(size=base.shape), nv]))

    # model upgrade: same texts, different model (a random rotation of the space plus noise)
    q, _ = np.linalg.qr(rng.normal(size=(DIM, DIM)))
    snaps["model_upgrade"] = make_snapshot(base_ids, base @ q + 0.05 * rng.normal(size=base.shape))

    # partial re-embed: 25% of docs passed through a changed text cleaner
    part = base.copy()
    idx = rng.choice(800, 200, replace=False)
    part[idx] = part[idx] + 0.9 * rng.normal(size=(200, DIM))
    snaps["partial_reembed"] = make_snapshot(base_ids, part)

    for name, s in snaps.items():
        save_npz(OUT / f"{name}.npz", s)

    summary = {}
    for name in ["nightly_refresh", "new_product_line", "model_upgrade", "partial_reembed"]:
        rep = compare(snaps["baseline"], snaps[name])
        (OUT / f"{name}.md").write_text(to_markdown(rep, f"baseline vs {name}"), encoding="utf-8")
        summary[name] = {"status": rep.status,
                         "checks": sorted({f["check"] for f in rep.findings if f["level"] != "ok"})}
        print(f"{name:18} {rep.status.upper():6} {', '.join(summary[name]['checks']) or '-'}")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
