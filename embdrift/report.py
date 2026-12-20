"""Compare a baseline snapshot with a current one and decide: ok, warn or drift.

Two different questions are answered, because they need different fixes:

* Did the *space* change? (same ids, re-embedded) -> self-similarity, neighbour
  churn, dimension and vector-length checks. A change here usually means a new
  embedding model or new text preprocessing, and queries embedded one way will
  miss documents embedded the other way. Fix: re-embed everything together.
* Did the *content* change? (whole-set distribution) -> centroid shift and MMD.
  A change here means the corpus or the query mix moved (new products, new
  topics). Fix: review retrieval quality and evaluation sets for the new topics.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import metrics as M
from .io import Snapshot

LEVELS = {"ok": 0, "warn": 1, "drift": 2}


@dataclass
class Thresholds:
    self_sim_warn: float = 0.95       # median cosine of the same id old vs new
    self_sim_drift: float = 0.80
    churn_warn: float = 0.20          # share of top-k neighbours that changed
    churn_drift: float = 0.40
    shift_warn: float = 0.10          # centroid move / baseline spread
    shift_drift: float = 0.25
    mmd_alpha: float = 0.01           # permutation-test significance
    removed_warn: float = 0.10        # share of baseline ids missing now
    added_warn: float = 0.30          # new ids as a share of the baseline
    norm_ratio_band: tuple = (0.9, 1.1)
    k: int = 10

    @classmethod
    def from_dict(cls, d: dict) -> "Thresholds":
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown threshold keys: {sorted(unknown)}")
        if "norm_ratio_band" in d:
            d = {**d, "norm_ratio_band": tuple(d["norm_ratio_band"])}
        return cls(**d)


@dataclass
class Report:
    status: str = "ok"
    findings: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)
    worst_ids: list = field(default_factory=list)

    def add(self, level: str, check: str, message: str, fix: str = ""):
        self.findings.append({"level": level, "check": check, "message": message, "fix": fix})
        if LEVELS[level] > LEVELS[self.status]:
            self.status = level

    def to_dict(self) -> dict:
        return {"status": self.status, "counts": self.counts, "metrics": self.metrics,
                "findings": self.findings, "worst_ids": self.worst_ids}


def compare(base: Snapshot, cur: Snapshot, th: Thresholds | None = None, *, seed: int = 0,
            n_perm: int = 200) -> Report:
    th = th or Thresholds()
    rep = Report()
    pos_b = {i: n for n, i in enumerate(base.ids)}
    pos_c = {i: n for n, i in enumerate(cur.ids)}
    shared = [i for i in base.ids if i in pos_c]
    removed = len(base) - len(shared)
    added = len(cur) - len(shared)
    rep.counts = {"baseline": len(base), "current": len(cur), "shared": len(shared),
                  "added": added, "removed": removed}

    if base.dim != cur.dim:
        rep.metrics["dimension"] = {"baseline": base.dim, "current": cur.dim}
        rep.add("drift", "dimension",
                f"vector size changed from {base.dim} to {cur.dim}: a different embedding model is in use",
                "re-embed the whole corpus and all stored queries with one model before comparing or serving")
        return rep

    # --- did the space change? -------------------------------------------
    nr = M.norm_ratio(base.vectors, cur.vectors)
    rep.metrics["norm_ratio"] = nr
    lo, hi = th.norm_ratio_band
    if not lo <= nr <= hi:
        rep.add("warn", "vector_length",
                f"average vector length changed {nr:.2f}x: normalisation was switched on or off",
                "use the same normalisation for index and query vectors (cosine scores depend on it)")

    if shared:
        bi = np.array([pos_b[i] for i in shared])
        ci = np.array([pos_c[i] for i in shared])
        a, b = base.vectors[bi], cur.vectors[ci]
        ss = M.self_similarity(a, b)
        sims = ss.pop("values")
        rep.metrics["self_similarity"] = ss
        order = np.argsort(sims)[:10]
        rep.worst_ids = [{"id": shared[j], "cosine": round(float(sims[j]), 4)} for j in order if sims[j] < 0.99]
        if ss["median"] < th.self_sim_drift:
            rep.add("drift", "self_similarity",
                    f"the same documents now embed differently (median cosine {ss['median']:.2f}): "
                    "embedding model or text preprocessing changed",
                    "re-embed the full index with the new model in one go; never mix old and new vectors")
        elif ss["median"] < th.self_sim_warn or ss["share_below_0_9"] > 0.05:
            rep.add("warn", "self_similarity",
                    f"{ss['share_below_0_9']:.0%} of unchanged ids moved (cosine < 0.9, median {ss['median']:.3f}): "
                    "part of the index was re-embedded differently",
                    "check the worst ids below; re-embed them, or the whole index, with the current pipeline")
        if len(shared) > th.k:
            nn = M.neighbour_overlap(a, b, k=th.k, seed=seed)
            rep.metrics["neighbours"] = nn
            if nn["churn"] > th.churn_drift:
                rep.add("drift", "neighbour_churn",
                        f"{nn['churn']:.0%} of top-{nn['k']} neighbours changed: retrieval results will change a lot",
                        "re-run the retrieval evaluation set before shipping this index")
            elif nn["churn"] > th.churn_warn:
                rep.add("warn", "neighbour_churn",
                        f"{nn['churn']:.0%} of top-{nn['k']} neighbours changed",
                        "spot-check retrieval on known queries")

    # --- did the content change? -----------------------------------------
    if any(f["level"] == "drift" for f in rep.findings):
        # the two snapshots are in different spaces, so comparing their
        # distributions would only repeat the finding above in a confusing way
        rep.metrics["content_checks"] = "skipped: the embedding space changed"
        return rep
    cs = M.centroid_shift(base.vectors, cur.vectors)
    rep.metrics["centroid_shift"] = cs
    md = M.mmd(base.vectors, cur.vectors, seed=seed, n_perm=n_perm)
    rep.metrics["mmd"] = md
    significant = md["p_value"] < th.mmd_alpha
    if cs["ratio"] > th.shift_drift and significant:
        rep.add("drift", "content_shift",
                f"the corpus centre moved {cs['ratio']:.2f} of the baseline spread (MMD p={md['p_value']:.3f})",
                "find the new clusters, add them to the retrieval eval set and check chunking for the new content")
    elif cs["ratio"] > th.shift_warn and significant:
        rep.add("warn", "content_shift",
                f"the corpus centre moved {cs['ratio']:.2f} of the baseline spread (MMD p={md['p_value']:.3f})",
                "review what was added; refresh eval queries if it is a new topic")
    elif significant:
        rep.add("warn", "distribution",
                f"the distribution changed (MMD p={md['p_value']:.3f}) without a large centre shift",
                "usually a mix change between existing topics; worth a look if it persists")

    if base and removed / len(base) > th.removed_warn:
        rep.add("warn", "removed", f"{removed} of {len(base)} baseline ids ({removed / len(base):.0%}) are gone",
                "confirm the deletions were intended (a failed ingest often looks like this)")
    if base and added / len(base) > th.added_warn:
        rep.add("warn", "added", f"{added} new ids ({added / len(base):.0%} of the baseline)",
                "large additions change retrieval; check the content shift above")
    if not rep.findings:
        rep.add("ok", "all", "no drift above thresholds")
    return rep


def to_markdown(rep: Report, title: str = "Embedding drift report") -> str:
    c = rep.counts
    out = [f"# {title}", "", f"**Status: {rep.status.upper()}**", "",
           f"Baseline {c.get('baseline')} vectors, current {c.get('current')}, shared {c.get('shared')}, "
           f"added {c.get('added')}, removed {c.get('removed')}.", ""]
    out += ["| Level | Check | Finding | Suggested fix |", "|---|---|---|---|"]
    for f in sorted(rep.findings, key=lambda f: -LEVELS[f["level"]]):
        out.append(f"| {f['level']} | {f['check']} | {f['message']} | {f['fix']} |")
    m = rep.metrics
    out += ["", "## Metrics", ""]
    if "self_similarity" in m:
        s = m["self_similarity"]
        out.append(f"- Same-id cosine: median {s['median']:.3f}, 5th percentile {s['p05']:.3f}, "
                   f"{s['share_below_0_9']:.1%} below 0.9")
    if "neighbours" in m:
        out.append(f"- Top-{m['neighbours']['k']} neighbour overlap: {m['neighbours']['mean_overlap']:.1%}")
    if "centroid_shift" in m:
        out.append(f"- Centroid shift: {m['centroid_shift']['ratio']:.3f} of baseline spread")
    if "mmd" in m:
        out.append(f"- MMD²: {m['mmd']['mmd2']:.4f} (permutation p = {m['mmd']['p_value']:.3f})")
    if "norm_ratio" in m:
        out.append(f"- Vector length ratio: {m['norm_ratio']:.3f}")
    if rep.worst_ids:
        out += ["", "## Ids that moved most", ""]
        out += [f"- `{w['id']}`: cosine {w['cosine']}" for w in rep.worst_ids]
    return "\n".join(out) + "\n"
