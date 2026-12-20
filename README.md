# embdrift

Detect drift between two embedding snapshots of the same corpus (or of your
query log), and say which kind of drift it is so the right person fixes it.

RAG and semantic-search systems fail quietly when embeddings change under them:

- **The embedding model is upgraded** (or a provider changes theirs) and only
  part of the index is re-embedded. Queries embedded with the new model now
  miss documents embedded with the old one, and nothing errors.
- **A preprocessing step changes** (a new HTML cleaner, different chunking,
  normalisation switched off) for some documents but not others.
- **The content moves**: a new product line or a new kind of customer question
  appears that the retrieval evaluation set never covered.

embdrift compares a baseline snapshot with a current one and answers two
separate questions:

| Question | Checks | Usual fix |
|---|---|---|
| Did the *space* change? | same-id cosine (old vs new vector of the same document), top-k neighbour churn, vector size, vector length | re-embed the whole index with one model and pipeline |
| Did the *content* change? | centroid shift relative to the baseline spread, MMD with a permutation test | add the new topics to the eval set, review chunking |

Each finding comes with a level (`ok`, `warn`, `drift`) and a suggested fix,
plus the ids that moved most, so a partial re-embed can be traced to the
documents it touched.

## Install

```bash
pip install -e .
```

Python 3.10+, numpy only. No model downloads: you bring the vectors.

## Snapshots

Dump ids and vectors from your pipeline or vector store in either format:

- `.npz` with arrays `ids` and `vectors`:
  `np.savez("snap.npz", ids=np.array(ids), vectors=matrix)`
- `.jsonl` with one `{"id": "...", "vector": [...]}` per line.

Snapshots are validated on load: duplicate ids, NaN or infinite values,
all-zero vectors and mixed dimensions are rejected with the offending id.

## Usage

```bash
embdrift compare baseline.npz current.npz --md report.md --json report.json --fail-on warn
```

Exit codes: `0` below `--fail-on`, `1` at or above it (default `drift`),
`2` bad input. Put it in the nightly re-index job before the new index is
promoted.

From Python:

```python
from embdrift import load, compare, to_markdown

rep = compare(load("baseline.npz"), load("current.npz"))
print(rep.status)            # ok / warn / drift
print(to_markdown(rep))
```

Thresholds can be overridden with a JSON file (`--thresholds`), for example
`{"churn_warn": 0.15, "shift_drift": 0.3}`. Unknown keys are an error, so a
typo cannot silently disable a check.

## Demo

`python examples/demo.py` builds a synthetic 800-document corpus (64-dim vectors
around 8 topic centres, so it runs anywhere) and four realistic changes:

| Scenario | What happened | Verdict |
|---|---|---|
| nightly_refresh | 20 docs added, 15 removed, same model | OK |
| new_product_line | 200 docs on a topic the corpus never had | WARN: content shift (centre moved 0.20 of the spread, MMD p = 0.005) |
| model_upgrade | every doc re-embedded with a different model | DRIFT: same-id cosine collapsed |
| partial_reembed | 25% of docs passed through a changed cleaner | WARN: 25% of ids moved, 36% top-10 neighbour churn, worst ids listed |

The model swap in the demo keeps every neighbourhood intact (it is a rotation
of the space), so neighbour churn alone would miss it. Same-id cosine catches
it, which is why both are checked. When the space has changed, the content
checks are skipped: comparing distributions across two different spaces would
only add noise.

CI runs the demo and checks each verdict.

## How the metrics work

- **Same-id cosine**: for ids in both snapshots, cosine between the old and new
  vector. Near 1.0 when the pipeline is unchanged.
- **Neighbour churn**: share of each item's top-k neighbours (cosine) that
  changed. This is what retrieval results depend on.
- **Centroid shift**: distance between the two mean unit vectors divided by the
  mean distance of baseline points to their centre, so it reads the same for
  any model or dimension.
- **MMD**: maximum mean discrepancy with an RBF kernel (median-heuristic
  bandwidth) and a permutation p-value. Samples are capped at 400 per side.

## Limits

- Synthetic demo data stands in for real vectors; thresholds are starting
  points and should be tuned on a few weeks of your own snapshots.
- Neighbour search is exact and in memory (up to 2,000 sampled items), which
  suits monitoring samples, not full billion-vector indexes.

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

13 tests cover snapshot validation, both file formats, each metric, the
verdict rules, threshold overrides, CLI exit codes and the demo scenarios.

## License

MIT
