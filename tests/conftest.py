import numpy as np
import pytest

from embdrift import make_snapshot


@pytest.fixture
def corpus():
    rng = np.random.default_rng(7)
    centres = rng.normal(size=(6, 32))
    t = rng.choice(6, 300)
    vecs = centres[t] + 0.6 * rng.normal(size=(300, 32))
    ids = [f"d{i}" for i in range(300)]
    return rng, ids, vecs, make_snapshot(ids, vecs)
