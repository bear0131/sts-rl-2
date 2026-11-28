import numpy as np
import slaythespire as sts

cache = sts.UpperValueRuntime(512 * 1024, 4)
data = np.arange(700, dtype=np.float32).reshape(-1, 1) % 151


def score(rows):
    return rows["x"][:, 0].copy()


np.testing.assert_array_equal(cache.forward_arrays({"x": data}, score), data[:, 0])
np.testing.assert_array_equal(cache.forward_arrays({"x": data}, score), data[:, 0])
assert cache.stats["batch_duplicates"] == 549
assert cache.stats["hits"] == len(data)
cache.clear()
assert cache.stats["bytes"] == 0

# A speculative read must leave the snapshot used by the eventual whole-batch
# commit intact, including the recency order that controls the next eviction.
cache = sts.UpperValueRuntime(1040, 1)
def query(*xs):
    return {"x": np.asarray(xs, np.float32).reshape(-1, 1)}

assert np.isnan(cache.probe_arrays(query(1))).all()
cache.forward_arrays(query(1, 2), score)
before = cache.stats
np.testing.assert_array_equal(cache.probe_arrays(query(1, 3, 1)), [1, np.nan, 1])
assert cache.stats == before
cache.forward_arrays(query(3), score)
np.testing.assert_array_equal(cache.probe_arrays(query(1, 2, 3)), [np.nan, 2, 3])
