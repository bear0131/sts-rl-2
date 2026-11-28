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

# A resumable sampler must retain the exact first value and the next eviction
# for each schema. A fresh prediction for the same row can differ by an ULP.
cache.forward_arrays(query(2), score)
saved = cache.checkpoint("weights-A/fp32")
other = sts.UpperValueRuntime(1040, 4)
other.restore(saved, "weights-A/fp32")
np.testing.assert_array_equal(other.probe_arrays(query(1, 2, 3)), [np.nan, 2, 3])
for instance in (cache, other):
    instance.forward_arrays(query(4), score)
    np.testing.assert_array_equal(instance.probe_arrays(query(2, 3, 4)), [2, np.nan, 4])
assert cache.checkpoint("weights-A/fp32") == other.checkpoint("weights-A/fp32")
before = other.checkpoint("weights-A/fp32")
for data, name in ((saved, "weights-B/fp32"), (saved[:-1], "weights-A/fp32"), (saved+b"x", "weights-A/fp32")):
    with np.testing.assert_raises(ValueError):
        other.restore(data, name)
    assert other.checkpoint("weights-A/fp32") == before

# Each distinct set of input field names gets its own scope even after a restart.
two = sts.UpperValueRuntime(16384, 1)
two.forward_arrays(query(5), score)
two.forward_arrays({"y": np.array([[5]], np.float32)}, lambda obs: -obs["y"][:, 0])
again = sts.UpperValueRuntime(two.max_bytes, 1)
again.restore(two.checkpoint("weights-C"), "weights-C")
np.testing.assert_array_equal(again.probe_arrays(query(5)), [5])
np.testing.assert_array_equal(again.probe_arrays({"y": np.array([[5]], np.float32)}), [-5])
