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
