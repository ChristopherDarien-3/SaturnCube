

def test_benchmark_reports_single_row_latency_and_parameter_count():
    import numpy as np
    import saturncube as sc
    X = np.random.default_rng(0).normal(size=(200, 4)).astype(np.float32)
    y = (X[:, 0] > 0).astype(int)
    result = sc.benchmark([("mlp", {"hidden": (8,)})], X, y, seeds=2, epochs=2, show=False)
    rows = {r["model"]: r for r in result.to_rows()}
    mlp = next(r for name, r in rows.items() if not r["baseline"])
    assert mlp["n_params"] == 4 * 8 + 8 + 8 * 2 + 2
    assert mlp["latency_ms"] > 0 and "ms/row" in str(result) and "params" in str(result)


def test_benchmark_reports_a_95_percent_interval_for_the_mean():
    import pytest
    import numpy as np
    import saturncube.evaluation as ev
    assert ev._ci95([1.0, 2.0, 3.0]) == pytest.approx(4.303 * 1.0 / np.sqrt(3))
    assert np.isnan(ev._ci95([1.0])) and np.isnan(ev._ci95([np.nan, 2.0]))
