import pytest

import saturncube as sc


def test_create_with_a_misspelled_name_suggests_the_closest_names():
    with pytest.raises(ValueError, match=r"unknown model 'gruu' \(did you mean 'gru'"):
        sc.create("gruu")


def test_create_with_a_name_that_matches_nothing_still_points_to_available():
    with pytest.raises(ValueError, match=r"unknown model 'zzzzzz'; sc\.available\(\) lists the \d+ registered names"):
        sc.create("zzzzzz")


def test_create_still_builds_registered_names_case_insensitively():
    assert isinstance(sc.create("GRU", hidden=8), sc.GRU)


def test_every_entry_point_gives_the_same_suggestion_for_a_misspelled_model():
    import numpy as np
    X, y = np.zeros((30, 3), dtype=np.float32), np.arange(30) % 2
    calls = [lambda: sc.create("mlpp"), lambda: sc.benchmark({"m": "mlpp"}, X, y, seeds=1, show=False),
             lambda: sc.TextModel("mlpp"), lambda: sc.auto_model("data.csv", model="mlpp"),
             lambda: sc.Calibrated("mlpp")]
    for call in calls:
        with pytest.raises(ValueError, match=r"unknown model 'mlpp' \(did you mean 'mlp'\?\); sc\.available\(\) lists the \d+ registered names"):
            call()


@pytest.mark.parametrize("name,shape", [("mlp", (0, 4)), ("gru", (0, 6, 2)), ("tcn", (0, 6, 2)), ("cnn", (0, 1, 8, 8))])
def test_fitting_on_no_rows_says_so_instead_of_dividing_by_zero(name, shape):
    import numpy as np
    with pytest.raises(ValueError, match="at least one training row"):
        sc.create(name, epochs=1).fit(np.zeros(shape, dtype=np.float32), np.zeros(0, dtype=int))


@pytest.mark.parametrize("name", ["gru", "tcn", "lstm", "mamba", "transformer_encoder"])
def test_sequence_models_refuse_nan_inputs_like_vector_models_do(name):
    import numpy as np
    X = np.random.default_rng(0).normal(size=(10, 6, 2)).astype(np.float32)
    X[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        sc.create(name, epochs=1).fit(X, np.arange(10) % 2)


def test_architecture_refuses_nan_inputs_too():
    import numpy as np
    X = np.random.default_rng(0).normal(size=(10, 6, 2)).astype(np.float32)
    X[1, 2, 1] = np.inf
    with pytest.raises(ValueError, match="NaN or infinite"):
        sc.Architecture(blocks=["gru", "tcn"], hidden=8, epochs=1).fit(X, np.arange(10) % 2)
