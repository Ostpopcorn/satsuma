import numpy as np
import pytest

from satsuma import ExperimentData


MISSING = ExperimentData.MissingKey()


def run_with(params, iteration=None, **series) -> ExperimentData:
    e = ExperimentData(params)
    if iteration is not None:
        e.iteration = iteration
    for name, value in series.items():
        e.series.set(name, value)
    return e


@pytest.fixture
def edata_a() -> ExperimentData:
    return run_with({"ml": {"p1": 1, "p2": 3.14}}, np.arange(10), curve=np.ones(10))


@pytest.fixture
def edata_b() -> ExperimentData:
    return run_with({"ml": {"p1": 1, "p2": 3.14}}, np.arange(10), curve=np.arange(10))


@pytest.fixture
def edata_c() -> ExperimentData:
    return run_with({"ml": {"p1": 2, "p2": 3.14}}, np.arange(10), curve=np.ones(10) * 2)


def conflicts_of(*params) -> dict:
    return ExperimentData.get_params_conflicts([ExperimentData(p) for p in params])


# Params

def test_no_conflicts(edata_a, edata_b):
    assert ExperimentData.get_params_conflicts([edata_a, edata_b]) == {}


def test_simple_conflict(edata_a, edata_c):
    assert ExperimentData.get_params_conflicts([edata_a, edata_c]) == {"ml": {"p1": [1, 2]}}


def test_nested_conflict():
    conflicts = conflicts_of({"ml": {"solver": {"method": "sgd", "lr": 0.01}}, "epochs": 100},
                             {"ml": {"solver": {"method": "adam", "lr": 0.01}}, "epochs": 100})
    assert conflicts == {"ml": {"solver": {"method": ["sgd", "adam"]}}}


def test_item_dict_conflict():
    conflicts = conflicts_of({"ml": {"solver": {"method": "sgd"}}, "epochs": 100},
                             {"ml": {"solver": "naive"}, "epochs": 100})
    assert conflicts == {"ml": {"solver": [{"method": "sgd"}, "naive"]}}


def test_missing_item_conflict():
    assert conflicts_of({"key": "value"}, {}) == {"key": ["value", MISSING]}


def test_multiple_conflicts():
    conflicts = conflicts_of({"ml": {"p1": 1, "p2": 3.14}, "data": "train"},
                             {"ml": {"p1": 2, "p2": 3.14}, "data": "test"})
    assert conflicts == {"ml": {"p1": [1, 2]}, "data": ["train", "test"]}


def test_partial_nesting():
    conflicts = conflicts_of({"ml": {"p1": 1, "p2": 3.14, "p3": {"nested": "value1"}}},
                             {"ml": {"p1": 2, "p2": 3.14, "p3": {"nested": "value2"}}})
    assert conflicts == {"ml": {"p1": [1, 2], "p3": {"nested": ["value1", "value2"]}}}


def test_empty_input():
    assert ExperimentData.get_params_conflicts([]) == {}


def test_single_experiment(edata_a):
    assert ExperimentData.get_params_conflicts([edata_a]) == {}


def test_three_experiments(edata_a, edata_b, edata_c):
    assert ExperimentData.get_params_conflicts([edata_a, edata_b, edata_c]) == \
        {"ml": {"p1": [1, 2]}}


def test_three_different_values():
    assert conflicts_of({"ml": {"p1": 1}}, {"ml": {"p1": 2}}, {"ml": {"p1": 3}}) == \
        {"ml": {"p1": [1, 2, 3]}}


def test_missing_keys():
    assert conflicts_of({"ml": {"p1": 1, "p2": 3.14}}, {"ml": {"p1": 1}}) == \
        {"ml": {"p2": [3.14, MISSING]}}


def test_none_values():
    assert conflicts_of({"ml": {"p1": None}}, {"ml": {"p1": None}}) == {}


def test_none_vs_value():
    assert conflicts_of({"ml": {"p1": None}}, {"ml": {"p1": 1}}) == {"ml": {"p1": [None, 1]}}


def test_numpy_array_values():
    """numpy arrays in params are stored as lists, and compared as such."""
    assert conflicts_of({"ml": {"weights": np.array([1.0, 2.0, 3.0])}},
                        {"ml": {"weights": np.array([1.0, 2.0, 3.0])}}) == {}


def test_numpy_array_conflicts():
    assert conflicts_of({"ml": {"weights": np.array([1.0, 2.0, 3.0])}},
                        {"ml": {"weights": np.array([4.0, 5.0, 6.0])}}) == \
        {"ml": {"weights": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]}}


def test_deeply_nested_structure():
    conflicts = conflicts_of({"level1": {"level2": {"level3": {"level4": "value_a"}}}},
                             {"level1": {"level2": {"level3": {"level4": "value_b"}}}})
    assert conflicts == {"level1": {"level2": {"level3": {"level4": ["value_a", "value_b"]}}}}


def test_mixed_types():
    conflicts = conflicts_of({"ml": {"p1": 1, "p2": "string", "p3": 3.14, "p4": True}},
                             {"ml": {"p1": 2, "p2": "string", "p3": 3.14, "p4": False}})
    assert conflicts == {"ml": {"p1": [1, 2], "p4": [True, False]}}


def test_values_are_compared_exactly():
    assert conflicts_of({"p": 1}, {"p": 1.0}) == {"p": [1, 1.0]}
    assert conflicts_of({"p": True}, {"p": 1}) == {"p": [True, 1]}
    assert conflicts_of({"p": float("nan")}, {"p": float("nan")}) == {}


def test_keys_are_reported_in_order_of_first_appearance():
    assert list(conflicts_of({"b": 1, "a": 1}, {"b": 2, "a": 2, "c": 0})) == ["b", "a", "c"]


def test_nested_dict_vs_value_conflict():
    conflicts = conflicts_of(
        {"config": {"optimizer": {"type": "adam", "lr": 0.001}, "batch_size": 32}},
        {"config": {"optimizer": "sgd", "batch_size": 32}},
        {"config": {"optimizer": {"type": "rmsprop", "lr": 0.001}, "batch_size": 32}})
    assert conflicts == {"config": {"optimizer": [{"type": "adam", "lr": 0.001}, "sgd",
                                                  {"type": "rmsprop", "lr": 0.001}]}}


def test_missing_keys_nested_structure():
    conflicts = conflicts_of(
        {"model": {"layers": {"hidden": 128, "output": 10}, "activation": "relu"},
         "training": {"epochs": 100}},
        {"model": {"layers": {"hidden": 128, "output": 10}},
         "training": {"epochs": 100, "lr": 0.01}},
        {"model": {"layers": {"hidden": 256, "output": 10}, "activation": "relu"}})
    assert conflicts == {
        "model": {"layers": {"hidden": [128, 256]}, "activation": ["relu", MISSING]},
        "training": [{"lr": [0.01, MISSING]}, MISSING]}


def test_complex_mixed_conflicts():
    conflicts = conflicts_of(
        {"exp": {"name": "baseline", "model": {"arch": "resnet", "depth": 50},
                 "data": {"source": "imagenet", "size": 1000}}},
        {"exp": {"name": "baseline", "model": "simple_cnn",
                 "data": {"source": "cifar", "size": 1000}}},
        {"exp": {"name": "variant", "model": {"arch": "vgg", "depth": 16},
                 "augmentation": True}})
    assert conflicts["exp"]["name"] == ["baseline", "variant"]
    assert conflicts["exp"]["model"] == [{"arch": "resnet", "depth": 50}, "simple_cnn",
                                         {"arch": "vgg", "depth": 16}]
    assert conflicts["exp"]["data"] == [{"source": ["imagenet", "cifar"]}, MISSING]
    assert conflicts["exp"]["augmentation"] == [True, MISSING]


# iteration, series and arrays

def shapes(conflicts: dict, name: str) -> list:
    """The shapes in the report for name, with MISSING for runs without it."""
    found = []
    for description in conflicts[name]:
        if description == MISSING:
            found.append(MISSING)
        else:
            found.append(tuple(description["shape"]))
    return found


def test_no_series_conflicts(edata_a, edata_b):
    assert ExperimentData.get_array_conflicts([edata_a, edata_b]) == {}


def test_different_iteration_length():
    conflicts = ExperimentData.get_array_conflicts([
        run_with({"p": 1}, np.arange(10), curve=np.ones(10)),
        run_with({"p": 1}, np.arange(15), curve=np.ones(15))])
    assert list(conflicts) == ["iteration", "curve"]
    assert shapes(conflicts, "iteration") == [(10,), (15,)]
    assert shapes(conflicts, "curve") == [(10,), (15,)]


def test_missing_series():
    conflicts = ExperimentData.get_array_conflicts([
        run_with({"p": 1}, np.arange(10), series_x=np.ones(10)),
        run_with({"p": 1}, np.arange(10))])
    assert shapes(conflicts, "series_x") == [(10,), MISSING]


def test_different_shapes():
    conflicts = ExperimentData.get_array_conflicts([
        run_with({"p": 1}, np.arange(10), matrix=np.ones((10, 5))),
        run_with({"p": 1}, np.arange(10), matrix=np.ones((10, 8)))])
    assert shapes(conflicts, "matrix") == [(10, 5), (10, 8)]


def test_three_objects_with_series_conflicts():
    conflicts = ExperimentData.get_array_conflicts([
        run_with({"p": 1}, np.arange(10), curve=np.ones(10)),
        run_with({"p": 1}, np.arange(10), curve=np.zeros(10)),
        run_with({"p": 1}, np.arange(15), curve=np.ones(15))])
    assert shapes(conflicts, "iteration") == [(10,), (15,)]
    assert shapes(conflicts, "curve") == [(10,), (15,)]


def test_empty_and_single_object_series():
    assert ExperimentData.get_array_conflicts([]) == {}
    assert ExperimentData.get_array_conflicts([run_with({"p": 1}, np.arange(10))]) == {}


def test_multiple_missing_series():
    conflicts = ExperimentData.get_array_conflicts([
        run_with({"p": 1}, np.arange(10), series_x=np.ones(10), series_y=np.ones(10)),
        run_with({"p": 1}, np.arange(10), series_y=np.ones(10), series_z=np.ones(10))])
    assert shapes(conflicts, "series_x") == [(10,), MISSING]
    assert "series_y" not in conflicts
    assert shapes(conflicts, "series_z") == [MISSING, (10,)]


def test_series_given_as_lists():
    """A list is stored as an array. A list of dicts would be an object array, which
    cannot be stored, since np.load refuses to read one."""
    conflicts = ExperimentData.get_array_conflicts([
        run_with({"p": 1}, np.arange(5), list_series=[float(i) for i in range(5)]),
        run_with({"p": 1}, np.arange(8), list_series=[float(i) for i in range(8)])])
    assert shapes(conflicts, "iteration") == [(5,), (8,)]
    assert shapes(conflicts, "list_series") == [(5,), (8,)]


def test_three_objects_complex_conflicts():
    conflicts = ExperimentData.get_array_conflicts([
        run_with({"p": 1}, np.arange(10), series_x=np.ones(10), series_y=np.ones((10, 3))),
        run_with({"p": 1}, np.arange(12), series_x=np.ones(12), series_z=np.ones((12, 5))),
        run_with({"p": 1}, np.arange(8), series_x=np.ones(8), series_y=np.ones((8, 7)),
                 series_z=np.ones((8, 5)))])
    assert shapes(conflicts, "iteration") == [(10,), (12,), (8,)]
    assert shapes(conflicts, "series_x") == [(10,), (12,), (8,)]
    assert shapes(conflicts, "series_y") == [(10, 3), MISSING, (8, 7)]
    assert shapes(conflicts, "series_z") == [MISSING, (12, 5), (8, 5)]


def test_what_else_keeps_runs_apart_is_reported():
    """Beyond shapes: the part a name is in, axes, attrs, and the values of iteration
    and of the arrays that label axes."""
    a = run_with({"p": 1}, np.arange(3), curve=np.ones(3))
    a.arrays.set("final", 1.0, attrs={"unit": "dB"})
    a.arrays.set("snr", np.array([0.0, 5.0]), axes=["snr"])
    b = run_with({"p": 1}, np.arange(3) + 1)
    b.arrays.set("curve", np.ones(3))
    b.arrays.set("final", 1.0)
    b.arrays.set("snr", np.array([0.0, 10.0]), axes=["snr"])

    conflicts = ExperimentData.get_array_conflicts([a, b])
    assert [d["values"] for d in conflicts["iteration"]] == [[0, 1, 2], [1, 2, 3]]
    assert [d["part"] for d in conflicts["curve"]] == ["series", "arrays"]
    assert [d["attrs"] for d in conflicts["final"]] == [{"unit": "dB"}, {}]
    assert [d["values"] for d in conflicts["snr"]] == [[0.0, 5.0], [0.0, 10.0]]
    assert a.can_merge_with(b) is False
