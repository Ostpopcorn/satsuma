import datetime
import logging
import warnings

import numpy as np
import pytest

from satsuma import ExperimentData, MergedSeries
from satsuma._format import validate

N = 6


def make_runs(count=3, **params) -> list:
    runs = []
    for i in range(count):
        e = ExperimentData(dict({"ml": {"p1": 1}}, **params), seed=i)
        e.props["id"] = f"run{i}"
        e.iteration = np.arange(N)
        e.series.set("acc", np.arange(N, dtype=float) + i)
        e.series.set("css", np.full((N, 2), float(i)))
        e.arrays.set("final", np.float64(i))
        runs.append(e)
    return runs


def merge_one(runs, methods) -> ExperimentData:
    merged = ExperimentData.merge(runs, methods=methods)
    assert len(merged) == 1
    validate(merged[0]._run)
    return merged[0]


# What a merge gives

def test_a_list_of_methods_gives_merged_series():
    merged = merge_one(make_runs(), ["mean", "std"])
    acc = merged["acc"]
    assert isinstance(acc, MergedSeries) and acc._fields == ("mean", "std")
    assert np.allclose(acc.mean, np.arange(N) + 1.0)
    assert np.allclose(acc.std, np.std([0.0, 1.0, 2.0]))
    assert merged["final"].mean == pytest.approx(1.0)
    assert merged["css"].shape == (N, 2)


def test_the_mean_alone_gives_plain_arrays():
    merged = merge_one(make_runs(), "mean")
    assert isinstance(merged["acc"], np.ndarray)
    assert np.allclose(merged["acc"], np.arange(N) + 1.0)
    assert merged.series.entry("acc").methods is None


def test_any_other_single_method_gives_merged_series():
    merged = merge_one(make_runs(), "max")
    assert merged["acc"]._fields == ("max",)
    assert np.allclose(merged["acc"].max, np.arange(N) + 2.0)


def test_props_and_meta_of_a_merged_run():
    runs = make_runs()
    for e, elapsed in zip(runs, (1.0, 2.0, 3.0)):
        e.props["elapsed_time"] = elapsed
    runs[1].meta["device"] = "gpu"
    before = datetime.datetime.now()
    merged = merge_one(runs, ["mean"])

    assert merged.props["id"] is None
    assert merged.props["num_merged"] == 3
    assert merged.props["merged_from"] == ["run0", "run1", "run2"]
    assert merged.props["elapsed_time"] == 6.0
    assert datetime.datetime.fromisoformat(merged.props["timestamp"]) >= before
    assert merged.props["seed"] == [0, 1, 2]
    assert dict(merged.meta) == {"device": [None, "gpu", None]}
    assert merged.compare_params(runs[0])


def test_iteration_is_copied():
    merged = merge_one(make_runs(), ["mean"])
    assert np.array_equal(merged.iteration, np.arange(N))
    assert merged._run["iteration"].methods is None


def test_coordinates_are_copied_and_must_agree():
    runs = make_runs()
    for i, e in enumerate(runs):
        e.arrays.set("snr", np.array([0.0, 5.0, 10.0]), axes=["snr"], attrs={"unit": "dB"})
        e.arrays.set("mse", np.full(3, float(i)), axes=["snr"])
    merged = merge_one(runs, ["mean", "std"])
    assert merged.arrays.entry("snr").methods is None
    assert np.array_equal(merged["snr"], [0.0, 5.0, 10.0])
    assert np.allclose(merged["mse"].mean, 1.0)

    runs[2].arrays.set("snr", np.array([0.0, 5.0, 20.0]), axes=["snr"], attrs={"unit": "dB"})
    assert len(ExperimentData.merge(runs)) == 2


# Which runs merge

def change_params(e):
    e.params["ml"] = {"p1": 2}


def change_params_type(e):
    e.params["ml"] = {"p1": 1.0}


def change_iteration_values(e):
    e.iteration = np.arange(N) + 1


def change_shape(e):
    e.arrays["final"] = np.ones(2)


def drop_array(e):
    del e.arrays["final"]


def change_attrs(e):
    e.arrays.set("final", np.float64(2.0), attrs={"unit": "dB"})


def change_axes(e):
    e.series.set("css", np.full((N, 2), 2.0), axes=["iteration", "receiver"])


@pytest.mark.parametrize("change", [change_params, change_params_type, change_iteration_values,
                                    change_shape, drop_array, change_attrs, change_axes])
def test_runs_that_differ_where_merging_compares_are_kept_apart(change):
    runs = make_runs()
    change(runs[2])
    groups = ExperimentData.merge(runs, methods=["mean"])
    assert [g.props["num_merged"] for g in groups] == [2, 1]
    assert not runs[0].can_merge_with(runs[2])
    assert runs[0].can_merge_with(runs[1])


def test_meta_and_dtype_do_not_keep_runs_apart():
    runs = make_runs()
    runs[2].meta["device"] = "gpu"
    runs[2].arrays["final"] = np.float32(2.0)
    assert len(ExperimentData.merge(runs)) == 1


def test_group_by_compatibility_numbers_the_groups_in_order():
    runs = make_runs(4)
    change_params(runs[1])
    groups = ExperimentData.group_by_compatibility(runs)
    assert list(groups) == [0, 1]
    assert groups[0] == [runs[0], runs[2], runs[3]]
    assert groups[1] == [runs[1]]
    assert ExperimentData.group_by_compatibility([]) == {}


# Merging merged runs

def test_merging_merged_groups_of_unequal_size_equals_merging_all_runs():
    runs = make_runs(5)
    methods = ["mean", "min", "max"]
    parts = [merge_one(runs[:2], methods), merge_one(runs[2:], methods)]
    again = merge_one(parts, methods)
    direct = merge_one(runs, methods)

    for name in ("acc", "css", "final"):
        for method in methods:
            assert np.allclose(getattr(again[name], method), getattr(direct[name], method))
    assert again.props["num_merged"] == 5
    assert again.props["merged_from"] == [f"run{i}" for i in range(5)]
    assert again.props["seed"] == [0, 1, 2, 3, 4]


def test_merged_and_single_runs_merge_together():
    runs = make_runs()
    again = merge_one([merge_one(runs[:2], ["mean"]), runs[2]], ["mean"])
    assert np.allclose(again["acc"].mean, np.arange(N) + 1.0)
    assert again.props["seed"] == [0, 1, 2]


def test_a_plain_mean_merges_again_as_a_mean():
    runs = make_runs(3)
    again = merge_one([merge_one(runs[:2], "mean"), runs[2]], "mean")
    assert np.allclose(again["acc"], np.arange(N) + 1.0)
    with pytest.raises(TypeError, match="holds the mean of 2 runs"):
        ExperimentData.merge([merge_one(runs[:2], "mean"), runs[2]], methods=["max"])


def test_var_and_std_of_merged_runs_are_refused():
    merged = merge_one(make_runs(), ["mean", "std"])
    with pytest.raises(TypeError, match="std cannot be computed from runs that are already merged"):
        ExperimentData.merge([merged], methods=["std"])


def test_a_method_the_sources_were_not_merged_with_is_refused():
    merged = merge_one(make_runs(), ["mean"])
    with pytest.raises(TypeError, match="merged without max"):
        ExperimentData.merge([merged], methods=["mean", "max"])


def test_unknown_duplicate_and_missing_methods_are_refused():
    with pytest.raises(ValueError, match="unknown merge method"):
        ExperimentData.merge(make_runs(), methods=["median"])
    with pytest.raises(ValueError, match="asked for twice"):
        ExperimentData.merge(make_runs(), methods=["mean", "mean"])
    with pytest.raises(ValueError, match="at least one"):
        ExperimentData.merge(make_runs(), methods=[])


# Values

def test_nan_is_treated_as_missing():
    runs = make_runs()
    runs[1].arrays["final"] = np.float64("nan")
    assert merge_one(runs, ["mean"])["final"].mean == pytest.approx(1.0)


def test_slots_that_are_nan_in_every_run_are_logged_not_warned(caplog):
    runs = make_runs()
    for e in runs:
        e.arrays["final"] = np.float64("nan")
    with warnings.catch_warnings(), caplog.at_level(logging.INFO, logger="satsuma"):
        warnings.simplefilter("error")
        merged = merge_one(runs, ["mean", "min", "std"])
    assert np.isnan(merged["final"].mean) and np.isnan(merged["final"].min)
    assert "'final': 3 empty slice warning(s) during merge" in caplog.text


def test_complex_values_stay_complex():
    runs = make_runs()
    for i, e in enumerate(runs):
        e.arrays["h"] = np.array([1 + 2j, 3 - 4j]) * (i + 1)
    merged = merge_one(runs, ["mean", "std"])
    assert np.allclose(merged["h"].mean, np.array([1 + 2j, 3 - 4j]) * 2)
    assert merged["h"].std.dtype.kind == "f"
    with pytest.raises(TypeError, match="complex, so it has no max"):
        ExperimentData.merge(runs, methods=["max"])


def test_integer_series_merge_to_floats():
    runs = make_runs()
    for i, e in enumerate(runs):
        e.arrays["count"] = np.array([i, i + 1])
    assert np.allclose(merge_one(runs, "mean")["count"], [1.0, 2.0])


def test_a_merged_run_round_trips(tmp_path):
    merged = merge_one(make_runs(), ["mean", "std"])
    back = ExperimentData.load_from_file(merged.dump(tmp_path))
    assert back.compare_data(merged) and back.compare_params(merged)
    assert dict(back.meta) == dict(merged.meta)
    assert back.props["merged_from"] == ["run0", "run1", "run2"]


# One series or array on its own

def test_merge_numeric_series_reduces_over_the_runs():
    reduced = ExperimentData.merge_numeric_series(make_runs(), "css", methods=["mean", "max"])
    assert reduced._fields == ("mean", "max")
    assert np.allclose(reduced.mean, np.ones((N, 2)))
    assert np.allclose(reduced.max, np.full((N, 2), 2.0))
    assert ExperimentData.merge_numeric_series(make_runs(), "final")._fields == ("mean",)


def test_merge_numeric_series_reduces_spatially():
    runs = make_runs()
    for e in runs:
        e.series.set("css", np.tile([0.0, 2.0], (N, 1)) + e["seed"])
    reduced = ExperimentData.merge_numeric_series(runs, "css", methods=["mean", "max"],
                                                  reduction="spatial")
    assert reduced.shape == (N,)
    assert np.allclose(reduced.mean, 2.0)
    assert np.allclose(reduced.max, 4.0)


def test_merge_numeric_series_refuses_what_it_cannot_reduce():
    runs = make_runs()
    with pytest.raises(ValueError, match="Invalid reduction"):
        ExperimentData.merge_numeric_series(runs, "acc", reduction="time")
    with pytest.raises(KeyError, match="no series or array 'nothing'"):
        ExperimentData.merge_numeric_series(runs, "nothing")
    runs[2].arrays["final"] = np.ones(2)
    with pytest.raises(ValueError, match="different shapes"):
        ExperimentData.merge_numeric_series(runs, "final")
