import numpy as np
import pytest

from satsuma import ExperimentData, Filter


LRS = [0.1, 0.01, 0.0, 1e-8]


def make_runs() -> list:
    runs = []
    for i, lr in enumerate(LRS):
        e = ExperimentData({"lr": lr, "net": {"w": 64 * (i + 1)}, "mode": "joint"}, seed=i)
        if i == 1:
            e.meta["note"] = "x"
        e.iteration = np.arange(3)
        e.series.set("train_mse", np.ones(3))
        if i % 2 == 0:
            e.arrays.set("final_mse", np.float64(i))
        runs.append(e)
    return runs


def seeds(runs) -> list:
    return [e["seed"] for e in runs]


def test_a_name_is_looked_up_in_props_params_and_meta():
    f = Filter()
    f["seed"] == 1
    assert seeds(f(make_runs())) == [1]
    f = Filter()
    f["lr"] == 0.1
    assert seeds(f(make_runs())) == [0]
    f = Filter()
    f["num_merged"] == 1
    assert seeds(f(make_runs())) == [0, 1, 2, 3]


def test_a_part_can_be_named():
    f = Filter()
    f.props["seed"] >= 2
    assert seeds(f(make_runs())) == [2, 3]
    f = Filter()
    f.params["seed"] == 1
    assert f(make_runs()) == []
    f = Filter()
    f.props["id"] == None  # noqa: E711, a condition, not a comparison
    assert len(f(make_runs())) == 4
    assert f.metadata is f.meta and f.parameters is f.params and f.properties is f.props


def test_equality_is_exact():
    f = Filter()
    f["lr"] == 0.0
    assert seeds(f(make_runs())) == [2]
    f = Filter()
    f.params["net", "w"] == 64.0
    assert f(make_runs()) == []
    f = Filter()
    f["net"] == {"w": 64}
    assert seeds(f(make_runs())) == [0]


def test_operators():
    runs = make_runs()
    for operator, value, expected in [(">", 0.01, [0]), ("<", 0.01, [2, 3]),
                                      (">=", 0.01, [0, 1]), ("<=", 0.0, [2]),
                                      ("!=", 0.1, [1, 2, 3]), ("in", [0.1, 0.0], [0, 2])]:
        assert seeds(Filter.quick_filter_on_value("lr", value, runs, operator)) == expected


def test_conditions_combine():
    f = Filter()
    f["lr"] < 0.05
    f.props["seed"] != 3
    f.params["net", "w"] > 64
    assert seeds(f(make_runs())) == [1, 2]


def test_values_of_another_type_do_not_match():
    runs = make_runs()
    runs[0].params["lr"] = None
    f = Filter()
    f["lr"] > 0.001
    assert seeds(f(runs)) == [1]
    f = Filter()
    f["mode"] > 1
    assert f(runs) == []


def test_no_key():
    f = Filter()
    f["note"] == Filter.NoKey
    assert seeds(f(make_runs())) == [0, 2, 3]
    f = Filter()
    f["note"] != Filter.NoKey
    assert seeds(f(make_runs())) == [1]
    f = Filter()
    f.params["net", "b"] == Filter.NoKey
    assert len(f(make_runs())) == 4
    with pytest.raises(ValueError, match="NoKey"):
        Filter()["note"] > Filter.NoKey


def test_a_condition_on_an_array_is_refused():
    f = Filter()
    f["final_mse"] < 1
    with pytest.raises(TypeError, match="has_series or has_array"):
        f(make_runs())
    f = Filter()
    f["iteration"] == [0, 1, 2]
    with pytest.raises(TypeError, match="iteration"):
        f(make_runs())


def test_has_series_and_has_array():
    runs = make_runs()
    assert seeds(Filter().has_array("final_mse")(runs)) == [0, 2]
    assert seeds(Filter().has_array("final_mse", present=False)(runs)) == [1, 3]
    assert len(Filter().has_series("train_mse")(runs)) == 4
    assert Filter().has_series("train_mse", "other")(runs) == []
    assert seeds(Filter.quick_filter_on_array("final_mse", runs)) == [0, 2]
    assert len(Filter.quick_filter_on_series("train_mse", runs)) == 4


def test_presence_is_tested_without_reading_arrays(tmp_path):
    for e in make_runs():
        e.dump(tmp_path / f"run{e['seed']}.json")
    runs = [ExperimentData.load_from_file(p) for p in sorted(tmp_path.glob("*.json"))]
    assert seeds(Filter().has_array("final_mse")(runs)) == [0, 2]
    assert not any(e.series.entry("train_mse").loaded for e in runs)


def test_presence_conditions_cannot_contradict_and_need_names():
    f = Filter().has_series("train_mse")
    assert f.has_series("train_mse") is f
    with pytest.raises(ValueError, match="already required to be present"):
        f.has_series("train_mse", present=False)
    with pytest.raises(TypeError):
        Filter().has_array("")


def test_inverse():
    f = Filter()
    f["seed"] == 1
    assert seeds(f(make_runs(), inverse=True)) == [0, 2, 3]


def test_a_node_with_a_condition_cannot_branch():
    f = Filter()
    f["net"] == {"w": 64}
    with pytest.raises(ValueError, match="branching node"):
        f["net", "w"] == 64


def test_repr_shows_the_conditions():
    f = Filter()
    f["lr"] < 0.05
    f.meta["note"] == "x"
    f.has_array("final_mse")
    assert repr(f) == ("Filter(any={'lr': (< 0.05)}, meta={'note': (== 'x')}, "
                       "arrays={'final_mse': (!= <no key>)})")


def run_with_rounds(rounds) -> ExperimentData:
    e = ExperimentData({"rounds_asked": rounds})
    if rounds is not None:
        e.iteration = np.arange(rounds)
    return e


def test_num_rounds():
    runs = [run_with_rounds(n) for n in (300, 200, 100, None)]
    f = Filter()
    f.num_rounds > 200
    assert [e["rounds_asked"] for e in f(runs)] == [300]
    f = Filter()
    f.num_rounds <= 200
    assert [e["rounds_asked"] for e in f(runs)] == [200, 100]
    f = Filter()
    f.num_rounds == None  # noqa: E711, a condition, not a comparison
    assert [e["rounds_asked"] for e in f(runs)] == [None]


def test_is_close_compares_numbers_as_numpy_does():
    runs = make_runs()
    f = Filter()
    f["lr"].is_close(0.0)
    assert seeds(f(runs)) == [2, 3]
    f = Filter()
    f["lr"].is_close(0.0, atol=0.0)
    assert seeds(f(runs)) == [2]
    f = Filter()
    f["lr"].is_close(0.1 + 1e-9, rtol=1e-6)
    assert seeds(f(runs)) == [0]
    assert seeds(Filter.quick_filter_on_value("lr", 0.0, runs, "isclose")) == [2, 3]


def test_is_close_matches_only_numbers_of_the_same_shape():
    runs = make_runs()
    runs[0].params["lr"] = None
    runs[1].params["lr"] = True
    runs[2].params["lr"] = "0.0"
    runs[3].params["lr"] = [0.0, 0.0]
    f = Filter()
    f["lr"].is_close(0.0)
    assert f(runs) == []
    f = Filter()
    f["lr"].is_close([0.0, 1e-12])
    assert seeds(f(runs)) == [3]


def test_repr_shows_num_rounds_and_is_close():
    f = Filter()
    f["lr"].is_close(0.1)
    f.num_rounds > 200
    assert repr(f) == "Filter(any={'lr': (isclose 0.1)}, num_rounds=(> 200))"
