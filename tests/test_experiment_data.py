import copy
import datetime
import gc
import json
import logging
import pickle
import re
import time
import weakref

import numpy as np
import pytest

from satsuma import ExperimentData, MergedSeries
from satsuma._format import Entry, FormatError, validate


PARAMS = {"S": 4, "lr": 0.1, "func": {"class": "FuncAverage", "K": 4}}


def make_run(seed=0, **params) -> ExperimentData:
    e = ExperimentData(dict(PARAMS, **params), {"device": "cpu"}, seed=seed)
    e.iteration = np.arange(5)
    e.series.set("train_mse", np.linspace(1.0, 0.0, 5) + seed)
    e.arrays.set("final_mse", np.float64(0.25 + seed))
    e.arrays.set("energy_per_sender", np.ones(4), axes=["sender"], attrs={"unit": "J"})
    return e


def assert_same_run(a: ExperimentData, b: ExperimentData) -> None:
    for part in ("props", "params", "meta"):
        assert dict(getattr(a, part)) == dict(getattr(b, part))
    assert np.array_equal(a.iteration, b.iteration)
    for part in ("series", "arrays"):
        assert list(getattr(a, part)) == list(getattr(b, part))
        for name in getattr(a, part):
            ea = getattr(a, part).entry(name)
            eb = getattr(b, part).entry(name)
            assert (ea.shape, ea.dtype, ea.axes, ea.attrs) == (eb.shape, eb.dtype, eb.axes, eb.attrs)
            assert np.array_equal(a[name], b[name])


# The parts and the names in them

def test_a_new_run_has_its_props():
    e = ExperimentData({"S": 4})
    assert e.props["id"] is None
    assert e.props["num_merged"] == 1
    assert e.props["elapsed_time"] == 0.0
    datetime.datetime.fromisoformat(e.props["timestamp"])
    assert "merged_from" not in e.props
    assert e.iteration is None and len(e.series) == 0 and len(e.arrays) == 0


def test_a_name_is_found_in_whichever_part_holds_it():
    e = make_run()
    assert e["lr"] == 0.1
    assert e["seed"] == 0
    assert e["num_merged"] == 1
    assert e["func", "K"] == 4
    assert np.array_equal(e["iteration"], np.arange(5))
    assert np.array_equal(e["train_mse"], np.linspace(1.0, 0.0, 5))
    assert e["energy_per_sender", 0] == 1.0
    assert [e.part_of(n) for n in ("id", "seed", "lr", "device", "iteration", "train_mse",
                                   "final_mse")] \
        == ["props", "props", "params", "meta", "iteration", "series", "arrays"]
    assert e.part_of("merged_from") is None
    assert "lr" in e and "nothing" not in e
    with pytest.raises(KeyError, match="'nothing' is not a name in this run"):
        e["nothing"]


def test_parts_and_their_aliases_are_the_same_objects():
    e = make_run()
    assert e.props is e.properties
    assert e.params is e.parameters
    assert e.meta is e.metadata
    assert e.params is e.params


def test_values_are_set_through_their_part():
    e = make_run()
    e.params["L"] = 3
    e.meta["host"] = "lab1"
    e.props["id"] = "abc"
    e.arrays["x"] = np.ones(2)
    e.series.set("acc", np.zeros(5), axes=["iteration"], attrs={"unit": "%"})
    del e.meta["host"]

    assert e["L"] == 3 and e["id"] == "abc" and "host" not in e
    assert e.arrays.entry("x").axes is None
    assert e.series.entry("acc").attrs == {"unit": "%"}
    validate(e._run)


def test_values_are_stored_in_canonical_form():
    e = make_run()
    e.params["shape"] = (2, 3)
    e.meta["n"] = np.int64(3)
    assert e["shape"] == [2, 3]
    assert type(e["n"]) is int
    with pytest.raises(TypeError, match="meta/bad: a value of type set"):
        e.meta["bad"] = {1, 2}


def test_attribute_access_and_item_assignment_are_refused():
    e = make_run()
    with pytest.raises(AttributeError, match="set through its part"):
        e.final_mse = np.ones(1)
    with pytest.raises(AttributeError):
        e.final_mse
    with pytest.raises(TypeError, match="set through its part"):
        e["final_mse"] = 1


def run_with_nan(part: str) -> ExperimentData:
    e = ExperimentData(PARAMS)
    e.iteration = np.arange(4)
    getattr(e, part)["x"] = np.full(4, np.nan)
    return e


@pytest.mark.parametrize("part", ["series", "arrays"])
def test_reading_an_array_returns_the_stored_array_and_it_is_writable(part):
    e = run_with_nan(part)
    stored = getattr(e, part)["x"]
    assert e["x"] is stored
    assert getattr(e, part)["x"] is stored
    assert stored.flags.writeable


@pytest.mark.parametrize("part", ["series", "arrays"])
@pytest.mark.parametrize("through", ["run", "part"])
def test_a_run_can_be_filled_in_place(part, through):
    e = run_with_nan(part)
    for i in range(4):
        if through == "run":
            e["x"][i] = i + 0.5
        else:
            getattr(e, part)["x"][i] = i + 0.5
    assert np.array_equal(getattr(e, part)["x"], np.arange(4) + 0.5)
    assert not np.isnan(e["x"]).any()


REFUSED = {
    "parameter named like an array": (
        lambda e: e.params.__setitem__("final_mse", 1), "used by both params and arrays"),
    "meta named like a parameter": (
        lambda e: e.meta.__setitem__("lr", 1), "used by both params and meta"),
    "parameter named like a props field": (
        lambda e: e.params.__setitem__("id", "x"), "used by both props and params"),
    "array named like a series": (
        lambda e: e.arrays.set("train_mse", np.ones(2)), "used by both series and arrays"),
    "series off the iteration axis": (
        lambda e: e.series.set("bad", np.ones(3)), "length of iteration"),
    "name with a leading underscore": (
        lambda e: e.arrays.set("_x", 1.0), "identifier"),
    "iteration of another length": (
        lambda e: setattr(e, "iteration", np.arange(6)), "length of iteration"),
    "no iteration under series": (
        lambda e: setattr(e, "iteration", None), "without iteration cannot hold series"),
}


@pytest.mark.parametrize("change, message", REFUSED.values(), ids=REFUSED.keys())
def test_a_change_that_breaks_a_rule_is_refused_and_undone(change, message):
    e = make_run()
    before = copy.deepcopy(e)
    with pytest.raises(FormatError, match=message):
        change(e)
    assert_same_run(e, before)
    validate(e._run)


def test_the_seed_is_a_prop():
    e = ExperimentData({"S": 1}, seed=np.int64(7))
    assert e["seed"] == 7 and type(e["seed"]) is int
    e.props["seed"] = 8
    assert e.props["seed"] == 8
    assert ExperimentData({"S": 1}).props["seed"] is None
    with pytest.raises(FormatError, match="seed must be an integer or null"):
        e.props["seed"] = 1.5
    with pytest.raises(FormatError, match="'seed' is used by both props and params"):
        ExperimentData({"seed": 1})


def test_props_kept_by_satsuma_cannot_be_set():
    e = make_run()
    with pytest.raises(KeyError, match="kept by satsuma"):
        e.props["num_merged"] = 2
    with pytest.raises(KeyError):
        del e.props["id"]


def test_iteration_comes_before_series():
    e = ExperimentData({"S": 1})
    with pytest.raises(FormatError, match="without iteration cannot hold series"):
        e.series.set("mse", np.ones(3))
    e.iteration = np.arange(3)
    e.series.set("mse", np.ones(3))
    assert e.num_rounds == 3


def test_num_rounds_and_path():
    e = make_run()
    assert e.num_rounds == 5
    assert ExperimentData({"S": 1}).num_rounds is None
    assert e.path is None


# Files

def test_dump_and_load_round_trip(tmp_path):
    e = make_run()
    e.props["id"] = "abc"
    path = e.dump(tmp_path)
    assert path == tmp_path / "abc.json"
    assert e.path == path

    back = ExperimentData.load_from_file(path)
    assert back.path == path
    assert_same_run(back, e)


def test_dump_without_an_id_names_the_file_after_the_time(tmp_path):
    path = make_run().dump(tmp_path)
    assert re.fullmatch(r"\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d-\d{6}\.json", path.name)


def test_dump_sets_an_unset_elapsed_time(tmp_path):
    e = make_run()
    time.sleep(0.01)
    e.dump(tmp_path / "a.json")
    assert e.props["elapsed_time"] > 0
    kept = ExperimentData({"S": 1}, elapsed_time=2.5)
    kept.dump(tmp_path / "b.json")
    assert ExperimentData.load_from_file(tmp_path / "b.json").props["elapsed_time"] == 2.5


def test_arrays_are_read_on_first_use(tmp_path):
    path = make_run().dump(tmp_path / "a.json")
    back = ExperimentData.load_from_file(path)
    assert not back.series.entry("train_mse").loaded
    back["train_mse"]
    assert back.series.entry("train_mse").loaded
    assert not back.arrays.entry("final_mse").loaded
    back.load()
    assert all(back.arrays.entry(name).loaded for name in back.arrays)


def loaded_names(e: ExperimentData) -> list:
    return [name for name, entry in e._named_entries() if entry.loaded]


def test_load_takes_a_whitelist_and_a_blacklist(tmp_path):
    path = make_run().dump(tmp_path / "a.json")

    back = ExperimentData.load_from_file(path)
    back.load(whitelist=["train_mse", "not_in_this_run"])
    assert loaded_names(back) == ["train_mse"]

    back = ExperimentData.load_from_file(path)
    back.load(blacklist=["final_mse"])
    assert loaded_names(back) == ["iteration", "train_mse", "energy_per_sender"]

    back = ExperimentData.load_from_file(path)
    back.load(whitelist=["train_mse", "final_mse"], blacklist=["final_mse"])
    assert loaded_names(back) == ["train_mse"]


def test_load_from_file_can_read_everything_at_once(tmp_path):
    path = make_run().dump(tmp_path / "a.json")
    assert loaded_names(ExperimentData.load_from_file(path)) == []
    assert loaded_names(ExperimentData.load_from_file(path, lazy=False)) == \
        ["iteration", "train_mse", "final_mse", "energy_per_sender"]


def test_load_from_file_checks_that_the_files_exist_only_when_asked(tmp_path):
    path = make_run().dump(tmp_path / "a.json")
    (tmp_path / "a.final_mse.npy").unlink()
    ExperimentData.load_from_file(path)
    with pytest.raises(FileNotFoundError, match="a.final_mse.npy"):
        ExperimentData.load_from_file(path, check_file_exists=True)


def test_purge_unloaded_keeps_only_what_was_loaded(tmp_path):
    e = make_run()
    e.arrays.set("extra", np.zeros(3))
    back = ExperimentData.load_from_file(e.dump(tmp_path / "a.json"))
    back.load(whitelist=["final_mse"])

    assert back.purge_unloaded() is back
    assert list(back.series) == [] and list(back.arrays) == ["final_mse"]
    assert back.num_rounds == 5
    written = ExperimentData.load_from_file(back.dump(tmp_path / "b.json"))
    assert list(written.arrays) == ["final_mse"] and list(written.series) == []


def test_purge_by_path_and_by_object(tmp_path, caplog):
    first = make_run()
    first.dump(tmp_path / "first.json")
    second_path = make_run(seed=1).dump(tmp_path / "second.json")

    ExperimentData.purge_by_path(tmp_path / "first")
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith("first")) == []

    ExperimentData.purge_by_object(ExperimentData.load_from_file(second_path))
    assert list(tmp_path.iterdir()) == []

    with caplog.at_level(logging.WARNING, logger="satsuma"):
        ExperimentData.purge_by_object(make_run())
    assert "No path to parameter file." in caplog.text
    with pytest.raises(FileNotFoundError):
        ExperimentData.purge_by_path(tmp_path / "first.json")


def merged_from_two(tmp_path) -> ExperimentData:
    """A merged run, built from its run dict, with its two sources stored as a and b."""
    for seed, identifier in enumerate(("a", "b")):
        source = make_run(seed=seed)
        source.props["id"] = identifier
        source.dump(tmp_path)
    run = {"props": {"id": None, "seed": [0, 1], "timestamp": "2026-11-27T10:00:00",
                     "elapsed_time": 2.0, "num_merged": 2, "merged_from": ["a", "b"]},
           "params": dict(PARAMS), "meta": {"device": ["cpu", "cpu"]}, "iteration": None,
           "series": {}, "arrays": {"final_mse": Entry.from_value(np.float64(0.75))}}
    return ExperimentData._from_run(run)


def test_purging_a_merged_run_never_touches_its_sources(tmp_path, caplog):
    merged = merged_from_two(tmp_path)
    with caplog.at_level(logging.WARNING, logger="satsuma"):
        ExperimentData.purge_by_object(merged)
    assert "merged from 2 runs and is not stored on disk" in caplog.text
    assert (tmp_path / "a.json").exists() and (tmp_path / "b.json").exists()

    stored = merged.dump(tmp_path / "merged.json")
    ExperimentData.purge_by_object(merged)
    assert not stored.exists()
    assert (tmp_path / "a.json").exists() and (tmp_path / "b.json").exists()


SPEC_EXAMPLE = {
    "format": 2,
    "props": {"id": "10529f68f6acce02", "seed": 0, "timestamp": "2026-09-07T16:41:20.426730",
              "elapsed_time": 5.581325, "num_merged": 1},
    "params": {"mode": "joint", "S": 4, "lr": 0.0001, "func": {"class": "FuncAverage", "K": 4}},
    "meta": {"device": "cpu"},
    "iteration": {"file": "10529f68f6acce02.iteration.npy", "dtype": "int64", "shape": [50]},
    "series": {"train_mse": {"file": "10529f68f6acce02.train_mse.npy", "dtype": "float64",
                             "shape": [50]}},
    "arrays": {
        "final_mse": {"file": "10529f68f6acce02.final_mse.npy", "dtype": "float64",
                      "shape": [], "attrs": {"description": "test MSE after training"}},
        "energy_per_sender": {"file": "10529f68f6acce02.energy_per_sender.npy",
                              "dtype": "float64", "shape": [4], "axes": ["sender"]}},
}


def test_the_example_of_the_specification_reads_and_writes_back(tmp_path):
    """FORMAT.md section 3, written by hand: both directions follow the spec, not just
    each other."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "10529f68f6acce02.json").write_text(json.dumps(SPEC_EXAMPLE, indent=2))
    np.save(source / "10529f68f6acce02.iteration.npy", np.arange(50, dtype=np.int64))
    np.save(source / "10529f68f6acce02.train_mse.npy", np.linspace(1.0, 0.0, 50))
    np.save(source / "10529f68f6acce02.final_mse.npy", np.float64(0.25))
    np.save(source / "10529f68f6acce02.energy_per_sender.npy", np.ones(4))

    e = ExperimentData.load_from_file(source / "10529f68f6acce02.json")
    assert e["lr"] == 0.0001 and e["device"] == "cpu" and e["final_mse"] == 0.25
    assert e.arrays.entry("energy_per_sender").axes == ["sender"]

    written = tmp_path / "written"
    written.mkdir()
    path = e.dump(written)
    assert json.loads(path.read_text()) == SPEC_EXAMPLE


# Comparing runs

def test_compare_params_is_exact():
    assert make_run().compare_params(make_run(seed=1))
    assert make_run(L=1).compare_params(make_run(L=1))
    assert not make_run(L=1).compare_params(make_run(L=1.0))
    assert not make_run(L=1).compare_params(make_run(L=True))
    assert make_run(lp=float("nan")).compare_params(make_run(lp=float("nan")))


def test_compare_data():
    assert make_run().compare_data(make_run())
    assert not make_run().compare_data(make_run(seed=1))

    a, b = make_run(), make_run()
    for e in (a, b):
        e.arrays["final_mse"] = np.float64("nan")
    assert a.compare_data(b)

    b.arrays.set("energy_per_sender", np.ones(4), axes=["sender"], attrs={"unit": "kJ"})
    assert not a.compare_data(b)
    b.arrays.set("energy_per_sender", np.ones(4, dtype=np.float32), axes=["sender"],
                 attrs={"unit": "J"})
    assert not a.compare_data(b)


def with_snr(e: ExperimentData, values) -> ExperimentData:
    e.arrays.set("snr", np.asarray(values, dtype=float), axes=["snr"])
    e.arrays.set("mse", np.ones(3), axes=["snr"])
    return e


def test_can_merge_with():
    assert make_run().can_merge_with(make_run(seed=1))
    assert not make_run().can_merge_with(make_run(L=2))
    other_shape = make_run()
    other_shape.arrays["final_mse"] = np.ones(2)
    assert not make_run().can_merge_with(other_shape)
    other_attrs = make_run()
    other_attrs.arrays.set("energy_per_sender", np.ones(4), axes=["sender"], attrs={"unit": "kJ"})
    assert not make_run().can_merge_with(other_attrs)
    assert with_snr(make_run(), [0, 5, 10]).can_merge_with(with_snr(make_run(seed=1), [0, 5, 10]))
    assert not with_snr(make_run(), [0, 5, 10]).can_merge_with(with_snr(make_run(), [0, 5, 20]))


def test_equality_is_identity():
    a, b = make_run(), make_run()
    assert a == a and a != b
    assert len({a, b}) == 2


# Slicing along the iteration axis

def test_slice_iterations_touches_iteration_and_series_only():
    e = make_run()
    assert e.slice_iterations(slice(1, 4)) is e
    assert np.array_equal(e.iteration, [1, 2, 3])
    assert np.array_equal(e["train_mse"], np.linspace(1.0, 0.0, 5)[1:4])
    assert e["final_mse"] == 0.25
    assert np.array_equal(e["energy_per_sender"], np.ones(4))


def test_slicing_slices_merged_series():
    e = make_run()
    e.series.set("acc", MergedSeries.make({"mean": np.arange(5.0), "std": np.ones(5)}))
    e.slice_iterations(slice(2))
    assert e["acc"]._fields == ("mean", "std")
    assert np.array_equal(e["acc"].mean, [0.0, 1.0])


def test_trim_iterations_and_trimming_beyond_the_run():
    e = make_run()
    e.trim_iterations(2)
    assert e.num_rounds == 2
    with pytest.warns(UserWarning, match="Trimming to length longer") as caught:
        assert e.trim_iterations(10) is e
    assert caught[0].filename == __file__
    assert e.num_rounds == 2


# Copies

def test_copies_and_pickles_are_whole_runs():
    e = make_run()
    for copied in (copy.deepcopy(e), pickle.loads(pickle.dumps(e))):
        assert_same_run(copied, e)
        assert copied.params is copied.parameters
    copied = copy.deepcopy(e)
    copied.params["S"] = 5
    assert e["S"] == 4


def test_repr_names_what_the_run_holds():
    assert repr(make_run()) == (
        "ExperimentData(id=None, params=['S', 'lr', 'func'], meta=['device'], iteration=5, "
        "series=['train_mse'], arrays=['final_mse', 'energy_per_sender'])")


def test_a_dropped_run_is_freed_without_the_garbage_collector():
    """A run and its part views must not refer to each other in a loop, or a run and
    the arrays it loaded wait for the collector instead of being freed at once."""
    gc.disable()
    try:
        e = make_run()
        freed = weakref.ref(e)
        del e
        assert freed() is None
    finally:
        gc.enable()
