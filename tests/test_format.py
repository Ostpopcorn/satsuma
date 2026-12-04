import json

import numpy as np
import pytest

from satsuma import MergedSeries
from satsuma._format import (Entry, FormatError, ROOT_KEYS, canonical, canonical_text,
                             delete_run, read_run, write_run)


def make_run(**parts) -> dict:
    run = {
        "props": {"id": "abc", "seed": 0, "timestamp": "2026-11-26T10:00:00",
                  "elapsed_time": 1.5, "num_merged": 1},
        "params": {"S": 4, "lr": 0.001, "func": {"class": "FuncAverage", "K": 4}},
        "meta": {"device": "cpu"},
        "iteration": Entry.from_value(np.arange(5)),
        "series": {"train_mse": Entry.from_value(np.linspace(1.0, 0.0, 5))},
        "arrays": {
            "final_mse": Entry.from_value(np.float64(0.25),
                                          attrs={"description": "test MSE after training"}),
            "energy_per_sender": Entry.from_value(np.ones(4), axes=["sender"],
                                                  attrs={"unit": "J"}),
        },
    }
    run.update(parts)
    return run


def merged_run() -> dict:
    final = MergedSeries.make({"mean": np.full(3, 2.0), "std": np.full(3, 0.5)})
    return make_run(
        props={"id": "m1", "seed": [0, 1], "timestamp": "2026-11-26T11:00:00",
               "elapsed_time": 3.0, "num_merged": 2, "merged_from": ["a", "b"]},
        meta={"device": ["cpu", "cpu"]},
        iteration=None, series={}, arrays={"final_mse": Entry.from_value(final)})


def stored_files(folder) -> list:
    return sorted(p.name for p in folder.iterdir())


# Canonical values (FORMAT.md section 2)

def test_canonical_converts_tuples_numpy_and_keys():
    value = {"t": (1, 2), "n": np.int64(3), "f": np.float32(0.5), "a": np.arange(3), 1: "x"}
    assert canonical(value) == {"t": [1, 2], "n": 3, "f": 0.5, "a": [0, 1, 2], "1": "x"}


def test_canonical_keeps_int_float_and_bool_apart():
    assert canonical_text(1) != canonical_text(1.0)
    assert canonical_text(True) != canonical_text(1)


def test_canonical_text_ignores_key_order_and_matches_nan():
    assert canonical_text({"b": 1, "a": 2}) == canonical_text({"a": 2, "b": 1})
    assert canonical_text({"lp": float("nan")}) == canonical_text({"lp": np.float64("nan")})


@pytest.mark.parametrize("value, path, type_name", [
    ({"net": {"w": {1, 2}}}, "net/w", "set"),
    ({"h": [1, 2j]}, "h/1", "complex"),
    ({"k": {(1, 2): 3}}, "k", "tuple"),
])
def test_canonical_names_what_cannot_be_stored(value, path, type_name):
    with pytest.raises(TypeError, match=f"{path}: a (value|key) of type {type_name}"):
        canonical(value)


# Writing and reading (sections 3 to 6)

def test_round_trip(tmp_path):
    run = make_run()
    write_run(tmp_path / "abc.json", run)
    back = read_run(tmp_path / "abc.json")

    for part in ("props", "params", "meta"):
        assert back[part] == run[part]
    assert np.array_equal(back["iteration"].value, run["iteration"].value)
    for part in ("series", "arrays"):
        assert back[part].keys() == run[part].keys()
        for name, entry in run[part].items():
            stored = back[part][name]
            assert (stored.shape, stored.dtype, stored.axes, stored.attrs) == \
                   (entry.shape, entry.dtype, entry.axes, entry.attrs)
            assert np.array_equal(stored.value, entry.value)


def test_layout_on_disk(tmp_path):
    write_run(tmp_path / "abc.json", make_run())
    doc = json.loads((tmp_path / "abc.json").read_text())

    assert list(doc) == list(ROOT_KEYS)
    assert doc["format"] == 2
    assert doc["iteration"] == {"file": "abc.iteration.npy", "dtype": "int64", "shape": [5]}
    assert doc["arrays"]["energy_per_sender"] == {
        "file": "abc.energy_per_sender.npy", "dtype": "float64", "shape": [4],
        "axes": ["sender"], "attrs": {"unit": "J"}}
    # axes and attrs are written only when set, and a 0-d array has shape [].
    assert doc["series"]["train_mse"] == {"file": "abc.train_mse.npy", "dtype": "float64",
                                          "shape": [5]}
    assert doc["arrays"]["final_mse"]["shape"] == []
    assert stored_files(tmp_path) == ["abc.energy_per_sender.npy", "abc.final_mse.npy",
                                      "abc.iteration.npy", "abc.json", "abc.train_mse.npy"]


def test_merged_entry_round_trip(tmp_path):
    write_run(tmp_path / "m1.json", merged_run())
    doc = json.loads((tmp_path / "m1.json").read_text())
    assert doc["arrays"]["final_mse"] == {
        "methods": {"mean": {"file": "m1.final_mse.mean.npy", "dtype": "float64"},
                    "std": {"file": "m1.final_mse.std.npy", "dtype": "float64"}},
        "shape": [3]}

    final = read_run(tmp_path / "m1.json")["arrays"]["final_mse"].value
    assert isinstance(final, MergedSeries)
    assert final._fields == ("mean", "std")
    assert np.array_equal(final.mean, np.full(3, 2.0))
    assert np.array_equal(final.std, np.full(3, 0.5))


def test_a_0d_merged_entry_round_trips(tmp_path):
    final = MergedSeries.make({"mean": np.float64(2.0), "std": np.float64(0.5)})
    run = merged_run()
    run["arrays"] = {"final_mse": Entry.from_value(final)}
    write_run(tmp_path / "m1.json", run)
    stored = read_run(tmp_path / "m1.json")["arrays"]["final_mse"]
    assert stored.shape == ()
    assert (float(stored.value.mean), float(stored.value.std)) == (2.0, 0.5)


def test_complex_arrays_round_trip(tmp_path):
    h = np.array([1 + 2j, 3 - 4j])
    write_run(tmp_path / "c.json", make_run(arrays={"h": Entry.from_value(h)}))
    stored = read_run(tmp_path / "c.json")["arrays"]["h"]
    assert stored.dtype == "complex128"
    assert np.array_equal(stored.value, h)


def test_object_arrays_are_refused():
    with pytest.raises(FormatError, match="object array"):
        Entry.from_value(np.array([{"a": 1}], dtype=object))


def test_reading_needs_only_the_json(tmp_path):
    write_run(tmp_path / "abc.json", make_run())
    for npy in tmp_path.glob("*.npy"):
        npy.unlink()

    run = read_run(tmp_path / "abc.json")
    entry = run["series"]["train_mse"]
    assert not entry.loaded
    assert (entry.shape, entry.dtype) == ((5,), "float64")
    with pytest.raises(FileNotFoundError):
        entry.value


def test_check_file_exists_finds_a_missing_array_without_reading_any(tmp_path):
    write_run(tmp_path / "m1.json", merged_run())
    (tmp_path / "m1.final_mse.std.npy").unlink()
    read_run(tmp_path / "m1.json")
    with pytest.raises(FileNotFoundError, match="m1.json lists m1.final_mse.std.npy"):
        read_run(tmp_path / "m1.json", check_file_exists=True)


def test_an_array_that_changed_on_disk_is_refused(tmp_path):
    write_run(tmp_path / "abc.json", make_run())
    run = read_run(tmp_path / "abc.json")
    np.save(tmp_path / "abc.train_mse.npy", np.zeros(6))
    with pytest.raises(FormatError, match="changed on disk"):
        run["series"]["train_mse"].value


def test_no_temporary_files_are_left(tmp_path):
    write_run(tmp_path / "abc.json", make_run())
    assert not list(tmp_path.glob("*.tmp"))


def test_an_invalid_run_writes_nothing(tmp_path):
    with pytest.raises(FormatError):
        write_run(tmp_path / "abc.json", make_run(params={"final_mse": 1}))
    with pytest.raises(TypeError):
        write_run(tmp_path / "abc.json", make_run(meta={"seed": {1, 2}}))
    assert stored_files(tmp_path) == []


def test_rewriting_removes_the_files_no_longer_listed(tmp_path):
    write_run(tmp_path / "abc.json", make_run())
    write_run(tmp_path / "abc.json", make_run(series={}, arrays={
        "final_mse": Entry.from_value(np.float64(0.5))}))

    assert stored_files(tmp_path) == ["abc.final_mse.npy", "abc.iteration.npy", "abc.json"]
    assert read_run(tmp_path / "abc.json")["arrays"]["final_mse"].value == 0.5


def test_a_run_can_be_written_over_the_files_it_was_read_from(tmp_path):
    write_run(tmp_path / "abc.json", make_run())
    run = read_run(tmp_path / "abc.json")
    run["meta"]["note"] = "rewritten"
    write_run(tmp_path / "abc.json", run)

    back = read_run(tmp_path / "abc.json")
    assert back["meta"]["note"] == "rewritten"
    assert np.array_equal(back["series"]["train_mse"].value, np.linspace(1.0, 0.0, 5))


def test_values_are_stored_in_canonical_form(tmp_path):
    write_run(tmp_path / "abc.json", make_run(params={"shape": (2, 3), "n": np.int64(7)}))
    assert read_run(tmp_path / "abc.json")["params"] == {"shape": [2, 3], "n": 7}


def test_attrs_changed_in_place_are_stored_in_canonical_form(tmp_path):
    entry = Entry.from_value(np.ones(2), attrs={"range": (0, 1)})
    entry.attrs["scale"] = np.float32(0.5)
    write_run(tmp_path / "abc.json", make_run(arrays={"x": entry}))
    assert read_run(tmp_path / "abc.json")["arrays"]["x"].attrs == {"range": [0, 1],
                                                                    "scale": 0.5}


def test_delete_run_removes_the_json_and_the_arrays_it_lists(tmp_path):
    write_run(tmp_path / "abc.json", make_run())
    np.save(tmp_path / "unrelated.npy", np.zeros(1))
    delete_run(tmp_path / "abc.json")
    assert stored_files(tmp_path) == ["unrelated.npy"]


# Rules of a run (sections 1, 3 and 4)

def with_arrays(**arrays):
    return lambda run: run["arrays"].update(arrays)


def with_props(**props):
    return lambda run: run["props"].update(props)


def coordinate(values, axes):
    return Entry.from_value(np.asarray(values, dtype=float), axes=axes)


INVALID = {
    "props field as a parameter": (
        lambda run: run["params"].update(id=1), "'id' is used by both props and params"),
    "props field that is absent": (
        lambda run: run["params"].update(merged_from=1), "'merged_from' is used by both"),
    "parameter and meta": (
        lambda run: run["meta"].update(S=1), "'S' is used by both params and meta"),
    "array named iteration": (
        with_arrays(iteration=Entry.from_value(np.ones(2))), "'iteration' is used by both"),
    "series and array": (
        with_arrays(train_mse=Entry.from_value(np.ones(2))), "'train_mse' is used by both"),
    "leading underscore": (with_arrays(_x=Entry.from_value(1.0)), "identifier"),
    "dot in a name": (lambda run: run["arrays"].update({"a.b": Entry.from_value(1.0)}),
                      "identifier"),
    "series without iteration": (
        lambda run: run.update(iteration=None), "without iteration cannot hold series"),
    "series off the iteration axis": (
        lambda run: run["series"].update(bad=Entry.from_value(np.ones(4))),
        "first axis must have the length of iteration"),
    "iteration not 1-D": (
        lambda run: run.update(iteration=Entry.from_value(np.ones((5, 2)))), "must be 1-D"),
    "merged iteration": (
        lambda run: run.update(iteration=Entry.from_value(
            MergedSeries.make({"mean": np.arange(5)}))), "never a merged entry"),
    "axes of the wrong length": (
        with_arrays(e=Entry.from_value(np.ones(4), axes=["a", "b"])), "must list 1 names"),
    "series axes not starting with iteration": (
        lambda run: run["series"].update(s=Entry.from_value(np.ones((5, 2)),
                                                            axes=["sender", None])),
        "must start with 'iteration'"),
    "iteration axis of the wrong length": (
        with_arrays(e=Entry.from_value(np.ones(3), axes=["iteration"])),
        "iteration has length 5"),
    "coordinate of the wrong length": (
        with_arrays(snr=coordinate([1, 2], ["snr"]),
                    mse=Entry.from_value(np.ones(3), axes=["snr"])),
        "must be 1-D with length 3"),
    "coordinate not labelled by itself": (
        with_arrays(snr=coordinate([1, 2, 3], None),
                    mse=Entry.from_value(np.ones(3), axes=["snr"])),
        r"its own axes must be \['snr'\]"),
    "axis named after a series": (
        with_arrays(e=Entry.from_value(np.ones(5), axes=["train_mse"])),
        "only arrays label axes"),
    "unknown props field": (with_props(host="x"), "unknown field 'host'"),
    "missing props field": (lambda run: run["props"].pop("timestamp"), "lacks the field"),
    "integer id": (with_props(id=5), "string or null"),
    "timestamp not ISO 8601": (with_props(timestamp="yesterday"), "ISO 8601"),
    "negative elapsed time": (with_props(elapsed_time=-1.0), ">= 0"),
    "num_merged of zero": (with_props(num_merged=0), "integer >= 1"),
    "merged run without merged_from": (with_props(num_merged=2), "needs merged_from"),
    "attrs that are not a dict": (
        lambda run: setattr(run["arrays"]["final_mse"], "attrs", [1]), "must be a dict"),
    "merged_from of the wrong length": (with_props(merged_from=["a"], num_merged=2),
                                        r"must list num_merged \(2\) ids"),
    "merged run with a meta value per run missing": (
        lambda run: run["props"].update(num_merged=2, merged_from=["a", "b"], seed=[0, 1]),
        "one value per original run"),
    "seed that is a float": (with_props(seed=1.5), "seed must be an integer or null"),
    "seed that is a bool": (with_props(seed=True), "seed must be an integer or null"),
    "merged run with one seed": (
        with_props(num_merged=2, merged_from=["a", "b"], seed=0), "one seed per original run"),
    "parameter named seed": (
        lambda run: run["params"].update(seed=1), "'seed' is used by both props and params"),
}


@pytest.mark.parametrize("change, message", INVALID.values(), ids=INVALID.keys())
def test_invalid_runs_are_refused(tmp_path, change, message):
    run = make_run()
    change(run)
    with pytest.raises(FormatError, match=message):
        write_run(tmp_path / "abc.json", run)


def test_a_coordinate_labels_axes(tmp_path):
    arrays = {"snr_db": Entry.from_value(np.linspace(0.0, 10.0, 6), axes=["snr_db"],
                                         attrs={"unit": "dB"}),
              "alternating": Entry.from_value(np.ones(6), axes=["snr_db"])}
    write_run(tmp_path / "a1.json", make_run(arrays=arrays))
    assert read_run(tmp_path / "a1.json")["arrays"]["alternating"].axes == ["snr_db"]


def test_a_merged_run_round_trips_its_props_and_meta(tmp_path):
    write_run(tmp_path / "m1.json", merged_run())
    back = read_run(tmp_path / "m1.json")
    assert back["props"]["merged_from"] == ["a", "b"]
    assert back["props"]["seed"] == [0, 1]
    assert back["meta"] == {"device": ["cpu", "cpu"]}


# Reading files that are not version 2 runs (section 6)

def write_doc(path, doc) -> None:
    path.write_text(json.dumps(doc))


def stored_doc(tmp_path) -> dict:
    write_run(tmp_path / "abc.json", make_run())
    return json.loads((tmp_path / "abc.json").read_text())


def test_a_file_from_before_version_2_is_not_read(tmp_path):
    write_doc(tmp_path / "old.json", {"id": "x", "misc": {}, "_arrays": []})
    with pytest.raises(FormatError, match="before format version 2"):
        read_run(tmp_path / "old.json")


def test_a_later_version_is_named(tmp_path):
    doc = stored_doc(tmp_path)
    doc["format"] = 3
    write_doc(tmp_path / "abc.json", doc)
    with pytest.raises(FormatError, match="format version 3"):
        read_run(tmp_path / "abc.json")


def test_text_that_is_not_json_is_refused(tmp_path):
    (tmp_path / "bad.json").write_text('{"format": 2, "props": ')
    with pytest.raises(FormatError, match="not valid JSON"):
        read_run(tmp_path / "bad.json")


def test_a_missing_root_key_is_named(tmp_path):
    doc = stored_doc(tmp_path)
    del doc["meta"]
    write_doc(tmp_path / "abc.json", doc)
    with pytest.raises(FormatError, match="lacks 'meta'"):
        read_run(tmp_path / "abc.json")


def test_unknown_keys_in_the_root_and_in_entries_are_ignored(tmp_path):
    doc = stored_doc(tmp_path)
    doc["comment"] = "added by hand"
    doc["series"]["train_mse"]["source"] = "added by hand"
    write_doc(tmp_path / "abc.json", doc)
    assert read_run(tmp_path / "abc.json")["series"]["train_mse"].shape == (5,)


def test_a_file_outside_the_folder_is_refused(tmp_path):
    doc = stored_doc(tmp_path)
    doc["arrays"]["final_mse"]["file"] = "../elsewhere.npy"
    write_doc(tmp_path / "abc.json", doc)
    with pytest.raises(FormatError, match="not the name of a file in the run's folder"):
        read_run(tmp_path / "abc.json")


def test_rewriting_never_deletes_outside_the_folder(tmp_path):
    folder = tmp_path / "runs"
    folder.mkdir()
    outside = tmp_path / "elsewhere.npy"
    np.save(outside, np.zeros(1))
    doc = stored_doc(folder)
    doc["arrays"]["final_mse"]["file"] = "../elsewhere.npy"
    write_doc(folder / "abc.json", doc)

    write_run(folder / "abc.json", make_run())
    assert outside.exists()
