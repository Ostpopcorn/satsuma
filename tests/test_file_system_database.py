import gc
import logging
import weakref

import numpy as np
import pytest

from satsuma import ExperimentData, FileSystemDatabase, Filter


PARAMS = {"S": 8, "L": 3}


def make_run(seed=0, **params) -> ExperimentData:
    e = ExperimentData(dict(PARAMS, **params), seed=seed)
    e.iteration = np.arange(3)
    e.series.set("acc", np.arange(3.0) + seed)
    return e


@pytest.fixture
def db(tmp_path) -> FileSystemDatabase:
    return FileSystemDatabase(tmp_path)


def stored_files(db) -> list:
    return sorted(p.name for p in db.path.iterdir())


def test_the_folder_must_exist(tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        FileSystemDatabase(tmp_path / "missing")
    (tmp_path / "file").write_text("")
    with pytest.raises(FileNotFoundError, match="not a directory"):
        FileSystemDatabase(tmp_path / "file")


def test_put_names_the_file_after_the_id(db):
    e = make_run()
    e.props["id"] = "abc"
    assert db.put(e) == "abc"
    assert stored_files(db) == ["abc.acc.npy", "abc.iteration.npy", "abc.json"]
    assert e.path == db.path / "abc.json"


def test_put_gives_a_run_without_an_id_one(db):
    identifier = db.put(make_run())
    assert len(identifier) == 16
    assert (db.path / f"{identifier}.json").exists()


def test_put_twice_overwrites_without_leaving_arrays_behind(db):
    e = make_run()
    e.arrays.set("extra", np.ones(2))
    identifier = db.put(e)
    del e.arrays["extra"]
    db.put(e)
    assert stored_files(db) == [f"{identifier}.acc.npy", f"{identifier}.iteration.npy",
                                f"{identifier}.json"]


def test_a_run_read_back_can_be_put_again(db):
    identifier = db.put(make_run(seed=2))
    db.put(db.get(identifier))
    assert np.array_equal(db.get(identifier)["acc"], np.arange(3.0) + 2)


def test_writes_in_place_are_stored_by_every_put(db):
    e = make_run()
    e.series["acc"][0] = 10.0
    identifier = db.put(e)
    assert np.array_equal(db.get(identifier)["acc"], [10.0, 1.0, 2.0])
    e["acc"][1] = 11.0
    db.put(e)
    assert np.array_equal(db.get(identifier)["acc"], [10.0, 11.0, 2.0])


def test_a_run_read_back_can_be_changed_in_place_and_put_again(db):
    identifier = db.put(make_run())
    e = db.get(identifier)
    assert e["acc"] is e["acc"]
    assert e["acc"].flags.writeable
    e["acc"][2] = 20.0
    db.put(e)
    assert np.array_equal(db.get(identifier)["acc"], [0.0, 1.0, 20.0])


def test_get_exists_and_delete_by_id(db):
    identifier = db.put(make_run())
    assert db.get(identifier).compare_data(make_run())
    assert db.exists(identifier)

    db.delete(identifier)
    assert stored_files(db) == []
    assert not db.exists(identifier)
    with pytest.raises(ValueError, match="No experiment"):
        db.get(identifier)
    with pytest.raises(ValueError, match="No experiment"):
        db.delete(identifier)


def test_a_run_stored_under_another_name_is_found_by_its_id(db):
    e = make_run()
    e.props["id"] = "xyz"
    e.dump(db.path / "by-hand.json")
    assert db.get("xyz").path == db.path / "by-hand.json"
    assert db.exists("xyz")
    db.delete("xyz")
    assert stored_files(db) == []


def test_list_identifiers_and_count(db):
    identifiers = {db.put(make_run(seed)) for seed in range(3)}
    assert set(db.list_identifiers()) == identifiers
    assert db.count() == 3


def test_query_filters_the_index(db):
    for seed in range(3):
        db.put(make_run(seed))
    f = Filter()
    f["seed"] >= 1
    assert sorted(e["seed"] for e in db.query(f)) == [1, 2]


def test_find_and_find_all_compare_params_exactly(db):
    for seed in range(3):
        db.put(make_run(seed))
    assert sorted(e["seed"] for e in db.find_all(PARAMS)) == [0, 1, 2]
    assert db.find(PARAMS)["seed"] in (0, 1, 2)
    assert db.find_all(dict(PARAMS, L=3.0)) == []
    assert db.find(dict(PARAMS, L=4)) is None


def test_explain_miss_names_the_differing_params(db):
    assert db.explain_miss(PARAMS) == {}
    db.put(make_run())
    assert db.explain_miss(dict(PARAMS, L=9), seed=0) == {"L": [9, 3]}
    assert db.explain_miss(PARAMS, seed=0) == {}
    assert db.explain_miss(dict(PARAMS, L=9), seed=5) == {"L": [9, 3]}


def test_refresh_index_picks_up_a_file_written_elsewhere(db):
    assert db.index == []
    make_run().dump(db.path / "elsewhere.json")
    assert db.index == []
    db.refresh_index()
    assert len(db.index) == 1


def test_put_and_delete_keep_the_index_in_step(db):
    assert db.index == []
    e = make_run()
    identifier = db.put(e)
    db.put(e)
    assert db.index == [e]
    db.delete(identifier)
    assert db.index == []


def test_files_that_cannot_be_read_are_skipped_with_a_warning(db, caplog):
    db.put(make_run())
    (db.path / "broken.json").write_text("{")
    (db.path / "old.json").write_text('{"id": null, "misc": {}, "_arrays": []}')
    with caplog.at_level(logging.WARNING, logger="satsuma"):
        assert len(db.index) == 1
    skipped = [r.getMessage() for r in caplog.records if "Skipping" in r.getMessage()]
    assert len(skipped) == 2
    assert any("broken.json" in m for m in skipped)
    assert any("before format version 2" in m for m in skipped)


def test_lookups_read_no_arrays(db, tmp_path):
    for seed in range(3):
        db.put(make_run(seed))
    fresh = FileSystemDatabase(db.path)
    assert len(fresh.find_all(PARAMS)) == 3
    assert not any(e.series.entry("acc").loaded for e in fresh.index)


def test_runs_keep_their_arrays_after_a_with_block(db):
    db.put(make_run(seed=1))
    with FileSystemDatabase(db.path) as other:
        runs = other.get_all_in_folder()
    assert np.array_equal(runs[0]["acc"], np.arange(3.0) + 1)


def loaded(e: ExperimentData) -> bool:
    return e.series.entry("acc").loaded


def test_get_and_get_all_in_folder_are_lazy_unless_told_otherwise(db):
    identifier = db.put(make_run())
    assert not loaded(db.get(identifier))
    assert loaded(db.get(identifier, lazy=False))
    assert not any(loaded(e) for e in db.get_all_in_folder())
    assert all(loaded(e) for e in db.get_all_in_folder(lazy=False))


def test_files_are_checked_only_when_asked(db, caplog):
    identifier = db.put(make_run())
    (db.path / f"{identifier}.acc.npy").unlink()
    db.get(identifier)
    with pytest.raises(FileNotFoundError, match=f"{identifier}.acc.npy"):
        db.get(identifier, check_file_exists=True)
    assert len(db.get_all_in_folder()) == 1
    with caplog.at_level(logging.WARNING, logger="satsuma"):
        assert db.get_all_in_folder(check_file_exists=True) == []
    assert "Skipping" in caplog.text


def test_find_all_reads_the_arrays_of_what_it_finds_when_asked(db):
    for seed in range(2):
        db.put(make_run(seed))
    fresh = FileSystemDatabase(db.path)
    assert not any(loaded(e) for e in fresh.find_all(PARAMS))
    assert all(loaded(e) for e in fresh.find_all(PARAMS, lazy=False))


def test_load_and_purge_unloaded_reach_every_run_handed_out(db):
    for seed in range(3):
        e = make_run(seed)
        e.arrays.set("extra", np.ones(2))
        db.put(e)
    fresh = FileSystemDatabase(db.path)
    from_get = fresh.get(fresh.list_identifiers()[0])
    from_folder = fresh.get_all_in_folder()
    from_index = fresh.index

    fresh.load(whitelist=["acc"])
    handed_out = [from_get] + from_folder + from_index
    assert all(loaded(e) for e in handed_out)
    assert not any(e.arrays.entry("extra").loaded for e in handed_out)

    fresh.purge_unloaded()
    assert all(list(e.arrays) == [] and list(e.series) == ["acc"] for e in handed_out)


def test_a_run_dropped_everywhere_is_not_kept_by_the_database(db):
    db.put(make_run())
    fresh = FileSystemDatabase(db.path)
    gc.disable()
    try:
        runs = fresh.get_all_in_folder()
        dropped = weakref.ref(runs[0])
        del runs
        assert dropped() is None
        assert len(fresh._handed_out) == 0
    finally:
        gc.enable()
