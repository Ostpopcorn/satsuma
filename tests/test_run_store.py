import gc
import json
import os
import threading
import time
import weakref

import numpy as np
import pytest

from satsuma import ExperimentData, RunStore
from satsuma._format import FormatError


PARAMS = {"S": 8, "L": 3, "nested": {"a": [1, 2]}}


@pytest.fixture
def stores():
    """Opens RunStores and closes them again afterwards.

    RunStore.__init__ registers an atexit hook that holds the store, its database and
    any arrays loaded into it for the life of the process, and a claim it owns keeps
    a thread touching that claim. A test that leaves a store open leaks both into the
    tests that follow.
    """
    opened = []

    def open_store(path, **kwargs) -> RunStore:
        store = RunStore(path, **kwargs)
        opened.append(store)
        return store

    yield open_store
    for store in opened:
        store.close()


@pytest.fixture
def store(tmp_path, stores) -> RunStore:
    return stores(tmp_path / "runs")


def make_run(store: RunStore, params=PARAMS, *, mse=0.5, seed=None, meta=None) -> ExperimentData:
    ed = store.new_experiment_data(params, seed, meta=meta)
    ed.arrays.set("final_mse", np.float64(mse))
    return ed


def claim_path_of(store: RunStore, params=PARAMS, seed=None):
    return store.path / f"{RunStore.key_for(params, seed)}.claim"


def test_key_is_stable_and_specific():
    reordered = {"nested": {"a": [1, 2]}, "L": 3, "S": 8}
    assert RunStore.key_for(PARAMS, seed=0) == RunStore.key_for(reordered, seed=0)
    assert RunStore.key_for(PARAMS, seed=0) != RunStore.key_for(PARAMS, seed=1)
    assert RunStore.key_for(PARAMS, seed=0) != RunStore.key_for(PARAMS)


def test_key_follows_the_canonical_form():
    """A tuple or numpy scalar names the run its stored list or number does."""
    assert RunStore.key_for({"shape": (2, 3)}, seed=np.int64(0)) == \
        RunStore.key_for({"shape": [2, 3]}, seed=0)
    assert RunStore.key_for({"L": 3}) != RunStore.key_for({"L": 3.0})


def test_a_parameter_named_like_the_seed_does_not_give_the_seeds_key():
    assert RunStore.key_for(dict(PARAMS, seed=1)) != RunStore.key_for(PARAMS, seed=1)


def test_meta_never_enters_the_key():
    """Two machines computing the same run name it the same way."""
    on_one = RunStore.new_experiment_data(PARAMS, 0, meta={"machine": "lab1"})
    on_other = RunStore.new_experiment_data(PARAMS, 0, meta={"machine": "lab2"})
    assert on_one.props["id"] == on_other.props["id"] == RunStore.key_for(PARAMS, 0)
    assert on_one["machine"] == "lab1"


def test_put_then_find(store):
    assert store.find(PARAMS, seed=0) is None

    ed = make_run(store, seed=0)
    ed.meta["device"] = "cpu"        # not part of the key
    store.put(ed)

    key = RunStore.key_for(PARAMS, seed=0)
    assert (store.path / f"{key}.json").exists()

    hit = store.find(PARAMS, seed=0)
    assert hit is not None
    assert hit["final_mse"] == pytest.approx(0.5)
    assert hit["seed"] == 0
    assert dict(hit.meta) == {"device": "cpu"}

    # Another seed, and other params, are different runs.
    assert store.find(PARAMS, seed=1) is None
    assert store.find(PARAMS) is None
    assert store.find(dict(PARAMS, L=4), seed=0) is None


def test_find_does_not_pile_up_in_the_database(store):
    """A sweep looks up thousands of runs; none of them may be retained here."""
    store.put(make_run(store, seed=0))
    store.database.refresh_index()

    for _ in range(3):
        assert store.find(PARAMS, seed=0) is not None
    assert store.database._index is None


def test_find_returns_a_run_with_its_arrays_loaded(store):
    store.put(make_run(store, seed=0))
    hit = store.find(PARAMS, seed=0)
    assert hit.arrays.entry("final_mse").loaded


def test_find_rejects_a_file_whose_params_no_longer_match_its_name(store):
    """The name is a hash of the params; nothing keeps the contents in step."""
    ed = make_run(store, seed=0)
    ed.params["L"] = 4                      # changed after the name had been taken
    store.put(ed)
    assert (store.path / f"{RunStore.key_for(PARAMS, seed=0)}.json").exists()

    assert store.find(PARAMS, seed=0) is None
    # find() only looks under the keyed name, and the run is not under its own.
    assert store.find(dict(PARAMS, L=4), seed=0) is None
    # The index still knows it for what it actually is.
    assert len(store.find_all(dict(PARAMS, L=4))) == 1


def test_find_rejects_a_file_whose_seed_no_longer_matches_its_name(store):
    ed = make_run(store, seed=0)
    ed.props["seed"] = 1
    store.put(ed)
    assert store.find(PARAMS, seed=0) is None
    assert store.find(PARAMS, seed=1) is None


def test_find_ignores_a_run_stored_under_another_name(store):
    """find() is a single stat of the keyed name; the index is find_all()'s job."""
    make_run(store, seed=0).dump(store.path / "stored-by-hand.json")

    assert store.find(PARAMS, seed=0) is None

    found = store.find_all(PARAMS)
    assert len(found) == 1
    assert found[0]["final_mse"] == pytest.approx(0.5)


def test_find_all_collects_every_seed(store):
    # Built before the puts, so they have to keep it in step rather than rebuild it.
    assert store.database.index == []
    for seed in (0, 1, 2):
        store.put(make_run(store, mse=seed, seed=seed))

    found = store.find_all(PARAMS)
    assert sorted(run["seed"] for run in found) == [0, 1, 2]
    assert store.find_all(dict(PARAMS, L=4)) == []


def test_find_all_gives_lazy_runs(store, stores):
    store.put(make_run(store, seed=0))
    found = stores(store.path).find_all(PARAMS)
    assert not found[0].arrays.entry("final_mse").loaded
    assert found[0].load()["final_mse"] == pytest.approx(0.5)


def test_claim_is_exclusive_and_released_by_put(store, stores):
    assert store.claim(PARAMS, seed=0) is True
    claim_path = claim_path_of(store, seed=0)
    assert claim_path.exists()

    # What the claim says, so a person looking at the folder knows what is running.
    owner = json.loads(claim_path.read_text())
    assert owner["seed"] == 0
    assert owner["params"] == PARAMS

    other_session = stores(store.path)
    assert other_session.claim(PARAMS, seed=0) is False

    store.put(make_run(store, seed=0))
    assert not claim_path.exists()


def test_put_refuses_a_run_that_is_not_named_after_its_key(store):
    """The database would name it after a fresh uuid, and the claim would stay held."""
    assert store.claim(PARAMS, seed=0) is True

    ed = ExperimentData(PARAMS, seed=0)     # built without a key
    ed.arrays.set("final_mse", np.float64(0.5))
    with pytest.raises(ValueError):
        store.put(ed)

    assert list(store.path.glob("*.json")) == []
    # The claim is untouched, so the caller can still give it up.
    assert claim_path_of(store, seed=0).exists()
    store.release(PARAMS, seed=0)
    assert not claim_path_of(store, seed=0).exists()


def test_release_frees_a_claim_without_a_result(store, stores):
    assert store.claim(PARAMS, seed=0) is True
    store.release(PARAMS, seed=0)
    assert not claim_path_of(store, seed=0).exists()

    other_session = stores(store.path)
    assert other_session.claim(PARAMS, seed=0) is True


def test_release_all_drops_only_our_own_claims(store, stores):
    other_session = stores(store.path)
    assert other_session.claim(PARAMS, seed=0) is True
    assert store.claim(PARAMS, seed=1) is True

    store.release_all()
    assert claim_path_of(store, seed=0).exists()
    assert not claim_path_of(store, seed=1).exists()


def silent_claim(store, seconds_ago: float, seed=None):
    """A claim left by a session that died that long ago."""
    claim_path = claim_path_of(store, seed=seed)
    claim_path.write_text("{}")
    then = time.time() - seconds_ago
    os.utime(claim_path, (then, then))
    return claim_path


def test_claim_takes_over_a_silent_claim_only_with_a_claim_timeout(store):
    claim_path = silent_claim(store, seconds_ago=600.0, seed=0)
    assert store.claim(PARAMS, seed=0) is False
    assert store.claim(PARAMS, seed=0, claim_timeout=300.0) is True
    owner = json.loads(claim_path.read_text())
    assert owner["pid"] == os.getpid() and owner["seed"] == 0
    store.put(make_run(store, seed=0))
    assert not claim_path.exists()


def test_claim_leaves_a_claim_that_is_not_silent_long_enough(store):
    silent_claim(store, seconds_ago=60.0, seed=0)
    assert store.claim(PARAMS, seed=0, claim_timeout=300.0) is False


def test_claim_never_takes_over_a_claim_that_is_kept_alive(stores, tmp_path):
    owner = stores(tmp_path / "runs", heartbeat_seconds=0.01)
    assert owner.claim(PARAMS, seed=0) is True
    other_session = stores(owner.path)
    time.sleep(0.05)
    assert other_session.claim(PARAMS, seed=0, claim_timeout=1.0) is False


def test_heartbeat_touches_a_claim_until_it_is_released(stores, tmp_path):
    """The signal a waiting session watches for: a claim whose mtime keeps moving."""
    store = stores(tmp_path / "runs", heartbeat_seconds=0.01)
    assert store.claim(PARAMS, seed=0) is True
    claim_path = claim_path_of(store, seed=0)

    first = claim_path.stat().st_mtime_ns
    deadline = time.time() + 5.0
    while claim_path.stat().st_mtime_ns == first and time.time() < deadline:
        time.sleep(0.01)
    assert claim_path.stat().st_mtime_ns != first, "the claim was never touched"

    store.release(PARAMS, seed=0)
    assert not claim_path.exists()

    # The heartbeat stopped with the claim: a file put back under that name is left
    # alone, rather than touched by a thread that outlived what it was heartbeating.
    claim_path.write_text("{}")
    settled = claim_path.stat().st_mtime_ns
    time.sleep(0.1)
    assert claim_path.stat().st_mtime_ns == settled


def test_a_closed_store_leaves_no_thread_or_reference_behind(tmp_path):
    """RunStore holds itself alive through atexit, so it has to be closed.

    Checked with a weakref rather than by counting atexit callbacks: unregister()
    clears its slot without shrinking _ncallbacks(), so the count never drops.
    """
    before_threads = threading.active_count()

    store = RunStore(tmp_path / "runs")
    assert store.claim(PARAMS, seed=0) is True
    assert threading.active_count() == before_threads + 1
    claim_path = claim_path_of(store, seed=0)

    store.close()
    assert not claim_path.exists()

    deadline = time.time() + 5.0
    while threading.active_count() > before_threads and time.time() < deadline:
        time.sleep(0.01)
    assert threading.active_count() == before_threads

    # Nothing holds the store any more, so it and its index can be collected.
    dead = weakref.ref(store)
    del store
    gc.collect()
    assert dead() is None


def damage(store, seed=None) -> str:
    """A run file whose array is gone: hand-edited, or a copy made by hand.

    The run file is written last, so a write in progress cannot leave this.
    """
    key = RunStore.key_for(PARAMS, seed)
    (store.path / f"{key}.final_mse.npy").unlink()
    return key


def corrupt_files(store) -> list:
    return sorted(p.name for p in store.path.glob("*.corrupt"))


def test_find_misses_a_run_whose_arrays_are_gone(store):
    store.put(make_run(store, seed=0))
    key = damage(store, seed=0)

    assert store.find(PARAMS, seed=0) is None
    # Set aside, so it stops answering for a key nobody could otherwise reclaim, but
    # can still be looked at.
    assert corrupt_files(store) == [f"{key}.json.corrupt"]


def test_a_damaged_run_is_set_aside_with_its_arrays(store):
    ed = make_run(store, seed=0)
    ed.arrays.set("extra", np.ones(2))
    store.put(ed)
    key = damage(store, seed=0)

    assert store.find(PARAMS, seed=0) is None
    assert corrupt_files(store) == [f"{key}.extra.npy.corrupt", f"{key}.json.corrupt"]
    assert [p.name for p in store.path.glob(f"{key}.*") if p.suffix != ".corrupt"] == []


def test_a_run_file_that_is_not_json_takes_its_arrays_along(store):
    store.put(make_run(store, seed=0))
    key = RunStore.key_for(PARAMS, seed=0)
    (store.path / f"{key}.json").write_text("{")

    assert store.find(PARAMS, seed=0) is None
    assert corrupt_files(store) == [f"{key}.final_mse.npy.corrupt", f"{key}.json.corrupt"]
    assert store.claim(PARAMS, seed=0) is True


def test_a_run_that_reads_on_the_second_try_is_not_set_aside(store, monkeypatch):
    """A run another session is writing over looks damaged for a moment."""
    store.put(make_run(store, seed=0))
    first_read = [True]
    read = RunStore._read

    def damaged_once(path):
        if first_read[0]:
            first_read[0] = False
            raise FormatError("changed on disk after its JSON was read")
        return read(path)

    monkeypatch.setattr(RunStore, "_read", staticmethod(damaged_once))
    assert store.find(PARAMS, seed=0)["final_mse"] == pytest.approx(0.5)
    assert corrupt_files(store) == []


def test_a_damaged_run_can_be_claimed_and_stored_again(store):
    store.put(make_run(store, seed=0))
    damage(store, seed=0)

    assert store.find(PARAMS, seed=0) is None
    assert store.claim(PARAMS, seed=0) is True
    store.put(make_run(store, mse=0.25, seed=0))
    assert store.find(PARAMS, seed=0)["final_mse"] == pytest.approx(0.25)


def test_wait_for_pending_reports_a_damaged_run_as_missing(store):
    store.put(make_run(store, seed=0))
    key = damage(store, seed=0)

    collected = list(store.wait_for_pending([(PARAMS, 0)], poll=0.01, wait_timeout=5.0))
    assert collected == [(PARAMS, 0, None)]
    assert not (store.path / f"{key}.json").exists()


def test_wait_for_pending_collects_a_finished_run(store, stores):
    owner = stores(store.path)
    owner.claim(PARAMS, seed=0)
    owner.put(make_run(owner, mse=0.25, seed=0))

    collected = list(store.wait_for_pending([(PARAMS, 0)], poll=0.01, wait_timeout=5.0))
    assert len(collected) == 1
    params, seed, run = collected[0]
    assert params == PARAMS
    assert seed == 0
    assert run["final_mse"] == pytest.approx(0.25)


def test_wait_for_pending_takes_over_a_silent_claim(store):
    """A claim nobody touches any more is dropped, and its run reported missing."""
    claim_path = claim_path_of(store, seed=0)
    claim_path.write_text("{}")     # written by a session that then died

    collected = list(store.wait_for_pending([(PARAMS, 0)], poll=0.01, claim_timeout=0.0,
                                            wait_timeout=5.0))
    assert collected == [(PARAMS, 0, None)]
    assert not claim_path.exists()

    # The run is free again.
    assert store.claim(PARAMS, seed=0) is True


def test_wait_for_pending_gives_up_after_wait_timeout(stores, tmp_path):
    """A claim that is still being touched is waited for, never taken over."""
    store = stores(tmp_path / "runs", heartbeat_seconds=0.01)
    store.claim(PARAMS, seed=0)

    collected = list(store.wait_for_pending([(PARAMS, 0)], poll=0.01, claim_timeout=60.0,
                                            wait_timeout=0.05))
    assert collected == []
    assert claim_path_of(store, seed=0).exists()


def test_wait_for_pending_without_waiting_still_collects_finished_runs(stores, tmp_path):
    """wait_timeout of 0 takes one look: what is there is collected, the rest is not."""
    store = stores(tmp_path / "runs", heartbeat_seconds=0.01)
    store.claim(PARAMS, seed=0)
    store.put(make_run(store, mse=0.25, seed=0))
    store.claim(PARAMS, seed=1)

    collected = list(store.wait_for_pending([(PARAMS, 0), (PARAMS, 1)], poll=60.0,
                                            claim_timeout=60.0, wait_timeout=0.0))
    assert [seed for _, seed, _ in collected] == [0]
    assert claim_path_of(store, seed=1).exists()


def test_explain_miss_names_the_differing_parameter(store):
    assert store.database.index == []
    store.put(make_run(store, seed=0))

    assert store.explain_miss(dict(PARAMS, L=9), seed=0) == {"L": [9, 3]}
    # An exact match has nothing to report either, so an empty dict on its own does
    # not say whether anything is stored.
    assert store.explain_miss(PARAMS, seed=0) == {}
