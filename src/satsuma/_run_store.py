"""A folder of stored runs, shared by any number of cooperating sessions."""

from pathlib import Path
from typing import Optional

import atexit
import datetime
import hashlib
import json
import logging
import os
import socket
import threading
import time

from ._experiment_data import ExperimentData
from ._file_system_database import FileSystemDatabase
from ._format import FormatError, canonical, canonical_text


_logger = logging.getLogger(__name__)

# How often the owner of a claim touches it to say it is still working. A claim that
# stops being touched is what tells the other sessions its owner is gone.
CLAIM_HEARTBEAT_SECONDS = 60.0

# Characters of the key hash used as a run's id.
KEY_LENGTH = 16

# Shared by wait_for_pending's signature and the command line, so the two cannot drift.
DEFAULT_POLL_SECONDS = 10.0
DEFAULT_CLAIM_TIMEOUT_SECONDS = 300.0
DEFAULT_WAIT_TIMEOUT_SECONDS = 60.0


class RunStore:
    """A folder of stored runs, shared by any number of cooperating sessions.

    A run is stored under a key derived from its params and its seed (key_for,
    FORMAT.md section 8), so every session names a run the same way before any of
    them has computed it. That is what makes cooperation possible: a session claims a
    run with claim() before computing it, and one that loses the claim picks the
    result up with wait_for_pending().

        store.find(params, seed=7)

    meta never enters the key: facts like the machine a run used are set on .meta,
    and do not keep two runs apart, nor keep them from merging.

    find() only looks under the keyed name; find_all() and explain_miss() go through
    the database index and so also see runs stored under some other name.

    On disk a run is a run file (FORMAT.md) named <key>.json, and a run being computed
    is <key>.claim.
    """

    def __init__(self, path: Path, *,
                 heartbeat_seconds: float = CLAIM_HEARTBEAT_SECONDS):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self._db = FileSystemDatabase(path)
        self._heartbeat_seconds = heartbeat_seconds
        # Claims this session owns: key -> the event that stops its heartbeat.
        self._beats: dict = {}
        # A crash cannot clean up after itself (that is what the heartbeat is for), but
        # Ctrl-C and a normal exit can, and then nobody waits out a claim timeout.
        atexit.register(self.release_all)

    def close(self) -> None:
        """Drop every claim this session owns and stop keeping this store alive.

        The atexit hook holds the store, and through it the index and any arrays
        loaded into it, so a store built per configuration has to be closed.
        """
        self.release_all()
        atexit.unregister(self.release_all)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, exc_tb):
        self.close()

    @property
    def path(self) -> Path:
        return self._db.path

    @property
    def database(self) -> FileSystemDatabase:
        """The database underneath, for queries this class does not cover."""
        return self._db

    def __len__(self) -> int:
        return len(self._db.index)

    @staticmethod
    def key_for(params: dict, seed: Optional[int] = None) -> str:
        """Stable name for one run, derived from its params and its seed.

        The hash of the canonical text of {"params": ..., "seed": ...}, so it is the
        same in every process, and a tuple or a numpy scalar gives the key its stored
        list or number does.
        """
        text = canonical_text({"params": params, "seed": seed})
        return hashlib.sha256(text.encode()).hexdigest()[:KEY_LENGTH]

    @classmethod
    def new_experiment_data(cls, params: dict, seed: Optional[int] = None, *,
                            meta: Optional[dict] = None) -> ExperimentData:
        """A results container for one run, named by its key.

        meta is stored with the run but is not part of its key. Its elapsed_time
        starts here, so build it immediately before the work it measures.
        """
        return ExperimentData(params, meta, id=cls.key_for(params, seed), seed=seed)

    def _run_path(self, key: str) -> Path:
        return self.path / f"{key}.json"

    def _claim_path(self, key: str) -> Path:
        return self.path / f"{key}.claim"

    @staticmethod
    def _matches(params: dict, seed: Optional[int], stored: ExperimentData) -> bool:
        """Whether a run really is the one that was asked for: params in full, and seed."""
        return (canonical_text(params) == canonical_text(stored._run["params"])
                and canonical_text(seed) == canonical_text(stored.props["seed"]))

    def _set_aside(self, path: Path, reason: Exception) -> None:
        """Rename a run that cannot be read, its JSON and its array files, by adding
        .corrupt to each name, so it can be computed again and still be inspected.

        The array files are found by name, <key>.*.npy, since a JSON that cannot be
        read cannot list them.
        """
        try:
            path.replace(path.with_name(path.name + ".corrupt"))
        except FileNotFoundError:
            return
        arrays = sorted(path.parent.glob(f"{path.stem}.*.npy"))
        for array in arrays:
            array.replace(array.with_name(array.name + ".corrupt"))
        _logger.warning(f"{path.name} cannot be read ({reason}); it and its {len(arrays)} "
                        f"array files are renamed to *.corrupt so the run can be computed "
                        f"again")
        # The index may hold the same run, with arrays that cannot be loaded.
        self._db.refresh_index()

    @staticmethod
    def _read(path: Path) -> ExperimentData:
        run = ExperimentData.load_from_file(path)
        run.load()
        return run

    def _load(self, key: str) -> Optional[ExperimentData]:
        """The run stored under key, with its arrays loaded, or None.

        Not through the database, so a sweep's lookups do not pile up in its index. A
        run that cannot be read is set aside, because while it sits there find() misses
        it and claim() refuses the key. It is read once more first: a run that another
        session is writing over has its new arrays before its new JSON, and looks
        damaged for that moment.
        """
        path = self._run_path(key)
        try:
            return self._read(path)
        except FileNotFoundError:
            if not path.exists():
                return None
        except (OSError, FormatError):
            pass
        try:
            return self._read(path)
        except FileNotFoundError as e:
            if not path.exists():
                return None
            self._set_aside(path, e)
        except (OSError, FormatError) as e:
            self._set_aside(path, e)
        return None

    def find(self, params: dict, seed: Optional[int] = None) -> Optional[ExperimentData]:
        """Return the stored run with these params and this seed, or None.

        Checked on disk every time rather than against the index, so a session sees the
        runs the others have finished since it started. What the name holds is confirmed
        before it is handed back, because a wrong cache hit would otherwise be silent.
        """
        key = self.key_for(params, seed)
        if not self._run_path(key).exists():
            return None
        stored = self._load(key)
        if stored is None:
            return None
        if self._matches(params, seed, stored):
            return stored
        _logger.warning(
            f"{key}.json does not hold the run its name says it does; its params or seed "
            f"were changed after the name was taken, or the name was reused by hand")
        return None

    def find_all(self, params: dict) -> list[ExperimentData]:
        """Every stored run with these params, of every seed, from the index.

        The runs are lazy: an array is read when first used, or by run.load(). Only
        runs stored before this session started are seen; call
        store.database.refresh_index() to pick up newer ones.
        """
        return self._db.find_all(params)

    def explain_miss(self, params: dict, seed: Optional[int] = None) -> dict:
        """Why the nearest stored run is not a match, as a dict of differences.

        An empty dict is not on its own an answer: it means either that a run with
        exactly these params is stored, or that nothing comparable is. Ask find()
        which of the two it is.
        """
        return self._db.explain_miss(params, seed)

    def claim(self, params: dict, seed: Optional[int] = None, *,
              claim_timeout: Optional[float] = None) -> bool:
        """Try to become the session that computes this run.

        The claim is <key>.claim, created exclusively: whoever creates it owns the run.
        False means another session got there first and this one should defer the run to
        wait_for_pending(). The owner touches its claim every heartbeat_seconds, which is
        how a waiting session tells long work apart from a session that died.

        With a claim_timeout, a claim that has gone silent for that long is voided and
        taken over here, the same judgement wait_for_pending() makes: its owner is
        gone, so the run is free rather than someone else's to finish.
        """
        key = self.key_for(params, seed)
        claim_path = self._claim_path(key)
        try:
            fd = os.open(claim_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if claim_timeout is None or not self._claim_went_silent(key, claim_timeout):
                return False
            # Two sessions can void the same stale claim and both compute the run. They
            # key it identically, so the loser only costs itself the time.
            claim_path.unlink(missing_ok=True)
            try:
                fd = os.open(claim_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                return False

        # The params are written out in full rather than summarized: the claim stands
        # in for the run file until it lands, so it says exactly which run is being
        # computed without anyone having to recompute a key to find out.
        owner = {
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "started": datetime.datetime.now().isoformat(),
            "seed": canonical(seed),
            "params": canonical(params),
        }
        with os.fdopen(fd, "w") as fp:
            json.dump(owner, fp, indent=2)

        if self._run_path(key).exists():
            # Another session finished this run between the lookup that sent us here
            # and this claim. Treated like a lost claim.
            claim_path.unlink(missing_ok=True)
            return False

        stop = threading.Event()
        thread = threading.Thread(target=self._heartbeat,
                                  args=(claim_path, stop, self._heartbeat_seconds),
                                  daemon=True)
        thread.start()
        self._beats[key] = stop
        return True

    @staticmethod
    def _heartbeat(claim_path: Path, stop: threading.Event, seconds: float) -> None:
        """Touch the claim until told to stop, or until it disappears.

        A daemon thread, so a session that dies stops heartbeating with it -- which is
        exactly the signal the other sessions wait for.
        """
        while not stop.wait(seconds):
            try:
                os.utime(claim_path, None)
            except OSError:
                return

    def _release(self, key: str) -> None:
        """Stop heartbeating a claim this session owns and remove it.

        A claim this session does not own belongs to whoever is computing that run, and
        is left alone.
        """
        stop = self._beats.pop(key, None)
        if stop is None:
            return
        stop.set()
        self._claim_path(key).unlink(missing_ok=True)

    def release(self, params: dict, seed: Optional[int] = None) -> None:
        """Give up a claim without storing a result.

        For work that failed: a session that carries on would otherwise keep
        heartbeating a claim it has abandoned.
        """
        self._release(self.key_for(params, seed))

    def put(self, experiment_data: ExperimentData) -> str:
        """Store a run under its key and drop the claim on it.

        A run without an id is refused: the database would name it after a fresh uuid,
        so it would land in a file no other session is watching while its claim stayed
        held. The run file is written last, so a session that sees it sees a run whose
        arrays are all there.
        """
        if experiment_data.props["id"] is None:
            raise ValueError(
                "RunStore.put needs a run whose id is its key; build it with "
                "new_experiment_data() so the sessions waiting for it can find it")
        key = experiment_data.props["id"]
        identifier = self._db.put(experiment_data)
        self._release(key)
        return identifier

    def _claim_went_silent(self, key: str, claim_timeout: float) -> bool:
        """Whether the claim on key has stopped being touched.

        A live owner touches its claim every heartbeat, so work is never taken over for
        being slow, only for going quiet.
        """
        try:
            mtime = self._claim_path(key).stat().st_mtime
        except OSError:
            # No claim. Either its owner finished between the listing and now, or it
            # never existed -- the result on disk is what decides.
            return not self._run_path(key).exists()
        return time.time() - mtime > claim_timeout

    def wait_for_pending(self, pending, *,
                         poll: float = DEFAULT_POLL_SECONDS,
                         claim_timeout: float = DEFAULT_CLAIM_TIMEOUT_SECONDS,
                         wait_timeout: float = DEFAULT_WAIT_TIMEOUT_SECONDS):
        """Yield (params, seed, run) for every run another session claimed.

        pending is a sequence of (params, seed) pairs. run is what its owner produced,
        or None when it never arrived -- the owner went quiet, or wait_timeout ran out.
        A claim whose owner is gone is dropped here, freeing the run for the next
        session. wait_timeout of 0 collects what is already there without waiting; inf
        waits for as long as the others keep working.

        Each round is one directory listing rather than one stat per run: on a network
        filesystem a repeated stat of a missing file can be answered from the client's
        cache, while listing the folder revalidates it.
        """
        remaining = list(pending)
        started = time.time()
        while remaining:
            present = {p.name for p in self.path.glob("*.json")}
            still = []
            for params, seed in remaining:
                key = self.key_for(params, seed)
                if f"{key}.json" in present:
                    # A run that cannot be read is reported as one that never arrived,
                    # which is what _load returning None already means here.
                    yield params, seed, self._load(key)
                elif self._claim_went_silent(key, claim_timeout):
                    self._claim_path(key).unlink(missing_ok=True)
                    yield params, seed, None
                else:
                    still.append((params, seed))

            remaining = still
            if not remaining:
                return
            if time.time() - started >= wait_timeout:
                print(f"Gave up waiting for {len(remaining)} run(s) after "
                      f"{wait_timeout:.0f}s")
                return
            time.sleep(poll)

    def release_all(self) -> None:
        """Drop every claim this session still owns."""
        for key in list(self._beats):
            self._release(key)


def add_cooperation_to_argparse(parser) -> None:
    """Add the options controlling how sessions share one store.

    Nothing has to be passed for two sessions of the same command to cooperate: the
    defaults are the cooperative behaviour, and these are for turning it off or for
    saying how patient a session should be with the others.
    """
    parser.add_argument(
        "--no-claim",
        action="store_true",
        default=False,
        help="Do not claim runs; compute every miss in this session alone",
    )
    parser.add_argument(
        "--claim-timeout",
        type=float,
        default=DEFAULT_CLAIM_TIMEOUT_SECONDS,
        help="Seconds a claim may go quiet before another session takes the run "
             "over (default: 300)",
    )
    parser.add_argument(
        "--poll",
        type=float,
        default=DEFAULT_POLL_SECONDS,
        help="Seconds between checks for runs another session is computing "
             "(default: 10)",
    )
    parser.add_argument(
        "--wait-timeout",
        type=float,
        default=DEFAULT_WAIT_TIMEOUT_SECONDS,
        help="Give up on the other sessions after this many seconds and use what "
             "is available; 0 does not wait, inf waits for as long as they keep "
             "working (default: 60)",
    )
