from pathlib import Path
from typing import Optional
import logging
import uuid
import weakref

from ._database import Database
from ._experiment_data import ExperimentData
from ._filter import Filter
from ._format import FormatError, canonical_text, delete_run


_logger = logging.getLogger(__name__)


class FileSystemDatabase(Database):
    """A folder of run files (FORMAT.md), stored and found again by id.

    put() names a run's file after its id, so get(), exists() and delete() find it
    with a single stat. A run read with lazy=True reads only its JSON, and each array
    is read when it is first used.

    The database remembers the runs it hands out, weakly: load() and purge_unloaded()
    reach every one of them that is still in use, and a run that is dropped
    everywhere else is freed as usual.
    """

    def __init__(self, path: str | Path):
        """path must be an existing folder."""
        super().__init__()
        self.path = path
        self._index = None
        self._handed_out = weakref.WeakSet()

    @property
    def path(self) -> Path:
        return self._path

    @path.setter
    def path(self, new_path) -> None:
        new_path = Path(new_path)
        if not new_path.exists():
            raise FileNotFoundError(f"Path \"{new_path.absolute()}\" does not exist")
        if not new_path.is_dir():
            raise FileNotFoundError(f"Path \"{new_path.absolute()}\" is not a directory")
        self._path = new_path

    @path.deleter
    def path(self) -> None:
        if hasattr(self, "_path"):
            del self._path

    def _read(self, json_path: Path, lazy: bool, check_file_exists: bool) -> ExperimentData:
        run = ExperimentData.load_from_file(json_path, lazy=lazy,
                                            check_file_exists=check_file_exists)
        self._handed_out.add(run)
        return run

    def get_all_in_folder(self, *, lazy: bool = True,
                          check_file_exists: bool = False) -> list[ExperimentData]:
        """Every run in the folder, read now. A file that cannot be read is skipped,
        with a warning.

        With lazy, only the JSON files are read, and each array when it is first used.
        check_file_exists makes sure every array file is there, at the cost of one
        stat per file, which is slow on a network drive.
        """
        runs = []
        for json_path in sorted(self._path.glob("*.json")):
            try:
                runs.append(self._read(json_path, lazy, check_file_exists))
            except (OSError, FormatError) as e:
                _logger.warning(f"Skipping {json_path.name}: {e}")
        _logger.info(f"Read {len(runs)} runs from {self._path}")
        return runs

    @property
    def index(self) -> list[ExperimentData]:
        """Every run in the folder, read once (JSON only) and kept.

        A snapshot, not a live view: files written afterwards by another session are
        not in it until refresh_index(). Arrays a lookup loads stay loaded for as long
        as the index holds the run.
        """
        if self._index is None:
            self._index = self.get_all_in_folder()
        return self._index

    def refresh_index(self) -> None:
        """Drop the index, so the next lookup reads the folder again."""
        self._index = None

    def query(self, filter: Filter) -> list[ExperimentData]:
        """The indexed runs that satisfy filter."""
        return filter(self.index)

    def find_all(self, params: dict, *, lazy: bool = True) -> list[ExperimentData]:
        """Every indexed run whose params equal these, compared exactly.

        The seed is a prop, not a param, so this is one parameter set across all its
        seeds. Without lazy, the arrays of what is found are read now.
        """
        params_text = canonical_text(params)
        found = [run for run in self.index
                 if canonical_text(run._run["params"]) == params_text]
        if not lazy:
            for run in found:
                run.load()
        return found

    def find(self, params: dict, *, lazy: bool = True) -> Optional[ExperimentData]:
        """The first indexed run with these params, or None."""
        found = self.find_all(params, lazy=lazy)
        if not found:
            return None
        return found[0]

    def explain_miss(self, params: dict, seed: Optional[int] = None) -> dict:
        """Why the nearest indexed run is not a match: the params that differ.

        Compares with the runs of this seed, or with every run if none has it. An empty
        dict is not on its own an answer: it means either that a run with exactly these
        params is stored, or that nothing is. find() tells which.
        """
        probe = ExperimentData(params)
        candidates = [run for run in self.index if run.props["seed"] == seed]
        if not candidates:
            candidates = self.index
        if not candidates:
            return {}
        conflicts = [ExperimentData.get_params_conflicts([probe, run]) for run in candidates]
        return min(conflicts, key=len)

    def _path_for_id(self, identifier) -> Path:
        return self._path / f"{identifier}.json"

    def _scan(self):
        """(path, run) for every readable run file in the folder, JSON only."""
        for json_path in sorted(self._path.glob("*.json")):
            try:
                yield json_path, ExperimentData.load_from_file(json_path)
            except (OSError, FormatError):
                continue

    def get(self, identifier: str, *, lazy: bool = True,
            check_file_exists: bool = False) -> ExperimentData:
        """The run with this id. Raises ValueError if there is none.

        A run stored by put() is found with a single stat; one stored under another
        name is found by reading the JSON files of the folder. lazy and
        check_file_exists are as for get_all_in_folder().
        """
        id_path = self._path_for_id(identifier)
        if id_path.exists():
            return self._read(id_path, lazy, check_file_exists)
        for json_path, run in self._scan():
            if run.props["id"] == str(identifier):
                return self._read(json_path, lazy, check_file_exists)
        raise ValueError(f"No experiment found with id={identifier}")

    def load(self, whitelist=None, blacklist=None) -> None:
        """Load the arrays of every run this database handed out that is still in use,
        as ExperimentData.load does for one run."""
        for run in list(self._handed_out):
            run.load(whitelist, blacklist)

    def purge_unloaded(self) -> None:
        """Remove the series and arrays not loaded from every run this database handed
        out that is still in use, as ExperimentData.purge_unloaded does for one run."""
        for run in list(self._handed_out):
            run.purge_unloaded()

    def list_identifiers(self) -> list[str]:
        """The ids of the runs in the folder (not their file names)."""
        return [run.props["id"] for _, run in self._scan() if run.props["id"] is not None]

    def count(self) -> int:
        return len(self.list_identifiers())

    def exists(self, identifier: str) -> bool:
        if self._path_for_id(identifier).exists():
            return True
        return str(identifier) in self.list_identifiers()

    def delete(self, identifier: str) -> None:
        """Delete the run with this id and its array files. Raises ValueError if there
        is none."""
        target = self._path_for_id(identifier)
        if not target.exists():
            target = None
            for json_path, run in self._scan():
                if run.props["id"] == str(identifier):
                    target = json_path
                    break
        if target is None:
            raise ValueError(f"No experiment found with id={identifier}")
        _logger.warning(f"Deleting experiment id={identifier}: {target.name}")
        delete_run(target)
        self._index_drop(str(identifier))

    def put(self, e_data: ExperimentData) -> str:
        """Store a run as <id>.json, give it a random id first if it has none, and
        return the id.

        Storing the same id again overwrites the run in place, and removes the array
        files the old version had and the new one does not.
        """
        if not isinstance(e_data, ExperimentData):
            raise TypeError(f"Expected ExperimentData, got {type(e_data).__name__}")
        if e_data.props["id"] is None:
            e_data.props["id"] = uuid.uuid4().hex[:16]
        identifier = e_data.props["id"]
        target = self._path_for_id(identifier)
        if target.exists():
            _logger.warning(f"Overwriting experiment id={identifier}: {target.name} already "
                            f"exists in {self._path}")
        e_data.dump(target)
        self._index_replace(e_data)
        return identifier

    def _index_replace(self, e_data: ExperimentData) -> None:
        if self._index is None:
            return
        self._index = [run for run in self._index if run.props["id"] != e_data.props["id"]]
        self._index.append(e_data)

    def _index_drop(self, identifier: str) -> None:
        if self._index is None:
            return
        self._index = [run for run in self._index if run.props["id"] != identifier]
