from ._experiment_data import ExperimentData
import abc


class Database(metaclass=abc.ABCMeta):
    """Where runs are stored and found again by id."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, exc_tb):
        pass

    @abc.abstractmethod
    def put(self, e_data: ExperimentData) -> str:
        """Store a run, give it an id if it has none, and return the id."""

    @abc.abstractmethod
    def get(self, identifier: str) -> ExperimentData:
        """The run stored under identifier."""
