from __future__ import annotations

import functools
from collections import namedtuple
from typing import Callable

import numpy as np


class MergedSeries:
    """A series reduced over several runs: one array per method, e.g. mean and std.

    ExperimentData.merge(methods=[...]) puts one in place of each series. It is a
    namedtuple with the methods as fields, in the order they were asked for, so
    ``s.mean``, ``s._fields``, ``s._asdict()`` and ``mean, std = s`` all work. Every
    combination of fields has one class, made once and reused, and all of them derive
    from MergedSeries, which is how ExperimentData and the databases recognise it.

    Make one with MergedSeries.make({"mean": ..., "std": ...}).
    """

    __slots__ = ()

    # The reductions merge() knows; the only allowed field names.
    METHODS = ("mean", "min", "max", "var", "std")

    @staticmethod
    def make(values: dict[str, np.ndarray]) -> MergedSeries:
        """A MergedSeries with one field per entry of values, in that order.

        All arrays must have the same shape, the shape of the series they reduce.
        """
        fields = tuple(values)
        if not fields:
            raise ValueError("A MergedSeries needs at least one method.")
        unknown = [f for f in fields if f not in MergedSeries.METHODS]
        if unknown:
            raise ValueError(f"Unknown merge method(s) {unknown}; "
                             f"known: {MergedSeries.METHODS}")
        arrays = [np.asarray(v) for v in values.values()]
        shapes = {a.shape for a in arrays}
        if len(shapes) > 1:
            raise ValueError(f"The arrays of a MergedSeries must have one shape, got "
                             f"{dict(zip(fields, (a.shape for a in arrays)))}")
        return _merged_series_type(fields)(*arrays)

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape of each array, which is that of the series that was merged."""
        return self[0].shape

    def __len__(self) -> int:
        """The length of the series along its first (time) axis, as for a plain series.

        Not the number of methods, which is len(s._fields), although iterating yields
        one array per method. A 0-d series has no length, as a 0-d numpy array has none.
        """
        if len(self.shape) == 0:
            raise TypeError("len() of a 0-d MergedSeries")
        return self.shape[0]

    @classmethod
    def _make(cls, iterable) -> MergedSeries:
        # Replaces the namedtuple's _make (used by _replace), which checks len()
        # against the number of fields, while __len__ above returns the series length.
        return MergedSeries.make(dict(zip(cls._fields, iterable, strict=True)))

    def slice(self, time_slice: slice) -> MergedSeries:
        """Every method's array sliced along the first (time) axis."""
        return self.map(lambda array: array[time_slice, ...])

    def map(self, function: Callable[[np.ndarray], np.ndarray]) -> MergedSeries:
        """The same methods, with function applied to each array."""
        return MergedSeries.make({f: function(a) for f, a in zip(self._fields, self)})

    def equals(self, other) -> bool:
        """True if other is a MergedSeries with the same methods and equal arrays.

        NaN is not equal to NaN, as for the plain series in compare_series_equals().
        """
        return (isinstance(other, MergedSeries)
                and self._fields == other._fields
                and all(a.shape == b.shape and not np.any(a != b)
                        for a, b in zip(self, other)))

    def __reduce__(self):
        # The classes are made at runtime, so pickle (and deepcopy) cannot find them by
        # name; rebuilding through make() finds the same class again.
        return MergedSeries.make, (dict(zip(self._fields, self)),)


@functools.cache
def _merged_series_type(fields: tuple[str, ...]) -> type:
    # MergedSeries first, so its __len__ comes before that of tuple.
    return type("MergedSeries", (MergedSeries, namedtuple("MergedSeries", fields)),
                {"__slots__": ()})
