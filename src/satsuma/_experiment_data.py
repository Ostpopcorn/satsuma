from __future__ import annotations

import copy
import datetime
import logging
import time
import warnings
from collections.abc import MutableMapping
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from ._format import (PROPS_FIELDS, Entry, FormatError, canonical, canonical_text,
                      delete_run, read_run, validate, write_run)
from ._merged_series import MergedSeries


_logger = logging.getLogger(__name__)


# props fields a caller may set; satsuma keeps num_merged and merged_from itself.
SETTABLE_PROPS = ("id", "seed", "timestamp", "elapsed_time")
ARRAY_PARTS = ("series", "arrays")
_REMOVE = object()


class MissingKey:
    """Stands in, in a conflict report, for a key that some runs do not have."""

    def __repr__(self):
        return "<ExperimentData.MissingKey>"

    def __str__(self):
        return "<missing key>"

    def __eq__(self, other):
        return isinstance(other, MissingKey)

    def __hash__(self):
        return hash("MissingKey")


def _change(run: dict, part: str, key: str, value) -> None:
    """Set (or with _REMOVE, delete) key of a part of run, and undo it if the run then
    breaks a rule."""
    target = run[part]
    before = dict(target)
    if value is _REMOVE:
        del target[key]
    else:
        target[key] = value
    try:
        validate(run)
    except FormatError:
        target.clear()
        target.update(before)
        raise


# The part views hold the run dict, not the ExperimentData: a view pointing back to its
# run would make a loop, and a run in a loop is freed only by the garbage collector.

class _DictPart(MutableMapping):
    """props, params or meta of a run, as a dict whose changes are checked as they are made.

    Only the top level is checked when set. A nested dict is the run's own, so changing
    it in place is not checked until the run is written.
    """

    def __init__(self, run: dict, part: str) -> None:
        self._run = run
        self._part = part

    def _dict(self) -> dict:
        return self._run[self._part]

    def __getitem__(self, key):
        return self._dict()[key]

    def __setitem__(self, key, value) -> None:
        if self._part == "props" and key not in SETTABLE_PROPS:
            raise KeyError(f"props {key!r} is kept by satsuma; a caller sets only "
                           f"{list(SETTABLE_PROPS)}")
        _change(self._run, self._part, key, canonical(value, (self._part, key)))

    def __delitem__(self, key) -> None:
        if self._part == "props":
            raise KeyError("props fields cannot be removed")
        if key not in self._dict():
            raise KeyError(key)
        _change(self._run, self._part, key, _REMOVE)

    def __contains__(self, key) -> bool:
        return key in self._dict()

    def __iter__(self):
        return iter(self._dict())

    def __len__(self) -> int:
        return len(self._dict())

    def __repr__(self) -> str:
        return repr(self._dict())


class _ArrayPart(MutableMapping):
    """series or arrays of a run: names mapped to arrays, each loaded on first use.

    set() stores an array with its axes and attrs, part[name] = array without them.
    entry(name) tells shape, dtype, axes and attrs without loading the array.
    part[name] returns the stored array itself, writable and not a copy, so writing
    into it changes the run.
    """

    def __init__(self, run: dict, part: str) -> None:
        self._run = run
        self._part = part

    def _entries(self) -> dict:
        return self._run[self._part]

    def entry(self, name: str) -> Entry:
        """What the run file says about name. Read it, do not change it."""
        return self._entries()[name]

    def set(self, name: str, value, *, axes=None, attrs=None) -> None:
        _change(self._run, self._part, name, Entry.from_value(value, axes=axes, attrs=attrs))

    def __getitem__(self, name: str):
        return self._entries()[name].value

    def __setitem__(self, name: str, value) -> None:
        self.set(name, value)

    def __delitem__(self, name: str) -> None:
        if name not in self._entries():
            raise KeyError(name)
        _change(self._run, self._part, name, _REMOVE)

    def __contains__(self, name) -> bool:
        return name in self._entries()

    def __iter__(self):
        return iter(self._entries())

    def __len__(self) -> int:
        return len(self._entries())

    def __repr__(self) -> str:
        return f"{self._part}({self._entries()!r})"


def _now() -> str:
    return datetime.datetime.now().isoformat()


def _values_key(array) -> tuple:
    """A hashable stand-in for an array's values, equal for equal values of any dtype."""
    array = np.asarray(array)
    if array.dtype.kind in "biuf":
        data = array.astype(np.float64).tobytes()
    elif array.dtype.kind == "c":
        data = array.astype(np.complex128).tobytes()
    else:
        data = repr(array.tolist()).encode()
    return (array.shape, data)


def _arrays_equal(a, b) -> bool:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind in "fc" and b.dtype.kind in "fc":
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def _entries_equal(a: Optional[Entry], b: Optional[Entry]) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if (a.shape, a.dtype, a.methods, a.axes) != (b.shape, b.dtype, b.methods, b.axes):
        return False
    if canonical_text(a.attrs) != canonical_text(b.attrs):
        return False
    if a.methods is None:
        return _arrays_equal(a.value, b.value)
    return all(_arrays_equal(x, y) for x, y in zip(a.value, b.value))


# The methods that can be computed again from merged runs: the min of minima, the max
# of maxima, and the mean of means weighted by num_merged. var and std would also need
# the mean and count of every merged group.
REMERGEABLE_METHODS = ("mean", "min", "max")


def _copy_entry(entry: Entry) -> Entry:
    return Entry.from_value(entry.value, axes=copy.copy(entry.axes), attrs=entry.attrs)


def _as_method_list(methods) -> list:
    if isinstance(methods, str):
        methods = [methods]
    else:
        methods = list(methods)
    unknown = [m for m in methods if m not in MergedSeries.METHODS]
    if unknown:
        raise ValueError(f"unknown merge method(s) {unknown}; the methods are "
                         f"{list(MergedSeries.METHODS)}")
    if not methods:
        raise ValueError("merging needs at least one method")
    if len(set(methods)) < len(methods):
        raise ValueError(f"a method is asked for twice: {methods}")
    return methods


def _reduce(name: str, entries: list, counts: list, methods: list,
            reduction: str = "runs") -> MergedSeries:
    """The entries of one name, reduced over the runs, one array per method.

    A plain entry of a run with num_merged > 1 holds the mean of its runs, and a
    merged entry its methods. Means are weighted by num_merged. reduction="spatial"
    reduces over every axis but the first as well.
    """
    kinds = []
    for entry, count in zip(entries, counts):
        if entry.methods is not None:
            kinds.append("merged")
        elif count > 1:
            kinds.append("mean")
        else:
            kinds.append("run")

    for method in methods:
        if method not in REMERGEABLE_METHODS and any(kind != "run" for kind in kinds):
            raise TypeError(f"{name!r}: {method} cannot be computed from runs that are "
                            f"already merged; merge the original runs instead")
        for index, (entry, kind) in enumerate(zip(entries, kinds)):
            if kind == "merged" and method not in entry.methods:
                raise TypeError(f"{name!r} of source {index} was merged without {method}, "
                                f"only with {list(entry.methods)}")
            if kind == "mean" and method != "mean":
                raise TypeError(f"{name!r} of source {index} holds the mean of "
                                f"{counts[index]} runs, so its {method} is unknown")

    dtypes = []
    for entry in entries:
        if entry.methods is None:
            dtypes.append(np.dtype(entry.dtype))
        else:
            dtypes.extend(np.dtype(dtype) for dtype in entry.dtype.values())
    for dtype in dtypes:
        if dtype.kind not in "biufc":
            raise TypeError(f"{name!r} has dtype {dtype}, which cannot be merged")
    result_dtype = np.result_type(np.float64, *dtypes)
    if result_dtype.kind == "c":
        for method in ("min", "max"):
            if method in methods:
                raise TypeError(f"{name!r} is complex, so it has no {method}")

    shape = entries[0].shape + (len(entries),)
    if reduction == "runs":
        axis = -1
    elif reduction == "spatial":
        axis = tuple(range(1, len(shape)))
    else:
        raise ValueError(f"Invalid reduction: {reduction}. Valid options: 'runs', 'spatial'")
    weights = np.broadcast_to(np.asarray(counts, dtype=float), shape)

    results = {}
    # Slots that are NaN in every run give "empty slice" warnings; they are counted
    # and logged rather than printed once per method.
    with warnings.catch_warnings(record=True) as caught, \
            np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("always")
        for method in methods:
            stack = np.full(shape, np.nan, dtype=result_dtype)
            for index, entry in enumerate(entries):
                value = entry.value
                if entry.methods is not None:
                    value = getattr(value, method)
                stack[..., index] = value
            if method == "mean":
                present = ~np.isnan(stack)
                total = np.sum(np.where(present, stack * weights, 0), axis=axis)
                count = np.sum(np.where(present, weights, 0), axis=axis)
                if np.any(count == 0):
                    warnings.warn("Mean of empty slice", RuntimeWarning)
                results[method] = total / count
            elif method == "min":
                results[method] = np.nanmin(stack, axis=axis)
            elif method == "max":
                results[method] = np.nanmax(stack, axis=axis)
            elif method == "var":
                results[method] = np.nanvar(stack, axis=axis)
            else:
                results[method] = np.nanstd(stack, axis=axis)
    if caught:
        _logger.info(f"{name!r}: {len(caught)} empty slice warning(s) during merge")
    return MergedSeries.make(results)


def _merge_meta(group: list) -> dict:
    """Every meta key mapped to its values, one per original run (FORMAT.md section 7)."""
    keys = []
    for run in group:
        for key in run._run["meta"]:
            if key not in keys:
                keys.append(key)
    merged = {key: [] for key in keys}
    for run in group:
        meta = run._run["meta"]
        props = run._run["props"]
        for key in keys:
            if "merged_from" in props:
                if key in meta:
                    merged[key].extend(meta[key])
                else:
                    merged[key].extend([None] * props["num_merged"])
            else:
                merged[key].append(meta.get(key))
    return copy.deepcopy(merged)


def _unique(values: list, key=canonical_text) -> list:
    """values without repeats, in order of first appearance."""
    seen = set()
    unique = []
    for value in values:
        k = key(value)
        if k not in seen:
            seen.add(k)
            unique.append(value)
    return unique


def _conflicts(dicts: list) -> dict:
    """The keys whose values differ between dicts, nested as the dicts are."""
    keys = []
    for d in dicts:
        for key in d:
            if key not in keys:
                keys.append(key)

    result = {}
    for key in keys:
        present = [d[key] for d in dicts if key in d]
        has_missing = len(present) < len(dicts)
        if all(isinstance(value, dict) for value in present):
            nested = _conflicts(present)
            if nested and has_missing:
                result[key] = [nested, MissingKey()]
            elif nested:
                result[key] = nested
            elif has_missing:
                result[key] = [present[0], MissingKey()]
            continue
        unique = _unique(present)
        if len(unique) > 1 or has_missing:
            if has_missing:
                unique.append(MissingKey())
            result[key] = unique
    return result


class ExperimentData:
    """One run: its props, params and meta, and its iteration, series and arrays.

    FORMAT.md defines the parts. Every name is used once per run, so e["name"] finds
    a value in whichever part holds it, and e["func", "K"] reaches into it. A value is
    set through its part, e.params["lr"] = 0.1 or e.series.set("mse", array, axes=...,
    attrs=...), and every change is checked as it is made. A run touches the disk only
    in dump() and load_from_file(), and arrays read from disk load on first use.
    e["mse"] returns the stored array itself, writable and not a copy, so a run can be
    filled in place, e["mse"][t] = value, and dump() stores what it holds then.

    e.properties, e.parameters and e.metadata are e.props, e.params and e.meta.
    """

    __slots__ = ("_run", "_path", "_created", "_props", "_params", "_meta",
                 "_series", "_arrays", "__weakref__")

    REMERGEABLE_METHODS = REMERGEABLE_METHODS
    MissingKey = MissingKey

    def __init__(self, params: dict, meta: Optional[dict] = None, *,
                 id: Optional[str] = None, seed: Optional[int] = None,
                 timestamp: Optional[str] = None, elapsed_time: float = 0.0) -> None:
        """A new run. seed is an integer or None; timestamp is ISO 8601 and defaults to
        now; elapsed_time is in seconds.

        elapsed_time left at 0 is set by dump() to the time since this object was made.
        """
        if timestamp is None:
            timestamp = _now()
        if meta is None:
            meta = {}
        run = {"props": canonical({"id": id, "seed": seed, "timestamp": timestamp,
                                   "elapsed_time": elapsed_time, "num_merged": 1}, ("props",)),
               "params": canonical(params, ("params",)),
               "meta": canonical(meta, ("meta",)),
               "iteration": None, "series": {}, "arrays": {}}
        self._attach(run, None)

    @classmethod
    def _from_run(cls, run: dict, path: Optional[Path] = None) -> ExperimentData:
        """A run around the run dict of _format.py, from read_run or a merge."""
        e = cls.__new__(cls)
        e._attach(run, path)
        return e

    def _attach(self, run: dict, path: Optional[Path]) -> None:
        validate(run)
        set_slot = object.__setattr__
        set_slot(self, "_run", run)
        set_slot(self, "_path", path)
        set_slot(self, "_created", time.time())
        for part in ("props", "params", "meta"):
            set_slot(self, f"_{part}", _DictPart(run, part))
        for part in ARRAY_PARTS:
            set_slot(self, f"_{part}", _ArrayPart(run, part))

    def __getstate__(self):
        return (self._run, self._path)

    def __setstate__(self, state) -> None:
        # Pickle and deepcopy restore through here, since __setattr__ refuses them.
        run, path = state
        self._attach(run, path)

    def __setattr__(self, name: str, value) -> None:
        if name == "iteration":
            object.__setattr__(self, name, value)
            return
        raise AttributeError(
            f"ExperimentData has no attribute {name!r} to set. A value is set through "
            f"its part: e.params[...], e.meta[...], e.series.set(...), e.arrays.set(...)")

    # The parts

    @property
    def props(self) -> _DictPart:
        """The run's id and seed, and what satsuma records: timestamp, elapsed_time,
        num_merged, merged_from."""
        return self._props

    @property
    def params(self) -> _DictPart:
        """The configuration that produced the run."""
        return self._params

    @property
    def meta(self) -> _DictPart:
        """What the caller records about the run: device, host, ... Never part of a key."""
        return self._meta

    @property
    def series(self) -> _ArrayPart:
        """Arrays whose first axis is the iteration axis."""
        return self._series

    @property
    def arrays(self) -> _ArrayPart:
        """Arrays without an iteration axis."""
        return self._arrays

    properties = props
    parameters = params
    metadata = meta

    @property
    def iteration(self) -> Optional[np.ndarray]:
        entry = self._run["iteration"]
        if entry is None:
            return None
        return entry.value

    @iteration.setter
    def iteration(self, value) -> None:
        before = self._run["iteration"]
        if value is None:
            self._run["iteration"] = None
        else:
            self._run["iteration"] = Entry.from_value(value)
        try:
            validate(self._run)
        except FormatError:
            self._run["iteration"] = before
            raise

    @property
    def num_rounds(self) -> Optional[int]:
        """The length of iteration, or None without one. Never reads an array file."""
        entry = self._run["iteration"]
        if entry is None:
            return None
        return entry.shape[0]

    @property
    def path(self) -> Optional[Path]:
        """The run file this run was read from or last written to, or None."""
        return self._path

    # Reading by name

    def part_of(self, name) -> Optional[str]:
        """The part that holds name: "props", "params", "meta", "iteration", "series",
        "arrays", or None if the run has no such name."""
        if name in PROPS_FIELDS:
            if name in self._run["props"]:
                return "props"
            return None
        if name == "iteration":
            if self._run["iteration"] is None:
                return None
            return "iteration"
        for part in ("params", "meta", "series", "arrays"):
            if name in self._run[part]:
                return part
        return None

    def __contains__(self, name) -> bool:
        return self.part_of(name) is not None

    def __getitem__(self, key):
        if isinstance(key, (tuple, list)):
            name = key[0]
            path = key[1:]
        else:
            name = key
            path = ()
        part = self.part_of(name)
        if part is None:
            raise KeyError(f"{name!r} is not a name in this run")
        if part == "iteration":
            value = self.iteration
        elif part in ARRAY_PARTS:
            value = self._run[part][name].value
        else:
            value = self._run[part][name]
        for step in path:
            value = value[step]
        return value

    def __setitem__(self, key, value) -> None:
        raise TypeError("a value is set through its part: e.params[...], e.meta[...], "
                        "e.series.set(...) or e.arrays.set(...)")

    def __repr__(self) -> str:
        run = self._run
        text = [f"id={run['props']['id']!r}", f"params={list(run['params'])}"]
        if run["meta"]:
            text.append(f"meta={list(run['meta'])}")
        if run["iteration"] is not None:
            text.append(f"iteration={run['iteration'].shape[0]}")
        for part in ARRAY_PARTS:
            if run[part]:
                text.append(f"{part}={list(run[part])}")
        if run["props"]["num_merged"] > 1:
            text.append(f"num_merged={run['props']['num_merged']}")
        return f"ExperimentData({', '.join(text)})"

    def _named_entries(self) -> list:
        """(name, Entry) for iteration, every series and every array."""
        named = []
        if self._run["iteration"] is not None:
            named.append(("iteration", self._run["iteration"]))
        for part in ARRAY_PARTS:
            named.extend(self._run[part].items())
        return named

    def load(self, whitelist=None, blacklist=None) -> ExperimentData:
        """Load the arrays that are still on disk. Returns self.

        All of them, or with a whitelist only the names in it, and never the names in
        blacklist. Names the run does not have are ignored, so one list serves runs
        that hold different arrays.
        """
        for name, entry in self._named_entries():
            if whitelist is not None and name not in whitelist:
                continue
            if blacklist is not None and name in blacklist:
                continue
            entry.load()
        return self

    def purge_unloaded(self) -> ExperimentData:
        """Remove every series and array that is still on disk, so the run holds only
        what was loaded. iteration stays, since series need it. Returns self."""
        for part in ARRAY_PARTS:
            unloaded = [name for name, entry in self._run[part].items() if not entry.loaded]
            for name in unloaded:
                _change(self._run, part, name, _REMOVE)
        return self

    # Comparing runs

    def compare_params(self, other: ExperimentData) -> bool:
        """True if both runs have the same params, compared exactly (FORMAT.md section 2)."""
        return canonical_text(self._run["params"]) == canonical_text(other._run["params"])

    def can_merge_with(self, other: ExperimentData) -> bool:
        """True if the two runs fall in one group when merged (FORMAT.md section 7)."""
        return self._merge_signature() == other._merge_signature()

    def compare_data(self, other: ExperimentData) -> bool:
        """True if iteration, series and arrays are equal: names, shapes, dtypes, axes,
        attrs and values, with NaN equal to NaN."""
        if not _entries_equal(self._run["iteration"], other._run["iteration"]):
            return False
        for part in ARRAY_PARTS:
            mine = self._run[part]
            theirs = other._run[part]
            if mine.keys() != theirs.keys():
                return False
            for name in mine:
                if not _entries_equal(mine[name], theirs[name]):
                    return False
        return True

    def _coordinates(self) -> set:
        """The names of the arrays that label an axis (FORMAT.md section 4)."""
        names = set()
        for part in ARRAY_PARTS:
            for entry in self._run[part].values():
                for axis in entry.axes or ():
                    if axis in self._run["arrays"]:
                        names.add(axis)
        return names

    def _merge_signature(self) -> tuple:
        iteration = self._run["iteration"]
        iteration_key = None
        if iteration is not None:
            iteration_key = _values_key(iteration.value)
        coordinates = self._coordinates()
        described = []
        for part in ARRAY_PARTS:
            for name in sorted(self._run[part]):
                entry = self._run[part][name]
                description = (part, name, entry.shape, canonical_text(entry.axes),
                               canonical_text(entry.attrs))
                if part == "arrays" and name in coordinates:
                    description += (_values_key(entry.value),)
                described.append(description)
        return (canonical_text(self._run["params"]), iteration_key, tuple(described))

    # Slicing along the iteration axis

    def slice_iterations(self, time_slice: slice) -> ExperimentData:
        """Slice iteration and every series along the iteration axis, in place.

        arrays are left as they are. Returns self.
        """
        iteration = self._run["iteration"]
        if iteration is None:
            raise ValueError("the run has no iteration to slice")
        series = {}
        for name, entry in self._run["series"].items():
            value = entry.value
            if isinstance(value, MergedSeries):
                value = value.slice(time_slice)
            else:
                value = value[time_slice, ...]
            series[name] = Entry.from_value(value, axes=entry.axes, attrs=entry.attrs)
        before = (iteration, self._run["series"])
        self._run["iteration"] = Entry.from_value(iteration.value[time_slice],
                                                  axes=iteration.axes, attrs=iteration.attrs)
        self._run["series"] = series
        try:
            validate(self._run)
        except FormatError:
            self._run["iteration"], self._run["series"] = before
            raise
        return self

    def trim_iterations(self, length: int) -> ExperimentData:
        """Keep the first length iterations of iteration and every series, in place.

        Useful after early stopping. Returns self.
        """
        if self.num_rounds is None:
            raise ValueError("the run has no iteration to trim")
        if self.num_rounds < length:
            warnings.warn("Trimming to length longer than iteration array. Ignoring...",
                          stacklevel=2)
            return self
        return self.slice_iterations(slice(length))

    # Merging

    @classmethod
    def group_by_compatibility(cls, runs: Sequence[ExperimentData]) -> dict[int, list[ExperimentData]]:
        """The runs in groups that can merge (FORMAT.md section 7), numbered in the order
        their first run appears."""
        groups = {}
        for run in runs:
            groups.setdefault(run._merge_signature(), []).append(run)
        return dict(enumerate(groups.values()))

    @classmethod
    def merge(cls, runs: Sequence[ExperimentData], *,
              methods: str | list[str] = "mean") -> list[ExperimentData]:
        """Merge the runs into one run per group that can merge (FORMAT.md section 7).

        methods="mean" gives plain arrays, which hold the mean. Any other method, or a
        list of methods, gives a MergedSeries per array, with one field per method.
        iteration and the arrays that label axes are copied rather than reduced.
        """
        plain = methods == "mean"
        methods = _as_method_list(methods)
        groups = cls.group_by_compatibility(runs)
        _logger.info(f"Merging {len(runs)} runs into {len(groups)} groups")
        return [cls._merge_group(group, methods, plain) for group in groups.values()]

    @classmethod
    def _merge_group(cls, group: list, methods: list, plain: bool) -> ExperimentData:
        first = group[0]
        merged_from = []
        seeds = []
        for source in group:
            props = source._run["props"]
            if "merged_from" in props:
                merged_from.extend(props["merged_from"])
                seeds.extend(props["seed"])
            else:
                merged_from.append(props["id"])
                seeds.append(props["seed"])
        counts = [source._run["props"]["num_merged"] for source in group]
        props = {"id": None, "seed": seeds, "timestamp": _now(),
                 "elapsed_time": sum(source._run["props"]["elapsed_time"] for source in group),
                 "num_merged": sum(counts), "merged_from": merged_from}
        run = {"props": props, "params": copy.deepcopy(first._run["params"]),
               "meta": _merge_meta(group), "iteration": None, "series": {}, "arrays": {}}

        if first._run["iteration"] is not None:
            run["iteration"] = _copy_entry(first._run["iteration"])
        coordinates = first._coordinates()
        for part in ARRAY_PARTS:
            for name, entry in first._run[part].items():
                if part == "arrays" and name in coordinates:
                    run[part][name] = _copy_entry(entry)
                    continue
                reduced = _reduce(name, [source._run[part][name] for source in group],
                                  counts, methods)
                value = reduced
                if plain:
                    value = reduced.mean
                run[part][name] = Entry.from_value(value, axes=copy.copy(entry.axes),
                                                   attrs=entry.attrs)
        return cls._from_run(run)

    @classmethod
    def merge_numeric_series(cls, sources: Sequence[ExperimentData], attr: str, *,
                             methods: str | list[str] = "mean",
                             reduction: str = "runs") -> MergedSeries:
        """One series or array of the sources, reduced, with one field per method.

        reduction="runs" reduces over the runs; "spatial" also over every axis but the
        first, the iteration axis of a series. Sources that are already merged
        contribute what they were merged with, as in merge().
        """
        methods = _as_method_list(methods)
        entries = []
        for index, source in enumerate(sources):
            part = source.part_of(attr)
            if part not in ARRAY_PARTS:
                raise KeyError(f"source {index} has no series or array {attr!r}")
            entries.append(source._run[part][attr])
        shapes = sorted({entry.shape for entry in entries})
        if len(shapes) > 1:
            raise ValueError(f"{attr!r} has different shapes in the sources: {shapes}")
        counts = [source._run["props"]["num_merged"] for source in sources]
        return _reduce(attr, entries, counts, methods, reduction)

    # Why runs do not merge

    @classmethod
    def get_params_conflicts(cls, runs: Sequence[ExperimentData]) -> dict:
        """The params whose values differ between the runs, nested as the params are.

        Each differing value is listed once, compared exactly (FORMAT.md section 2),
        with MissingKey() where some runs do not have the key. Empty if all params
        agree.

            >>> a = ExperimentData({"ml": {"p1": 1, "p2": 3.14}})
            >>> b = ExperimentData({"ml": {"p1": 2, "p2": 3.14}})
            >>> ExperimentData.get_params_conflicts([a, b])
            {'ml': {'p1': [1, 2]}}
        """
        if len(runs) < 2:
            return {}
        return _conflicts([run._run["params"] for run in runs])

    def _describe(self, name: str):
        part = self.part_of(name)
        if part not in ("iteration",) + ARRAY_PARTS:
            return MissingKey()
        if part == "iteration":
            entry = self._run["iteration"]
        else:
            entry = self._run[part][name]
        description = {"part": part, "shape": list(entry.shape), "axes": entry.axes,
                       "attrs": entry.attrs}
        if part == "iteration" or (part == "arrays" and name in self._coordinates()):
            description["values"] = entry.value.tolist()
        return description

    @classmethod
    def get_array_conflicts(cls, runs: Sequence[ExperimentData]) -> dict:
        """The iteration, series and arrays that keep runs from merging.

        Each name that differs maps to its distinct descriptions: part, shape, axes and
        attrs, and the values of iteration and of the arrays that label axes, with
        MissingKey() for runs that do not have the name. Empty if they all agree.
        """
        if len(runs) < 2:
            return {}
        names = []
        for run in runs:
            candidates = list(run._run["series"]) + list(run._run["arrays"])
            if run._run["iteration"] is not None:
                candidates.insert(0, "iteration")
            for name in candidates:
                if name not in names:
                    names.append(name)
        conflicts = {}
        for name in names:
            unique = _unique([run._describe(name) for run in runs], key=repr)
            if len(unique) > 1:
                conflicts[name] = unique
        return conflicts

    # Files

    def dump(self, path: Path = Path("./")) -> Path:
        """Write the run to path, a .json file or a folder, and return the file written.

        In a folder the file is <id>.json, or <timestamp>.json for a run without an id.
        """
        path = Path(path)
        if path.is_dir():
            stem = self._run["props"]["id"]
            if stem is None:
                stem = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
            path = path / f"{stem}.json"
        elif path.suffix == "":
            path = path.with_suffix(".json")
        if not path.parent.is_dir():
            raise FileNotFoundError(f"Folder \"{path.parent.absolute()}\" does not exist.")
        if self._run["props"]["elapsed_time"] == 0:
            self._run["props"]["elapsed_time"] = time.time() - self._created
        write_run(path, self._run)
        object.__setattr__(self, "_path", path)
        return path

    @classmethod
    def load_from_file(cls, path: Path, *, lazy: bool = True,
                       check_file_exists: bool = False) -> ExperimentData:
        """The run stored at path.

        With lazy, its arrays stay on disk until first used; without, they are all
        read now. check_file_exists makes sure every array file is there without
        reading it, at the cost of one stat per file, which is slow on a network drive.
        """
        path = Path(path)
        if path.suffix == "":
            path = path.with_suffix(".json")
        e = cls._from_run(read_run(path, check_file_exists=check_file_exists), path)
        if not lazy:
            e.load()
        return e

    @classmethod
    def purge_by_path(cls, path: Path) -> None:
        """Delete the run file at path and the array files it lists.

        Raises FileNotFoundError if there is no run file at path.
        """
        path = Path(path)
        if path.suffix == "":
            path = path.with_suffix(".json")
        delete_run(path)
        _logger.warning(f"Purged {path.absolute()}")

    @classmethod
    def purge_by_object(cls, e: ExperimentData) -> None:
        """Delete the run file e was read from or last written to, and its arrays.

        The runs a merged run was merged from are never deleted.
        """
        if e.path is None:
            if "merged_from" in e.props:
                _logger.warning(
                    f"The run is merged from {e.props['num_merged']} runs and is not "
                    f"stored on disk, so it cannot be purged this way; the runs it was "
                    f"merged from are left alone.")
            else:
                _logger.warning("No path to parameter file.")
            return
        cls.purge_by_path(e.path)
