"""Reading and writing run files in format version 2, as FORMAT.md specifies.

A run is handled here as a dict with the parts of FORMAT.md section 1: "props",
"params" and "meta" hold JSON-native values, "iteration" is an Entry or None, and
"series" and "arrays" map names to Entries.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ._merged_series import MergedSeries


_logger = logging.getLogger(__name__)

FORMAT_VERSION = 2
PROPS_FIELDS = ("id", "seed", "timestamp", "elapsed_time", "num_merged", "merged_from")
REQUIRED_PROPS = ("id", "seed", "timestamp", "elapsed_time", "num_merged")
ROOT_KEYS = ("format", "props", "params", "meta", "iteration", "series", "arrays")
ARRAY_PARTS = ("series", "arrays")


class FormatError(ValueError):
    """A run that does not follow FORMAT.md, in memory or on disk."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise FormatError(message)


def _where(path: tuple) -> str:
    if not path:
        return "the value"
    return "/".join(str(key) for key in path)


def _plain(value: Any, path: tuple) -> Any:
    """value with numpy types replaced by Python ones. Raises for what JSON cannot hold."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    elif isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, dict):
        plain = {}
        for key, item in value.items():
            if isinstance(key, np.generic):
                key = key.item()
            if not (key is None or isinstance(key, (str, int, float))):
                raise TypeError(f"{_where(path)}: a key of type {type(key).__name__} "
                                f"cannot be stored in a run file")
            plain[key] = _plain(item, path + (key,))
        return plain
    if isinstance(value, (list, tuple)):
        return [_plain(item, path + (index,)) for index, item in enumerate(value)]
    if value is None or isinstance(value, (str, int, float)):
        return value
    raise TypeError(f"{_where(path)}: a value of type {type(value).__name__} cannot be "
                    f"stored in a run file")


def canonical(value: Any, path: tuple = ()) -> Any:
    """value as it reads back from a run file (FORMAT.md section 2).

    path names where value sits, for the error raised when it cannot be stored.
    """
    return json.loads(json.dumps(_plain(value, path)))


def canonical_text(value: Any) -> str:
    """The text two values are compared by, and RunStore keys are hashed from."""
    return json.dumps(canonical(value), sort_keys=True)


def _load_array(path: Path, shape: tuple, dtype: str) -> np.ndarray:
    with open(path, "rb") as fp:
        array = np.load(fp, allow_pickle=False)
    if array.shape != shape or str(array.dtype) != dtype:
        raise FormatError(
            f"{path.name} changed on disk after its JSON was read: it holds "
            f"{array.dtype} {list(array.shape)}, the JSON says {dtype} {list(shape)}")
    return array


class Entry:
    """One array of a run: what its entry in the run file says about it, and its data.

    An entry read from a file loads its data on first use, and checks the data
    against the entry's shape and dtype.
    """

    __slots__ = ("shape", "dtype", "methods", "axes", "attrs", "_value", "_files")

    def __init__(self, shape: tuple, dtype, methods, axes, attrs: dict, value, files) -> None:
        # Entry.from_value and _entry_from_json build entries; this is what they share.
        self.shape = shape
        self.dtype = dtype  # a str, or {method: str} for a merged entry
        self.methods = methods  # None for a plain entry
        self.axes = axes
        self.attrs = attrs
        self._value = value
        self._files = files

    @classmethod
    def from_value(cls, value, *, axes=None, attrs=None) -> Entry:
        """An entry holding value, an array or a MergedSeries."""
        if isinstance(value, MergedSeries):
            methods = tuple(value._fields)
            arrays = [getattr(value, method) for method in methods]
            dtype = {method: str(array.dtype) for method, array in zip(methods, arrays)}
        else:
            value = np.asarray(value)
            methods = None
            arrays = [value]
            dtype = str(value.dtype)
        for array in arrays:
            _check(array.dtype != object,
                   "an object array cannot be stored, since np.load refuses to read one")
        if axes is not None:
            axes = list(axes)
        return cls(tuple(int(n) for n in value.shape), dtype, methods, axes,
                   canonical(attrs or {}, ("attrs",)), value, None)

    @property
    def loaded(self) -> bool:
        return self._value is not None

    @property
    def value(self):
        """The array, or the MergedSeries of a merged entry, loaded if need be."""
        return self.load()

    def load(self):
        if self._value is None:
            if self.methods is None:
                self._value = _load_array(self._files, self.shape, self.dtype)
            else:
                self._value = MergedSeries.make(
                    {method: _load_array(self._files[method], self.shape, self.dtype[method])
                     for method in self.methods})
        return self._value

    def __repr__(self) -> str:
        if self.methods is None:
            kind = self.dtype
        else:
            kind = "merged " + "/".join(self.methods)
        state = "loaded"
        if not self.loaded:
            state = "on disk"
        return f"Entry({kind}, shape={list(self.shape)}, {state})"


def _is_name(name) -> bool:
    return isinstance(name, str) and name.isidentifier() and not name.startswith("_")


def _is_count(n) -> bool:
    return isinstance(n, int) and not isinstance(n, bool) and n >= 0


def _is_isoformat(text) -> bool:
    if not isinstance(text, str):
        return False
    try:
        datetime.datetime.fromisoformat(text)
    except ValueError:
        return False
    return True


def _validate_props(props) -> None:
    _check(isinstance(props, dict), "props must be an object")
    for field in props:
        _check(field in PROPS_FIELDS,
               f"props has an unknown field {field!r}; the fields are {list(PROPS_FIELDS)}")
    for field in REQUIRED_PROPS:
        _check(field in props, f"props lacks the field {field!r}")
    _check(props["id"] is None or isinstance(props["id"], str),
           "props id must be a string or null")
    _check(_is_isoformat(props["timestamp"]), "props timestamp must be an ISO 8601 string")
    elapsed = props["elapsed_time"]
    _check(isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool) and elapsed >= 0,
           "props elapsed_time must be a number of seconds >= 0")
    count = props["num_merged"]
    _check(_is_count(count) and count >= 1, "props num_merged must be an integer >= 1")
    _check(count == 1 or "merged_from" in props,
           f"props num_merged is {count}, so the run is merged and needs merged_from")
    if "merged_from" in props:
        merged_from = props["merged_from"]
        _check(isinstance(merged_from, list) and len(merged_from) == count,
               f"props merged_from must list num_merged ({count}) ids")
        for source in merged_from:
            _check(source is None or isinstance(source, str),
                   "props merged_from holds ids: strings, or null")
        seeds = props["seed"]
        _check(isinstance(seeds, list) and len(seeds) == count,
               f"props seed of a merged run must list one seed per original run ({count})")
    else:
        seeds = [props["seed"]]
    for seed in seeds:
        _check(seed is None or (isinstance(seed, int) and not isinstance(seed, bool)),
               f"props seed must be an integer or null, got {seed!r}")


def _validate_namespace(run: dict) -> None:
    owners = {field: "props" for field in PROPS_FIELDS}
    owners["iteration"] = "iteration"
    for part in ("params", "meta", "series", "arrays"):
        for name in run[part]:
            _check(name not in owners,
                   f"{name!r} is used by both {owners.get(name)} and {part}; "
                   f"a name is used once per run")
            owners[name] = part


def _validate_axes(part: str, name: str, entry: Entry, run: dict) -> None:
    axes = entry.axes
    if axes is None:
        return
    where = f"{part} {name!r}"
    _check(isinstance(axes, list) and len(axes) == len(entry.shape),
           f"{where} has {len(entry.shape)} axes, so axes must list {len(entry.shape)} names")
    for index, axis in enumerate(axes):
        if axis is None:
            continue
        _check(isinstance(axis, str) and axis.isidentifier(),
               f"{where}: axis name {axis!r} must be a Python identifier, or null")
        length = entry.shape[index]
        if axis == "iteration":
            iteration = run["iteration"]
            _check(iteration is not None,
                   f"{where} has an axis 'iteration', but the run has no iteration")
            _check(length == iteration.shape[0],
                   f"{where}: axis {index} is 'iteration' and has length {length}, "
                   f"but iteration has length {iteration.shape[0]}")
        elif axis in run["arrays"]:
            coordinate = run["arrays"][axis]
            _check(coordinate.shape == (length,),
                   f"{where}: axis {index} is labelled by array {axis!r}, which must be "
                   f"1-D with length {length}; it has shape {list(coordinate.shape)}")
            _check(coordinate.axes == [axis],
                   f"array {axis!r} labels an axis, so its own axes must be [{axis!r}]")
        else:
            _check(axis not in run["series"],
                   f"{where}: axis {index} is named after series {axis!r}, but only "
                   f"arrays label axes")


def validate(run: dict) -> None:
    """Raise FormatError unless run follows FORMAT.md, sections 1, 3 and 4."""
    for part in ROOT_KEYS[1:]:
        _check(part in run, f"the run lacks {part}")
    _validate_props(run["props"])
    for part in ("params", "meta"):
        _check(isinstance(run[part], dict), f"{part} must be an object")
        for key in run[part]:
            _check(isinstance(key, str), f"{part} keys must be strings, got {key!r}")
    for part in ARRAY_PARTS:
        _check(isinstance(run[part], dict), f"{part} must be an object")
        for name, entry in run[part].items():
            _check(_is_name(name),
                   f"{part} name {name!r} must be a Python identifier that does not "
                   f"start with '_'")
            _check(isinstance(entry, Entry), f"{part} {name!r} must be an Entry")
            _check(isinstance(entry.attrs, dict), f"the attrs of {part} {name!r} must be a dict")
    _validate_namespace(run)

    iteration = run["iteration"]
    if iteration is not None:
        _check(isinstance(iteration, Entry), "iteration must be an Entry, or None")
        _check(iteration.methods is None,
               "iteration is copied when runs merge, so it is never a merged entry")
        _check(len(iteration.shape) == 1,
               f"iteration must be 1-D, it has shape {list(iteration.shape)}")
        _check(iteration.axes is None or iteration.axes == ["iteration"],
               "the axes of iteration, when given, are ['iteration']")
    else:
        _check(not run["series"],
               "a run without iteration cannot hold series; store them in arrays")
    for name, entry in run["series"].items():
        _check(entry.shape[:1] == iteration.shape,
               f"series {name!r} has shape {list(entry.shape)}, but its first axis must "
               f"have the length of iteration, {iteration.shape[0]}")

    for part in ARRAY_PARTS:
        for name, entry in run[part].items():
            _validate_axes(part, name, entry, run)
    for name, entry in run["series"].items():
        _check(entry.axes is None or entry.axes[0] == "iteration",
               f"the axes of series {name!r} must start with 'iteration'")

    merged_from = run["props"].get("merged_from")
    if merged_from is not None:
        for key, value in run["meta"].items():
            _check(isinstance(value, list) and len(value) == len(merged_from),
                   f"meta {key!r} of a merged run must list one value per original run "
                   f"({len(merged_from)})")


def _file_name(name, where: str) -> str:
    _check(isinstance(name, str) and name not in ("", ".", "..")
           and Path(name).name == name and "\\" not in name,
           f"{where}: {name!r} is not the name of a file in the run's folder")
    return name


def _entry_from_json(entry_doc, folder: Path, where: str) -> Entry:
    _check(isinstance(entry_doc, dict), f"{where} must be an object")
    shape = entry_doc.get("shape")
    _check(isinstance(shape, list) and all(_is_count(n) for n in shape),
           f"{where}: shape must be a list of integers >= 0")
    attrs = entry_doc.get("attrs", {})
    _check(isinstance(attrs, dict), f"{where}: attrs must be an object")
    axes = entry_doc.get("axes")

    if "methods" in entry_doc:
        methods_doc = entry_doc["methods"]
        _check(isinstance(methods_doc, dict) and len(methods_doc) > 0,
               f"{where}: methods must name at least one method")
        files = {}
        dtype = {}
        for method, file_doc in methods_doc.items():
            _check(method in MergedSeries.METHODS,
                   f"{where}: unknown method {method!r}; the methods are "
                   f"{list(MergedSeries.METHODS)}")
            _check(isinstance(file_doc, dict) and isinstance(file_doc.get("dtype"), str),
                   f"{where}: method {method!r} must give a file and a dtype")
            files[method] = folder / _file_name(file_doc.get("file"), where)
            dtype[method] = file_doc["dtype"]
        return Entry(tuple(shape), dtype, tuple(methods_doc), axes, attrs, None, files)

    _check(isinstance(entry_doc.get("dtype"), str), f"{where}: dtype must be a string")
    return Entry(tuple(shape), entry_doc["dtype"], None, axes, attrs, None,
                 folder / _file_name(entry_doc.get("file"), where))


def read_run(json_path: Path, *, check_file_exists: bool = False) -> dict:
    """The run stored at json_path. Its arrays stay on disk until an Entry is used.

    Raises FormatError for a file that is not valid JSON, not format version 2, or
    not a valid run, and OSError when it cannot be opened. With check_file_exists,
    every array file the run lists must exist, or FileNotFoundError is raised; that
    costs one stat per file, which is slow on a network drive.
    """
    json_path = Path(json_path)
    with open(json_path, "r") as fp:
        try:
            doc = json.load(fp)
        except ValueError as e:
            raise FormatError(f"{json_path.name} is not valid JSON: {e}") from e

    _check(isinstance(doc, dict), f"{json_path.name} does not hold a JSON object")
    _check("format" in doc,
           f"{json_path.name} was written by satsuma before format version 2, which "
           f"is not read")
    _check(doc["format"] == FORMAT_VERSION,
           f"{json_path.name} has format version {doc['format']!r}; this satsuma reads "
           f"version {FORMAT_VERSION}")
    for key in ROOT_KEYS:
        _check(key in doc, f"{json_path.name} lacks {key!r}")

    folder = json_path.parent
    run = {"props": doc["props"], "params": doc["params"], "meta": doc["meta"],
           "iteration": None, "series": {}, "arrays": {}}
    if doc["iteration"] is not None:
        run["iteration"] = _entry_from_json(doc["iteration"], folder,
                                            f"{json_path.name}: iteration")
    for part in ARRAY_PARTS:
        _check(isinstance(doc[part], dict), f"{json_path.name}: {part} must be an object")
        for name, entry_doc in doc[part].items():
            run[part][name] = _entry_from_json(entry_doc, folder,
                                               f"{json_path.name}: {part} {name!r}")
    try:
        validate(run)
    except FormatError as e:
        raise FormatError(f"{json_path.name}: {e}") from None

    if check_file_exists:
        entries = list(run["series"].values()) + list(run["arrays"].values())
        if run["iteration"] is not None:
            entries.append(run["iteration"])
        for entry in entries:
            files = entry._files
            if isinstance(files, dict):
                files = list(files.values())
            else:
                files = [files]
            for path in files:
                if not path.exists():
                    raise FileNotFoundError(f"{json_path.name} lists {path.name}, which "
                                            f"does not exist")
    return run


def _replace_with(path: Path, write: Callable, mode: str) -> None:
    """Write path through a temporary file, so it appears complete or not at all."""
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, mode) as fp:
            write(fp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _save_array(path: Path, array: np.ndarray) -> None:
    _replace_with(path, lambda fp: np.save(fp, array, allow_pickle=False), "wb")


def _write_entry(folder: Path, stem: str, name: str, entry: Entry) -> dict:
    if entry.methods is None:
        file_name = f"{stem}.{name}.npy"
        _save_array(folder / file_name, entry.value)
        entry_doc = {"file": file_name, "dtype": entry.dtype, "shape": list(entry.shape)}
    else:
        methods_doc = {}
        for method, array in zip(entry.methods, entry.value):
            file_name = f"{stem}.{name}.{method}.npy"
            _save_array(folder / file_name, array)
            methods_doc[method] = {"file": file_name, "dtype": entry.dtype[method]}
        entry_doc = {"methods": methods_doc, "shape": list(entry.shape)}
    if entry.axes is not None:
        entry_doc["axes"] = list(entry.axes)
    if entry.attrs:
        entry_doc["attrs"] = canonical(entry.attrs, (name, "attrs"))
    return entry_doc


def _entry_docs(doc: dict) -> list:
    entry_docs = list(doc["series"].values()) + list(doc["arrays"].values())
    if doc["iteration"] is not None:
        entry_docs.append(doc["iteration"])
    return entry_docs


def _files_of(doc: dict) -> set:
    """The array files a run file lists."""
    names = set()
    for entry_doc in _entry_docs(doc):
        if "methods" in entry_doc:
            file_docs = list(entry_doc["methods"].values())
        else:
            file_docs = [entry_doc]
        for file_doc in file_docs:
            names.add(_file_name(file_doc["file"], "a run file"))
    return names


def _listed_files(json_path: Path) -> set:
    """The array files listed by the run file at json_path, if one is there."""
    if not json_path.exists():
        return set()
    try:
        with open(json_path, "r") as fp:
            doc = json.load(fp)
        _check(isinstance(doc, dict) and doc.get("format") == FORMAT_VERSION,
               "it is not a version 2 run file")
        return _files_of(doc)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        _logger.warning(f"{json_path.name} is replaced, but the files it lists cannot be "
                        f"read ({e}); they are left where they are")
        return set()


def write_run(json_path: Path, run: dict) -> Path:
    """Write run as json_path, with its array files next to it (FORMAT.md section 5).

    Nothing is written unless the whole run is valid. Entries still on disk are
    loaded first, so a run can be written over the files it was read from.
    """
    json_path = Path(json_path)
    if json_path.suffix != ".json":
        raise ValueError(f"a run file ends in .json, {json_path.name!r} does not")
    run = dict(run)
    for part in ("props", "params", "meta"):
        run[part] = canonical(run[part], (part,))
    validate(run)

    entries = list(run["series"].values()) + list(run["arrays"].values())
    if run["iteration"] is not None:
        entries.append(run["iteration"])
    for entry in entries:
        entry.load()

    folder = json_path.parent
    stem = json_path.stem
    doc = {"format": FORMAT_VERSION, "props": run["props"], "params": run["params"],
           "meta": run["meta"], "iteration": None, "series": {}, "arrays": {}}
    if run["iteration"] is not None:
        doc["iteration"] = _write_entry(folder, stem, "iteration", run["iteration"])
    for part in ARRAY_PARTS:
        for name, entry in run[part].items():
            doc[part][name] = _write_entry(folder, stem, name, entry)

    old_files = _listed_files(json_path)
    _replace_with(json_path, lambda fp: json.dump(doc, fp, indent=2), "w")
    for name in old_files - _files_of(doc):
        (folder / name).unlink(missing_ok=True)
    return json_path


def delete_run(json_path: Path) -> None:
    """Delete the run file at json_path and the array files it lists.

    The JSON goes first, so the run disappears at once and no reader finds it with
    some of its arrays gone.
    """
    json_path = Path(json_path)
    files = _listed_files(json_path)
    json_path.unlink()
    for name in files:
        (json_path.parent / name).unlink(missing_ok=True)
