from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ._experiment_data import ExperimentData
from ._format import canonical_text

# np.isclose's defaults. atol makes everything within 1e-08 of zero close to zero.
DEFAULT_RTOL = 1e-05
DEFAULT_ATOL = 1e-08


class Filter(object):
    """Selects runs by conditions on their props, params and meta, and by the arrays
    they hold.

        f = Filter()
        f["lr"] == 0.1                  # a name in props, params or meta
        f.params["func", "K"] > 2       # a name in params only
        f.meta["device"] == "cpu"       # a name in meta only
        f["seed"].is_in([0, 1])
        f["snr_db"].is_close(10.0, atol=0.0)
        f.props["num_merged"] == 1
        f.num_rounds > 200              # runs with more than 200 iterations
        f["note"] == Filter.NoKey       # runs without the name
        f.has_series("train_mse")       # runs that hold this series
        f.has_array("final_mse", present=False)
        selected = f(runs)

    == and != compare exactly, as FORMAT.md section 2 defines, so 1 and 1.0 differ;
    is_close compares numbers as np.isclose does. A comparison between values of
    different types (a number and None, say) is no match rather than an error. A
    condition on a series or an array is refused, since it would compare element by
    element; has_series and has_array test presence.

    f.properties, f.parameters and f.metadata are f.props, f.params and f.meta.
    """

    class NoKey:
        """Sentinel to filter for runs missing a key."""
        def __repr__(self):
            return "<Filter.NoKey>"

        def __str__(self):
            return "<no key>"

        def __eq__(self, other):
            return isinstance(other, Filter.NoKey)

        def __hash__(self):
            return hash("NoKey")

    class FilterPath(dict):
        """
        Represents a hierarchical path of filtering conditions.

        Each FilterPath can be either a branching node with child keys or a leaf node with assigned conditions
        and operators to be applied during filtering.
        """

        def __init__(self) -> None:
            self._value = []
            self._operator = []
            # What == and != compare against, or the set of them for "in".
            self._prepared = []
            super().__init__()

        def append_condition(self, value, operator) -> None:
            """
            Appends a filtering condition to the current (leaf) node.

            Args:
                value: The value to compare against.
                operator: One of '==', '!=', '<', '>', '<=', '>=', 'in' and 'isclose'
                    (with the default tolerances of is_close).

            Raises:
                ValueError: If the current node is not a leaf node.
                ValueError: If NoKey is used with an operator other than '==' or '!='.
            """
            prepared = None
            is_nokey = value is Filter.NoKey or isinstance(value, Filter.NoKey)
            if not is_nokey and operator in ("==", "!="):
                prepared = canonical_text(value)
            elif operator == "in":
                prepared = {canonical_text(item) for item in value}
            elif operator == "isclose":
                prepared = (DEFAULT_RTOL, DEFAULT_ATOL)
            self._append(value, operator, prepared)

        def _append(self, value, operator: str, prepared) -> None:
            if not self._is_leaf():
                raise ValueError("Can only assign conditions to leaf nodes.")
            is_nokey = value is Filter.NoKey or isinstance(value, Filter.NoKey)
            if is_nokey and operator not in ("==", "!="):
                raise ValueError("NoKey can only be used with '==' or '!=' operators.")
            if operator not in ("==", "!=", "<", ">", "<=", ">=", "in", "isclose"):
                raise ValueError(f"Unsupported operator \"{operator}\"")
            self._value.append(value)
            self._operator.append(operator)
            self._prepared.append(prepared)

        def __eq__(self, rhs) -> None:
            self.append_condition(rhs, "==")
            return None

        def __lt__(self, rhs) -> None:
            self.append_condition(rhs, "<")
            return None

        def __gt__(self, rhs) -> None:
            self.append_condition(rhs, ">")
            return None

        def __le__(self, rhs) -> None:
            self.append_condition(rhs, "<=")
            return None

        def __ge__(self, rhs) -> None:
            self.append_condition(rhs, ">=")
            return None

        def __ne__(self, rhs) -> None:
            self.append_condition(rhs, "!=")
            return None

        def is_in(self, rhs) -> None:
            self.append_condition(rhs, "in")
            return None

        def is_close(self, rhs, *, rtol: float = DEFAULT_RTOL,
                     atol: float = DEFAULT_ATOL) -> None:
            """Appends a condition that holds where np.isclose(value, rhs, rtol, atol)
            does, for a number or a list of numbers of rhs's shape.

            The defaults are numpy's. atol=1e-08 makes everything within 1e-08 of zero
            close to zero, so pass atol=0.0 to tell 0 and 1e-08 apart. Anything that is
            not a number (a bool, None, a string) never matches.
            """
            self._append(rhs, "isclose", (rtol, atol))
            return None

        @staticmethod
        def _is_close(lhs, value, rtol: float, atol: float) -> bool:
            a = np.asarray(lhs)
            b = np.asarray(value)
            if a.dtype.kind not in "iuf" or b.dtype.kind not in "iuf" or a.shape != b.shape:
                return False
            return bool(np.all(np.isclose(a, b, rtol=rtol, atol=atol)))

        @staticmethod
        def _holds(lhs, operator: str, value, prepared) -> bool:
            if operator == "==":
                return canonical_text(lhs) == prepared
            if operator == "!=":
                return canonical_text(lhs) != prepared
            if operator == "in":
                return canonical_text(lhs) in prepared
            if operator == "isclose":
                rtol, atol = prepared
                return Filter.FilterPath._is_close(lhs, value, rtol, atol)
            try:
                if operator == ">":
                    return bool(lhs > value)
                if operator == "<":
                    return bool(lhs < value)
                if operator == ">=":
                    return bool(lhs >= value)
                return bool(lhs <= value)
            except TypeError:
                return False

        def filter(self, lhs) -> bool:
            """True if lhs, a dict or a value, satisfies every condition below this node."""
            if self._has_assigned_condition():
                for operator, value, prepared in zip(self._operator, self._value, self._prepared):
                    if not self._holds(lhs, operator, value, prepared):
                        return False
                return True

            for key in self.keys():
                if not isinstance(lhs, dict):
                    return False
                child = self[key]
                nokey_op = child._get_nokey_operator()
                if nokey_op is not None:
                    key_exists = key in lhs
                    if nokey_op == "==" and key_exists:
                        return False
                    if nokey_op == "!=" and not key_exists:
                        return False
                else:
                    if key not in lhs:
                        return False
                    if not child.filter(lhs[key]):
                        return False
            return True

        def _is_leaf(self) -> bool:
            return len(self.keys()) == 0

        def _has_assigned_condition(self) -> bool:
            return len(self._value) > 0

        def _get_nokey_operator(self) -> str | None:
            """The operator ('==' or '!=') of this node's NoKey condition, or None."""
            for i, v in enumerate(self._value):
                if v is Filter.NoKey or isinstance(v, Filter.NoKey):
                    return self._operator[i]
            return None

        def _traverse_one_step(self, key) -> tuple[Any, Any]:
            if not isinstance(key, (tuple, list)):
                key = (key,)
            current_key = key[0]
            if current_key not in self.keys():
                if self._has_assigned_condition():
                    raise ValueError("Cannot convert node with condition to a branching node.")
                dict.__setitem__(self, current_key, Filter.FilterPath())
            entry = dict.__getitem__(self, current_key)
            return entry, tuple(key[1:])

        def __getitem__(self, key: Any) -> Any:
            """The child node for key, a single key or a path of keys, created if need be."""
            entry, rest = self._traverse_one_step(key)
            if len(rest) > 0:
                return entry[rest]
            return entry

        def __delitem__(self, key):
            if not isinstance(key, (tuple, list)):
                key = (key,)
            if len(key) == 0:
                raise Exception("Cannot use zero-length keys here.")
            if len(key) == 1:
                dict.__delitem__(self, key[0])
                return
            entry, rest = self._traverse_one_step(key)
            del entry[rest]

        def __repr__(self) -> str:
            if self._has_assigned_condition():
                parts = []
                for operator, v in zip(self._operator, self._value):
                    if v is Filter.NoKey:
                        v_str = str(Filter.NoKey())
                    else:
                        v_str = repr(v)
                    parts.append(f"{operator} {v_str}")
                return "(" + ", ".join(parts) + ")"
            return super().__repr__()

    def __init__(self):
        self._any = self.FilterPath()
        self._props = self.FilterPath()
        self._params = self.FilterPath()
        self._meta = self.FilterPath()
        # Presence conditions on series and arrays. Their children carry NoKey
        # conditions, see _require.
        self._series = self.FilterPath()
        self._arrays = self.FilterPath()
        # Conditions on the length of iteration; a run without one never matches.
        self._num_rounds = self.FilterPath()

    @property
    def num_rounds(self) -> Filter.FilterPath:
        """The condition node for a run's num_rounds, the length of its iteration."""
        return self._num_rounds

    @property
    def props(self) -> Filter.FilterPath:
        return self._props

    @property
    def params(self) -> Filter.FilterPath:
        return self._params

    @property
    def meta(self) -> Filter.FilterPath:
        return self._meta

    properties = props
    parameters = params
    metadata = meta

    def __repr__(self) -> str:
        shown = []
        for name in ("any", "props", "params", "meta", "series", "arrays"):
            structure = getattr(self, f"_{name}")
            if len(structure) > 0:
                shown.append(f"{name}={structure!r}")
        if self._num_rounds._has_assigned_condition():
            shown.append(f"num_rounds={self._num_rounds!r}")
        return f"Filter({', '.join(shown)})"

    def __getitem__(self, key: Any) -> Filter.FilterPath:
        """The condition node for a name in props, params or meta (or a path into it)."""
        return self._any[key]

    def __delitem__(self, key):
        del self._any[key]

    def __call__(self, *args, **kwargs):
        return self.filter(*args, **kwargs)

    def _require(self, structure: Filter.FilterPath, names: tuple, present: bool) -> Filter:
        operator = "!="
        if not present:
            operator = "=="
        for name in names:
            if not isinstance(name, str) or not name:
                raise TypeError(f"Names must be non-empty strings, got {name!r}")
            node = structure[name]
            assigned = node._get_nokey_operator()
            if assigned == operator:
                continue
            if assigned is not None:
                state = "absent"
                if assigned == "!=":
                    state = "present"
                raise ValueError(f"\"{name}\" is already required to be {state}.")
            node.append_condition(Filter.NoKey, operator)
        return self

    def has_series(self, *names: str, present: bool = True) -> Filter:
        """Require that the named series exist (or, with present=False, that they do not).

        Only presence is tested, never contents, so no array is read. Returns self.
        """
        return self._require(self._series, names, present)

    def has_array(self, *names: str, present: bool = True) -> Filter:
        """Require that the named arrays exist (or, with present=False, that they do not).

        Only presence is tested, never contents, so no array is read. Returns self.
        """
        return self._require(self._arrays, names, present)

    def _match(self, run: ExperimentData) -> bool:
        parts = run._run
        if len(self._any) > 0:
            for name in self._any:
                part = run.part_of(name)
                if part in ("iteration", "series", "arrays"):
                    raise TypeError(f"{name!r} is in {part} of a run, and a condition on "
                                    f"an array would compare element by element; use "
                                    f"has_series or has_array to test presence")
            # Names are unique per run, so the three parts flatten without a clash.
            names = {**parts["props"], **parts["params"], **parts["meta"]}
            if not self._any.filter(names):
                return False
        for part in ("props", "params", "meta"):
            structure = getattr(self, f"_{part}")
            if len(structure) > 0 and not structure.filter(parts[part]):
                return False
        for part in ("series", "arrays"):
            structure = getattr(self, f"_{part}")
            if len(structure) > 0 and not structure.filter(dict.fromkeys(parts[part])):
                return False
        if self._num_rounds._has_assigned_condition() and \
                not self._num_rounds.filter(run.num_rounds):
            return False
        return True

    def filter(self, data: Sequence[ExperimentData], *, inverse=False) -> list[ExperimentData]:
        """The runs that satisfy every condition, or with inverse=True, the others."""
        return [run for run in data if self._match(run) == (not inverse)]

    @classmethod
    def quick_filter_on_value(cls, path, rhs, data: Sequence[ExperimentData], operator="==", *,
                              inverse=False) -> list[ExperimentData]:
        """Filter data on one condition on a name in props, params or meta."""
        f = cls()
        f[path].append_condition(rhs, operator)
        return f.filter(data, inverse=inverse)

    @classmethod
    def quick_filter_on_series(cls, names, data: Sequence[ExperimentData], *,
                               present: bool = True, inverse: bool = False) -> list[ExperimentData]:
        """Filter data on the presence of one or more series."""
        if isinstance(names, str):
            names = (names,)
        return cls().has_series(*names, present=present).filter(data, inverse=inverse)

    @classmethod
    def quick_filter_on_array(cls, names, data: Sequence[ExperimentData], *,
                              present: bool = True, inverse: bool = False) -> list[ExperimentData]:
        """Filter data on the presence of one or more arrays."""
        if isinstance(names, str):
            names = (names,)
        return cls().has_array(*names, present=present).filter(data, inverse=inverse)
