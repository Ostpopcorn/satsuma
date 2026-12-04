import copy
import pickle

import numpy as np
import pytest

from satsuma import MergedSeries


def test_behaves_like_the_namedtuple_merge_used_to_return():
    s = MergedSeries.make({"mean": np.arange(3.0), "std": np.ones(3)})
    assert isinstance(s, tuple) and isinstance(s, MergedSeries)
    assert s._fields == ("mean", "std")
    assert np.array_equal(s.mean, np.arange(3.0))
    mean, std = s
    assert np.array_equal(std, np.ones(3))
    assert list(s._asdict()) == ["mean", "std"]
    assert s.shape == (3,)


def test_len_is_the_number_of_rounds_not_of_methods():
    s = MergedSeries.make({"mean": np.zeros((5, 2)), "std": np.zeros((5, 2)), "max": np.zeros((5, 2))})
    assert len(s) == 5
    assert len(s._fields) == 3
    assert len(tuple(s)) == 3
    assert np.asarray(s).shape == (3, 5, 2)


def test_a_0d_merged_series_has_no_length_but_iterates():
    s = MergedSeries.make({"mean": np.float64(1.0), "std": np.float64(0.5)})
    assert s.shape == ()
    with pytest.raises(TypeError):
        len(s)
    assert [float(a) for a in s] == [1.0, 0.5]
    assert len(list(s)) == 2


def test_replace_still_works_despite_len():
    s = MergedSeries.make({"mean": np.arange(3.0), "std": np.ones(3)})
    replaced = s._replace(mean=np.zeros(3))
    assert type(replaced) is type(s)
    assert np.array_equal(replaced.mean, np.zeros(3))
    assert np.array_equal(replaced.std, np.ones(3))


def test_slice_slices_every_method_along_time():
    s = MergedSeries.make({"mean": np.arange(10.0), "std": np.arange(10.0) * 2})
    sliced = s.slice(slice(2, 8, 2))
    assert sliced._fields == ("mean", "std")
    assert np.array_equal(sliced.mean, [2.0, 4.0, 6.0])
    assert np.array_equal(sliced.std, [4.0, 8.0, 12.0])
    assert len(sliced) == 3


def test_one_class_per_field_combination():
    a = MergedSeries.make({"mean": np.zeros(2), "std": np.zeros(2)})
    b = MergedSeries.make({"mean": np.ones(2), "std": np.ones(2)})
    c = MergedSeries.make({"std": np.ones(2), "mean": np.ones(2)})
    assert type(a) is type(b)
    assert type(a) is not type(c)


def test_rejects_unknown_methods_and_mixed_shapes():
    with pytest.raises(ValueError, match="Unknown merge method"):
        MergedSeries.make({"median": np.zeros(2)})
    with pytest.raises(ValueError, match="one shape"):
        MergedSeries.make({"mean": np.zeros(2), "std": np.zeros(3)})
    with pytest.raises(ValueError, match="at least one"):
        MergedSeries.make({})


def test_pickles_and_deep_copies():
    s = MergedSeries.make({"mean": np.arange(3.0), "std": np.ones(3)})
    for copied in (pickle.loads(pickle.dumps(s)), copy.deepcopy(s)):
        assert type(copied) is type(s)
        assert copied.equals(s)


def test_equals_compares_fields_and_values():
    s = MergedSeries.make({"mean": np.arange(3.0), "std": np.ones(3)})
    assert s.equals(MergedSeries.make({"mean": np.arange(3.0), "std": np.ones(3)}))
    assert not s.equals(MergedSeries.make({"mean": np.arange(3.0), "std": np.zeros(3)}))
    assert not s.equals(MergedSeries.make({"mean": np.arange(3.0)}))
    assert not s.equals(np.arange(3.0))
