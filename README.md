# satsuma

Store, find and merge the results of experiment runs.

A run is one JSON file plus one `.npy` file per array. The JSON holds what the run
is (`props`), the configuration that produced it (`params`), what you want to record
about it (`meta`), and an entry per array. The arrays are read lazily, so a folder
of thousands of runs can be searched by reading only the JSON. The file format is
versioned and specified in [src/satsuma/FORMAT.md](src/satsuma/FORMAT.md).

## Install

```
pip install git+https://github.com/Ostpopcorn/satsuma.git
```

or, with uv, `uv add git+https://github.com/Ostpopcorn/satsuma.git`. The only
dependency is numpy.

## A run

```python
import numpy as np
from satsuma import ExperimentData, FileSystemDatabase, Filter

run = ExperimentData({"lr": 0.01, "layers": 3}, meta={"host": "box1"}, seed=7)
run.iteration = np.arange(100)
run.series.set("loss", np.linspace(1.0, 0.1, 100))
run.arrays.set("final_weights", np.zeros((3, 4)), axes=["layer", None])

run["lr"]           # 0.01, from params
run["seed"]         # 7, from props
run["loss"]         # the series, read from disk when first used
run.params, run.meta, run.props, run.series, run.arrays
```

Every name in a run is unique across its parts, so `run["name"]` always means one
value.

## A folder of runs

```python
from pathlib import Path

Path("results").mkdir(exist_ok=True)
db = FileSystemDatabase("results")
db.put(run)
runs = db.get_all_in_folder()

f = Filter()
f["lr"] < 0.1
f.num_rounds > 50
selected = f(runs)

merged = ExperimentData.merge(selected, methods=["mean", "std"])
```

`merge` groups the runs that can be merged (equal params and equal array layout)
and reduces each group over its runs, so runs that differ only in their seed become
one run with a mean and a standard deviation per series.

## Sharing work between sessions

`RunStore` keys each run by its params and seed. Several processes, on one machine
or on several sharing a folder, can then split a sweep between them: each claims a
run before computing it, skips the runs others have claimed, and collects those
results when they are done.

```python
from satsuma import RunStore

store = RunStore("results")
params = {"lr": 0.01, "layers": 3}
run = store.find(params, seed=7)
if run is None and store.claim(params, seed=7):
    run = RunStore.new_experiment_data(params, seed=7)
    ...  # compute and fill in the run
    store.put(run)
```

## Tests

```
uv run pytest
```
