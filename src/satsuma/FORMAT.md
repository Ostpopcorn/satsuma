# satsuma run file format, version 2

A stored run (one ExperimentData) is one JSON file plus one `.npy` file per array.
This document defines what a run holds, how it is laid out on disk, and how it is
written and read. It does not define the Python interface.

## 1. What a run holds

| Part         | Holds                                                     | Merging requires                     |
|--------------|-----------------------------------------------------------|--------------------------------------|
| `props`      | the run's id and seed, and what satsuma records: timestamp, elapsed_time, num_merged, merged_from | nothing |
| `params`     | the configuration that produced the run                   | equal, in full                       |
| `meta`       | what the caller records about the run: device, host, ...  | nothing                              |
| `iteration`  | optional 1-D array, the iteration axis                    | equal values                         |
| `series`     | arrays whose first axis is the iteration axis             | equal names, shapes, axes and attrs  |
| `arrays`     | arrays without an iteration axis                          | equal names, shapes, axes and attrs; coordinates with equal values |

A lookup matches a run on its `params`, in full, and its `seed`, which together
make the key of a RunStore (section 8). `meta` never takes part in matching, so
facts like the machine a run used do not tell two runs apart.

Rules:

- One namespace per run: the six field names of `props` (section 3, whether a
  run has them or not), the top-level keys of `params` and `meta`, the name
  `iteration`, and the names of the series and arrays. Each name is used at most
  once, so a name identifies one value in the run. Keys nested inside `params`
  and `meta` are free.
- `series` may be non-empty only when `iteration` is present, and every series has
  `shape[0] == len(iteration)`.
- Slicing or trimming a run along the iteration axis touches `iteration` and
  `series`, never `arrays`.
- The name of a series or array is a Python identifier that does not start with
  `_`.
- `params` and `meta` are JSON objects with string keys.

## 2. Values in params, meta and attrs

A value is stored in its canonical form: numpy scalars and arrays converted with
`.item()` / `.tolist()`, then a JSON round trip, `json.loads(json.dumps(value))`.
Values are canonicalised when they are set, so a run in memory equals the same run
read back from disk.

- Tuples become lists. Non-string keys become strings (`1` becomes `"1"`).
- Anything else that is not JSON serialisable is rejected, with an error naming
  the key path.
- NaN, inf and -inf are allowed. Python's json writes them as `NaN` and
  `Infinity`, which strict JSON parsers reject.
- Nothing else is normalised: `1` and `1.0` stay different, as do `true` and `1`.

Two values are equal when `json.dumps(v, sort_keys=True)` gives the same text for
both. RunStore hashes the same text for a key, so matching, merging and keys
agree. NaN equals NaN.

## 3. Layout on disk

A single run:

```json
{
  "format": 2,
  "props": {
    "id": "10529f68f6acce02",
    "seed": 0,
    "timestamp": "2026-09-07T16:41:20.426730",
    "elapsed_time": 5.581325,
    "num_merged": 1
  },
  "params": {"mode": "joint", "S": 4, "lr": 0.0001,
             "func": {"class": "FuncAverage", "K": 4}},
  "meta": {"device": "cpu"},
  "iteration": {"file": "10529f68f6acce02.iteration.npy", "dtype": "int64", "shape": [50]},
  "series": {
    "train_mse": {"file": "10529f68f6acce02.train_mse.npy", "dtype": "float64",
                  "shape": [50]}
  },
  "arrays": {
    "final_mse": {"file": "10529f68f6acce02.final_mse.npy", "dtype": "float64",
                  "shape": [], "attrs": {"description": "test MSE after training"}},
    "energy_per_sender": {"file": "10529f68f6acce02.energy_per_sender.npy",
                          "dtype": "float64", "shape": [4], "axes": ["sender"]}
  }
}
```

Root keys, all required:

- `format`: the integer 2.
- `props`:
  - `id`: a string, or null for a run never stored through a database.
  - `seed`: an integer, or null for a run without one. On a merged run, a list
    with one per original run (section 7).
  - `timestamp`: ISO 8601. When the run started, or for a merged run, when it was
    merged.
  - `elapsed_time`: seconds, a number >= 0.
  - `num_merged`: an integer >= 1, the number of original runs this run combines.
  - `merged_from`: present exactly on a merged run (section 7), so a run with
    `num_merged > 1` has it. A list of length `num_merged` with the ids of the
    original runs, null for one that had none.
- `params`, `meta`: objects (section 2).
- `iteration`: a plain entry (section 4), or null.
- `series`, `arrays`: objects mapping a name to an entry. They may be empty.

File names are relative to the folder of the JSON. A reader uses the names listed
and never derives them. A writer names them:

```
<stem>.json
<stem>.iteration.npy
<stem>.<name>.npy
<stem>.<name>.<method>.npy
```

The stem is the run's id. A run without an id, dumped to a folder, gets the
timestamp of the dump, `YYYY-MM-DD_HH-MM-SS-ffffff`. Names cannot contain a dot,
so a file name parses one way only.

Arrays are written with `np.save(..., allow_pickle=False)`. Object arrays are
rejected when written, because `np.load` refuses them by default.

## 4. Entries

An `.npy` file holds only dtype, shape and data. Everything else known about an
array lives in its entry. An entry is plain or merged:

```json
"energy_per_sender": {"file": "a1.energy_per_sender.npy", "dtype": "float64",
                      "shape": [4], "axes": ["sender"], "attrs": {"unit": "J"}}

"final_mse": {"methods": {"mean": {"file": "3f2a.final_mse.mean.npy", "dtype": "float64"},
                          "std":  {"file": "3f2a.final_mse.std.npy",  "dtype": "float64"}},
              "shape": []}
```

- `file` and `dtype` (plain), or `methods` (merged): one `{"file", "dtype"}` per
  method. The methods are `mean`, `min`, `max`, `var` and `std`, in the order they
  were computed.
- `dtype`: `str(array.dtype)`, for example `"float64"`, `"complex128"`, `"<U5"`.
- `shape`: a list of integers, `[]` for a 0-d array. Every file of a merged entry
  has this shape.
- `axes`: optional. One name per axis, each a Python identifier or null. A
  series' first axis is `"iteration"`, and its `axes`, when given, must start
  with it. The `axes` of `iteration`, when given, is `["iteration"]`.
- `attrs`: optional. A JSON object, canonicalised as in section 2. The keys
  `unit` (a string such as `"dB"`) and `description` (one sentence) are the
  convention. Any others are free.

`axes` and `attrs` are written only when set. A reader takes a missing `axes` as
all null and a missing `attrs` as `{}`.

Coordinates follow the netCDF convention. An axis named after a 1-D array in
`arrays` is labelled by that array's values, and that array's own `axes` is its
name:

```json
"snr_db":      {"file": "a1.snr_db.npy", "dtype": "float64", "shape": [6],
                "axes": ["snr_db"], "attrs": {"unit": "dB"}},
"alternating": {"file": "a1.alternating.npy", "dtype": "float64", "shape": [6],
                "axes": ["snr_db"]}
```

A writer rejects an axis named after an array that is not 1-D or does not have
that axis's length. The `iteration` axis is labelled by the `iteration` entry in
the same way.

## 5. Writing

1. Each `.npy` is written to a temporary name in the same folder, ending in
   `.tmp` and unique to the writer, then moved onto its final name with
   `os.replace`.
2. The JSON is written last, the same way.
3. When the run replaces an older one with the same stem, the files the old JSON
   lists and the new one does not are deleted after the new JSON is in place.

A run exists if and only if its JSON exists. A reader never sees a partly written
JSON, and every file a JSON lists exists when the JSON appears. A reader that read
a JSON before the run was replaced can still load arrays of the new version. The
shape and dtype check in section 6 catches this when either differs.

Readers ignore `.tmp` files. One left behind by a crashed writer is garbage and
may be deleted.

## 6. Reading

- `format` 2: this document. `format` missing: a file written by satsuma before
  version 2, which is not read. Anything else: an error naming the version found.
- Loading one file that cannot be read raises. Listing a folder skips such files,
  with one warning per file.
- Readers ignore keys they do not know, in the root and in entries.
- Reading only the metadata needs nothing but the JSON. Shapes and dtypes come
  from the entries, so no `.npy` is opened, not even `iteration`.
- A loaded array whose shape or dtype differs from its entry raises an error
  saying the file changed on disk after its JSON was read.
- A run that cannot be read is reported, never deleted by a reader. That covers a
  JSON that cannot be parsed, and an array file that is missing or has changed.
  RunStore reads such a run once more, since a run that another session is writing
  over looks damaged for a moment. If it still cannot be read, RunStore renames its
  JSON and its array files (`<stem>.*.npy`) by adding `.corrupt` to each name, so
  the run can be computed again and its files can still be inspected.

## 7. Merged runs

This section covers what a merged run looks like on disk, not how merging is
called.

- Runs merge when all of these hold:
  - their `params` are equal (section 2);
  - their `iteration` is null in both, or has equal values;
  - they have the same series and the same arrays, with equal `shape`, `axes` and
    `attrs`;
  - the arrays used as coordinates (section 4) have equal values.

  `dtype`, `props` and `meta` are not compared.
- `iteration` and the coordinate arrays are copied as plain entries. Every other
  series and array is reduced over the runs with the requested methods, with NaN
  treated as missing.
- In a run with `num_merged > 1`, a plain entry holds the mean over the runs. The
  copied `iteration` and coordinates fit this rule, since they are equal in every
  source. A merge that computes any method besides the mean stores merged
  entries.
- When merged runs are merged again, `mean` is weighted by `num_merged`, and `var`
  and `std` cannot be computed.
- `props`:
  - `id`: null until the run is stored.
  - `seed`: the sources' seeds, one per original run, concatenated in order, so
    runs that differ only in their seed merge into one.
  - `timestamp`: when the merge was made. The sources' timestamps are found
    through `merged_from`, for sources that were stored.
  - `elapsed_time` and `num_merged`: sums over the sources.
  - `merged_from`: the sources' original ids, concatenated in order.
- `meta`: every key maps to a list with one value per original run, in order. A
  run without the key contributes null. Merging merged runs concatenates these
  lists, so in a run with `merged_from`, every meta value is a list of length
  `num_merged`.

## 8. RunStore folders

- A run stored by RunStore has its key as both its id and its stem. The key is
  the first 16 hex characters of the sha256 of
  `json.dumps({"params": params, "seed": seed}, sort_keys=True)`, with
  canonical values (section 2). `meta` is not part of it.
- `<stem>.claim` marks a run being computed. It is a JSON with host, pid, started,
  seed and params, and its owner touches it every heartbeat.

## 9. Versioning

- A change that an older reader would misread raises the version number. So does
  adding a field to `props`, since it can clash with a name that a stored run
  already uses (section 1).
- Adding a root key, or a key in an entry, that older readers can ignore does not
  raise the version number.
- Writers write only the newest version. Readers read every version from 2 on.
