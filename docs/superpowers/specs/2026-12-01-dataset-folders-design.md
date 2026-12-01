# Dataset folders in flights.yaml

## Intent

The raw and processed data currently live in this repo under the hardcoded paths
`data/onboard`, `data/mocap` and `data/processed`. Instead, `flights.yaml` names a
dataset folder per campaign, so `../datasets/Bluejay/` can hold several campaigns
(`inplane`, `thrust_estimation`, ...), each self-contained:

```
<dataset folder>/
├── onboard/<log>.csv
├── mocap/<take>.csv
└── processed/<flight>.csv     # written by process_data
```

## Approaches

- **A. Group flights by dataset (picked).** Each campaign is a block with its folder
  and its flights. Clean, and a whole campaign can be processed at once.
- B. A `folder:` setting in `defaults`, overridable per flight. Least code, but every
  flight outside the default campaign repeats its folder.

## Design

```yaml
defaults:
  rigid_body: FlapperRL
  mocap_cutoff_hz: 30

datasets:
  inplane:
    folder: ../datasets/Bluejay/inplane
    flights:
      lateral_slow01: {onboard: lateral_slow01, mocap: lateral_slow01}
      ...
```

- A relative `folder` resolves against the directory of `flights.yaml`, not the
  current directory; absolute paths and `~` also work. The scripts can then run from
  anywhere.
- Settings merge as global `defaults` < dataset block < flight, so a dataset can set
  e.g. its own `rigid_body` (my call: same merge as today, one more level, cheap).
- `Config` gains a `dataset` field; `onboard_path`, `mocap_path` and `processed_path`
  point into the dataset folder.
- CLI (`process_data.py`, `rerun_visuals.py`): an argument is a dataset name (all its
  flights), `dataset/flight`, or a bare flight name when it is unique across datasets;
  an ambiguous bare name is an error listing the matches. `process_data.py` with no
  argument processes everything. `data_loader.py` lists the flights grouped by dataset.
- Pairing: every flight names both files, `{onboard: ..., mocap: ...}`, and a flight
  missing either is an error. (A first version defaulted both to the flight name;
  dropped because the entries then read differently per dataset and a forgotten
  field silently picked `<flight>.csv`.) Several flights can point at the same take.
- Onboard columns: the onboard log is carried through as is, so campaigns can log
  different variables. The pipeline needs only `timestamp`, `gyro.x/y/z` and
  `controller.cmd_thrust`; `process` checks for them up front and names the missing
  ones in its error, instead of failing with a bare `KeyError` later.
- `flights.yaml` gets the current `inplane` flights under `datasets.inplane`.
- README: usage examples and the data layout section updated.

## Non-goals

- Filling in the `thrust_estimation` pairings (its mocap takes, `hover_m*`, don't share
  names with its onboard logs, `thrust*`) or `BLHeli_thrust_estimation` (no mocap).
  They can be added to the yaml later.
- Deleting the repo's `data/` folder: it is identical to `Bluejay/inplane` and becomes
  unused, but removing it is left to the user.
- Changing the processing itself or the output columns.
