# Dataset Folders Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `flights.yaml` groups flights by dataset folder; each flight reads `<folder>/onboard`, `<folder>/mocap` and writes `<folder>/processed`.

**Architecture:** `data_loader` owns the yaml schema, path resolution and CLI-name resolution; `process_data` and `rerun_visuals` only consume `Config` and `resolve`. The processing itself is unchanged.

**Tech Stack:** Python 3.12, pandas, PyYAML, pytest (new dev dependency), uv.

**Spec:** `docs/superpowers/specs/2026-12-01-dataset-folders-design.md`

## Global Constraints

- yaml schema: top-level `defaults` and `datasets`; each dataset has `folder`, `flights`, and optionally any setting key.
- A relative `folder` resolves against the directory of `flights.yaml`; `~` is expanded; absolute paths are kept.
- Settings merge: global `defaults` < dataset block (minus `folder`/`flights`) < flight entry.
- `onboard` and `mocap` default to the flight name; a flight entry may be `{}` or empty (`None`).
- Qualified flight names are `dataset/flight`.
- Required onboard columns: `timestamp`, `gyro.x`, `gyro.y`, `gyro.z`, `controller.cmd_thrust`.
- Do not commit: the working tree already holds the user's uncommitted edits to the same files.
- Do not delete or modify the repo's `data/` folder.

## Review Focus

1. Same flight name in two datasets (`thrust00` exists in two Bluejay campaigns): a bare name must error listing `dataset/flight` matches, never silently pick one. → Task 1 `test_bare_name_ambiguous`.
2. A CLI list naming a dataset and one of its flights (`inplane inplane/circle_01`): each flight processed once, order kept. → Task 1 `test_resolve_dedupes`.
3. Flight entry left empty in yaml (`circle_01:` → `None`): defaults to the flight name, no crash. → Task 1 `test_files_default_to_flight_name`.
4. Running from a directory other than the repo root: paths still land in the dataset folder. → Task 1 `test_relative_folder_resolves_against_yaml`.
5. Onboard log missing a required column: clear error naming it, raised before the mocap is read. → Task 2 `test_missing_onboard_columns`.

---

### Task 1: Dataset-grouped yaml in data_loader

**Files:**
- Modify: `src/flapper_data/data_loader.py` (Config, `_read_yaml`, `flights`, `load`, `__main__`; add `resolve`)
- Modify: `flights.yaml` (new schema, `inplane` dataset at `../datasets/Bluejay/inplane`)
- Modify: `pyproject.toml`, `uv.lock` (via `uv add --dev pytest`)
- Create: `tests/test_data_loader.py`

**Interfaces:**
- Produces:
  - `Config` gains `dataset: str` as its first field; `onboard_path`, `mocap_path`, `processed_path` stay `str`, now absolute.
  - `flights(yaml_path: Path = _FLIGHTS_YAML) -> list[str]` — all qualified names, yaml order.
  - `resolve(names: list[str], yaml_path: Path = _FLIGHTS_YAML) -> list[str]` — each name is a dataset (all its flights), `dataset/flight`, or a bare flight name unique across datasets; `[]` → all flights; result deduplicated in order. Unknown name → `KeyError`; bare name matching several flights, or a dataset and a flight → `ValueError` listing the matches.
  - `load(flight: str, yaml_path: Path = _FLIGHTS_YAML) -> Config` — accepts a qualified or unique bare name (same errors as `resolve`).

- [ ] **Step 1:** `uv add --dev pytest`.
- [ ] **Step 2: Write the failing tests** in `tests/test_data_loader.py`, each writing its yaml under pytest's `tmp_path`:
  - `test_relative_folder_resolves_against_yaml`: yaml at `tmp_path/"cfg"/"flights.yaml"`, `folder: ../ds`, flight `f1: {}` → `load("ds1/f1", y).onboard_path == str(tmp_path/"ds"/"onboard"/"f1.csv")`, `mocap_path` likewise under `mocap/`, `processed_path == str(tmp_path/"ds"/"processed"/"f1.csv")`, `dataset == "ds1"`, `flight == "f1"`.
  - `test_absolute_folder`: `folder: <tmp_path/"abs">` → paths under it.
  - `test_files_default_to_flight_name`: entries `f1:` (None) and `f2: {mocap: take2}` → f1 uses `f1.csv` for both; f2 uses `onboard/f2.csv`, `mocap/take2.csv`.
  - `test_settings_merge`: defaults `rigid_body: A, mocap_cutoff_hz: 30`; dataset `rigid_body: B`; flight `mocap_cutoff_hz: 20` → `rigid_body == "B"`, `mocap_cutoff_hz == 20.0`; another flight in the same dataset gets `30.0`.
  - `test_resolve`: datasets `a: {f1, f2}`, `b: {g1}` → `resolve([]) == ["a/f1", "a/f2", "b/g1"]`, `resolve(["a"]) == ["a/f1", "a/f2"]`, `resolve(["g1"]) == ["b/g1"]`, `resolve(["b/g1"]) == ["b/g1"]`; `resolve(["nope"])` raises `KeyError`.
  - `test_resolve_dedupes`: `resolve(["a", "a/f1"]) == ["a/f1", "a/f2"]`.
  - `test_bare_name_ambiguous`: `f1` in both `a` and `b` → `resolve(["f1"])` and `load("f1")` raise `ValueError` whose message contains `a/f1` and `b/f1`.
- [ ] **Step 3:** `uv run pytest tests/test_data_loader.py -v` → FAIL (old `load` signature / no `resolve`).
- [ ] **Step 4: Implement** the Interfaces above in `data_loader.py`; `_read_yaml(yaml_path)` takes the path. `__main__` prints one line per dataset: `<dataset> (<resolved folder>): <flight> <flight> ...`.
- [ ] **Step 5:** `uv run pytest tests/test_data_loader.py -v` → all PASS.
- [ ] **Step 6: Rewrite `flights.yaml`** to the new schema: header comment describes `datasets`/`folder`/defaulting; `inplane` holds the 15 current flights, written `{}` except `longitudinal_{slow01,medium01,fast01,fast02}: {mocap: <name>_dihedral}` and `climb_slow03: {onboard: climb_slow03_CORRUPTED}`; keep the dihedral and `trial_nomocap01` comments.
- [ ] **Step 7:** `uv run src/flapper_data/data_loader.py` → prints `inplane (/home/.../datasets/Bluejay/inplane): ` and the 15 flights.

### Task 2: CLIs, onboard column check, README

**Files:**
- Modify: `src/flapper_data/process_data.py` (`process`, `__main__`; add `REQUIRED_ONBOARD`)
- Modify: `src/flapper_data/rerun_visuals.py` (`__main__` help text)
- Modify: `README.md` (usage, data layout, files table)
- Create: `tests/test_process_data.py`

**Interfaces:**
- Consumes: `data_loader.resolve`, `data_loader.load`, `Config` from Task 1.
- Produces: `REQUIRED_ONBOARD = ["timestamp", "gyro.x", "gyro.y", "gyro.z", "controller.cmd_thrust"]` in `process_data`.

- [ ] **Step 1: Write the failing test** `test_missing_onboard_columns` in `tests/test_process_data.py`: onboard csv in `tmp_path` with only `timestamp,gyro.x,gyro.y,gyro.z`; `Config` with that `onboard_path` and a non-existent `mocap_path` → `process(cfg)` raises `ValueError` whose message contains `controller.cmd_thrust` and the onboard path (proves the check runs before the mocap is read).
- [ ] **Step 2:** `uv run pytest tests/test_process_data.py -v` → FAIL (`FileNotFoundError` on the mocap).
- [ ] **Step 3: Implement** the check in `process` right after `pd.read_csv(cfg.onboard_path)`. `__main__`: `for flight in data_loader.resolve(args.flights)`, help text `"Datasets, dataset/flight or flight names from flights.yaml (default: all)"`. `rerun_visuals` help: `"Flight from flights.yaml: dataset/flight, or the flight name if unique"`.
- [ ] **Step 4:** `uv run pytest -v` → all PASS.
- [ ] **Step 5: README:** usage examples use `inplane/lateral_slow01` / `inplane`; the util examples point at `../datasets/Bluejay/inplane/onboard[/bin]`; replace "Run everything from the repository root" with: dataset folders resolve from `flights.yaml`, util paths from the current directory; the data layout section shows `<dataset folder>/{onboard,mocap,processed}` and the `flights.yaml` dataset block; files table row for `flights.yaml` mentions datasets.
- [ ] **Step 6: End-to-end:** from `/tmp`-free scratch dir (not the repo root), `uv run --project <repo> <repo>/src/flapper_data/process_data.py inplane/lateral_slow01` → writes `../datasets/Bluejay/inplane/processed/lateral_slow01.csv`; correlation line printed; compare with `data/processed/lateral_slow01.csv` (`cmp`) and report whether identical.
