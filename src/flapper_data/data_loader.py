import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.spatial.transform import Rotation as R

_FLIGHTS_YAML = Path(__file__).resolve().parents[2] / "flights.yaml"

# Prefixes of the wing rigid bodies in the raw mocap columns, see read_mocap_markers
_WING_PREFIX = {
    "FlapperLeftWing": "fblw",
    "FlapperRightWing": "fbrw",
}

# Labeled markers on the two dihedral arms; the marker set is called 'dihedral' or
# 'dihedrals' depending on the take
_DIHEDRAL_MARKERS = {f"{name}:{side}": side for name in ("dihedral", "dihedrals") for side in ("left", "right")}

# Flapping motors: m2 drives the left wings, m4 the right ones. The Bluejay firmware logs
# their speed as motor.m2_rpm / motor.m4_rpm, see rpm_to_freq
GEAR_RATIO = 2000 / 121  # motor revolutions per wing stroke
RPM_DROPOUT = 65535  # logged by the firmware when no RPM reading is available

# Seconds after takeoff when the drone hovers, for flights.yaml files that don't set it
DIHEDRAL_HOVER = (3.0, 6.0)


@dataclass
class Config:
    dataset: str
    flight: str
    onboard_path: str
    mocap_path: str
    processed_path: str
    rigid_body: str
    mocap_cutoff_hz: float
    clock_scale: float | None = None  # mocap time = clock_scale * onboard time + time_offset
    time_offset: float | None = None
    dihedral_hover: tuple[float, float] = DIHEDRAL_HOVER  # s after takeoff, zero of the dihedral angles


def _read_yaml(yaml_path: Path) -> dict:
    with open(yaml_path) as f:
        return yaml.safe_load(f)


def _datasets(data: dict) -> dict:
    """The datasets of flights.yaml, with flights: {} when a dataset lists none."""
    return {name: {**block, "flights": block.get("flights") or {}} for name, block in (data.get("datasets") or {}).items()}


def _folder(yaml_path: Path, dataset: str, block: dict) -> Path:
    """Folder of a dataset; a relative one is taken from the directory of flights.yaml."""
    if "folder" not in block:
        raise KeyError(f"Dataset '{dataset}' in {yaml_path} has no folder")
    return (yaml_path.parent / Path(block["folder"]).expanduser()).resolve()


def flights(yaml_path: Path = _FLIGHTS_YAML, archived: bool = True) -> list[str]:
    """The flights in flights.yaml, as dataset/flight; without the archived datasets if archived is False."""
    return [
        f"{name}/{flight}"
        for name, block in _datasets(_read_yaml(yaml_path)).items()
        if archived or not block.get("archived", False)
        for flight in block["flights"]
    ]


def _match(name: str, all_flights: list[str], datasets: dict) -> list[str]:
    """The flights a command-line name stands for: a dataset, dataset/flight, or a flight name."""
    if "/" in name:
        return [name] if name in all_flights else []
    matches = [f for f in all_flights if f.split("/", 1)[1] == name]
    if name in datasets:
        if matches:
            raise ValueError(f"'{name}' is both a dataset and the flight {', '.join(matches)}: use dataset/flight")
        return [f for f in all_flights if f.split("/", 1)[0] == name]
    if len(matches) > 1:
        raise ValueError(f"Flight '{name}' is in several datasets: use one of {', '.join(matches)}")
    return matches


def resolve(names: list[str], yaml_path: Path = _FLIGHTS_YAML) -> list[str]:
    """
    Expand command-line names to dataset/flight, in order and without repeats.

    A name is a dataset (all its flights), dataset/flight, or a flight name that is
    unique across the datasets. No names means all the flights of the datasets that are
    not archived; archived ones are only used when named.
    """
    if not names:
        return flights(yaml_path, archived=False)
    all_flights = flights(yaml_path)
    datasets = _datasets(_read_yaml(yaml_path))
    resolved = []
    for name in names:
        matches = _match(name, all_flights, datasets)
        if not matches:
            raise KeyError(f"'{name}' is not a dataset or flight in {yaml_path}")
        resolved += [f for f in matches if f not in resolved]
    return resolved


def load(flight: str, yaml_path: Path = _FLIGHTS_YAML) -> Config:
    """Build the Config of a flight (dataset/flight, or a unique flight name) from flights.yaml."""
    data = _read_yaml(yaml_path)
    datasets = _datasets(data)
    matches = _match(flight, flights(yaml_path), {})
    if not matches:
        raise KeyError(f"Flight '{flight}' is not listed in {yaml_path}")
    dataset, flight = matches[0].split("/", 1)
    block = datasets[dataset]
    dataset_settings = {k: v for k, v in block.items() if k not in ("folder", "flights", "archived")}
    settings = {**(data.get("defaults") or {}), **dataset_settings, **(block["flights"][flight] or {})}
    missing = [field for field in ("onboard", "mocap") if field not in settings]
    if missing:
        raise KeyError(f"Flight '{dataset}/{flight}' in {yaml_path} has no {' and no '.join(missing)} file")
    folder = _folder(yaml_path, dataset, block)
    return Config(
        dataset=dataset,
        flight=flight,
        onboard_path=str(folder / "onboard" / f"{settings['onboard']}.csv"),
        mocap_path=str(folder / "mocap" / f"{settings['mocap']}.csv"),
        processed_path=str(folder / "processed" / f"{flight}.csv"),
        rigid_body=settings["rigid_body"],
        mocap_cutoff_hz=float(settings["mocap_cutoff_hz"]),
        clock_scale=settings.get("clock_scale"),
        time_offset=settings.get("time_offset"),
        dihedral_hover=tuple(float(s) for s in settings.get("dihedral_hover", DIHEDRAL_HOVER)),
    )


def _read_mocap_header(path: str) -> tuple[list, dict]:
    """Return the 7 header rows of a Motive CSV export and its metadata (the first row)."""
    with open(path) as f:
        reader = csv.reader(f)
        rows = [next(reader) for _ in range(7)]

    metadata = dict(zip(rows[0][::2], rows[0][1::2]))
    if metadata["Format Version"] != "1.23":
        print(f"Warning: {path} has format version {metadata['Format Version']}, only 1.23 is tested")
    return rows, metadata


def _quaternion(data: pd.DataFrame, prefix: str, rotation_type: str) -> pd.DataFrame:
    """Make sure the rotation columns <prefix>x/y/z/w hold a quaternion.

    Motive exports the rotation either as a quaternion or as Euler angles in degrees
    (intrinsic, in the order of 'Rotation Type', e.g. ZYX); the latter are converted.
    Untracked frames stay NaN.
    """
    if rotation_type == "Quaternion":
        return data
    angles = data[[f"{prefix}{axis.lower()}" for axis in rotation_type]].to_numpy()
    tracked = ~np.isnan(angles).any(axis=1)
    quat = np.full((len(data), 4), np.nan)
    quat[tracked] = R.from_euler(rotation_type, angles[tracked], degrees=True).as_quat()
    data[[f"{prefix}{axis}" for axis in "xyzw"]] = quat
    return data


def read_mocap_markers(path: str, rigid_body: str) -> tuple[pd.DataFrame, float]:
    """Read the raw rigid bodies and their markers from a Motive CSV export.

    The drone rigid body gets the prefix 'fb'; the wing rigid bodies of older
    recordings get 'fblw' and 'fbrw'. Other rigid bodies and unlabeled markers
    are ignored. Columns are named e.g. fbx (position), fbqx (quaternion) and
    fb1x (marker 1, where the solved rigid body places it) and fbm1x (marker 1 as
    measured), in the Motive frame. The dihedral markers, when the take has
    them, are named dlx/dly/dlz (left) and drx/dry/drz (right). Returns them with
    the time column, and the capture frame rate.
    """
    rows, metadata = _read_mocap_header(path)
    prefixes = {rigid_body: "fb", **_WING_PREFIX}

    # Rows 2, 3, 5 and 6 hold the type, name, measure (Rotation/Position) and axis of each column
    cols = {1: "time"}
    for i, (typ, name, measure, axis) in enumerate(zip(rows[2], rows[3], rows[5], rows[6])):
        if typ == "Marker" and name in _DIHEDRAL_MARKERS:
            cols[i] = f"d{_DIHEDRAL_MARKERS[name][0]}{axis.lower()}"  # e.g. dlx
            continue
        body = name.split(":")[0]
        if body not in prefixes:
            continue
        prefix = prefixes[body]
        ax = axis.lower()

        if typ == "Marker" and (number := re.search(r":Marker(\d+)$", name)):
            cols[i] = f"{prefix}m{number[1]}{ax}"  # e.g. fbm1x
        elif typ == "Rigid Body":
            cols[i] = f"{prefix}q{ax}" if measure == "Rotation" else f"{prefix}{ax}"  # e.g. fbqx, fbx
        elif typ == "Rigid Body Marker":
            marker_num = int(re.search(r"(\d+)$", name).group(1))
            cols[i] = f"{prefix}{marker_num}{ax}"  # e.g. fb1x

    data = pd.read_csv(path, skiprows=7, header=None, usecols=list(cols)).rename(columns=cols)
    for prefix in set(prefixes.values()):
        if f"{prefix}qx" in data:
            data = _quaternion(data, f"{prefix}q", metadata["Rotation Type"])
    return data, float(metadata["Capture Frame Rate"])


def read_mocap(path: str, rigid_body: str) -> tuple[pd.DataFrame, float]:
    """Read the pose of one rigid body from a Motive CSV export.

    Returns a DataFrame with the columns time, qx, qy, qz, qw, x, y, z in the
    Motive frame (Y up), and the capture frame rate. Frames where the rigid body
    was not tracked are NaN.

    When the take has the dihedral markers, their positions are appended as
    dihedral_left.x/y/z and dihedral_right.x/y/z, in the Motive frame as well.
    """
    rows, metadata = _read_mocap_header(path)

    # Rows 2, 3, 5 and 6 hold the type, name, measure (Rotation/Position) and axis of each column
    cols = {}
    for i, (typ, name, measure, axis) in enumerate(zip(rows[2], rows[3], rows[5], rows[6])):
        if typ == "Rigid Body" and name == rigid_body and measure in ("Rotation", "Position"):
            prefix = "q" if measure == "Rotation" else ""
            cols[i] = f"{prefix}{axis.lower()}"
        elif typ == "Marker" and name in _DIHEDRAL_MARKERS:
            cols[i] = f"dihedral_{_DIHEDRAL_MARKERS[name]}.{axis.lower()}"
    if "x" not in cols.values():
        raise ValueError(f"Rigid body '{rigid_body}' not found in {path}")

    data = pd.read_csv(path, skiprows=7, header=None, usecols=[1, *cols])
    data = _quaternion(data.rename(columns={1: "time", **cols}), "q", metadata["Rotation Type"])
    markers = [c for c in data.columns if c.startswith("dihedral_")]
    return data[["time", "qx", "qy", "qz", "qw", "x", "y", "z", *markers]], float(metadata["Capture Frame Rate"])


def rpm_to_freq(rpm) -> np.ndarray:
    """Flapping motor speed in RPM (before the gearbox) -> wing stroke frequency in Hz.

    RPM_DROPOUT and NaN samples are linearly interpolated from the neighbouring valid
    readings (nearest valid reading at the edges); all NaN if there is none.
    """
    rpm = np.asarray(rpm, dtype=float)
    valid = np.isfinite(rpm) & (rpm != RPM_DROPOUT)
    if not valid.any():
        return np.full(len(rpm), np.nan)
    idx = np.arange(len(rpm))
    return np.interp(idx, idx[valid], rpm[valid]) / 60.0 / GEAR_RATIO


if __name__ == "__main__":
    for name, block in _datasets(_read_yaml(_FLIGHTS_YAML)).items():
        print(f"{name}{' [archived]' if block.get('archived') else ''} ({_folder(_FLIGHTS_YAML, name, block)}):", *block["flights"])
