import argparse
import os
import re
import warnings

import numpy as np
import pandas as pd
from scipy import signal
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as R

from flapper_data import data_loader

OUTPUT_RATE = 200  # Hz
ONBOARD_RATE = 200  # Hz, nominal rate of the onboard log
MAX_GAP = 0.05  # s, mocap dropouts longer than this are NaN in the output
CHECK_CUTOFF = 5  # Hz, low-pass of the gyro and mocap rates compared to check the sync

# Frames whose pose is far from the median pose of the frames within JUMP_WINDOW are
# rigid-body mis-solves, e.g. an orientation flipped for a few frames, and are dropped
JUMP_WINDOW = 0.25  # s
JUMP_ANGLE = np.radians(45)  # rad, median angle to the frames in the window
JUMP_DISTANCE = 0.05  # m, distance to the median position in the window

# Dihedral marker positions further than this from their median position in the body
# frame are mislabeled markers, and are dropped
DIHEDRAL_RANGE = 0.03  # m

# Both dihedral arms turn around one hinge, HINGE_FORWARD ahead of the top marker and
# midway between the dihedral markers, and sweep in the body x-y plane
HINGE_FORWARD = 0.010  # m
TOP_CENTRED = 0.002  # m, see top_marker
AIRBORNE = 0.3  # m, above the lowest position of the take

# Search range of the clock scale of the sync, around the initial guess
SCALE_RANGE = 0.005  # relative

# Maps the Motive frame (Z forward, X left, Y up) to NED. The rigid body axes follow
# the same convention, so the same matrix maps them to the FRD body frame.
MOTIVE_TO_NED = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])

POS = ["ned.x", "ned.y", "ned.z"]
QUAT = ["ned.qw", "ned.qx", "ned.qy", "ned.qz"]
EULER = ["ned.roll", "ned.pitch", "ned.yaw"]
VEL_NED = ["ned.velx", "ned.vely", "ned.velz"]
VEL_FRD = ["frd.velx", "frd.vely", "frd.velz"]
RATES = ["frd.p", "frd.q", "frd.r"]
DIHEDRALS = ["dihedral_left", "dihedral_right"]  # each with .x/.y/.z, prefixed with frd.

# Onboard columns the sync needs; all the others are carried through as they are
REQUIRED_ONBOARD = ["timestamp", "gyro.x", "gyro.y", "gyro.z", "controller.cmd_thrust"]


def _long_gaps(tracked, max_frames):
    """Mask of the untracked frames that belong to a dropout longer than max_frames."""
    edges = np.diff(np.r_[0, (~tracked).astype(int), 0])
    mask = np.zeros(len(tracked), dtype=bool)
    for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if end - start > max_frames:
            mask[start:end] = True
    return mask


def _mis_solves(pos, quat, tracked, fps):
    """
    Mask of the frames whose pose is far from the poses around them.

    Comparing with the median over a window, instead of with the previous frame, also
    catches runs of mis-solved frames, as long as they are shorter than half the window.
    """
    half = int(JUMP_WINDOW * fps / 2)
    n = len(pos)
    angles = np.full((n, 2 * half), np.nan)
    window = np.full((n, 2 * half + 1, 3), np.nan)
    window[:, half] = pos
    for col, shift in enumerate([*range(-half, 0), *range(1, half + 1)]):
        here = slice(max(0, -shift), n - max(0, shift))
        there = slice(max(0, shift), n - max(0, -shift))
        dots = np.abs(np.einsum("ij,ij->i", quat[here], quat[there]))
        angles[here, col] = 2 * np.arccos(np.minimum(1, dots))
        window[here, col + (shift > 0)] = pos[there]

    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # windows without tracked frames
        angle = np.nanmedian(angles, axis=1)
        distance = np.linalg.norm(pos - np.nanmedian(window, axis=1), axis=1)
        return tracked & ((angle > JUMP_ANGLE) | (distance > JUMP_DISTANCE))


def mocap_states(mocap, fps, cutoff):
    """
    Pose, velocity and body rates of the drone at the mocap frame rate.

    The position and quaternion are low-passed (zero phase) and then differentiated:
    the velocity by central differences, the body rates from the relative rotation
    between the neighbouring frames.

    Untracked and mis-solved frames are dropouts: they are interpolated before filtering,
    and the 'gap' column marks the ones in dropouts longer than MAX_GAP.

    The dihedral markers, when the take has them, are expressed in the body frame using
    the unfiltered pose of the same frame, and low-passed alike. Each has its own gap
    column, e.g. 'frd.dihedral_left.gap'.

    Returns a DataFrame with the time, the POS, QUAT, VEL_NED, VEL_FRD and RATES columns,
    and the 'gap' column.
    """
    t = mocap["time"].to_numpy()
    tracked = mocap[["qx", "qy", "qz", "qw", "x", "y", "z"]].notna().all(axis=1).to_numpy()

    pos = mocap[["x", "y", "z"]].to_numpy() @ MOTIVE_TO_NED.T
    # The vector part of a quaternion rotates like a vector
    quat = np.column_stack([mocap["qw"], mocap[["qx", "qy", "qz"]].to_numpy() @ MOTIVE_TO_NED.T])

    mis_solved = _mis_solves(pos, quat, tracked, fps)
    gap = _long_gaps(tracked & ~mis_solved, int(MAX_GAP * fps))
    print(f"Mocap dropouts: {(~tracked).sum()} untracked and {mis_solved.sum()} mis-solved frames, "
          f"{gap.sum()} of them in dropouts longer than {MAX_GAP} s")
    tracked = tracked & ~mis_solved
    pos[~tracked] = np.nan
    quat[~tracked] = np.nan

    # q and -q are the same rotation: pick the sign that keeps the quaternion continuous
    valid = np.flatnonzero(tracked)
    dots = np.einsum("ij,ij->i", quat[valid[1:]], quat[valid[:-1]])
    quat[valid] *= np.cumprod(np.r_[1, np.where(dots < 0, -1, 1)])[:, np.newaxis]

    b, a = signal.butter(4, cutoff, fs=fps)

    # Dihedral markers in the body frame, from the raw pose
    dihedrals = {}
    for name in DIHEDRALS:
        cols = [f"{name}.{axis}" for axis in "xyz"]
        if cols[0] not in mocap:
            continue
        marker = np.full((len(t), 3), np.nan)
        raw_rot = R.from_quat(quat[valid], scalar_first=True)
        marker[valid] = raw_rot.inv().apply(mocap[cols].to_numpy()[valid] @ MOTIVE_TO_NED.T - pos[valid])
        labeled = ~np.isnan(marker).any(axis=1)
        mislabeled = labeled & (np.linalg.norm(marker - np.nanmedian(marker, axis=0), axis=1) > DIHEDRAL_RANGE)
        marker[mislabeled] = np.nan
        marker_gap = _long_gaps(labeled & ~mislabeled, int(MAX_GAP * fps))
        print(f"{name}: {(~labeled).sum()} frames without the marker and {mislabeled.sum()} mislabeled, "
              f"{marker_gap.sum()} of them in dropouts longer than {MAX_GAP} s")
        marker = pd.DataFrame(marker).interpolate(limit_direction="both").to_numpy()
        dihedrals[name] = signal.filtfilt(b, a, marker, axis=0), marker_gap

    # Fill the dropouts, then low-pass
    pos = pd.DataFrame(pos).interpolate(limit_direction="both").to_numpy()
    quat = pd.DataFrame(quat).interpolate(limit_direction="both").to_numpy()

    pos = signal.filtfilt(b, a, pos, axis=0)
    quat = signal.filtfilt(b, a, quat, axis=0)
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)

    rot = R.from_quat(quat, scalar_first=True)  # FRD -> NED

    vel_ned = np.gradient(pos, t, axis=0)
    vel_frd = rot.inv().apply(vel_ned)

    # Central differences, one-sided at the ends
    n = len(t)
    before = np.r_[0, np.arange(n - 2), n - 2]
    after = np.r_[1, np.arange(2, n), n - 1]
    rates = (rot[before].inv() * rot[after]).as_rotvec() / (t[after] - t[before])[:, np.newaxis]

    states = pd.DataFrame(np.column_stack([pos, quat, vel_ned, vel_frd, rates]), columns=POS + QUAT + VEL_NED + VEL_FRD + RATES)
    states.insert(0, "time", t)
    states["gap"] = gap
    for name, (marker, marker_gap) in dihedrals.items():
        states[[f"frd.{name}.{axis}" for axis in "xyz"]] = marker
        states[f"frd.{name}.gap"] = marker_gap
    return states


def _xcorr(t_ref, ref, t_sig, sig):
    """
    Offset that best aligns sig with ref, so that ref(t + offset) ~ sig(t), and the
    correlation at that offset (summed over the columns).
    Both signals are resampled to a uniform grid at OUTPUT_RATE.
    """
    dt = 1 / OUTPUT_RATE

    def uniform(t, x):
        grid = np.arange(t[0], t[-1], dt)
        x = np.column_stack([np.interp(grid, t, col) for col in x.T])
        return (x - x.mean(axis=0)) / x.std(axis=0)

    ref, sig = uniform(t_ref, ref), uniform(t_sig, sig)
    corr = sum(signal.correlate(ref[:, i], sig[:, i], method="fft") for i in range(ref.shape[1]))
    offsets = signal.correlation_lags(len(ref), len(sig)) * dt + t_ref[0] - t_sig[0]

    k = 1 + np.argmax(corr[1:-1])

    # Parabolic interpolation of the peak, for sub-sample resolution
    c0, c1, c2 = corr[k - 1 : k + 2]
    shift = 0.5 * (c0 - c2) / (c0 - 2 * c1 + c2)
    return offsets[k] + shift * dt, c1


def sync(onboard, states, cutoff):
    """
    Fits the onboard clock to the mocap clock: mocap time = scale * onboard time + offset,
    with the onboard time starting at 0 at the first onboard sample.

    Scale and offset are found by maximising the cross-correlation of the gyro and the
    mocap body rates, low-passed alike. The offset is searched over the whole take.
    """
    t_onboard = (onboard["timestamp"].to_numpy() - onboard["timestamp"].iloc[0]) / 1000
    t_mocap = states["time"].to_numpy()

    # Initial guess: the log runs at its nominal rate
    scale0 = 1 / (ONBOARD_RATE * np.mean(np.diff(t_onboard)))

    # The gyro is in x forward, y left, z up, in deg/s
    gyro = np.radians(onboard[["gyro.x", "gyro.y", "gyro.z"]].to_numpy()) * [1, -1, -1]
    gyro = signal.filtfilt(*signal.butter(4, cutoff, fs=ONBOARD_RATE), gyro, axis=0)
    rates = states[RATES].to_numpy()

    def best(scales):
        fits = [(*_xcorr(t_mocap, rates, s * t_onboard, gyro), s) for s in scales]
        offset, _, scale = max(fits, key=lambda fit: fit[1])
        return scale, offset

    scale, _ = best(scale0 * (1 + np.arange(-SCALE_RANGE, SCALE_RANGE + 1e-9, 1e-4)))
    scale, offset = best(scale * (1 + np.arange(-1e-4, 1e-4 + 1e-9, 1e-5)))
    return scale, offset


def sync_quality(onboard, states, scale, offset):
    """
    Correlation of the gyro and the mocap body rates while flying (thrust > 0), per axis,
    both low-passed at CHECK_CUTOFF.
    """
    t_onboard = (onboard["timestamp"].to_numpy() - onboard["timestamp"].iloc[0]) / 1000
    t = scale * t_onboard + offset
    t_mocap = states["time"].to_numpy()
    flying = (onboard["controller.cmd_thrust"].to_numpy() > 0) & (t > t_mocap[0]) & (t < t_mocap[-1])

    gyro = np.radians(onboard[["gyro.x", "gyro.y", "gyro.z"]].to_numpy()) * [1, -1, -1]
    gyro = signal.filtfilt(*signal.butter(4, CHECK_CUTOFF, fs=ONBOARD_RATE), gyro, axis=0)
    fps = 1 / np.mean(np.diff(t_mocap))
    rates = signal.filtfilt(*signal.butter(4, CHECK_CUTOFF, fs=fps), states[RATES].to_numpy(), axis=0)
    return [np.corrcoef(gyro[flying, i], np.interp(t[flying], t_mocap, rates[:, i]))[0, 1] for i in range(3)]


def merge(onboard, states, scale, offset):
    """
    Combines the onboard and mocap data on a uniform OUTPUT_RATE grid, over the time
    both were recording. Each grid point takes the nearest onboard sample, unchanged,
    and the mocap states interpolated from the mocap frames.
    """
    t_onboard = (onboard["timestamp"].to_numpy() - onboard["timestamp"].iloc[0]) / 1000
    t_onboard = scale * t_onboard + offset
    t_mocap = states["time"].to_numpy()

    start = max(t_onboard[0], t_mocap[0])
    end = min(t_onboard[-1], t_mocap[-1])
    grid = start + np.arange(int((end - start) * OUTPUT_RATE) + 1) / OUTPUT_RATE

    # Nearest onboard sample
    idx = np.clip(np.searchsorted(t_onboard, grid), 1, len(t_onboard) - 1)
    idx -= grid - t_onboard[idx - 1] < t_onboard[idx] - grid
    merged = onboard.iloc[idx].reset_index(drop=True).add_prefix("onboard.")
    merged.insert(0, "time", np.arange(len(grid)) / OUTPUT_RATE)

    cols = POS + QUAT + VEL_NED + VEL_FRD + RATES
    mocap = pd.DataFrame(CubicSpline(t_mocap, states[cols].to_numpy())(grid), columns=cols)
    quat = mocap[QUAT].to_numpy()
    mocap[QUAT] = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    yaw, pitch, roll = R.from_quat(mocap[QUAT].to_numpy(), scalar_first=True).as_euler("ZYX").T
    mocap[EULER] = np.column_stack([roll, pitch, yaw])

    gap = np.interp(grid, t_mocap, states["gap"].astype(float)) > 0
    mocap.loc[gap] = np.nan
    mocap = mocap[POS + QUAT + EULER + VEL_NED + VEL_FRD + RATES]

    for name in DIHEDRALS:
        cols = [f"frd.{name}.{axis}" for axis in "xyz"]
        if cols[0] not in states:
            continue
        mocap[cols] = CubicSpline(t_mocap, states[cols].to_numpy())(grid)
        marker_gap = np.interp(grid, t_mocap, states[f"frd.{name}.gap"].astype(float)) > 0
        mocap.loc[gap | marker_gap, cols] = np.nan

    return pd.concat([merged, mocap.add_prefix("optitrack.")], axis=1)


def top_marker(mocap: pd.DataFrame) -> np.ndarray:
    """Position of the top marker, on the spine, in the body FRD frame [m].

    OptiTrack sometimes detects this marker several mm to the side, in many separate frames,
    and the rigid body may have been defined with it there. So this is the median of its
    measured position over the airborne frames where it is within TOP_CENTRED of the plane midway
    between the dihedral markers, where the spine is.

    mocap is the raw take, as returned by data_loader.read_mocap_markers.
    """
    def points(name):
        return mocap[[f"{name}{axis}" for axis in "xyz"]].to_numpy()

    # The highest marker of the rigid body; the Motive y axis of the body points up
    tracked = mocap["fbqx"].notna().to_numpy()
    rot = R.from_quat(mocap.loc[tracked, ["fbqx", "fbqy", "fbqz", "fbqw"]].to_numpy()).inv()
    origin = points("fb")[tracked]
    numbers = [m[1] for c in mocap.columns if (m := re.match(r"^fb(\d+)x$", c))]
    top = max(numbers, key=lambda n: np.nanmedian(rot.apply(points(f"fb{n}")[tracked] - origin)[:, 1]))

    marker, left, right = points(f"fbm{top}")[tracked], points("dl")[tracked], points("dr")[tracked]
    across = right - left
    offset = np.einsum("ij,ij->i", marker - (left + right) / 2, across) / np.linalg.norm(across, axis=1)
    airborne = origin[:, 1] > np.percentile(origin[:, 1], 1) + AIRBORNE
    centred = airborne & (np.abs(offset) < TOP_CENTRED)
    if not centred.any():
        raise ValueError("The top marker is never midway between the dihedral markers, so the spine can't be located")
    print(f"Top marker centred between the dihedral markers in {centred.sum() / (airborne & np.isfinite(offset)).sum():.0%} of the airborne frames")
    # The Motive body axes map to FRD like its world axes map to NED
    return MOTIVE_TO_NED @ np.median(rot.apply(marker - origin)[centred], axis=0)


def hovering(df: pd.DataFrame, hover: tuple[float, float]) -> np.ndarray:
    """Mask of the hover window, hover = (start, end) in seconds after takeoff."""
    t = df["time"].to_numpy()
    takeoff = t[np.argmax(df["onboard.controller.cmd_thrust"].to_numpy() > 0)]
    return (t >= takeoff + hover[0]) & (t <= takeoff + hover[1])


def hinge_position(df: pd.DataFrame, top: np.ndarray, hover: tuple[float, float]) -> np.ndarray:
    """Hinge of the dihedral arms in the body FRD frame [m], at the height of their markers.

    HINGE_FORWARD ahead of the top marker, and midway between the dihedral markers in hover.
    """
    left, right = (
        df.loc[hovering(df, hover), [f"optitrack.frd.dihedral_{side}.{axis}" for axis in "yz"]].median().to_numpy()
        for side in ("left", "right")
    )
    return np.array([top[0] + HINGE_FORWARD, *(left + right) / 2])


def dihedral_angles(processed, hover, top):
    """
    Dihedral angle of each arm [rad], from the dihedral markers of a merged flight.

    Seen from above (the body x-y plane), both arms turn around the hinge of the mechanism,
    see hinge_position; top is the top_marker of the take. The angle of its marker is measured
    from the lateral axis, positive with the arm forward on both sides, and is zero at
    its median while hovering: hover = (start, end) in seconds after takeoff, the first
    sample with thrust. Zero dihedral is the hover position, where the pitch moment is
    zero; the servo neutral of the firmware may sit away from it.
    Each side is measured on its own; they are not averaged.

    Returns the columns DIHEDRALS, NaN where the marker is not seen, or no columns when
    the flight has no dihedral markers.
    """
    cols = {name: [f"optitrack.frd.{name}.{axis}" for axis in "xy"] for name in DIHEDRALS}
    if not all(c[0] in processed for c in cols.values()):
        return pd.DataFrame(index=processed.index)

    if not (processed["onboard.controller.cmd_thrust"] > 0).any():
        raise ValueError("The drone never takes off (no thrust), so it has no hover to zero the dihedral angles at")
    hover_rows = hovering(processed, hover)

    xy = {name: processed[c].to_numpy() for name, c in cols.items()}
    for name, marker in xy.items():
        if not (hover_rows & ~np.isnan(marker).any(axis=1)).any():
            raise ValueError(f"No {name} marker while hovering, {hover[0]:g}-{hover[1]:g} s after takeoff: "
                             f"set dihedral_hover in flights.yaml")
    hinge = hinge_position(processed, top, hover)
    angles = pd.DataFrame(index=processed.index)
    for name, side in zip(DIHEDRALS, (-1, 1)):  # the left marker is on -y
        angle = np.arctan2(xy[name][:, 0] - hinge[0], side * (xy[name][:, 1] - hinge[1]))
        angles[name] = angle - np.nanmedian(angle[hover_rows])
    return angles


def process(cfg):
    if not cfg.mocap_cutoff_hz < OUTPUT_RATE / 2:
        raise ValueError(f"mocap_cutoff_hz must be below {OUTPUT_RATE / 2} Hz")

    onboard = pd.read_csv(cfg.onboard_path)
    missing = [col for col in REQUIRED_ONBOARD if col not in onboard]
    if missing:
        raise ValueError(f"{cfg.onboard_path} is missing the columns {', '.join(missing)}")
    mocap, fps = data_loader.read_mocap(cfg.mocap_path, cfg.rigid_body)
    print(f"Onboard: {cfg.onboard_path}, {len(onboard)} samples")
    print(f"Mocap:   {cfg.mocap_path}, {len(mocap)} frames at {fps:g} Hz")

    states = mocap_states(mocap, fps, cfg.mocap_cutoff_hz)

    if cfg.clock_scale is not None and cfg.time_offset is not None:
        scale, offset = cfg.clock_scale, cfg.time_offset
        print("Sync from flights.yaml")
    else:
        scale, offset = sync(onboard, states, cfg.mocap_cutoff_hz)

    rate = 1 / (scale * np.mean(np.diff(onboard["timestamp"])) / 1000)
    corr = sync_quality(onboard, states, scale, offset)
    print(f"Sync: mocap time = {scale:.5f} * onboard time + {offset:.3f} s (onboard log at {rate:.2f} Hz)")
    print(f"Gyro vs mocap rates correlation while flying: p {corr[0]:.2f}, q {corr[1]:.2f}, r {corr[2]:.2f}")
    if np.mean(corr) < 0.5:
        print("Warning: poor correlation, check the sync")

    processed = merge(onboard, states, scale, offset)
    if f"optitrack.frd.{DIHEDRALS[0]}.x" in processed:
        top = top_marker(data_loader.read_mocap_markers(cfg.mocap_path, cfg.rigid_body)[0])
        angles = dihedral_angles(processed, cfg.dihedral_hover, top)
        hinge = 1000 * hinge_position(processed, top, cfg.dihedral_hover)
        print(f"Dihedral hinge at x {hinge[0]:.1f}, y {hinge[1]:.1f} mm in the body frame")
        processed = processed.join(angles.add_prefix("optitrack."))
        ranges = ", ".join(f"{name} {np.degrees(angles[name].min()):.1f} to {np.degrees(angles[name].max()):.1f} deg"
                           for name in DIHEDRALS)
        print(f"Dihedral angles, zero while hovering {cfg.dihedral_hover[0]:g}-{cfg.dihedral_hover[1]:g} s "
              f"after takeoff: {ranges}")
    os.makedirs(os.path.dirname(cfg.processed_path), exist_ok=True)
    processed.to_csv(cfg.processed_path, index=False)
    print(f"Saved {len(processed)} rows ({len(processed) / OUTPUT_RATE:.1f} s) to {cfg.processed_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sync and merge the onboard and mocap data of a flight")
    parser.add_argument("flights", nargs="*", help="Datasets, dataset/flight or flight names from flights.yaml (default: all)")
    args = parser.parse_args()

    for flight in data_loader.resolve(args.flights):
        print(f"=== {flight}")
        process(data_loader.load(flight))
