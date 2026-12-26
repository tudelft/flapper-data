"""
Shows every signal of onboard log csvs (as written by write_to_csv.py) in the Rerun
viewer, and the drone in 3D from the pose streamed to it (locSrv). Needs no mocap take.

usage: uv run src/flapper_data/utils/onboard_rerun.py ../datasets/Bluejay/archive/paper_inplane/inplane07.csv [more.csv ...]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rerun as rr
import rerun.blueprint as rrb
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation as R

from flapper_data.data_loader import rpm_to_freq
from flapper_data.rerun_visuals import MIS_SOLVED_COLOR, RPM_COLUMNS, log_flapper, trail_view

# The mocap sometimes mis-solves the rigid body for a few frames, typically half a turn
# off, and streams that pose to the drone. A streamed attitude further than
# LOCSRV_JUMP_ANGLE from the last good one, turned by the gyro since, is one of those.
# After LOCSRV_MAX_DROPOUT without a good pose the stream is trusted again.
LOCSRV_JUMP_ANGLE = np.radians(60)
LOCSRV_MAX_DROPOUT = 0.5  # s
LOCSRV_ATTITUDE = [
    "timestamp",
    *(f"gyro.{axis}" for axis in "xyz"),
    *(f"locSrv.{name}" for name in ("qx", "qy", "qz", "qw")),
]
LOCSRV_POSITION = [f"locSrv.{axis}" for axis in "xyz"]

# The onboard log is x forward, y left, z up, for the world and the body: half a turn
# around x from NED and FRD
FLU_TO_NED = np.array([1, -1, -1])


def locsrv_attitude(log: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Attitude streamed to the drone (locSrv.qx/qy/qz/qw of an onboard log).

    Returns the quaternion (x, y, z, w) of the FRD body frame in NED, and the mask of the
    samples whose attitude is good: False for the rigid-body mis-solves.
    """
    quat = log[["locSrv.qx", "locSrv.qy", "locSrv.qz", "locSrv.qw"]].to_numpy() * [*FLU_TO_NED, 1]
    rot = R.from_quat(quat)

    t = log["timestamp"].to_numpy() / 1000
    gyro = np.radians(log[["gyro.x", "gyro.y", "gyro.z"]].to_numpy()) * FLU_TO_NED
    turn = R.from_rotvec(gyro[1:] * np.diff(t)[:, np.newaxis])  # between consecutive samples

    good = np.ones(len(log), dtype=bool)
    expected, last_good = rot[0], t[0]
    for k in range(1, len(log)):
        expected = expected * turn[k - 1]
        if (expected.inv() * rot[k]).magnitude() < LOCSRV_JUMP_ANGLE or t[k] - last_good > LOCSRV_MAX_DROPOUT:
            expected, last_good = rot[k], t[k]
        else:
            good[k] = False
    return quat, good


def locsrv_pose(log: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pose streamed to the drone (the locSrv.* columns of an onboard log) in NED.

    Returns the position, the quaternion (x, y, z, w) of the FRD body frame, and the mask
    of the samples whose pose is good: False for the rigid-body mis-solves.
    """
    quat, good = locsrv_attitude(log)
    return log[LOCSRV_POSITION].to_numpy() * FLU_TO_NED, quat, good


ACC_CUTOFF = 10.0  # Hz, low-pass of the accelerometer, which the flapping shakes by several g
VEL_CUTOFF = 10.0  # Hz, low-pass of the streamed position, before differentiating it
TARGET_COLOR = [0, 200, 255]

# Time series of an onboard log in tabs: (tab, ((entity root, view name), ...))
ONBOARD_TABS = (
    ("attitude", (
        ("attitude", "attitude NED [deg]"),
        ("rates", "body rates FRD [deg/s]"),
        ("rate_setpoint", "rate setpoint, as logged [deg/s]"),
    )),
    ("position", (
        ("position", "position NED [m]"),
        ("velocity", "velocity NED [m/s]"),
    )),
    ("controller", (
        ("thrust", "thrust command"),
        ("attitude_command", "attitude commands, as logged"),
    )),
    ("actuators", (
        ("motors", "motor output [PWM]"),
        ("flapping_frequency", "flapping frequency [Hz]"),
    )),
    ("sensors", (
        ("acceleration", f"accelerometer FRD [g], {ACC_CUTOFF:g} Hz low-pass"),
        ("battery", "battery [V]"),
    )),
)


def _lowpass(values: np.ndarray, cutoff: float, fs: float) -> np.ndarray:
    """Zero-phase low-pass, so the filtered signal is not shifted in time."""
    return filtfilt(*butter(4, cutoff, fs=fs), values, axis=0)


def locsrv_velocity(t: np.ndarray, pos: np.ndarray, good: np.ndarray) -> np.ndarray:
    """Velocity of the pose streamed to the drone, from its positions pos at the times t [s].

    The position is interpolated over the samples that are not good, low-passed at
    VEL_CUTOFF, and differentiated.
    """
    pos = np.column_stack([np.interp(t, t[good], p[good]) for p in pos.T])
    return np.gradient(_lowpass(pos, VEL_CUTOFF, 1 / np.median(np.diff(t))), t, axis=0)


def log_onboard(log: pd.DataFrame) -> rrb.Blueprint:
    """Log every signal of an onboard log, and the pose streamed to the drone (locSrv) in 3D.

    Returns the layout, with a view for each group of signals the log has: older logging
    configurations have fewer of them, and the 3D view needs the locSrv position and
    quaternion. Signals are turned to NED and FRD, with the angles in degrees, except the
    rate setpoints and the attitude commands (controller.cmd_*), which stay as logged.
    Each attitude, position and velocity has the locSrv value, the setpoint
    (controller.*, ctrltarget.*) and the onboard estimate (stateEstimate.*) overlaid,
    where the log has them. The locSrv velocity is the derivative of its position.
    """
    df = log.add_prefix("onboard.")  # named as in a processed flight, for the wings
    df.insert(0, "time", (log["timestamp"] - log["timestamp"].iloc[0]) / 1000)
    fs = 1 / df["time"].diff().median()
    logged = set()

    def has(*columns):
        return all(col in log for col in columns)

    def series(path, values, rows=slice(None)):
        time = rr.TimeColumn("time", duration=df["time"][rows])
        rr.send_columns(path, indexes=[time], columns=rr.Scalars.columns(scalars=values))
        logged.add(path.split("/")[1])

    good = np.ones(len(log), dtype=bool)
    if has(*LOCSRV_ATTITUDE):
        quat, good = locsrv_attitude(log)
        print(f"locSrv: {(~good).sum()} of {len(log)} poses are mis-solved ({(~good).mean():.1%}) and not used")
        yaw, pitch, roll = np.degrees(R.from_quat(quat[good]).as_euler("ZYX")).T
        for name, angle in (("roll", roll), ("pitch", pitch), ("yaw", yaw)):
            series(f"/attitude/{name}/locSrv", angle, good)
    # The attitude setpoint has roll and pitch as in FRD, and yaw the other way round
    for name, sign in (("roll", 1), ("pitch", 1), ("yaw", -1)):
        if has(f"controller.{name}"):
            series(f"/attitude/{name}/setpoint", sign * log[f"controller.{name}"].to_numpy())

    if has(*LOCSRV_POSITION):
        pos = log[LOCSRV_POSITION].to_numpy() * FLU_TO_NED
        for i, axis in enumerate("xyz"):
            series(f"/position/{axis}/locSrv", pos[good, i], good)
        vel = locsrv_velocity(df["time"].to_numpy(), pos, good)
        for i, axis in enumerate("xyz"):
            series(f"/velocity/{axis}/locSrv", vel[good, i], good)
        series("/velocity/magnitude/locSrv", np.linalg.norm(vel[good], axis=1), good)
    target_columns = [f"ctrltarget.{axis}" for axis in "xyz"]
    if has(*target_columns):
        target = log[target_columns].to_numpy() * FLU_TO_NED
        for i, axis in enumerate("xyz"):
            series(f"/position/{axis}/setpoint", target[:, i])
    if has("stateEstimate.z"):
        series("/position/z/estimate", -log["stateEstimate.z"].to_numpy())
    for i, axis in enumerate("xyz"):
        if has(f"stateEstimate.v{axis}"):
            series(f"/velocity/{axis}/estimate", FLU_TO_NED[i] * log[f"stateEstimate.v{axis}"].to_numpy())

    gyro_columns = [f"gyro.{axis}" for axis in "xyz"]
    if has(*gyro_columns):
        gyro = log[gyro_columns].to_numpy() * FLU_TO_NED
        for i, axis in enumerate("pqr"):
            series(f"/rates/{axis}", gyro[:, i])
    for name in ("roll", "pitch", "yaw"):
        if has(f"controller.{name}Rate"):
            series(f"/rate_setpoint/{name}", log[f"controller.{name}Rate"].to_numpy())

    for side, col in RPM_COLUMNS.items():
        if col in df:
            series(f"/flapping_frequency/{side}", rpm_to_freq(df[col]))
    if has("controller.cmd_thrust"):
        series("/thrust/cmd_thrust", log["controller.cmd_thrust"].to_numpy())
    for name in ("roll", "pitch", "yaw"):
        if has(f"controller.cmd_{name}"):
            series(f"/attitude_command/{name}", log[f"controller.cmd_{name}"].to_numpy())
    for i in range(1, 5):
        if has(f"motor.m{i}"):
            series(f"/motors/m{i}", log[f"motor.m{i}"].to_numpy())
    acc_columns = [f"acc.{axis}" for axis in "xyz"]
    if has(*acc_columns):
        acc = _lowpass(log[acc_columns].to_numpy(), ACC_CUTOFF, fs) * FLU_TO_NED
        for i, axis in enumerate("xyz"):
            series(f"/acceleration/{axis}", acc[:, i])
    if has("pm.vbat"):
        series("/battery/vbat", log["pm.vbat"].to_numpy())

    pose = has(*LOCSRV_ATTITUDE, *LOCSRV_POSITION)
    if pose:
        log_flapper(df, good, pos[good], quat[good])
        if not good.all():
            rr.log("/flapper/mis_solved", rr.Points3D(pos[~good], radii=0.006, colors=MIS_SOLVED_COLOR), static=True)
        if has(*target_columns, "controller.cmd_thrust"):
            # The position setpoint, while the drone is commanded to fly
            flying = (log["controller.cmd_thrust"] > 0).to_numpy()
            rr.log("/flapper/setpoint", rr.Points3D.from_fields(radii=0.01, colors=TARGET_COLOR), static=True)
            rr.send_columns(
                "/flapper/setpoint",
                indexes=[rr.TimeColumn("time", duration=df["time"])],
                columns=rr.Points3D.columns(positions=target[flying]).partition(flying.astype(int)),
            )

    tabs = []
    for tab, views in ONBOARD_TABS:
        shown = [rrb.TimeSeriesView(origin=f"/{root}/", name=name) for root, name in views if root in logged]
        if shown:
            tabs.append(rrb.Vertical(*shown, name=tab))
    layout = rrb.Horizontal(trail_view(), rrb.Tabs(*tabs)) if pose else rrb.Tabs(*tabs)
    return rrb.Blueprint(layout, collapse_panels=False)


def main():
    parser = argparse.ArgumentParser(description="Show every signal of onboard log csvs in the Rerun viewer")
    parser.add_argument("files", nargs="+", type=Path, help="onboard log csv files, one recording each")
    args = parser.parse_args()
    for path in args.files:
        rec = rr.RecordingStream("flapper_onboard", recording_id=path.stem)
        rec.spawn()
        with rec:
            print(path.name)
            rec.send_blueprint(log_onboard(pd.read_csv(path)))


if __name__ == "__main__":
    main()
