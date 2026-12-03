import numpy as np
import pandas as pd
import pytest
import rerun as rr
from scipy.spatial.transform import Rotation as R

from flapper_data.rerun_visuals import locsrv_pose, log_onboard, log_processed

RATE = 200  # Hz
HALF_TURN = R.from_euler("x", 180, degrees=True)


def onboard_log(rot, pos=(0.0, 0.0, 1.0), flipped=()):
    """
    An onboard log at 200 Hz of a drone with the attitudes rot, in the frames of the log
    (x forward, y left, z up, for the world and the body), and the gyro that goes with
    them. The streamed pose of the flipped samples is half a turn off, and 10 cm away.
    """
    n = len(rot)
    rates = np.zeros((n, 3))
    rates[1:] = np.degrees((rot[:-1].inv() * rot[1:]).as_rotvec()) * RATE
    quat = rot.as_quat()
    pos = np.tile(np.asarray(pos, dtype=float), (n, 1))
    flipped = list(flipped)
    quat[flipped] = (rot[flipped] * HALF_TURN).as_quat()
    pos[flipped] += [0.0, 0.0, 0.1]

    log = pd.DataFrame({"timestamp": 5000 + np.arange(n) * 1000 / RATE})
    log[["gyro.x", "gyro.y", "gyro.z"]] = rates
    log[["locSrv.qx", "locSrv.qy", "locSrv.qz", "locSrv.qw"]] = quat
    log[["locSrv.x", "locSrv.y", "locSrv.z"]] = pos
    log["motor.m2_rpm"] = 13000
    log["motor.m4_rpm"] = 13000
    return log


def yawing(rate, n=400):
    """Attitudes of a level drone turning left at rate [deg/s]."""
    return R.from_euler("Z", np.arange(n)[:, np.newaxis] * rate / RATE, degrees=True)


def test_locsrv_pose_is_in_ned():
    # Turned 90 deg to the left with the nose 20 deg down, 3 m above the floor
    rot = R.from_euler("ZY", [[90, 20]] * 10, degrees=True)
    pos, quat, good = locsrv_pose(onboard_log(rot, pos=(1.0, 2.0, 3.0)))

    np.testing.assert_allclose(pos, [[1.0, -2.0, -3.0]] * 10)
    yaw, pitch, roll = R.from_quat(quat).as_euler("ZYX", degrees=True).T
    np.testing.assert_allclose(yaw, -90)
    np.testing.assert_allclose(pitch, -20)
    np.testing.assert_allclose(roll, 0, atol=1e-9)
    assert good.all()


def test_locsrv_pose_drops_flipped_samples():
    flipped = [100, 250, 251]
    _, _, good = locsrv_pose(onboard_log(yawing(15), flipped=flipped))

    assert np.flatnonzero(~good).tolist() == flipped


def test_locsrv_pose_follows_the_gyro_through_flipped_samples():
    # The drone turns by 80 deg during the flipped samples: the first good pose after them
    # is far from the last good one before, but where the gyro says it should be
    flipped = list(range(100, 120))
    _, _, good = locsrv_pose(onboard_log(yawing(800), flipped=flipped))

    assert np.flatnonzero(~good).tolist() == flipped


def test_locsrv_pose_recovers_from_a_flipped_first_sample():
    _, _, good = locsrv_pose(onboard_log(yawing(15), flipped=[0]))

    assert good[RATE:].all()  # within a second


def processed_flight(n=400):
    """A processed flight at 200 Hz of a drone that hovers at 1 m, without the dihedral markers."""
    df = pd.DataFrame({"time": np.arange(n) / RATE})
    columns = {
        "onboard.gyro.": "xyz",
        "optitrack.frd.": "pqr",
        "optitrack.ned.": ["roll", "pitch", "yaw", "x", "y", "velx", "vely", "velz", "qx", "qy", "qz"],
    }
    for prefix, names in columns.items():
        for name in names:
            df[prefix + name] = 0.0
    df["optitrack.ned.z"] = -1.0
    df["optitrack.ned.qw"] = 1.0
    df["onboard.motor.m2_rpm"] = 13000
    df["onboard.motor.m4_rpm"] = 13000
    return df


def logged_entities(tmp_path, log, flight):
    """Entity paths of the recording that log(flight) makes."""
    path = tmp_path / "flight.rrd"
    rr.init("test")
    rr.save(path)
    log(flight)
    rr.disconnect()
    return {column.entity_path for column in rr.recording.load_recording(path).schema().component_columns()}


FLAPPER = {
    "/flapper/trajectory",
    "/flapper/trail",
    "/flapper/body",
    "/flapper/body/skeleton",
    "/flapper/body/wing_left",
    "/flapper/body/wing_right",
}


def test_log_processed_draws_the_flapper(tmp_path):
    assert FLAPPER <= logged_entities(tmp_path, log_processed, processed_flight())


def test_log_onboard_draws_the_flapper(tmp_path):
    entities = logged_entities(tmp_path, log_onboard, onboard_log(yawing(15), flipped=[100]))

    assert FLAPPER <= entities
    assert "/flapper/mis_solved" in entities
    for series in ("/position/z", "/attitude/yaw", "/rates/r", "/flapping_frequency/left"):
        assert series in entities


def test_log_onboard_without_mis_solved_poses(tmp_path):
    assert "/flapper/mis_solved" not in logged_entities(tmp_path, log_onboard, onboard_log(yawing(15)))


def test_log_onboard_missing_columns():
    log = onboard_log(yawing(15)).drop(columns=["locSrv.x", "locSrv.y"])

    with pytest.raises(ValueError, match="locSrv.x, locSrv.y"):
        log_onboard(log)
