import numpy as np
import pandas as pd
import rerun as rr

from flapper_data.rerun_visuals import hinge_angles, log_dihedral_arms, log_processed

RATE = 200  # Hz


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


def dihedral_flight(true):
    """Arms of 40 mm around a hinge at x 6, y 2 mm, swept back by 0.15 rad plus true."""
    df = processed_flight(len(true))
    df["onboard.controller.cmd_thrust"] = 1.0
    for side, sign in (("left", -1), ("right", 1)):
        df[f"optitrack.frd.dihedral_{side}.x"] = 0.006 + 0.04 * np.sin(true - 0.15)
        df[f"optitrack.frd.dihedral_{side}.y"] = 0.002 + sign * 0.04 * np.cos(true - 0.15)
        df[f"optitrack.frd.dihedral_{side}.z"] = -0.054
    return df


def test_hinge_angles_zero_at_hover_and_positive_forward():
    t = np.arange(2000) / RATE
    angles = hinge_angles(dihedral_flight(np.where(t < 7, 0.0, 0.1)), np.array([0.006, 0.002]), (3, 6))
    for angle, zero in angles.values():
        np.testing.assert_allclose(zero, -0.15, atol=1e-6)
        np.testing.assert_allclose(angle[t > 8.5] - zero, 0.1, atol=1e-3)


def test_dihedral_arms_are_drawn_on_the_body(tmp_path):
    def log(df):
        log_dihedral_arms(df, np.array([-0.004, 0.002, -0.085]), (3, 6))

    entities = logged_entities(tmp_path, log, dihedral_flight(np.zeros(2000)))
    assert {"/flapper/body/dihedral/hinge", "/flapper/body/dihedral/left/arm", "/hinge_angle/right"} <= entities
