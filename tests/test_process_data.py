import numpy as np
import pandas as pd
import pytest

from flapper_data.data_loader import Config
from flapper_data.process_data import HINGE_FORWARD, dihedral_angles, hinge_position, process, top_marker


def test_missing_onboard_columns(tmp_path):
    onboard = tmp_path / "onboard" / "f1.csv"
    onboard.parent.mkdir()
    onboard.write_text("timestamp,gyro.x,gyro.y,gyro.z\n0,0,0,0\n5,0,0,0\n")
    cfg = Config(
        dataset="ds1",
        flight="f1",
        onboard_path=str(onboard),
        mocap_path=str(tmp_path / "mocap" / "missing.csv"),
        processed_path=str(tmp_path / "processed" / "f1.csv"),
        rigid_body="FlapperRL",
        mocap_cutoff_hz=30.0,
    )
    with pytest.raises(ValueError) as err:
        process(cfg)
    assert "controller.cmd_thrust" in str(err.value)
    assert str(onboard) in str(err.value)


TAKEOFF = 2.0  # s
LEVER = 0.0375  # m, from the vertical axis of the rigid body to each marker
CENTRE = np.array([0.002, 0.003])  # m, the hinge the arms turn around
TOP = np.array([CENTRE[0] - HINGE_FORWARD, 0.005, -0.081])  # m, only its x matters


def merged_flight(delta, mount=0.04):
    """
    A merged flight at 200 Hz with the dihedral markers on arms that both turn by
    delta(t) [rad] (positive forward) around CENTRE, seen from above. At delta = 0 the
    left arm points mount [rad] forward of the lateral axis and the right one mount
    backward, as if the rigid body were yawed on the drone.
    """
    t = np.arange(0, 12, 1 / 200)
    angle = delta(t)
    df = pd.DataFrame({"time": t, "onboard.controller.cmd_thrust": np.where(t >= TAKEOFF, 30000, 0)})
    for name, side, offset in (("dihedral_left", -1, mount), ("dihedral_right", 1, -mount)):
        df[f"optitrack.frd.{name}.x"] = CENTRE[0] + LEVER * np.sin(angle + offset)
        df[f"optitrack.frd.{name}.y"] = CENTRE[1] + side * LEVER * np.cos(angle + offset)
        df[f"optitrack.frd.{name}.z"] = -0.054
    return df


def steps(t):
    """0.2 rad while climbing, 0 while hovering 3-6 s after takeoff, then -0.1 rad."""
    return np.select([t < TAKEOFF + 3, t <= TAKEOFF + 6], [0.2, 0.0], -0.1)


def test_dihedral_angles_zero_at_hover():
    df = merged_flight(steps)
    angles = dihedral_angles(df, (3, 6), TOP)
    assert list(angles.columns) == ["dihedral_left", "dihedral_right"]
    for name in angles:
        np.testing.assert_allclose(angles[name], steps(df["time"]), atol=1e-9)


def test_dihedral_angles_positive_forward():
    df = merged_flight(lambda t: np.where(t > TAKEOFF + 8, 0.1, 0.0))
    angles = dihedral_angles(df, (3, 6), TOP)
    forward = df["time"] > TAKEOFF + 8
    assert (angles.loc[forward] > 0.09).all().all()
    assert (df.loc[forward, "optitrack.frd.dihedral_left.x"] > CENTRE[0]).all()


def test_dihedral_angles_follow_hover_window():
    df = merged_flight(steps, mount=0)  # the hinge is only midway between the markers with symmetric arms
    angles = dihedral_angles(df, (0.5, 2.5), TOP)  # during the climb, at 0.2 rad
    climbing = df["time"] < TAKEOFF + 3
    np.testing.assert_allclose(angles.loc[climbing, "dihedral_left"], 0, atol=1e-9)
    np.testing.assert_allclose(angles["dihedral_left"], steps(df["time"]) - 0.2, atol=1e-9)


def test_dihedral_angles_nan_where_marker_missing():
    df = merged_flight(steps)
    lost = (df["time"] > 9) & (df["time"] < 9.5)
    df.loc[lost, [f"optitrack.frd.dihedral_left.{axis}" for axis in "xyz"]] = np.nan
    angles = dihedral_angles(df, (3, 6), TOP)
    assert angles.loc[lost, "dihedral_left"].isna().all()
    assert angles.loc[~lost, "dihedral_left"].notna().all()
    assert angles["dihedral_right"].notna().all()


def test_dihedral_angles_without_markers():
    df = merged_flight(steps).drop(columns=[c for c in merged_flight(steps) if "dihedral" in c])
    assert dihedral_angles(df, (3, 6), TOP).empty


def test_dihedral_angles_no_marker_while_hovering():
    df = merged_flight(steps)
    hovering = (df["time"] >= TAKEOFF + 3) & (df["time"] <= TAKEOFF + 6)
    df.loc[hovering, [f"optitrack.frd.dihedral_right.{axis}" for axis in "xyz"]] = np.nan
    with pytest.raises(ValueError) as err:
        dihedral_angles(df, (3, 6), TOP)
    assert "dihedral_right" in str(err.value) and "dihedral_hover" in str(err.value)


def test_hinge_midway_between_the_markers_and_ahead_of_the_top_marker():
    hinge = hinge_position(merged_flight(steps), TOP, (3, 6))
    np.testing.assert_allclose(hinge, [*CENTRE, -0.054], atol=1e-9)


def test_top_marker_ignores_the_frames_where_it_is_detected_to_the_side():
    """Level drone in the Motive frame (Z forward, X left, Y up); most frames are off to the side."""
    n = 100
    frames = {
        "fb": (0, 0, 0), "fb1": (-0.006, 0.085, -0.004), "fb2": (0, -0.17, 0.06),
        "dl": (0.0355, 0.054, 0), "dr": (-0.0395, 0.054, 0), "fbm1": (-0.006, 0.085, -0.004),
    }
    mocap = pd.DataFrame({f"{name}{axis}": np.full(n, float(v)) for name, p in frames.items() for axis, v in zip("xyz", p)})
    mocap[["fbqx", "fbqy", "fbqz", "fbqw"]] = [0.0, 0.0, 0.0, 1.0]
    mocap.loc[:39, ["fbm1x", "fbm1y", "fbm1z"]] = [-0.002, 0.081, -0.008]
    # On the ground it is centred too, but elsewhere: those frames don't count
    mocap.loc[90:, "fbm1x"] = -0.001
    mocap.loc[:89, [c for c in mocap if c.endswith("y") and "q" not in c]] += 1.0
    np.testing.assert_allclose(top_marker(mocap), [-0.008, 0.002, -0.081], atol=1e-9)
