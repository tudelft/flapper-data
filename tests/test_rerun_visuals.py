import numpy as np
import pandas as pd
import rerun as rr

from flapper_data.rerun_visuals import log_processed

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
