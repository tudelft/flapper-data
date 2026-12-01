import pytest

from flapper_data.data_loader import Config
from flapper_data.process_data import process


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
