import pytest
import yaml

from flapper_data.data_loader import flights, load, resolve


def write_yaml(path, datasets, defaults=None):
    """Write a flights.yaml at path and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"defaults": defaults or {"rigid_body": "FlapperRL", "mocap_cutoff_hz": 30}, "datasets": datasets}
    path.write_text(yaml.safe_dump(data))
    return path


def pair(name):
    """A flight entry whose onboard log and take are both named name."""
    return {"onboard": name, "mocap": name}


def test_relative_folder_resolves_against_yaml(tmp_path):
    y = write_yaml(tmp_path / "cfg" / "flights.yaml", {"ds1": {"folder": "../ds", "flights": {"f1": pair("f1")}}})
    cfg = load("ds1/f1", y)
    assert cfg.dataset == "ds1"
    assert cfg.flight == "f1"
    assert cfg.onboard_path == str(tmp_path / "ds" / "onboard" / "f1.csv")
    assert cfg.mocap_path == str(tmp_path / "ds" / "mocap" / "f1.csv")
    assert cfg.processed_path == str(tmp_path / "ds" / "processed" / "f1.csv")


def test_absolute_folder(tmp_path):
    y = write_yaml(tmp_path / "cfg" / "flights.yaml", {"ds1": {"folder": str(tmp_path / "abs"), "flights": {"f1": pair("f1")}}})
    cfg = load("ds1/f1", y)
    assert cfg.onboard_path == str(tmp_path / "abs" / "onboard" / "f1.csv")
    assert cfg.processed_path == str(tmp_path / "abs" / "processed" / "f1.csv")


def test_file_names_from_entry(tmp_path):
    y = write_yaml(tmp_path / "flights.yaml", {"ds1": {"folder": "ds", "flights": {"f1": {"onboard": "log1", "mocap": "take1"}}}})
    cfg = load("ds1/f1", y)
    assert cfg.onboard_path == str(tmp_path / "ds" / "onboard" / "log1.csv")
    assert cfg.mocap_path == str(tmp_path / "ds" / "mocap" / "take1.csv")
    assert cfg.processed_path == str(tmp_path / "ds" / "processed" / "f1.csv")


def test_settings_merge(tmp_path):
    y = write_yaml(
        tmp_path / "flights.yaml",
        {"ds1": {"folder": "ds", "rigid_body": "B", "flights": {"f1": {"mocap_cutoff_hz": 20, **pair("f1")}, "f2": pair("f2")}}},
        defaults={"rigid_body": "A", "mocap_cutoff_hz": 30},
    )
    f1, f2 = load("ds1/f1", y), load("ds1/f2", y)
    assert f1.rigid_body == "B"
    assert f1.mocap_cutoff_hz == 20.0
    assert f2.mocap_cutoff_hz == 30.0


def two_datasets(tmp_path, b_flights=("g1",)):
    return write_yaml(
        tmp_path / "flights.yaml",
        {
            "a": {"folder": "a", "flights": {"f1": pair("f1"), "f2": pair("f2")}},
            "b": {"folder": "b", "flights": {name: pair(name) for name in b_flights}},
        },
    )


def test_resolve(tmp_path):
    y = two_datasets(tmp_path)
    assert flights(y) == ["a/f1", "a/f2", "b/g1"]
    assert resolve([], y) == ["a/f1", "a/f2", "b/g1"]
    assert resolve(["a"], y) == ["a/f1", "a/f2"]
    assert resolve(["g1"], y) == ["b/g1"]
    assert resolve(["b/g1"], y) == ["b/g1"]
    with pytest.raises(KeyError):
        resolve(["nope"], y)
    with pytest.raises(KeyError):
        resolve(["a/g1"], y)


def test_archived_datasets_only_when_named(tmp_path):
    y = write_yaml(
        tmp_path / "flights.yaml",
        {
            "old": {"folder": "old", "archived": True, "flights": {"f1": pair("f1")}},
            "new": {"folder": "new", "flights": {"g1": pair("g1")}},
        },
    )
    assert flights(y) == ["new/g1", "old/f1"]
    assert flights(y, archived=False) == ["new/g1"]
    assert resolve([], y) == ["new/g1"]
    assert resolve(["old"], y) == ["old/f1"]
    assert resolve(["f1"], y) == ["old/f1"]
    assert load("f1", y).onboard_path.endswith("old/onboard/f1.csv")


def test_resolve_dedupes(tmp_path):
    y = two_datasets(tmp_path)
    assert resolve(["a", "a/f1"], y) == ["a/f1", "a/f2"]


def test_bare_name_ambiguous(tmp_path):
    y = two_datasets(tmp_path, b_flights=("f1",))
    for call in (lambda: resolve(["f1"], y), lambda: load("f1", y)):
        with pytest.raises(ValueError) as err:
            call()
        assert "a/f1" in str(err.value) and "b/f1" in str(err.value)


def test_bare_name_loads(tmp_path):
    y = two_datasets(tmp_path)
    assert load("g1", y).dataset == "b"


@pytest.mark.parametrize("entry, field", [(None, "onboard"), ({"onboard": "log1"}, "mocap"), ({"mocap": "take1"}, "onboard")])
def test_missing_file_names_raise(tmp_path, entry, field):
    y = write_yaml(tmp_path / "flights.yaml", {"ds1": {"folder": "ds", "flights": {"f1": entry}}})
    with pytest.raises(KeyError) as err:
        load("ds1/f1", y)
    assert "ds1/f1" in str(err.value) and field in str(err.value)


def test_dihedral_hover(tmp_path):
    y = write_yaml(
        tmp_path / "flights.yaml",
        {"ds1": {"folder": "ds", "flights": {"f1": pair("f1"), "f2": {"dihedral_hover": [4, 8], **pair("f2")}}}},
    )
    assert load("ds1/f1", y).dihedral_hover == (3.0, 6.0)
    assert load("ds1/f2", y).dihedral_hover == (4.0, 8.0)
