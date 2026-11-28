from pathlib import Path

import numpy as np
import pytest

from py_aimio import aim_info, read_aim, write_aim


DATA_FILE = Path(__file__).parent.parent / "data" / "DB_07_DNN_DR_T1_TRAB_MASK.AIM"


def _require_sample_data() -> None:
    if not DATA_FILE.exists():
        pytest.skip(f"Sample AIM test data not available: {DATA_FILE}")


def test_aim_info_and_read():
    _require_sample_data()
    p = str(DATA_FILE)
    info = aim_info(p)
    assert "dimensions" in info
    arr, meta = read_aim(p)
    assert isinstance(arr, np.ndarray)
    assert arr.size > 0
    # ensure metadata dimensions match the array when available
    if "dimensions" in meta:
        md = tuple(meta["dimensions"])
        ashp = tuple(arr.shape)
        # metadata may be (x,y,z) while numpy array is (z,y,x)
        assert md == ashp or md[::-1] == ashp


def test_roundtrip(tmp_path):
    _require_sample_data()
    p = str(DATA_FILE)
    arr, meta = read_aim(p)
    out = tmp_path / "out.AIM"
    write_aim(str(out), arr, meta)
    arr2, meta2 = read_aim(str(out))
    assert arr.shape == arr2.shape
    assert np.array_equal(arr, arr2)
    for key in ("dimensions", "buffer_type", "element_size"):
        if key in meta:
            assert meta2.get(key) == meta.get(key)


def test_write_preserves_position_and_offset_metadata(tmp_path):
    arr = np.zeros((4, 5, 6), dtype=np.int16)
    meta = {
        "element_size": (0.061, 0.062, 0.063),
        "position": (930, 702, 11),
        "offset": (1, 2, 3),
    }

    out = tmp_path / "positioned.AIM"
    write_aim(str(out), arr, meta)
    _arr2, meta2 = read_aim(str(out))

    assert meta2["dimensions"] == (6, 5, 4)
    assert meta2["position"] == meta["position"]
    assert meta2["offset"] == meta["offset"]


D1TCHAR = (1 << 16) + 1  # AimIO AIMFILE_TYPE_D1Tchar: uncompressed char storage


def _two_value_char_volume():
    # Two values with long runs: AimIO would pick a compressed type by default.
    arr = np.zeros((6, 7, 8), dtype=np.int8)
    arr[2:4, 2:5, 3:6] = 127
    return arr


def test_write_int8_compresses_by_default(tmp_path):
    arr = _two_value_char_volume()
    out = tmp_path / "default.AIM"
    write_aim(str(out), arr, {"element_size": (0.06, 0.06, 0.06)})
    assert aim_info(str(out))["aim_type"] != D1TCHAR
    arr2, _ = read_aim(str(out))
    assert np.array_equal(arr2, arr)


def test_write_int8_uncompressed(tmp_path):
    arr = _two_value_char_volume()
    arr[0, 0, 0] = 126  # a third value, as in a cortical/trabecular SEG
    out = tmp_path / "plain.aim"
    write_aim(str(out), arr, {"element_size": (0.06, 0.06, 0.06), "position": (10, 20, 30)}, compress=False)

    info = aim_info(str(out))
    assert info["aim_type"] == D1TCHAR
    # Header followed by exactly one byte per voxel.
    assert out.stat().st_size == info["byte_offset"] + arr.size
    arr2, meta2 = read_aim(str(out))
    assert np.array_equal(arr2, arr)
    assert meta2["position"] == (10, 20, 30)
