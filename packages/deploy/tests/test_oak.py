"""OAK camera naming and size checks (no depthai or cameras needed)."""
import pytest

from deploy.hw.oak import assign, check_size

NAMES = ("oak", "oak_1")


def test_names_follow_mxid_order_like_the_recorder():
    # discovery order must not matter: the lower MxId is always "oak"
    assert assign(NAMES, {}, ["19443010B1", "18443010A0"]) == {"oak": "18443010A0", "oak_1": "19443010B1"}
    assert assign(NAMES, {"oak": None, "oak_1": None}, ["18443010A0", "19443010B1"])["oak"] == "18443010A0"


def test_pinned_mxid_wins_and_the_rest_fill_in_order():
    got = assign(NAMES, {"oak": "19443010B1"}, ["18443010A0", "19443010B1"])
    assert got == {"oak": "19443010B1", "oak_1": "18443010A0"}


def test_missing_cameras_are_reported():
    with pytest.raises(RuntimeError, match="oak_1"):
        assign(NAMES, {}, ["18443010A0"])
    with pytest.raises(RuntimeError, match="MxId X"):
        assign(NAMES, {"oak_1": "X"}, ["18443010A0", "19443010B1"])


def test_size_must_be_the_sensor_scaled_by_one_factor():
    assert check_size(960, 540) == 0.5
    assert check_size(1920, 1080) == 1
    for w, h in ((848, 480), (1280, 800), (3840, 2160)):
        with pytest.raises(ValueError):
            check_size(w, h)
