import pytest

from distance_estimator import distance_to_camera, estimate_focal_length


def test_focal_length_and_distance_round_trip():
    focal = estimate_focal_length(100, 10, 64)
    assert focal == pytest.approx(64)
    assert distance_to_camera(10, focal, 64) == pytest.approx(100)


@pytest.mark.parametrize("args", [(0, 64, 10), (10, 0, 10), (10, 64, 0)])
def test_distance_rejects_non_positive_measurements(args):
    with pytest.raises(ValueError):
        distance_to_camera(*args)
