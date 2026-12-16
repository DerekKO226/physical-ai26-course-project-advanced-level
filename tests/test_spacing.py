import numpy as np
from color_matching.spacing import pose_and_jacobian, release_offset, shift


def test_spacing_is_local_to_repeated_releases():
    assert not any(release_offset([2, 1, 0], t) for t in range(1620))
    assert not any(release_offset([1]*3, t) for t in (0, 450, 650, 870, 1079, 1190, 1619, 1620))
    assert release_offset([1]*3, 990) == -.048
    assert release_offset([1]*3, 1530) == .052
    assert release_offset([0, 1, 0], 1530) == -.048


def test_shift_preserves_flange_pose_except_x():
    q = [-.073,-.08,.079,-2.897,.024,2.856,.77]
    for dx in (-.048,.052):
        expected, _ = pose_and_jacobian(q)
        expected[0, 3] += dx
        actual, _ = pose_and_jacobian(shift(q, dx))
        np.testing.assert_allclose(actual, expected, atol=.002)
