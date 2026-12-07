"""
Unit tests for the cropping tools in processing/cropping.py: CropBox, crop_image and
combine_crop_boxes.
"""

import numpy as np

from src.micro_gui.processing.cropping import (
    CropBox,
    combine_crop_boxes,
    crop_image,
)


def test_crop_image_returns_independent_copy():
    volume = np.arange(4 * 5 * 6).reshape(4, 5, 6)
    box = CropBox(z_start=1, z_stop=3, y_start=0, y_stop=2, x_start=2, x_stop=5)

    cropped = crop_image(volume, box)

    assert cropped.shape == (2, 2, 3)
    np.testing.assert_array_equal(cropped, volume[1:3, 0:2, 2:5])
    assert cropped.base is None  # owns its data, so the original can be freed


def test_combine_crop_boxes_gives_the_same_voxels_as_cropping_twice():
    volume = np.arange(20 * 30 * 40).reshape(20, 30, 40)
    outer = CropBox(z_start=2, z_stop=18, y_start=5, y_stop=25, x_start=10, x_stop=30)
    inner = CropBox(z_start=3, z_stop=9, y_start=0, y_stop=20, x_start=4, x_stop=8)  # relative to `outer`

    combined = combine_crop_boxes(outer, inner)

    np.testing.assert_array_equal(crop_image(volume, combined), crop_image(crop_image(volume, outer), inner))
    assert combined == CropBox(z_start=5, z_stop=11, y_start=5, y_stop=25, x_start=14, x_stop=18)


def test_combine_crop_boxes_without_earlier_crop():
    inner = CropBox(z_start=1, z_stop=2, y_start=3, y_stop=4, x_start=5, x_stop=6)
    assert combine_crop_boxes(None, inner) is inner


def test_crop_box_fits_in():
    box = CropBox(z_start=0, z_stop=10, y_start=5, y_stop=20, x_start=5, x_stop=20)
    assert box.fits_in((10, 20, 20))
    assert not box.fits_in((9, 20, 20))    # one slice too few
    assert not box.fits_in((10, 20, 19))   # one column too few
    assert not CropBox(3, 3, 0, 5, 0, 5).fits_in((10, 10, 10))  # empty Z range
