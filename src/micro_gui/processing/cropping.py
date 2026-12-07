"""
Cropping tools for segmented microstructure images: the box to keep (CropBox), cutting it
out of an image (crop_image), and combining two crops into one box in the coordinates of
the original image (combine_crop_boxes). The box itself is chosen by the user in the
Process > Cropping > Crop Box dialog.

Axis convention (same as the rest of the app): a 3D volume is (Z, Y, X), with Z the
vertical axis / slice index, and a 2D image is (Y, X).
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class CropBox:
    """
    A box to cut out of an image, in pixel/voxel indices.

    Starts are inclusive and stops are exclusive, exactly like Python/numpy slicing,
    so `x_stop - x_start` is the width in pixels. For a 2D image the Z range is just
    (0, 1) and is ignored when cropping.
    """

    z_start: int
    z_stop: int
    y_start: int
    y_stop: int
    x_start: int
    x_stop: int

    @property
    def size_zyx(self) -> Tuple[int, int, int]:
        """(depth, height, width) of the box, in voxels."""
        return (self.z_stop - self.z_start, self.y_stop - self.y_start, self.x_stop - self.x_start)

    def slices(self, ndim: int) -> tuple:
        """
        The box as a tuple of slice objects, ready for indexing:
        `image[box.slices(image.ndim)]`.

        Args:
            ndim: 2 for a (Y, X) image, 3 for a (Z, Y, X) volume.
        """
        yx = (slice(self.y_start, self.y_stop), slice(self.x_start, self.x_stop))
        if ndim == 2:
            return yx
        return (slice(self.z_start, self.z_stop),) + yx

    def fits_in(self, shape_zyx) -> bool:
        """True if the box is non-empty and lies completely inside a (Z, Y, X) volume of this shape."""
        n_z, n_y, n_x = shape_zyx
        return (0 <= self.z_start < self.z_stop <= n_z
                and 0 <= self.y_start < self.y_stop <= n_y
                and 0 <= self.x_start < self.x_stop <= n_x)


def combine_crop_boxes(outer: Optional[CropBox], inner: CropBox) -> CropBox:
    """
    Express `inner` in the coordinates of the original image, when `inner` was chosen on
    an image that had already been cropped to `outer` - e.g. a Z range picked after an
    earlier crop in X/Y. Cutting the result out of the original gives the same voxels as
    cutting `outer` and then `inner`.

    outer=None means the image wasn't cropped before, so `inner` is returned as it is.
    """
    if outer is None:
        return inner
    return CropBox(
        z_start=outer.z_start + inner.z_start, z_stop=outer.z_start + inner.z_stop,
        y_start=outer.y_start + inner.y_start, y_stop=outer.y_start + inner.y_stop,
        x_start=outer.x_start + inner.x_start, x_stop=outer.x_start + inner.x_stop,
    )


def crop_image(image: np.ndarray, box: CropBox) -> np.ndarray:
    """
    Cut a CropBox out of a 2D or 3D image.

    Returns a copy, not a view: a numpy slice keeps the WHOLE original array alive in
    memory for as long as the slice exists, which would defeat the point of cropping
    a large volume. The copy is also stored contiguously, which keeps later
    calculations on it fast.
    """
    return image[box.slices(image.ndim)].copy()
