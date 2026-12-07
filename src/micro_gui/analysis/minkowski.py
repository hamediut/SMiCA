"""
Minkowski functional (MF) calculations for 2D and 3D binary microstructure images.
"""
import numpy as np
from quantimpy import minkowski as mk

# QuantImPy's raw functionals() output follows Mecke's normalized Minkowski-
# functional convention, not the plain integral-geometry definitions (V, S, M,
# chi) used in the report equations. These constants convert QuantImPy's raw
# output back to the true physical/topological quantities. Verified empirically
# against analytic sphere/disk/cube values - do not "simplify" these away.
#
# The area (2D) / volume (3D) is NOT taken from QuantImPy: it works on the cells
# between neighbouring pixel centres and never counts the pixels of the last row
# and column (and last slice in 3D) - an all-foreground 40x40 image gives 39x39.
# Counting the foreground pixels instead makes the area/volume fraction exactly
# the phase fraction (same as S2(0) in the SMDs).
_EULER_NORM_2D = np.pi
_LENGTH_NORM_2D = 2 * np.pi

_SURFACE_NORM_3D = 8.0
_CURVATURE_NORM_3D = 2 * np.pi ** 2
_EULER_NORM_3D = 4 * np.pi / 3

def minkowski_2d(image: np.ndarray, res: float = 1.0) -> dict:
    """Compute true Minkowski functionals for a single 2D binary image, plus
    their "specific" (density) versions, normalized by the physical area of
    the whole image domain (not just the foreground phase).

    The foreground is every non-zero pixel (after Binarize: the chosen phase).
    - area: number of foreground pixels x pixel area, so area_fraction is the
      phase fraction (the porosity when the foreground is the pore space).
    - perimeter: length of the boundary, estimated by QuantImPy from every 2x2
      block of pixels so the pixel staircase is smoothed out (a digital disk
      gives ~2*pi*r, not the longer count of pixel edges). The image border is
      not counted as boundary.
    - euler: number of objects minus number of holes (4-connected foreground);
      objects cut by the image border count partly (1/2 along an edge, 1/4 in
      a corner).

    res: pixel size (physical units per pixel).
    """
    image = image.astype(bool)
    _, length, euler = mk.functionals(image, (res, res))
    area = np.count_nonzero(image) * res ** 2  # see the note at the top of this module

    perimeter = length * _LENGTH_NORM_2D
    euler_true = euler * _EULER_NORM_2D
    domain_area = image.size * res ** 2  # physical area of the whole image

    return {
        'area': area,
        'perimeter': perimeter,
        'euler': euler_true,
        'area_fraction': area / domain_area,              # dimensionless: the phase fraction
        'specific_perimeter': perimeter / domain_area,     # 1/length
        'specific_euler': euler_true / domain_area,        # 1/length^2
    }


def minkowski_3d(image: np.ndarray, res: float = 1.0) -> dict:
    """Compute true Minkowski functionals for a single 3D binary image, plus
    their "specific" (density) versions, normalized by the physical volume of
    the whole image domain (not just the foreground phase).

    The foreground is every non-zero voxel. volume is the number of foreground
    voxels x voxel volume, so volume_fraction is the phase fraction (the
    porosity when the foreground is the pore space); the other functionals come from
    QuantImPy, like the perimeter and Euler characteristic in minkowski_2d.

    res: voxel size (physical units per voxel, assumed isotropic).
    """
    image = image.astype(bool)
    _, surface, curvature, euler = mk.functionals(image, (res, res, res))
    volume = np.count_nonzero(image) * res ** 3  # see the note at the top of this module

    surface_area = surface * _SURFACE_NORM_3D
    mean_curv = curvature * _CURVATURE_NORM_3D
    euler_true = euler * _EULER_NORM_3D
    domain_volume = image.size * res ** 3  # physical volume of the whole image

    return {
        'volume': volume,
        'surface_area': surface_area,
        'mean_curv': mean_curv,
        'euler': euler_true,
        'volume_fraction': volume / domain_volume,                # dimensionless: the phase fraction
        'specific_surface_area': surface_area / domain_volume,    # 1/length
        'specific_mean_curv': mean_curv / domain_volume,          # 1/length^2
        'specific_euler': euler_true / domain_volume,             # 1/length^3
    }

