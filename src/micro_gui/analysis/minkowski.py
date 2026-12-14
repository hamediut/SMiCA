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
#
# The 3D mean curvature is not taken from QuantImPy either - see "3D mean
# curvature" below.
_EULER_NORM_2D = np.pi
_LENGTH_NORM_2D = 2 * np.pi

_SURFACE_NORM_3D = 8.0
_EULER_NORM_3D = 4 * np.pi / 3

# QuantImPy's C code uses 32-bit integers for voxel positions. A volume with more
# than 2**31 - 1 voxels (e.g. 2980 x 855 x 855) makes it read outside the array,
# and the whole program crashes without any Python error. It also needs ~5 bytes
# of memory per voxel. So a 3D volume is passed to it in Z-chunks of at most this
# many voxels (see _functionals_3d_chunked).
_MAX_CHUNK_VOXELS = 2 ** 28  # ~268 million voxels


# ---- 3D mean curvature ----------------------------------------------------------
#
# QuantImPy's mean curvature is wrong for concave surfaces. Its C code adds up one
# count per plane direction (see below), and that count is negative where the
# surface is concave. But it is stored in an unsigned integer (32 bits on Windows),
# so a negative count wraps around to ~4.3e9 and the result becomes a huge,
# meaningless positive number: a spherical cavity of radius 20 voxels gave
# ~5e9 instead of -251. Convex shapes were not affected.
#
# So it is computed here, with the same estimator (Ohser & Muecklich, 2000; Lang
# et al., 2001), signed numbers, and a symmetric rule for structures cut by the
# image border (see _mean_curvature_lut). Crofton's formula gives the integral of
# the mean curvature H = (k1 + k2) / 2 over the surface as
#
#     M = 4 pi * sum over i of  gamma_i * d_i * chi_i
#
# over 13 lattice directions i (3 axes, 6 face diagonals, 4 space diagonals):
#   chi_i    the Euler number of the image's sections by all the lattice planes
#            perpendicular to direction i, added up,
#   d_i      the spacing of those planes: res, res / sqrt(2), res / sqrt(3),
#   gamma_i  the share of all directions that direction i stands for: the area of
#            its cell in the spherical Voronoi diagram of the 26 directions +-i,
#            divided by 4 pi (computed with scipy.spatial.SphericalVoronoi; see
#            tests/test_minkowski.py).
# A ball of radius r has M = +4 pi r; a spherical cavity has M = -4 pi r.
#
# Accuracy: ~1% for structures without a preferred direction (balls, porous
# media). 13 directions only approximate all directions, so structures lined up
# with the image axes come out lower: a cylinder along Z gets 0.927 x its true M
# (the same in QuantImPy).
_GAMMA_AXIS = 0.045777891205
_GAMMA_FACE_DIAGONAL = 0.036980627876
_GAMMA_SPACE_DIAGONAL = 0.035195639782

# Corner k of a 2x2x2 cell is bit k of the cell's configuration number (0-255);
# its offset from the cell's first corner along (Z, Y, X) is:
_CELL_CORNERS = np.array([(k & 1, (k >> 1) & 1, (k >> 2) & 1) for k in range(8)])


def _mean_curvature_lut() -> np.ndarray:
    """Contribution of one 2x2x2 cell of each configuration (index 0-255) to the
    mean curvature integral M, for a voxel size of 1 (M scales with the voxel size).

    In every cell, each of the 13 directions has one section by a plane
    perpendicular to it: a square (axes), a 1 x sqrt(2) rectangle (face diagonals),
    or two triangles with sides of sqrt(2) (space diagonals). The Euler number of a
    plane section adds up, over the plane's
      - squares/rectangles: ([1 corner in the foreground] - [3 corners in it]) / 4
      - triangles: ([1 corner of one triangle in the foreground] - [2 corners of
        the other triangle in it]) / 3, averaged over both choices of "one" and
        "other"
    so it is +1 for a convex outline (an object) and -1 for a concave one (a hole).
    Every term changes sign when foreground and background are swapped, so the
    background always has exactly -M of the foreground.

    QuantImPy uses only one of the two triangle choices. For structures that the
    image border does not cut, both give the same result (exactly QuantImPy's for
    convex shapes); for structures cut by the border, only the average keeps
    foreground and background exactly opposite.
    """
    in_foreground = (np.arange(256)[:, None] >> np.arange(8)) & 1  # (configuration, corner)

    def corners_in_foreground(corners):
        return in_foreground[:, corners].sum(axis=1)

    def corners_at(normal, choose):
        """Indices of the corners in one plane perpendicular to `normal`;
        choose(levels) picks the plane among the levels holding the right
        number of corners."""
        height = _CELL_CORNERS @ np.array(normal)
        return np.flatnonzero(height == choose(height))

    def square_level(height):     # the level with 4 corners (the lower one for an axis)
        levels, counts = np.unique(height, return_counts=True)
        return levels[counts == 4].min()

    def triangle_level(height, upper):
        levels, counts = np.unique(height, return_counts=True)
        with_3 = levels[counts == 3]
        return with_3.max() if upper else with_3.min()

    lut = np.zeros(256)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    face_diagonals = [(1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1)]
    for normals, gamma, spacing in [(axes, _GAMMA_AXIS, 1.0),
                                    (face_diagonals, _GAMMA_FACE_DIAGONAL, 1 / np.sqrt(2))]:
        for normal in normals:
            n = corners_in_foreground(corners_at(normal, square_level))
            euler = ((n == 1).astype(float) - (n == 3)) / 4
            lut += 4 * np.pi * gamma * spacing * euler

    space_diagonals = [(1, 1, 1), (1, -1, 1), (-1, 1, 1), (-1, -1, 1)]
    for normal in space_diagonals:
        n_upper = corners_in_foreground(corners_at(normal, lambda h: triangle_level(h, upper=True)))
        n_lower = corners_in_foreground(corners_at(normal, lambda h: triangle_level(h, upper=False)))
        euler = (((n_upper == 1).astype(float) - (n_lower == 2))
                 + ((n_lower == 1).astype(float) - (n_upper == 2))) / 2 / 3
        lut += 4 * np.pi * _GAMMA_SPACE_DIAGONAL * (1 / np.sqrt(3)) * euler
    return lut


_MEAN_CURVATURE_LUT = _mean_curvature_lut()


def _cell_configuration_histogram(chunk: np.ndarray) -> np.ndarray:
    """How many 2x2x2 cells of a bool (Z, Y, X) volume have each of the 256
    configurations (see _CELL_CORNERS). Signed 64-bit counts, so no overflow."""
    voxels = chunk.view(np.uint8)  # bool -> 0/1 without a copy
    histogram = np.zeros(256, dtype=np.int64)
    # np.bincount makes an int64 copy of its input, so the cells are counted a few
    # slices at a time (~16 million cells, ~130 MB for that copy).
    block = max(1, 2 ** 24 // (chunk.shape[1] * chunk.shape[2]))
    for z0 in range(0, chunk.shape[0] - 1, block):
        slab = voxels[z0:z0 + block + 1]
        # bits 0, 2, 4, 6: the cell's 4 corners in its first Z-slice ...
        in_slice = (slab[:, :-1, :-1] | (slab[:, 1:, :-1] << 2)
                    | (slab[:, :-1, 1:] << 4) | (slab[:, 1:, 1:] << 6))
        # ... and bits 1, 3, 5, 7: the same 4 corners one slice further
        configurations = in_slice[:-1] | (in_slice[1:] << 1)
        histogram += np.bincount(configurations.ravel(), minlength=256)
    return histogram


def _functionals_3d_chunked(image: np.ndarray, res: float):
    """The 3D functionals of `image`, computed in chunks along Z so that no single
    QuantImPy call gets more than _MAX_CHUNK_VOXELS voxels.

    Returns (surface, euler, histogram): QuantImPy's raw surface and Euler
    characteristic, and the cell configuration histogram that the mean curvature
    is computed from (see _MEAN_CURVATURE_LUT).

    All three add up a contribution from every 2x2x2 cell between neighbouring
    voxels, without padding the border. Consecutive chunks share ONE slice, so
    every cell is counted exactly once and the sum equals the whole-volume result
    (to floating-point rounding). Without the shared slice, the cells across each
    cut would be missing. A volume up to _MAX_CHUNK_VOXELS is one chunk.

    The foreground is every non-zero voxel. Each chunk is converted to bool on its
    own, so there is never a full-size bool copy of the volume in memory.
    """
    n_z = image.shape[0]
    slice_voxels = image.shape[1] * image.shape[2]
    step = max(1, _MAX_CHUNK_VOXELS // slice_voxels - 1)  # a chunk holds step + 1 slices

    surface = euler = 0.0
    histogram = np.zeros(256, dtype=np.int64)
    for z0 in range(0, max(n_z - 1, 1), step):
        # + 1: the slice shared with the next chunk. ascontiguousarray: QuantImPy
        # refuses arrays that are not in C order (e.g. a transposed view).
        chunk = np.ascontiguousarray(image[z0:z0 + step + 1], dtype=bool)
        # QuantImPy's own mean curvature (third value) is not used - see "3D mean curvature"
        _, chunk_surface, _, chunk_euler = mk.functionals(chunk, (res, res, res))
        surface += chunk_surface
        euler += chunk_euler
        histogram += _cell_configuration_histogram(chunk)
    return surface, euler, histogram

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

    The foreground is every non-zero voxel.
    - volume: number of foreground voxels x voxel volume, so volume_fraction is the
      phase fraction (the porosity when the foreground is the pore space).
    - surface_area and euler: from QuantImPy, like the perimeter and Euler
      characteristic in minkowski_2d. As in 2D, the image border is not counted as
      surface, and objects cut by the border count partly in the Euler characteristic.
    - mean_curv: the integral of the mean curvature (k1 + k2) / 2 over the surface,
      computed in this module (see "3D mean curvature" at the top): positive where
      the foreground is convex (grains), negative where it is concave (cavities).
      4 pi r for a ball of radius r, -4 pi r for a spherical cavity.
    Everything is computed on Z-chunks of the volume (see _functionals_3d_chunked),
    which gives the same result as the whole volume and works for volumes of any size.

    res: voxel size (physical units per voxel, assumed isotropic).
    """
    # no image.astype(bool) here: that would be a second full-size copy (2.2 GB
    # for a 2980 x 855 x 855 volume) - each chunk is converted on its own instead.
    surface, euler, histogram = _functionals_3d_chunked(image, res)
    volume = np.count_nonzero(image) * res ** 3  # see the note at the top of this module

    surface_area = surface * _SURFACE_NORM_3D
    mean_curv = res * float(histogram @ _MEAN_CURVATURE_LUT)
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

