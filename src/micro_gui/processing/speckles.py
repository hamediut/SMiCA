"""
Process > Remove Speckles: clean isolated specks out of a binary image, before any
calculation runs on it.

Segmented XCT images often contain thousands of specks of one or a few voxels each
(noise, or structure below the resolution), in both phases. Every analysis sees them:
each speck adds +1 to the Euler characteristic (as much as a whole connected pore
network), a one-voxel chord to the chord-length distribution, and a component to
Connected Components. In a 2980 x 855 x 855 sandstone volume (pore space as the
foreground), 68 220 single pore voxels and 7 226 single solid voxels inside the pores
turned the Euler characteristic of the pore space from -44 696 into +29 870.

Two steps, each with its own maximum size (0 skips it):
  1. remove foreground specks: isolated foreground objects of at most
     `foreground_max_size` voxels become background (0);
  2. fill background specks: isolated background objects of at most
     `background_max_size` voxels, enclosed by the foreground, become foreground (1).
Step 2 runs on the result of step 1, so e.g. a foreground speck inside a small
background pocket is removed first, and the pocket is then filled whole.

Which voxels belong to one object (connectivity):
  - 'face': voxels sharing a face (6 neighbours in 3D), pixels sharing an edge (4 in
    2D). This is how the Minkowski Euler characteristic and the SMD cluster functions
    count separate objects, so it is the default.
  - 'full': also voxels touching at an edge or corner (26 in 3D), pixels touching at a
    corner (8 in 2D) - Connected Components' default.
The background always uses the other rule: with 'face', a background speck counts as
isolated only if none of its 26 neighbours is background. This is how the Euler
characteristic counts holes and cavities, so filling a background speck changes the
Euler characteristic just as removing a foreground speck does.

Outside the image counts as neither phase, so a speck at the image border is treated
like any other.

GUI-free, so it runs in background threads and can be tested on plain numpy arrays.
"""

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
from scipy import ndimage

# The two connectivity rules (see the module docstring), and the background's rule for each.
CONNECTIVITIES = ('face', 'full')
_OTHER_CONNECTIVITY = {'face': 'full', 'full': 'face'}

# A 3D volume is cleaned a block of Z-slices at a time, each block labelled together
# with max_size more slices on both sides, so the memory needed does not grow with the
# size of the volume. An object of at most max_size voxels spans at most max_size
# slices, so if it has a voxel in the block, it lies entirely inside that region and is
# seen whole. An object that the region cuts off has more than max_size voxels inside
# it, so it is never taken for a speck. The result is exact, whatever the block size.
# Cleaning works in place: removing (or filling) a speck never changes whether any
# other object is a speck, so the blocks already cleaned do not change the result for
# the next ones.
_BLOCK_VOXELS = 2 ** 25  # ~33 million voxels labelled at a time


@dataclass(frozen=True)
class SpeckleSettings:
    """
    What Process > Remove Speckles does (see the module docstring).

    foreground_max_size: remove isolated foreground objects of at most this many
        pixels/voxels; 0 removes nothing.
    background_max_size: fill isolated background objects of at most this many
        pixels/voxels; 0 fills nothing.
    connectivity: 'face' or 'full' - for the foreground; the background uses the other.
    """

    foreground_max_size: int = 1
    background_max_size: int = 1
    connectivity: str = 'face'

    def __post_init__(self):
        for name in ('foreground_max_size', 'background_max_size'):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or value < 0:
                raise ValueError(f"{name} must be a whole number >= 0, got {value!r}")
            object.__setattr__(self, name, int(value))  # e.g. 2.0 or np.int64(2) -> 2
        if self.connectivity not in CONNECTIVITIES:
            raise ValueError(f"connectivity must be one of {CONNECTIVITIES}, got {self.connectivity!r}")

    def describe(self, unit: str = "voxel") -> str:
        """In words, e.g. "foreground specks up to 1 voxel removed, background specks up
        to 1 voxel filled (face connectivity)". unit: "voxel" or "pixel"."""
        def amount(n):
            return f"{n} {unit}" + ("" if n == 1 else "s")

        steps = []
        if self.foreground_max_size:
            steps.append(f"foreground specks up to {amount(self.foreground_max_size)} removed")
        if self.background_max_size:
            steps.append(f"background specks up to {amount(self.background_max_size)} filled")
        return f"{', '.join(steps) or 'nothing changed'} ({self.connectivity} connectivity)"

    def short_description(self) -> str:
        """For a window title, e.g. "specks removed <= 1, filled <= 1"."""
        steps = []
        if self.foreground_max_size:
            steps.append(f"removed ≤ {self.foreground_max_size}")
        if self.background_max_size:
            steps.append(f"filled ≤ {self.background_max_size}")
        return "specks " + ", ".join(steps) if steps else "specks unchanged"


def _structure(connectivity: str, planar: bool) -> np.ndarray:
    """3 x 3 x 3 neighbourhood for ndimage.label. planar: only within each slice (2D)."""
    if not planar:
        return ndimage.generate_binary_structure(3, 1 if connectivity == 'face' else 3)
    structure = np.zeros((3, 3, 3), dtype=bool)
    structure[1] = ndimage.generate_binary_structure(2, 1 if connectivity == 'face' else 2)
    return structure


def _single_voxel_specks(region: np.ndarray, c0: int, c1: int, structure: np.ndarray) -> np.ndarray:
    """Voxels of slices c0:c1 of `region` (bool: in the phase) that are in the phase
    but have no neighbour in it. Same result as labelling and keeping the objects of
    one voxel, ~4x faster."""
    p = np.pad(region, 1)  # outside the image: not in the phase
    offsets = [tuple(o - 1) for o in np.argwhere(structure) if tuple(o) != (1, 1, 1)]
    if len(offsets) in (8, 26):
        # every neighbour: count the phase's voxels in each 3 x 3 (x 3) box with sums
        # along each axis - much faster than 26 shifted copies. The box holds the voxel
        # itself too, so it has a neighbour when the count is above 1.
        counts = p.view(np.uint8)[c0:c1 + 2]  # the block's slices with one more on each side
        counts = counts[:-2] + counts[1:-1] + counts[2:] if len(offsets) == 26 else counts[1:-1]
        counts = counts[:, :-2] + counts[:, 1:-1] + counts[:, 2:]
        counts = counts[:, :, :-2] + counts[:, :, 1:-1] + counts[:, :, 2:]
        has_neighbour = counts > 1
    else:
        n_y, n_x = region.shape[1:]
        has_neighbour = np.zeros((c1 - c0, n_y, n_x), dtype=bool)
        for dz, dy, dx in offsets:
            has_neighbour |= p[c0 + 1 + dz:c1 + 1 + dz, 1 + dy:1 + dy + n_y, 1 + dx:1 + dx + n_x]
    return region[c0:c1] & ~has_neighbour


def _specks(region: np.ndarray, c0: int, c1: int, max_size: int, structure: np.ndarray) -> np.ndarray:
    """Voxels of slices c0:c1 of `region` (bool: in the phase) that belong to an object
    of the phase of at most max_size voxels, as seen within `region`."""
    if max_size == 1:
        return _single_voxel_specks(region, c0, c1, structure)
    # int64 labels: np.bincount would otherwise make a 64-bit copy of them
    labels = np.empty(region.shape, dtype=np.int64)
    ndimage.label(region, structure=structure, output=labels)
    sizes = np.bincount(labels.ravel())
    small = sizes <= max_size
    small[0] = False  # label 0: not in the phase
    return small[labels[c0:c1]]


def _clean_phase(stack: np.ndarray, foreground: bool, max_size: int, structure: np.ndarray,
                 planar: bool, new_value, report: Callable[[int], bool]) -> Optional[int]:
    """
    Set every voxel of `stack` (Z, Y, X; changed in place) that belongs to an isolated
    object of at most max_size voxels of one phase (foreground: non-zero; background:
    zero) to new_value. See _BLOCK_VOXELS for how and why it works block by block.

    report(slices done) is called after each block; when it returns False, cleaning
    stops and None is returned. Otherwise returns how many voxels were changed.
    """
    n_z = stack.shape[0]
    margin = 0 if planar else max_size  # a 2D object never reaches another slice
    slice_voxels = stack.shape[1] * stack.shape[2]
    block = max(_BLOCK_VOXELS // slice_voxels - 2 * margin, margin, 1)
    changed = 0
    for b0 in range(0, n_z, block):
        b1 = min(b0 + block, n_z)
        lo, hi = max(b0 - margin, 0), min(b1 + margin, n_z)
        region = stack[lo:hi] != 0 if foreground else stack[lo:hi] == 0
        speck = _specks(region, b0 - lo, b1 - lo, max_size, structure)
        del region
        n = int(np.count_nonzero(speck))
        if n:
            stack[b0:b1][speck] = new_value
        changed += n
        if not report(b1):
            return None
    return changed


def remove_speckles(
    image: np.ndarray,
    settings: SpeckleSettings,
    per_frame_2d: bool = False,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> Optional[Tuple[int, int]]:
    """
    Remove the foreground specks and fill the background specks of `image`, IN PLACE
    (see the module docstring). The foreground is every non-zero pixel/voxel; removed
    ones become 0, filled ones 1 (True for a bool image).

    Args:
        image: a 2D image (Y, X), a 3D volume (Z, Y, X), or with per_frame_2d=True a
            stack of 2D images (T, Y, X), e.g. a 2D time series.
        settings: what to remove and fill, and the connectivity.
        per_frame_2d: clean each 2D frame of a 3D array on its own, with the 2D rule.
        progress_callback: optional f(done, total), in slices (frames, or 1 for a 2D
            image), counted once for each of the two steps that runs.
        should_cancel: optional f() -> bool, checked after each block of slices.

    Returns:
        (voxels removed, voxels filled), or None if should_cancel() returned True - the
        image is then only partly cleaned.
    """
    if image.ndim not in (2, 3):
        raise ValueError(f"Expected a 2D image or a 3D array, got {image.ndim} dimensions")
    if per_frame_2d and image.ndim != 3:
        raise ValueError("per_frame_2d needs a stack of 2D frames (a 3D array)")

    planar = per_frame_2d or image.ndim == 2
    stack = image[None] if image.ndim == 2 else image  # a view: changes reach `image`
    n_z = stack.shape[0]

    steps = []  # (foreground?, max size, connectivity, new value)
    if settings.foreground_max_size:
        steps.append((True, settings.foreground_max_size, settings.connectivity, 0))
    if settings.background_max_size:
        steps.append((False, settings.background_max_size,
                      _OTHER_CONNECTIVITY[settings.connectivity], 1))
    total = len(steps) * n_z

    counts = {True: 0, False: 0}
    for k, (foreground, max_size, connectivity, new_value) in enumerate(steps):
        def report(done, k=k):
            if progress_callback is not None:
                progress_callback(k * n_z + done, total)
            return should_cancel is None or not should_cancel()

        changed = _clean_phase(stack, foreground, max_size, _structure(connectivity, planar),
                               planar, new_value, report)
        if changed is None:
            return None
        counts[foreground] = changed
    return counts[True], counts[False]
