"""
Image processing operations for the Micro_GUI application (the tools behind the
Process menu), kept free of any Qt code so they can run in background threads and
be unit-tested on plain numpy arrays.
"""

from .cropping import (
    CropBox,
    combine_crop_boxes,
    crop_image,
)
from .speckles import (
    SpeckleSettings,
    remove_speckles,
)

__all__ = [
    'CropBox',
    'combine_crop_boxes',
    'crop_image',
    'SpeckleSettings',
    'remove_speckles',
]
