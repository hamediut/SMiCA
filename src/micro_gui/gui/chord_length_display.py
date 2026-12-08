"""
Shared by the two chord length result windows (single image and evolution): the units the
results are shown in, and the controls above the distribution plot (bin width and the
longest chord length shown).

The calculation works in pixels/voxels (compute_chord_length_result); the pixel size and
unit chosen in the settings dialog only scale what is shown and exported:
lengths x pixel size, p(z) / pixel size.
"""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget, QHBoxLayout, QLabel, QSpinBox, QDoubleSpinBox

from ..analysis.smds import chord_histogram

# The unit combo's "no physical unit" choice (same list as the Minkowski settings dialogs).
PIXEL_UNIT = 'pixels/voxels'

# Default bin width: about this many bins up to the default longest chord length shown.
DEFAULT_N_BINS = 50


def length_unit(unit: str, ndim: int) -> str:
    """Unit of a length in the plots and CSV files: the chosen unit (e.g. "µm"), or
    "pixels"/"voxels" when no physical unit was chosen."""
    if unit == PIXEL_UNIT:
        return 'pixels' if ndim == 2 else 'voxels'
    return unit


def per_length_unit(unit: str, ndim: int) -> str:
    """Unit of p(z), a density per unit of length: e.g. "µm⁻¹", or "1/pixel"."""
    if unit == PIXEL_UNIT:
        return '1/pixel' if ndim == 2 else '1/voxel'
    return f"{unit}⁻¹"


def default_bin_width(max_length_px: int) -> int:
    """A whole number of pixels giving about DEFAULT_N_BINS bins up to max_length_px."""
    return max(1, round(max_length_px / DEFAULT_N_BINS))


def physical_histogram(chords, bin_width_px: int, max_length_px: float, pixel_size: float):
    """
    chord_histogram() in physical units: (edges, p_z) with the edges in the chosen unit
    and p_z per that unit - e.g. edges in µm and p(z) in 1/µm.
    """
    edges, p_z = chord_histogram(chords, bin_width=bin_width_px, max_length=max_length_px)
    return edges * pixel_size, p_z / pixel_size


class ChordDistributionControls(QWidget):
    """
    The row above a chord-length distribution plot:

    - Bin width, in whole pixels/voxels - chords are whole numbers of pixels, so a whole
      number per bin keeps the histogram free of binning artefacts (see chord_histogram).
      Its physical size is shown next to it.
    - Max chord length to display, in the chosen unit - longer chords are left out of the
      plot (p(z) itself stays normalized over all chords).

    `changed` is emitted whenever either value changes, so the window can redraw.
    """

    changed = Signal()

    def __init__(self, pixel_size: float, unit: str, ndim: int, default_max_px: int, parent=None):
        super().__init__(parent)
        self.pixel_size = pixel_size
        self.unit = unit
        self.length_unit = length_unit(unit, ndim)
        self.pixel_word = 'px' if ndim == 2 else 'voxels'

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(QLabel("Bin width:"))
        self.bin_width_spinbox = QSpinBox()
        self.bin_width_spinbox.setRange(1, 100000)
        self.bin_width_spinbox.setSuffix(f" {self.pixel_word}")
        self.bin_width_spinbox.setValue(default_bin_width(default_max_px))
        self.bin_width_spinbox.setToolTip(
            "Width of each histogram bin, in whole pixels/voxels. Chord lengths are whole "
            "numbers of pixels, so every bin then holds the same number of possible lengths."
        )
        layout.addWidget(self.bin_width_spinbox)
        self.bin_width_label = QLabel()  # the bin width in the physical unit, e.g. "= 1.3 µm"
        layout.addWidget(self.bin_width_label)

        layout.addSpacing(20)
        layout.addWidget(QLabel("Max chord length to display:"))
        self.max_length_spinbox = QDoubleSpinBox()
        self.max_length_spinbox.setDecimals(4 if unit != PIXEL_UNIT else 0)
        self.max_length_spinbox.setRange(pixel_size, 1e9)
        self.max_length_spinbox.setSingleStep(pixel_size * self.bin_width_spinbox.value())
        self.max_length_spinbox.setSuffix(f" {self.length_unit}")
        self.max_length_spinbox.setValue(default_max_px * pixel_size)
        self.max_length_spinbox.setToolTip(
            "Longest chord length shown, rounded up to whole bins. The default covers 99% of "
            "the chords. p(z) is normalized over all chords, so its values don't change with this."
        )
        layout.addWidget(self.max_length_spinbox)
        layout.addStretch()

        self._update_bin_width_label()
        self.bin_width_spinbox.valueChanged.connect(self._on_bin_width_changed)
        self.max_length_spinbox.valueChanged.connect(self.changed)

    def _update_bin_width_label(self):
        """Show the bin width in the physical unit - nothing to add when that is pixels."""
        if self.unit == PIXEL_UNIT:
            self.bin_width_label.setText("")
        else:
            self.bin_width_label.setText(f"= {self.bin_width_px() * self.pixel_size:.4g} {self.length_unit}")

    def _on_bin_width_changed(self):
        self._update_bin_width_label()
        self.max_length_spinbox.setSingleStep(self.pixel_size * self.bin_width_px())
        self.changed.emit()

    def bin_width_px(self) -> int:
        return self.bin_width_spinbox.value()

    def max_length_px(self) -> float:
        """The longest chord length shown, converted back to pixels/voxels."""
        return self.max_length_spinbox.value() / self.pixel_size
