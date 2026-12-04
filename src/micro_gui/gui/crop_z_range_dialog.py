"""
Dialog for the Process > Cropping > Crop Z Range... settings.
"""

from typing import Callable, Tuple

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton, QGroupBox,
    QSpinBox, QCheckBox
)


class CropZRangeDialog(QDialog):
    """
    Keep only a range of Z slices, from - to (both included). E.g. to cut the top or
    bottom off a square column found by Crop Center, or to choose where a cube starts.

    With "Cube" ticked, the number of slices is fixed to the width of the (square)
    slices, so the result is a cube, and only the first slice is chosen.

    Non-modal, so the user can scroll through the slices in the main window to find where
    the range should start and end; the "Current slice" buttons copy the slice shown
    there. The caller therefore opens it with show() (not exec()) and reacts to its
    `accepted` signal.
    """

    def __init__(self, n_slices: int, height: int, width: int,
                 current_slice: Callable[[], int], parent=None):
        """
        Args:
            n_slices: number of Z slices in the volume.
            height, width: size of each slice in Y and X, in pixels.
            current_slice: function returning the slice index shown in the main window.
            parent: parent window.
        """
        super().__init__(parent)

        self.n_slices = n_slices
        self.height = height
        self.width = width
        self._current_slice = current_slice

        # Filled in by _accept() when the user clicks OK - stop is exclusive, like Python slicing.
        self.z_start = 0
        self.z_stop = n_slices

        self.setWindowTitle("Crop Z Range")
        self.setModal(False)  # non-modal: the slice slider in the main window stays usable
        self.setMinimumWidth(440)

        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        info_label = QLabel(
            f"Keep only the slices from - to (both included) of the {self.n_slices} slices "
            f"(0 - {self.n_slices - 1}).\n\n"
            "Tip: scroll through the slices in the main window while this dialog is open, "
            "and use 'Current slice' to copy the slice shown there."
        )
        info_label.setWordWrap(True)
        layout.addWidget(info_label)

        range_group = QGroupBox("Slices to Keep")
        grid = QGridLayout()

        self.from_spin = QSpinBox()
        self.from_spin.setRange(0, self.n_slices - 1)
        self.from_spin.setValue(0)
        from_button = QPushButton("Current slice")
        from_button.clicked.connect(lambda: self.from_spin.setValue(self._current_slice()))

        self.to_spin = QSpinBox()
        self.to_spin.setRange(0, self.n_slices - 1)
        self.to_spin.setValue(self.n_slices - 1)
        self.to_button = QPushButton("Current slice")
        self.to_button.clicked.connect(lambda: self.to_spin.setValue(self._current_slice()))

        grid.addWidget(QLabel("From slice:"), 0, 0)
        grid.addWidget(self.from_spin, 0, 1)
        grid.addWidget(from_button, 0, 2)
        grid.addWidget(QLabel("To slice:"), 1, 0)
        grid.addWidget(self.to_spin, 1, 1)
        grid.addWidget(self.to_button, 1, 2)
        range_group.setLayout(grid)
        layout.addWidget(range_group)

        # A cube needs square slices, and at least as many slices as the square is wide.
        side = self.width
        self.cube_check = QCheckBox(
            f"Cube: keep exactly {side} slices (the width of the slices), "
            f"giving a {side} x {side} x {side} cube"
        )
        if self.height != self.width:
            self.cube_check.setEnabled(False)
            self.cube_check.setToolTip(
                f"The slices are {self.width} x {self.height} - only square slices can make "
                "a cube (use Crop Center first)."
            )
        elif self.n_slices < side:
            self.cube_check.setEnabled(False)
            self.cube_check.setToolTip(f"A cube needs {side} slices, but there are only {self.n_slices}.")
        layout.addWidget(self.cube_check)

        self.result_label = QLabel()
        layout.addWidget(self.result_label)

        button_layout = QHBoxLayout()
        self.ok_button = QPushButton("OK")
        self.ok_button.clicked.connect(self._accept)
        cancel_button = QPushButton("Cancel")
        cancel_button.clicked.connect(self.reject)
        button_layout.addStretch()
        button_layout.addWidget(self.ok_button)
        button_layout.addWidget(cancel_button)
        layout.addLayout(button_layout)

        self.from_spin.valueChanged.connect(self._update)
        self.to_spin.valueChanged.connect(self._update)
        self.cube_check.toggled.connect(self._update)
        self._update()

    def _update(self):
        """Keep the range valid (to >= from; a fixed depth for a cube) and show the resulting size."""
        cube = self.cube_check.isChecked()

        # Signals blocked while the spin boxes are adjusted here, so these changes don't
        # call _update again.
        for spin in (self.from_spin, self.to_spin):
            spin.blockSignals(True)
        if cube:
            self.from_spin.setMaximum(self.n_slices - self.width)  # the cube must fit below
            self.to_spin.setMinimum(0)
            self.to_spin.setValue(self.from_spin.value() + self.width - 1)
        else:
            self.from_spin.setMaximum(self.n_slices - 1)
            self.to_spin.setMinimum(self.from_spin.value())  # also raises "to" if it was below "from"
        for spin in (self.from_spin, self.to_spin):
            spin.blockSignals(False)

        self.to_spin.setEnabled(not cube)
        self.to_button.setEnabled(not cube)

        start, stop = self.from_spin.value(), self.to_spin.value() + 1
        self.result_label.setText(
            f"Result: {self.width} x {self.height} x {stop - start} (X x Y x Z), "
            f"slices {start} - {stop - 1}"
        )

    def _accept(self):
        """Store the chosen range and close the dialog."""
        self.z_start = self.from_spin.value()
        self.z_stop = self.to_spin.value() + 1
        self.accept()

    def get_z_range(self) -> Tuple[int, int]:
        """(z_start, z_stop) of the slices to keep - z_stop exclusive, like Python slicing."""
        return self.z_start, self.z_stop
