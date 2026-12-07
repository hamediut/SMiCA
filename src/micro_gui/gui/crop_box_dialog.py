"""
Dialog for the Process > Cropping > Crop Box... settings.
"""

from typing import Callable, Optional, Tuple

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QFormLayout, QLabel, QPushButton,
    QGroupBox, QSpinBox, QCheckBox
)

# Smallest box kept in X and Y, in pixels: anything smaller is useless for the analyses -
# and a volume only 3 or 4 pixels wide would be mistaken for an RGB image when shown.
MIN_SIDE = 5
# Smallest number of Z slices kept: a single slice would turn the volume into a 2D image.
MIN_SLICES = 2


class CropBoxDialog(QDialog):
    """
    Choose a box to keep:

    - in X and Y, either a square centered in the image ("Center square" - only its side
      is chosen), or any box ("manual"), typed in or drawn on the image with the mouse;
    - for volumes, also a range of Z slices (from - to, both included), e.g. to cut the
      top or bottom off a column, or - with "Cube" - to choose where a cube starts.

    Non-modal, so the user can scroll through the slices, hover over the image and draw on
    it while choosing. The dialog only holds the numbers; the viewer shows the box on the
    image (box_changed tells it when to redraw) and passes rectangles drawn with the mouse
    back in with set_xy_box(). It opens the dialog with show() and reacts to `accepted`.

    All "to" values in the dialog are inclusive, matching the pixel positions shown when
    hovering over the image; the getters return Python-style exclusive stops.
    """

    box_changed = Signal()            # any setting changed - redraw the box on the image
    draw_mode_toggled = Signal(bool)  # the "Draw rectangle" button was switched on/off

    def __init__(self, height: int, width: int, n_slices: Optional[int] = None,
                 current_slice: Optional[Callable[[], int]] = None, parent=None):
        """
        Args:
            height, width: size of the image (each slice) in Y and X, in pixels.
            n_slices: number of Z slices - None for data without a Z axis (a 2D image, or
                a time series of 2D images), which hides the Z part of the dialog.
            current_slice: function returning the slice index shown in the main window,
                for the "Current slice" buttons. Only used with n_slices.
            parent: parent window.
        """
        super().__init__(parent)

        self.height = height
        self.width = width
        self.n_slices = n_slices
        self.has_z = n_slices is not None
        self._current_slice = current_slice or (lambda: 0)
        self._min_w = min(MIN_SIDE, width)
        self._min_h = min(MIN_SIDE, height)
        self._updating = False  # True while _update() adjusts the widgets itself

        self.setWindowTitle("Crop Box")
        self.setModal(False)  # non-modal: the main window (sliders, hover, drawing) stays usable
        self.setMinimumWidth(460)

        self._setup_ui()

    # ------------------------------------------------------------------------------

    def _spin(self, low: int, high: int, value: int) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(low, high)
        spin.setValue(value)
        spin.valueChanged.connect(self._update)
        return spin

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        text = ("Choose the box to keep. In X and Y: either a square centered in the image, or "
                "any box - type its corners, or draw it on the image.")
        if self.has_z:
            text += " Then choose the range of Z slices to keep."
        text += ("\n\nThe box is shown on the image while this dialog is open"
                 + (" (dashed on slices outside the Z range)." if self.has_z else "."))
        info_label = QLabel(text)
        info_label.setWordWrap(True)
        layout.addWidget(info_label)

        # --- X and Y --------------------------------------------------------------------
        xy_group = QGroupBox("Crop in X and Y")
        xy_layout = QVBoxLayout()

        self.center_check = QCheckBox("Center square (same width and height, centered in the image)")
        self.center_check.toggled.connect(self._update)
        xy_layout.addWidget(self.center_check)

        side_row = QFormLayout()
        largest_square = min(self.width, self.height)
        self.side_spin = self._spin(min(self._min_w, self._min_h), largest_square, largest_square)
        self.side_spin.setSuffix(" px")
        side_row.addRow("Side (width = height):", self.side_spin)
        xy_layout.addLayout(side_row)

        manual_grid = QGridLayout()
        self.x_from = self._spin(0, self.width - self._min_w, 0)
        self.x_to = self._spin(self._min_w - 1, self.width - 1, self.width - 1)
        self.y_from = self._spin(0, self.height - self._min_h, 0)
        self.y_to = self._spin(self._min_h - 1, self.height - 1, self.height - 1)
        manual_grid.addWidget(QLabel("X from:"), 0, 0)
        manual_grid.addWidget(self.x_from, 0, 1)
        manual_grid.addWidget(QLabel("to:"), 0, 2)
        manual_grid.addWidget(self.x_to, 0, 3)
        manual_grid.addWidget(QLabel("Y from:"), 1, 0)
        manual_grid.addWidget(self.y_from, 1, 1)
        manual_grid.addWidget(QLabel("to:"), 1, 2)
        manual_grid.addWidget(self.y_to, 1, 3)
        xy_layout.addLayout(manual_grid)

        self.draw_button = QPushButton("Draw rectangle")
        self.draw_button.setCheckable(True)
        self.draw_button.setToolTip(
            "While this is pressed: drag on the image to draw a new box, drag inside the box "
            "to move it, or drag its edges and corners to resize it. The numbers above follow."
        )
        self.draw_button.toggled.connect(self.draw_mode_toggled.emit)
        xy_layout.addWidget(self.draw_button)

        xy_group.setLayout(xy_layout)
        layout.addWidget(xy_group)

        # --- Z --------------------------------------------------------------------------
        if self.has_z:
            z_group = QGroupBox("Slices to Keep (Z)")
            z_layout = QVBoxLayout()
            grid = QGridLayout()
            self.z_from = self._spin(0, self.n_slices - MIN_SLICES, 0)
            self.z_to = self._spin(MIN_SLICES - 1, self.n_slices - 1, self.n_slices - 1)
            from_button = QPushButton("Current slice")
            from_button.clicked.connect(lambda: self.z_from.setValue(self._current_slice()))
            self.z_to_button = QPushButton("Current slice")
            self.z_to_button.clicked.connect(lambda: self.z_to.setValue(self._current_slice()))
            grid.addWidget(QLabel("From slice:"), 0, 0)
            grid.addWidget(self.z_from, 0, 1)
            grid.addWidget(from_button, 0, 2)
            grid.addWidget(QLabel("To slice:"), 1, 0)
            grid.addWidget(self.z_to, 1, 1)
            grid.addWidget(self.z_to_button, 1, 2)
            z_layout.addLayout(grid)

            self.cube_check = QCheckBox()
            self.cube_check.toggled.connect(self._update)
            z_layout.addWidget(self.cube_check)
            z_group.setLayout(z_layout)
            layout.addWidget(z_group)

        self.result_label = QLabel()
        self.result_label.setWordWrap(True)
        layout.addWidget(self.result_label)

        button_layout = QHBoxLayout()
        self.ok_button = QPushButton("OK")
        self.ok_button.clicked.connect(self.accept)
        cancel_button = QPushButton("Cancel")
        cancel_button.clicked.connect(self.reject)
        button_layout.addStretch()
        button_layout.addWidget(self.ok_button)
        button_layout.addWidget(cancel_button)
        layout.addLayout(button_layout)

        self._update()

    # ------------------------------------------------------------------------------

    def _update(self, *_):
        """
        Keep every value valid after any change, enable what applies, show the result -
        then tell the viewer to redraw the box (box_changed).
        """
        if self._updating:
            return  # a change made by this method itself
        self._updating = True
        try:
            center = self.center_check.isChecked()
            self.side_spin.setEnabled(center)
            for widget in (self.x_from, self.x_to, self.y_from, self.y_to, self.draw_button):
                widget.setEnabled(not center)
            if center:
                self.draw_button.setChecked(False)  # drawing only makes sense for a manual box
                # Show the centered square's coordinates in the (disabled) manual fields, so
                # unticking "Center square" starts from it.
                side = self.side_spin.value()
                x_start = (self.width - side) // 2
                y_start = (self.height - side) // 2
                self.x_to.setMinimum(0)
                self.y_to.setMinimum(0)
                self.x_from.setValue(x_start)
                self.x_to.setValue(x_start + side - 1)
                self.y_from.setValue(y_start)
                self.y_to.setValue(y_start + side - 1)
            # "to" stays at least the minimum size above "from" (this also raises "to" if needed).
            self.x_to.setMinimum(self.x_from.value() + self._min_w - 1)
            self.y_to.setMinimum(self.y_from.value() + self._min_h - 1)

            x_start, y_start, x_stop, y_stop = self.get_xy_box()
            box_w, box_h = x_stop - x_start, y_stop - y_start

            if self.has_z:
                # A cube needs a square box in X/Y, and at least that many slices.
                can_cube = box_w == box_h and self.n_slices >= box_w
                self.cube_check.setEnabled(can_cube)
                if not can_cube:
                    self.cube_check.setChecked(False)
                    self.cube_check.setText("Cube (needs a square box in X and Y, e.g. Center square)")
                else:
                    self.cube_check.setText(
                        f"Cube: keep exactly {box_w} slices (the width of the box), "
                        f"giving a {box_w} x {box_w} x {box_w} cube"
                    )
                cube = self.cube_check.isChecked()
                if cube:
                    self.z_from.setMaximum(self.n_slices - box_w)  # the cube must fit below
                    self.z_to.setMinimum(0)
                    self.z_to.setValue(self.z_from.value() + box_w - 1)
                else:
                    self.z_from.setMaximum(self.n_slices - MIN_SLICES)
                    self.z_to.setMinimum(self.z_from.value() + MIN_SLICES - 1)
                self.z_to.setEnabled(not cube)
                self.z_to_button.setEnabled(not cube)

            size = f"{box_w} x {box_h}"
            where = f"X {x_start} - {x_stop - 1}, Y {y_start} - {y_stop - 1}"
            if self.has_z:
                z_start, z_stop = self.get_z_range()
                size += f" x {z_stop - z_start} (X x Y x Z)"
                where += f", Z {z_start} - {z_stop - 1}"
            else:
                size += " (X x Y)"
            self.result_label.setText(f"Result: {size}\n{where}")
        finally:
            self._updating = False
        self.box_changed.emit()

    def set_xy_box(self, x_start: int, y_start: int, x_stop: int, y_stop: int):
        """
        Set the manual box in X/Y (stops exclusive) - e.g. a rectangle drawn on the image.
        A box below the minimum size is widened to it; ignored while "Center square" is on.
        """
        if self.center_check.isChecked():
            return
        boxes = []
        for start, stop, size, minimum in ((x_start, x_stop, self.width, self._min_w),
                                           (y_start, y_stop, self.height, self._min_h)):
            start, stop = max(0, min(start, size)), max(0, min(stop, size))
            if stop - start < minimum:
                stop = min(size, start + minimum)
                start = stop - minimum
            boxes.append((start, stop))
        (x_start, x_stop), (y_start, y_stop) = boxes

        self._updating = True
        try:
            # Lift the "to >= from" rule while both ends change, so neither is clamped
            # against the other's old value; _update() below restores it.
            self.x_to.setMinimum(0)
            self.y_to.setMinimum(0)
            self.x_from.setValue(x_start)
            self.x_to.setValue(x_stop - 1)
            self.y_from.setValue(y_start)
            self.y_to.setValue(y_stop - 1)
        finally:
            self._updating = False
        self._update()

    # ------------------------------------------------------------------------------

    def get_xy_box(self) -> Tuple[int, int, int, int]:
        """(x_start, y_start, x_stop, y_stop) of the box in X/Y - stops exclusive."""
        return (self.x_from.value(), self.y_from.value(),
                self.x_to.value() + 1, self.y_to.value() + 1)

    def get_z_range(self) -> Optional[Tuple[int, int]]:
        """(z_start, z_stop) of the slices to keep - z_stop exclusive - or None without a Z axis."""
        if not self.has_z:
            return None
        return self.z_from.value(), self.z_to.value() + 1
