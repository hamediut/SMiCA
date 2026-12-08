"""
Dialog for configuring the Chord Length calculation across a stack (Z-slices of a volume,
a 2D time series, or a time series of 3D volumes) - the "evolution" counterpart to
ChordLengthSettingsDialog.
"""

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QSpinBox, QDoubleSpinBox, QComboBox, QPushButton, QGroupBox, QFormLayout
)


class ChordLengthEvolutionSettingsDialog(QDialog):
    """
    Lets the user pick a step size (skip slices for speed) and direction, plus the same
    num_points and pixel/voxel size + unit as the single-image dialog. Which SPECIFIC
    slices get overlaid in the distribution plot, and its bins, are decided later,
    interactively, in the plot window - not here (this dialog only controls what gets
    COMPUTED, and the unit it is shown in).
    """

    def __init__(self, n_slices : int, axis_label: str = "slice", parent = None):
        super().__init__(parent)

        self.n_slices = n_slices
        self.axis_label = axis_label

        # Will hold the chosen values after OK - None means "dialog was cancelled"
        self.step = None
        self.reverse_direction = None
        self.num_points = None
        self.resolution = None
        self.unit = None

        self.setWindowTitle("Chord Length Evolution Settings")
        self.setModal(True)
        self.setMinimumWidth(380)

        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        info_label = QLabel(
            f"Computes the chord length of the foreground phase independently on every "
            f"{self.axis_label} ({self.n_slices} total)."
        
        )

        info_label.setWordWrap(True)
        layout.addWidget(info_label)

        # --- step + direction: copied from SliceEvolutionSettingsDialog verbatim ---

        step_row = QHBoxLayout()
        step_row.addWidget(QLabel(f"Use every Nth {self.axis_label}:"))
        self.step_spinbox = QSpinBox()
        self.step_spinbox.setRange(1, max(1, self.n_slices -1))
        self.step_spinbox.setValue(1)
        self.step_spinbox.setToolTip(f"1 = every {self.axis_label}; 5 = every 5th, etc.")
        step_row.addWidget(self.step_spinbox)
        layout.addLayout(step_row)

        direction_row = QHBoxLayout()
        direction_row.addWidget(QLabel(f"Direction"))
        self.direction_combo = QComboBox()
        self.direction_combo.addItem(f"First -> Last {self.axis_label}", userData=False)
        self.direction_combo.addItem(f"Last -> First {self.axis_label}", userData=True)
        direction_row.addWidget(self.direction_combo, stretch = 1)
        layout.addLayout(direction_row)

        # --- num_points + pixel size/unit: same fields as ChordLengthSettingsDialog --

        setting_group = QGroupBox("Chord Length Settings")
        form_layout = QFormLayout()

        self.num_points_spinbox = QSpinBox()
        self.num_points_spinbox.setRange(2, 20)
        self.num_points_spinbox.setValue(2)
        self.num_points_spinbox.setToolTip(
            "Number of small-r S2 samples used to fit the slope at r=0 - keep at 2 (see "
            "chord_length_from_S2's docstring)."
        )
        form_layout.addRow("num_points (S2 slope fit):", self.num_points_spinbox)


        # Pixel/voxel size + unit: the same fields as the Minkowski settings. The chords are
        # measured in pixels; the result windows multiply every length by this size.
        self.resolution_spinbox = QDoubleSpinBox()
        self.resolution_spinbox.setRange(0.0001, 100000.0)
        self.resolution_spinbox.setDecimals(4)
        self.resolution_spinbox.setValue(1.0)
        self.resolution_spinbox.setToolTip(
            "Physical size of one pixel/voxel (isotropic). Chord lengths are shown in this "
            "unit - leave at 1.0 with 'pixels/voxels' for results in pixel/voxel units."
        )
        form_layout.addRow("Pixel/voxel size:", self.resolution_spinbox)

        self.unit_combo = QComboBox()
        self.unit_combo.addItems(['\u00b5m', 'mm', 'nm', 'pixels/voxels'])
        self.unit_combo.setToolTip(
            "Physical unit the pixel/voxel size above is expressed in - a label for the plot "
            "axes and CSV columns, no conversion is applied."
        )
        form_layout.addRow("Unit:", self.unit_combo)

        setting_group.setLayout(form_layout)

        layout.addWidget(setting_group)

        button_layout = QHBoxLayout()
        self.ok_button = QPushButton("OK")
        self.ok_button.clicked.connect(self._accept)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)
        button_layout.addStretch()
        button_layout.addWidget(self.ok_button)
        button_layout.addWidget(self.cancel_button)
        layout.addLayout(button_layout)

    def _accept(self):
        """No validation needed here - every field is already range/choice-constrained."""
        self.step = self.step_spinbox.value()
        self.reverse_direction =  self.direction_combo.currentData()
        self.num_points = self.num_points_spinbox.value()
        self.resolution = self.resolution_spinbox.value()
        self.unit = self.unit_combo.currentText()
        self.accept()

    def get_step(self):
        return self.step
    
    def get_reverse_direction(self):
        return self.reverse_direction

    def get_num_points(self):
        return self.num_points

    def get_resolution(self):
        """Pixel/voxel size, in the unit from get_unit()."""
        return self.resolution

    def get_unit(self):
        return self.unit





        




