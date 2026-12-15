"""
Dialog for Process > Remove Speckles: which isolated specks to clean out of the binary
image - foreground specks to remove, background specks to fill - and the connectivity.
The cleaning itself is in processing/speckles.py.
"""

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QCheckBox, QSpinBox,
    QComboBox, QPushButton, QGroupBox, QGridLayout
)

from ..processing.speckles import CONNECTIVITIES, SpeckleSettings

# Largest speck size that can be chosen. A 3D volume is cleaned in blocks of slices, each
# labelled with this many extra slices on both sides (see processing/speckles.py), so a
# larger size needs more memory and time.
MAX_SPECKLE_SIZE = 100


class SpeckleRemovalDialog(QDialog):
    """
    Settings for Process > Remove Speckles. By default both steps are on with a size of
    1, i.e. isolated single voxels of either phase are cleaned, with face connectivity.

    is_3d: a 3D volume (voxels, 6/26 neighbours) rather than 2D images (pixels, 4/8).
    note: optional extra text under the description, e.g. that a 4D time series is
        cleaned time step by time step.
    """

    def __init__(self, is_3d: bool = True, note: str = "", parent=None):
        super().__init__(parent)
        self.is_3d = is_3d
        self.note = note
        self.settings = None

        self.setWindowTitle("Remove Speckles")
        self.setModal(True)
        self.setMinimumWidth(460)

        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        units = "voxels" if self.is_3d else "pixels"

        info_label = QLabel(
            f"Clean isolated specks (segmentation noise) out of the binary image. Every "
            f"calculation afterwards uses the cleaned image. Each isolated speck adds +1 to "
            f"the Euler characteristic, a one-{units[:-1]} chord to the chord lengths and a "
            f"component to Connected Components."
        )
        info_label.setWordWrap(True)
        layout.addWidget(info_label)
        if self.note:
            note_label = QLabel(self.note)
            note_label.setWordWrap(True)
            layout.addWidget(note_label)

        settings_group = QGroupBox("Speckles")
        grid = QGridLayout()

        self.foreground_check = QCheckBox("Remove foreground (1) specks up to:")
        self.foreground_check.setToolTip(
            f"Isolated objects of the foreground phase with at most this many {units} "
            "become background (0)."
        )
        self.foreground_spin = self._size_spinbox(units)

        self.background_check = QCheckBox("Fill background (0) specks up to:")
        self.background_check.setToolTip(
            f"Isolated objects of the background phase with at most this many {units}, "
            "enclosed by the foreground, become foreground (1). Runs after the foreground "
            "specks are removed."
        )
        self.background_spin = self._size_spinbox(units)

        for row, (check, spin) in enumerate([(self.foreground_check, self.foreground_spin),
                                             (self.background_check, self.background_spin)]):
            check.setChecked(True)
            check.toggled.connect(spin.setEnabled)
            check.toggled.connect(self._update_ok_button)
            grid.addWidget(check, row, 0)
            grid.addWidget(spin, row, 1)

        # Item i <-> processing.speckles.CONNECTIVITIES[i]
        self.connectivity_combo = QComboBox()
        if self.is_3d:
            self.connectivity_combo.addItems(["6 (face)", "26 (face + edge + corner)"])
            other_rule = "26 neighbours with 6 (face), 6 neighbours with 26"
        else:
            self.connectivity_combo.addItems(["4 (face)", "8 (face + corner)"])
            other_rule = "8 neighbours with 4 (face), 4 neighbours with 8"
        self.connectivity_combo.setToolTip(
            f"Which {units} make up one object of the foreground. Face is how the Minkowski "
            f"Euler characteristic and the SMD cluster functions count separate objects. "
            f"Background specks are found with the other rule ({other_rule}), the way the "
            f"Euler characteristic counts holes and cavities."
        )
        grid.addWidget(QLabel("Foreground connectivity:"), 2, 0)
        grid.addWidget(self.connectivity_combo, 2, 1)

        settings_group.setLayout(grid)
        layout.addWidget(settings_group)

        button_layout = QHBoxLayout()
        self.ok_button = QPushButton("OK")
        self.ok_button.clicked.connect(self._accept)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)
        button_layout.addStretch()
        button_layout.addWidget(self.ok_button)
        button_layout.addWidget(self.cancel_button)
        layout.addLayout(button_layout)

    @staticmethod
    def _size_spinbox(units: str) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(1, MAX_SPECKLE_SIZE)
        # "1 voxel", "2 voxels", ...
        spin.valueChanged.connect(lambda n: spin.setSuffix(f" {units[:-1] if n == 1 else units}"))
        spin.setValue(1)
        spin.setSuffix(f" {units[:-1]}")
        spin.setToolTip(
            f"1: only single isolated {units}. Larger values also clean specks of a few "
            f"{units} (at most {MAX_SPECKLE_SIZE})."
        )
        return spin

    def _update_ok_button(self):
        """OK needs at least one of the two steps."""
        self.ok_button.setEnabled(self.foreground_check.isChecked() or self.background_check.isChecked())

    def _accept(self):
        self.settings = SpeckleSettings(
            foreground_max_size=self.foreground_spin.value() if self.foreground_check.isChecked() else 0,
            background_max_size=self.background_spin.value() if self.background_check.isChecked() else 0,
            connectivity=CONNECTIVITIES[self.connectivity_combo.currentIndex()],
        )
        self.accept()

    def get_settings(self) -> SpeckleSettings:
        return self.settings
