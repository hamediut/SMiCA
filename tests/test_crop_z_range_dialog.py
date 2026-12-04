"""
Tests for the Process > Cropping > Crop Z Range... dialog (run offscreen, never shown).
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before the QApplication exists

import pytest
from PySide6.QtWidgets import QApplication

from src.micro_gui.gui.crop_z_range_dialog import CropZRangeDialog


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_default_keeps_every_slice(qapp):
    dialog = CropZRangeDialog(100, 40, 40, current_slice=lambda: 0)
    dialog._accept()
    assert dialog.get_z_range() == (0, 100)


def test_from_to_are_inclusive_and_to_never_below_from(qapp):
    dialog = CropZRangeDialog(100, 40, 40, current_slice=lambda: 0)
    dialog.from_spin.setValue(30)
    dialog.to_spin.setValue(10)          # below "from" - raised to "from"
    assert dialog.to_spin.value() == 30
    dialog.to_spin.setValue(59)
    dialog._accept()
    assert dialog.get_z_range() == (30, 60)


def test_cube_fixes_the_depth_to_the_width(qapp):
    dialog = CropZRangeDialog(100, 40, 40, current_slice=lambda: 75)
    dialog.cube_check.setChecked(True)
    assert not dialog.to_spin.isEnabled()

    dialog.from_spin.setValue(20)
    dialog._accept()
    assert dialog.get_z_range() == (20, 60)  # 40 slices, like the 40 x 40 slices

    # The cube must fit: "Current slice" 75 is clamped so that 40 slices remain below it.
    dialog.from_spin.setValue(dialog._current_slice())
    assert dialog.from_spin.value() == 60
    dialog._accept()
    assert dialog.get_z_range() == (60, 100)


def test_cube_needs_square_slices_and_enough_of_them(qapp):
    assert not CropZRangeDialog(100, 40, 50, current_slice=lambda: 0).cube_check.isEnabled()
    assert not CropZRangeDialog(30, 40, 40, current_slice=lambda: 0).cube_check.isEnabled()
    assert CropZRangeDialog(40, 40, 40, current_slice=lambda: 0).cube_check.isEnabled()
