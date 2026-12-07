"""
Tests for the Process > Cropping > Crop Box... dialog (run offscreen, never shown).
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before the QApplication exists

import pytest
from PySide6.QtWidgets import QApplication

from src.micro_gui.gui.crop_box_dialog import MIN_SIDE, MIN_SLICES, CropBoxDialog


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_default_keeps_everything(qapp):
    dialog = CropBoxDialog(60, 80, n_slices=100)
    assert dialog.get_xy_box() == (0, 0, 80, 60)
    assert dialog.get_z_range() == (0, 100)


def test_center_square_is_centered_and_only_its_side_is_chosen(qapp):
    dialog = CropBoxDialog(60, 80, n_slices=100)
    dialog.center_check.setChecked(True)
    dialog.side_spin.setValue(40)

    assert dialog.get_xy_box() == (20, 10, 60, 50)  # (80 - 40) / 2 = 20, (60 - 40) / 2 = 10
    assert not dialog.x_from.isEnabled() and not dialog.draw_button.isEnabled()

    # Unticking starts the manual box from the centered square.
    dialog.center_check.setChecked(False)
    assert dialog.get_xy_box() == (20, 10, 60, 50) and dialog.x_from.isEnabled()


def test_manual_box_keeps_the_minimum_size(qapp):
    dialog = CropBoxDialog(60, 80)
    dialog.x_from.setValue(30)
    dialog.x_to.setValue(10)   # below "from" - raised to the smallest allowed box
    x_start, _, x_stop, _ = dialog.get_xy_box()
    assert (x_start, x_stop - x_start) == (30, MIN_SIDE)


def test_drawn_rectangle_sets_the_manual_box(qapp):
    dialog = CropBoxDialog(60, 80, n_slices=100)
    changes = []
    dialog.box_changed.connect(lambda: changes.append(dialog.get_xy_box()))

    dialog.set_xy_box(12, 5, 52, 45)
    assert dialog.get_xy_box() == (12, 5, 52, 45)
    assert changes[-1] == (12, 5, 52, 45)  # the viewer is told to redraw

    dialog.set_xy_box(78, 3, 79, 4)       # a tiny box at the edge is widened, inside the image
    assert dialog.get_xy_box() == (75, 3, 80, 8)


def test_drawn_rectangle_ignored_for_center_square(qapp):
    dialog = CropBoxDialog(60, 80)
    dialog.center_check.setChecked(True)
    before = dialog.get_xy_box()
    dialog.set_xy_box(0, 0, 10, 10)
    assert dialog.get_xy_box() == before


def test_center_square_switches_drawing_off(qapp):
    dialog = CropBoxDialog(60, 80)
    toggles = []
    dialog.draw_mode_toggled.connect(toggles.append)
    dialog.draw_button.setChecked(True)
    dialog.center_check.setChecked(True)
    assert toggles == [True, False]


def test_cube_follows_the_square_side(qapp):
    dialog = CropBoxDialog(60, 80, n_slices=100, current_slice=lambda: 90)
    assert not dialog.cube_check.isEnabled()  # 80 x 60 is not square

    dialog.center_check.setChecked(True)
    dialog.side_spin.setValue(40)
    dialog.cube_check.setChecked(True)
    dialog.z_from.setValue(10)
    assert dialog.get_z_range() == (10, 50)  # 40 slices, like the 40 x 40 square

    dialog.side_spin.setValue(30)             # a smaller square -> a smaller cube
    assert dialog.get_z_range() == (10, 40)

    dialog.z_from.setValue(dialog._current_slice())  # 90: clamped so the cube still fits
    assert dialog.get_z_range() == (70, 100)

    dialog.center_check.setChecked(False)
    dialog.set_xy_box(0, 0, 50, 30)           # no longer square -> no cube
    assert not dialog.cube_check.isEnabled() and not dialog.cube_check.isChecked()


def test_z_range_keeps_at_least_two_slices(qapp):
    dialog = CropBoxDialog(60, 80, n_slices=100)
    dialog.z_from.setValue(99)                # at most n - MIN_SLICES
    dialog.z_to.setValue(0)
    z_start, z_stop = dialog.get_z_range()
    assert z_stop - z_start == MIN_SLICES and z_stop <= 100


def test_no_z_part_for_2d_data(qapp):
    dialog = CropBoxDialog(60, 80, n_slices=None)
    assert dialog.get_z_range() is None
    assert not hasattr(dialog, "z_from")
    assert "Z" not in dialog.result_label.text()
