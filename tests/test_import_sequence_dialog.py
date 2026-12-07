"""
Tests for ImportSequenceDialog's "a subfolder of 2D slices" mode (File > Import Time Series).

Runs the real dialog without showing it (Qt's offscreen platform). The folder picker and
the "remember last folder" settings are replaced, so the tests never open a window or
change the user's saved settings, and message boxes are recorded instead of shown.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before the QApplication exists

import numpy as np
import pytest
import tifffile
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from src.micro_gui.gui import import_sequence_dialog as dialog_module
from src.micro_gui.gui.import_sequence_dialog import ImportSequenceDialog
from src.micro_gui.utils.image_utils import load_volume


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def messages(monkeypatch):
    """Record message boxes instead of showing them (a shown one would block the test).
    Questions are answered with `messages.answer` (Yes by default)."""

    class Recorder(list):
        answer = QMessageBox.Yes

    recorded = Recorder()

    def warning(parent, title, text, *args):
        recorded.append(("warning", title))
        return QMessageBox.Ok

    def question(parent, title, text, *args):
        recorded.append(("question", title))
        return recorded.answer

    monkeypatch.setattr(dialog_module.QMessageBox, "warning", staticmethod(warning))
    monkeypatch.setattr(dialog_module.QMessageBox, "question", staticmethod(question))
    return recorded


@pytest.fixture
def parent_folder(tmp_path):
    """
    A parent folder with 3 time steps, one subfolder each. The subfolder names sort
    differently alphabetically (t_0, t_10, t_5) than by number (0, 5, 10), and so do the
    slice names inside (slice_1, slice_10, slice_2 vs 1, 2, 10). Every pixel of a slice
    holds 100 * time step + slice number, so the loaded order can be checked.
    """
    for t in (0, 5, 10):
        folder = tmp_path / f"t_{t}"
        folder.mkdir()
        for z in (1, 2, 10):
            tifffile.imwrite(folder / f"slice_{z}.tif", np.full((4, 6), 100 * t + z, dtype=np.uint16))
    return tmp_path


def open_dialog(monkeypatch, folder):
    """A Time Series import dialog that has just 'browsed' to `folder`."""
    monkeypatch.setattr(dialog_module, "suggested_open_dir", lambda: "")
    monkeypatch.setattr(dialog_module, "remember_open_dir", lambda path: None)
    monkeypatch.setattr(dialog_module.QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *args: str(folder)))
    dialog = ImportSequenceDialog(ask_file_type=True)
    dialog._browse_folder()
    return dialog


def table_column(dialog, column):
    return [dialog.preview_table.item(row, column).text() for row in range(dialog.preview_table.rowCount())]


def test_parent_folder_switches_to_subfolder_mode(qapp, monkeypatch, messages, parent_folder):
    dialog = open_dialog(monkeypatch, parent_folder)

    assert dialog.radio_folders.isChecked()
    assert table_column(dialog, 1) == ["t_0", "t_5", "t_10"]   # sorted by number, not name
    assert table_column(dialog, 3) == ["3", "3", "3"]          # slices per subfolder
    assert dialog.ok_button.isEnabled()
    assert messages == []


def test_ok_returns_one_slice_list_per_time_step_in_z_order(qapp, monkeypatch, messages, parent_folder):
    dialog = open_dialog(monkeypatch, parent_folder)
    dialog.low_memory_checkbox.setChecked(True)
    dialog._accept()

    assert dialog.result() == ImportSequenceDialog.Accepted
    assert dialog.get_is_3d_volumes() and dialog.get_low_memory_mode()
    assert dialog.get_sorted_values() == [0, 5, 10]

    sources = dialog.get_volume_sources()
    assert [os.path.basename(p) for p in sources[0]] == ["slice_1.tif", "slice_2.tif", "slice_10.tif"]

    volume = load_volume(sources[1])  # time step 5
    assert volume.shape == (3, 4, 6)
    assert volume[:, 0, 0].tolist() == [501, 502, 510]


def test_ok_does_not_list_the_subfolders_again(qapp, monkeypatch, messages, parent_folder):
    # Listing a folder can take a minute on a slow network share, so OK must reuse the
    # file names listed during the scan.
    dialog = open_dialog(monkeypatch, parent_folder)

    def no_listing(*args):
        raise AssertionError("a folder was listed again")
    monkeypatch.setattr(dialog_module, "list_tiff_files", no_listing)
    monkeypatch.setattr(dialog_module, "list_slice_folders", no_listing)
    monkeypatch.setattr(dialog_module.os, "listdir", no_listing)

    dialog._accept()
    assert dialog.result() == ImportSequenceDialog.Accepted
    assert [len(paths) for paths in dialog.get_volume_sources()] == [3, 3, 3]


def test_unchecked_subfolders_are_left_out(qapp, monkeypatch, messages, parent_folder):
    dialog = open_dialog(monkeypatch, parent_folder)
    dialog.preview_table.item(1, 0).setCheckState(Qt.Unchecked)  # t_5
    dialog._accept()

    assert dialog.get_sorted_values() == [0, 10]
    assert len(dialog.get_volume_sources()) == 2


def test_different_slice_counts_need_low_memory_mode(qapp, monkeypatch, messages, parent_folder):
    tifffile.imwrite(parent_folder / "t_5" / "slice_11.tif", np.zeros((4, 6), dtype=np.uint16))
    dialog = open_dialog(monkeypatch, parent_folder)
    assert table_column(dialog, 3) == ["3", "4", "3"]

    # Without low-memory mode the volumes would have to be stacked - refused up front.
    dialog._accept()
    assert messages == [("warning", "Different Slice Counts")]
    assert dialog.result() != ImportSequenceDialog.Accepted
    assert dialog.get_volume_sources() is None

    # In low-memory mode the user is asked, and "No" keeps the dialog open.
    dialog.low_memory_checkbox.setChecked(True)
    messages.answer = QMessageBox.No
    dialog._accept()
    assert messages[-1] == ("question", "Different Slice Counts")
    assert dialog.result() != ImportSequenceDialog.Accepted

    messages.answer = QMessageBox.Yes
    dialog._accept()
    assert dialog.result() == ImportSequenceDialog.Accepted
    assert [len(paths) for paths in dialog.get_volume_sources()] == [3, 4, 3]


def test_switching_back_to_files_rescans_the_folder(qapp, monkeypatch, messages, parent_folder):
    dialog = open_dialog(monkeypatch, parent_folder)
    dialog.radio_3d.setChecked(True)  # the parent folder has no TIFF files of its own

    assert messages == [("warning", "No Images Found")]
    assert dialog.preview_table.rowCount() == 0
    assert not dialog.ok_button.isEnabled()
    assert not dialog.slice_sort_row.isVisibleTo(dialog)
