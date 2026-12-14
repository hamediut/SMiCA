"""
Tests for the Minkowski functionals (analysis/minkowski.py) and the labels of the area/volume
fraction in the results table and the evolution plot/CSV (gui/minkowski_*). The windows run
offscreen; the save dialog and the "remember last folder" setting are replaced.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before the QApplication exists

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication
from skimage.morphology import ball, disk

from src.micro_gui.analysis import minkowski
from src.micro_gui.analysis.minkowski import minkowski_2d, minkowski_3d
from src.micro_gui.gui import minkowski_evolution_plot_window
from src.micro_gui.gui.minkowski_evolution_plot_window import MinkowskiEvolutionPlotWindow
from src.micro_gui.gui.minkowski_results_dialog import MinkowskiResultsDialog


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


# ---- area / volume = number of foreground pixels / voxels ----

def test_area_fraction_is_the_phase_fraction_2d():
    image = (np.random.default_rng(0).random((60, 70)) < 0.3).astype(np.uint8)
    result = minkowski_2d(image, res=2.0)
    assert result['area'] == image.sum() * 4.0
    assert result['area_fraction'] == pytest.approx(image.mean())


def test_last_row_and_column_count_too():
    """QuantImPy's own area leaves them out (an all-foreground 40x40 image gave 39x39)."""
    assert minkowski_2d(np.ones((40, 40), np.uint8))['area_fraction'] == 1.0
    image = np.zeros((40, 40), np.uint8)
    image[39, 39] = 1
    assert minkowski_2d(image)['area'] == 1.0
    assert minkowski_3d(np.ones((20, 20, 20), np.uint8))['volume_fraction'] == 1.0


def test_volume_fraction_is_the_phase_fraction_3d():
    volume = (np.random.default_rng(1).random((30, 25, 20)) < 0.4).astype(np.uint8)
    result = minkowski_3d(volume, res=0.5)
    assert result['volume'] == pytest.approx(volume.sum() * 0.125)
    assert result['volume_fraction'] == pytest.approx(volume.mean())


def test_every_nonzero_value_is_foreground():
    image = np.zeros((20, 20), np.uint8)
    image[2:5, 2:5] = 255
    assert minkowski_2d(image)['area'] == 9


def test_perimeter_and_euler_still_come_from_quantimpy():
    image = np.zeros((128, 128), np.uint8)
    image[16:113, 16:113] = disk(48)
    result = minkowski_2d(image)
    assert result['perimeter'] == pytest.approx(2 * np.pi * 48, rel=0.01)
    assert result['euler'] == pytest.approx(1.0)
    image[50:80, 50:80] = 0   # a hole: one object minus one hole
    assert minkowski_2d(image)['euler'] == pytest.approx(0.0, abs=1e-9)


def test_3d_in_chunks_gives_the_whole_volume_result(monkeypatch):
    """QuantImPy crashes above 2**31 voxels, so minkowski_3d passes it Z-chunks that
    share one slice. Forcing 16-slice chunks on a small volume (5 chunks) must give
    the same result as a single QuantImPy call on the whole volume."""
    rng = np.random.default_rng(4)
    volume = np.zeros((70, 40, 40), np.uint8)
    for z, y, x in rng.integers(6, [64, 34, 34], size=(12, 3)):  # 12 overlapping balls
        volume[z - 5:z + 6, y - 5:y + 6, x - 5:x + 6] |= ball(5)
    whole = minkowski_3d(volume, res=0.5)  # 64,000 voxels: one chunk

    monkeypatch.setattr(minkowski, "_MAX_CHUNK_VOXELS", 16 * 40 * 40)
    chunked = minkowski_3d(volume, res=0.5)
    for key, value in whole.items():
        assert chunked[key] == pytest.approx(value, rel=1e-12), key


# ---- labels ----

@pytest.mark.parametrize("is_3d, label", [(False, "Area fraction (phase fraction)"),
                                          (True, "Volume fraction (phase fraction)")])
def test_results_table_says_phase_fraction(qapp, is_3d, label):
    image = np.ones((4, 10, 10), np.uint8) if is_3d else np.eye(10, dtype=np.uint8)
    result = minkowski_3d(image) if is_3d else minkowski_2d(image)
    dialog = MinkowskiResultsDialog(result, "px", is_3d=is_3d)
    labels = [dialog.table.item(row, 0).text() for row in range(dialog.table.rowCount())]
    assert label in labels
    dialog.close()


def _export_evolution_csv(window, csv_path, monkeypatch):
    """File > Export All Data as CSV to csv_path; returns the rows split at ';'."""
    monkeypatch.setattr(minkowski_evolution_plot_window, "suggested_save_path", lambda name: name)
    monkeypatch.setattr(minkowski_evolution_plot_window, "remember_save_dir", lambda path: None)
    monkeypatch.setattr(minkowski_evolution_plot_window.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *args: (str(csv_path), "")))
    window.export_csv()
    return [row.split(";") for row in csv_path.read_text(encoding="utf-8").splitlines()]


def test_evolution_plot_and_csv_say_phase_fraction(qapp, tmp_path, monkeypatch):
    frames = (np.random.default_rng(2).random((3, 30, 30)) < 0.3).astype(np.uint8)
    results = [minkowski_2d(frame) for frame in frames]
    window = MinkowskiEvolutionPlotWindow([0, 1, 2], results, "px", is_3d=False, axis_label="time step")
    try:
        area_figure = window._figures['area']
        assert area_figure.axes[1].get_ylabel() == "Area Fraction (Phase Fraction)"

        rows = _export_evolution_csv(window, tmp_path / "evolution.csv", monkeypatch)
        assert rows[0] == ["time step", "area", "perimeter", "euler",
                           "area_fraction (phase fraction)", "specific_perimeter", "specific_euler"]
        fractions = [float(row[4]) for row in rows[1:]]
        np.testing.assert_allclose(fractions, frames.mean(axis=(1, 2)), atol=1e-6)
    finally:
        window.close()


def test_3d_evolution_plot_and_csv_say_volume_fraction(qapp, tmp_path, monkeypatch):
    volumes = (np.random.default_rng(3).random((2, 12, 12, 12)) < 0.4).astype(np.uint8)
    results = [minkowski_3d(volume) for volume in volumes]
    window = MinkowskiEvolutionPlotWindow([0, 1], results, "px", is_3d=True, axis_label="time step")
    try:
        assert window._figures['volume'].axes[1].get_ylabel() == "Volume Fraction (Phase Fraction)"

        rows = _export_evolution_csv(window, tmp_path / "evolution_3d.csv", monkeypatch)
        assert rows[0] == ["time step", "volume", "surface_area", "mean_curv", "euler",
                           "volume_fraction (phase fraction)", "specific_surface_area",
                           "specific_mean_curv", "specific_euler"]
        fractions = [float(row[5]) for row in rows[1:]]
        np.testing.assert_allclose(fractions, volumes.mean(axis=(1, 2, 3)), atol=1e-6)
    finally:
        window.close()
