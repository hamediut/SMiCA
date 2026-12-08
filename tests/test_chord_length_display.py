"""
Tests for how chord length results are binned, shown and exported: chord_histogram /
chord_length_quantile (analysis/smds.py), the two result windows and the two settings
dialogs. The windows run offscreen; the save dialog and the "remember last folder"
setting are replaced, so nothing is shown or stored.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before the QApplication exists

import numpy as np
import pandas as pd
import pytest
from PySide6.QtWidgets import QApplication

from src.micro_gui.analysis.smds import chord_histogram, chord_length_quantile, compute_chord_length_result
from src.micro_gui.gui import chord_length_plot_window, chord_length_evolution_plot_window
from src.micro_gui.gui.chord_length_plot_window import ChordLengthPlotWindow
from src.micro_gui.gui.chord_length_evolution_plot_window import ChordLengthEvolutionPlotWindow
from src.micro_gui.gui.chord_length_settings_dialog import ChordLengthSettingsDialog
from src.micro_gui.gui.chord_length_evolution_settings_dialog import ChordLengthEvolutionSettingsDialog


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def random_result(seed, shape=(60, 60), fraction=0.5):
    image = (np.random.default_rng(seed).random(shape) < fraction).astype(np.uint8)
    return compute_chord_length_result(image, phase=1)


def close_window(window):
    """Run the redraws the window still has queued (matplotlib's draw_idle) before closing it,
    so they don't fire on a deleted canvas in a later test that processes events."""
    QApplication.processEvents()
    window.close()
    QApplication.processEvents()


def answer_save_dialog(monkeypatch, module, path):
    monkeypatch.setattr(module, "suggested_save_path", lambda name: name)
    monkeypatch.setattr(module, "remember_save_dir", lambda p: None)
    monkeypatch.setattr(module.QFileDialog, "getSaveFileName", staticmethod(lambda *a: (str(path), "")))


# ---- chord_histogram / chord_length_quantile -----------------------------------------

@pytest.mark.parametrize("bin_width", [1, 2, 3, 7])
def test_flat_lengths_give_a_flat_histogram(bin_width):
    """Whole-number chords: every bin holds bin_width lengths, so no zigzag (40 bins over
    0-100, i.e. 2.5 px wide, gave alternately 0.8 and 1.2 of the true value)."""
    chords = np.repeat(np.arange(1, 211), 10).astype(float)  # every length 1..210 equally common
    edges, p_z = chord_histogram(chords, bin_width=bin_width, max_length=210)
    full_bins = p_z[: 210 // bin_width]
    np.testing.assert_allclose(full_bins, 1 / 210)
    assert edges[0] == 0.5 and np.allclose(np.diff(edges), bin_width)


def test_p_z_is_normalized_over_all_chords():
    chords = np.array([1, 1, 2, 3, 10, 50], dtype=float)
    edges, p_z = chord_histogram(chords, bin_width=1, max_length=5)
    assert len(p_z) == 5
    # the bars hold the fraction of chords up to max_length (4 of 6), whatever is cut off
    assert (p_z * np.diff(edges)).sum() == pytest.approx(4 / 6)
    assert p_z[0] == pytest.approx(2 / 6)


def test_max_length_is_rounded_up_to_whole_bins():
    edges, _ = chord_histogram([1, 2, 3], bin_width=4, max_length=9)
    assert len(edges) - 1 == 3 and edges[-1] == 12.5


def test_no_chords_gives_an_empty_distribution():
    edges, p_z = chord_histogram([], bin_width=2, max_length=10)
    assert len(p_z) == 5 and not p_z.any()
    assert chord_length_quantile([]) == 1


def test_quantile_covers_the_requested_fraction():
    chords = np.array([1] * 90 + [5] * 9 + [400])
    assert chord_length_quantile(chords, 0.99) == 5
    assert chord_length_quantile(chords, 0.90) == 1
    assert chord_length_quantile(chords, 1.0) == 400


# ---- single-image window --------------------------------------------------------------

def test_single_window_shows_physical_units(qapp):
    result = random_result(0)
    window = ChordLengthPlotWindow(result, pixel_size=0.5, unit='µm')
    try:
        assert window.ax.get_xlabel() == "Chord length z (µm)"
        assert window.ax.get_ylabel() == "Probability density p(z) (µm⁻¹)"
        legend = [t.get_text() for t in window.ax.get_legend().get_texts()]
        assert f"mean, direct = {result['ell_direct'] * 0.5:.3g} µm" in legend
        assert f"mean via S2 = {result['ell_via_s2'] * 0.5:.3g} µm" in legend
        assert window.controls.bin_width_label.text() == f"= {window.controls.bin_width_px() * 0.5:.4g} µm"
    finally:
        close_window(window)


def test_single_window_without_physical_unit_uses_pixels(qapp):
    window = ChordLengthPlotWindow(random_result(1), pixel_size=1.0, unit='pixels/voxels')
    try:
        assert window.ax.get_xlabel() == "Chord length z (pixels)"
        assert window.ax.get_ylabel() == "Probability density p(z) (1/pixel)"
        assert window.controls.bin_width_label.text() == ""
    finally:
        close_window(window)


def test_single_window_csv_is_what_is_drawn(qapp, tmp_path, monkeypatch):
    result = random_result(2)
    window = ChordLengthPlotWindow(result, pixel_size=2.0, unit='mm')
    try:
        window.controls.bin_width_spinbox.setValue(2)
        window.controls.max_length_spinbox.setValue(20.0)   # mm = 10 px
        drawn = [patch.get_height() for patch in window.ax.patches]

        answer_save_dialog(monkeypatch, chord_length_plot_window, tmp_path / "dist")
        window.export_csv()
        table = pd.read_csv(tmp_path / "dist.csv", sep=";", encoding="utf-8-sig")

        assert list(table.columns) == ["chord_length_from (mm)", "chord_length_to (mm)",
                                       "chord_length_center (mm)", "p_z (mm⁻¹)"]
        np.testing.assert_allclose(table["p_z (mm⁻¹)"], drawn, rtol=1e-5)
        np.testing.assert_allclose(table["chord_length_from (mm)"], [1, 5, 9, 13, 17])   # (0.5, 2.5, ...) px x 2
        # p(z) in 1/mm = p(z) in 1/px divided by the pixel size
        _, p_px = chord_histogram(result['chords'], bin_width=2, max_length=10)
        np.testing.assert_allclose(table["p_z (mm⁻¹)"], p_px / 2.0, rtol=1e-5)
    finally:
        close_window(window)


# ---- evolution window -----------------------------------------------------------------

@pytest.fixture
def evolution_window(qapp):
    results = [random_result(seed, fraction=f) for seed, f in ((3, 0.4), (4, 0.5), (5, 0.6))]
    window = ChordLengthEvolutionPlotWindow([0, 5, 10], results, axis_label="time step",
                                            pixel_size=0.25, unit='µm')
    yield window, results
    close_window(window)


def test_mean_tab_in_physical_units(evolution_window, tmp_path, monkeypatch):
    window, results = evolution_window
    ax = window._figures['mean'].axes[0]
    assert ax.get_ylabel() == "Mean chord length (µm)"
    np.testing.assert_allclose(ax.lines[1].get_ydata(), [r['ell_direct'] * 0.25 for r in results])

    window.tabs.setCurrentIndex(0)
    answer_save_dialog(monkeypatch, chord_length_evolution_plot_window, tmp_path / "mean.csv")
    window.export_csv()
    table = pd.read_csv(tmp_path / "mean.csv", sep=";", encoding="utf-8-sig")
    assert list(table.columns) == ["time step", "ell_via_s2 (µm)", "ell_direct (µm)"]
    np.testing.assert_allclose(table["ell_via_s2 (µm)"], [r['ell_via_s2'] * 0.25 for r in results], rtol=1e-5)


def test_distribution_csv_is_what_is_drawn(evolution_window, tmp_path, monkeypatch):
    """The bug: the export used to save the histogram made during the calculation (other
    bins, whole range), not the bars on screen."""
    window, results = evolution_window
    window.slice_list.clearSelection()
    window.slice_list.item(1).setSelected(True)   # time step 5
    window.slice_list.item(2).setSelected(True)   # time step 10
    window.distribution_controls.bin_width_spinbox.setValue(3)
    window.distribution_controls.max_length_spinbox.setValue(3.0)   # µm = 12 px -> 4 bins of 3 px

    window.tabs.setCurrentIndex(1)
    answer_save_dialog(monkeypatch, chord_length_evolution_plot_window, tmp_path / "dist.csv")
    window.export_csv()
    table = pd.read_csv(tmp_path / "dist.csv", sep=";", encoding="utf-8-sig")

    assert list(table.columns) == ["chord_length_from (µm)", "chord_length_to (µm)", "chord_length_center (µm)",
                                   "p_z time step 5 (µm⁻¹)", "p_z time step 10 (µm⁻¹)"]
    assert len(table) == 4
    for column, i in (("p_z time step 5 (µm⁻¹)", 1), ("p_z time step 10 (µm⁻¹)", 2)):
        _, p_px = chord_histogram(results[i]['chords'], bin_width=3, max_length=12)
        np.testing.assert_allclose(table[column], p_px / 0.25, rtol=1e-5)

    # the bars on screen have the same heights (drawn for time step 5 first)
    heights = [patch.get_height() for patch in window.ax_dist.patches][:4]
    np.testing.assert_allclose(table["p_z time step 5 (µm⁻¹)"], heights, rtol=1e-5)
    assert window.ax_dist.get_xlabel() == "Chord length z (µm)"


def test_default_max_length_covers_99_percent_of_every_slice(evolution_window):
    window, results = evolution_window
    expected_px = max(chord_length_quantile(r['chords']) for r in results)
    assert window.distribution_controls.max_length_px() == pytest.approx(expected_px)


# ---- settings dialogs -------------------------------------------------------------------

@pytest.mark.parametrize("make_dialog", [
    lambda: ChordLengthSettingsDialog(),
    lambda: ChordLengthEvolutionSettingsDialog(10, axis_label="time step"),
])
def test_settings_dialogs_ask_for_pixel_size_not_bins(qapp, make_dialog):
    dialog = make_dialog()
    assert not hasattr(dialog, "nbins_spinbox")
    dialog.resolution_spinbox.setValue(0.65)
    dialog.unit_combo.setCurrentText("mm")
    dialog.ok_button.click()
    assert dialog.get_resolution() == pytest.approx(0.65)
    assert dialog.get_unit() == "mm"
    assert dialog.get_num_points() == 2
