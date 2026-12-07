"""
Tests for File > Export Data as CSV in the RES/REV results window (gui/rev_plot_window.py),
on the real output of RES() (2D) and REV() (3D). The export saves the curves of the active
tab only (S2 or F2). Runs offscreen; the save dialog and the "remember last folder" settings
are replaced, so nothing is shown or stored.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before the QApplication exists

import numpy as np
import pandas as pd
import pytest
from PySide6.QtWidgets import QApplication

from src.micro_gui.analysis.smds import REV, RES
from src.micro_gui.gui import rev_plot_window
from src.micro_gui.gui.rev_plot_window import RevPlotWindow


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def res_window(qapp):
    image = (np.random.default_rng(0).random((80, 80)) < 0.3).astype(np.uint8)
    s2, f2 = RES(image, [16, 32], 3)
    window = RevPlotWindow(s2, f2, calc_type="RES")
    yield window, s2, f2
    window.close()


@pytest.fixture
def save_dialog(tmp_path, monkeypatch):
    """Answer the save dialog with tmp_path/<suggested name> (no extension typed - .csv is
    added), and record the suggested names."""
    suggested = []

    def suggest(name):
        suggested.append(name)
        return name

    monkeypatch.setattr(rev_plot_window, "suggested_save_path", suggest)
    monkeypatch.setattr(rev_plot_window, "remember_save_dir", lambda path: None)
    monkeypatch.setattr(rev_plot_window.QFileDialog, "getSaveFileName",
                        staticmethod(lambda parent, title, name, filters: (str(tmp_path / name), "")))
    return suggested


@pytest.mark.parametrize("function", ["S2", "F2"])
def test_table_has_original_then_mean_and_std_per_size(res_window, function):
    window, _, _ = res_window
    table = window.curves_table(function)
    assert list(table.columns) == [
        f"{function}_original", f"{function}_size16_mean", f"{function}_size16_std",
        f"{function}_size32_mean", f"{function}_size32_std",
    ]
    assert table.index.name == "r" and list(table.index) == list(range(40))  # 80 // 2 values of r


def test_values_and_shorter_curves(res_window):
    window, s2, f2 = res_window
    np.testing.assert_allclose(window.curves_table("S2")["S2_original"], s2['original'])
    np.testing.assert_allclose(window.curves_table("F2")["F2_size32_mean"].iloc[:16], f2['sub_32']['f2']['mean'])
    # a 16-pixel subimage only has r = 0..7: the rest of its column is empty
    column = window.curves_table("S2")["S2_size16_mean"]
    assert column.iloc[:8].notna().all() and column.iloc[8:].isna().all()


@pytest.mark.parametrize("tab, function", [(0, "S2"), (1, "F2")])
def test_export_saves_only_the_active_tab(res_window, save_dialog, tmp_path, tab, function):
    window, s2, f2 = res_window
    window.tabs.setCurrentIndex(tab)

    window.export_csv()

    assert save_dialog == [f"res_{function.lower()}_curves"]   # e.g. "res_s2_curves"
    read_back = pd.read_csv(tmp_path / f"res_{function.lower()}_curves.csv", sep=";", index_col="r")
    assert list(read_back.columns) == list(window.curves_table(function).columns)
    assert all(name.startswith(function) for name in read_back.columns)   # nothing of the other tab
    expected = (s2 if function == "S2" else f2)['original']
    np.testing.assert_allclose(read_back[f"{function}_original"], expected, atol=1e-6)
    assert read_back[f"{function}_size16_mean"].iloc[8:].isna().all()   # empty cells read back as missing


def test_rev_3d_exports_the_active_tab_too(qapp, save_dialog, tmp_path):
    volume = (np.random.default_rng(1).random((24, 24, 24)) < 0.4).astype(np.uint8)
    s2, f2 = REV(volume, [8, 12], 2)
    window = RevPlotWindow(s2, f2, calc_type="REV")
    try:
        window.tabs.setCurrentIndex(1)   # F2
        window.export_csv()
        read_back = pd.read_csv(tmp_path / "rev_f2_curves.csv", sep=";", index_col="r")
        assert list(read_back.columns) == ["F2_original", "F2_size8_mean", "F2_size8_std",
                                           "F2_size12_mean", "F2_size12_std"]
        assert len(read_back) == 12 and read_back["F2_size8_mean"].notna().sum() == 4
    finally:
        window.close()
