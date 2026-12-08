"""
Plot window for displaying single-image Chord Length results.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('QtAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

from PySide6.QtWidgets import QMainWindow, QFileDialog, QMessageBox, QWidget, QVBoxLayout

from ..analysis.smds import chord_length_quantile
from .save_dialog_helper import suggested_save_path, remember_save_dir
from .plot_style import figure_size, save_figure
from .chord_length_display import (
    ChordDistributionControls, length_unit, per_length_unit, physical_histogram
)


class ChordLengthPlotWindow(QMainWindow):
    """
    Window to display Chord Length results for a single 2D/3D image: the chord-length
    distribution p(z) of the foreground phase, with the mean chord length of both methods
    (from the S2 slope, and direct) as vertical lines.

    Everything is shown in the unit chosen in the settings dialog (lengths x pixel size,
    p(z) / pixel size). The bin width and the longest chord length shown are chosen above
    the plot (ChordDistributionControls) - the raw chord lengths are kept in the result,
    so the plot is redrawn without recomputing anything.

    File menu: save the plot, or export the distribution as drawn to a CSV file.
    """

    def __init__(self, result: dict, pixel_size: float = 1.0, unit: str = 'pixels/voxels', parent=None):
        super().__init__(parent)

        self.setWindowTitle("Chord Length Results")
        self.setGeometry(150, 150, 850, 650)

        self.result = result  # the whole dict - the raw result['chords'] are re-binned on every redraw
        self.pixel_size = pixel_size
        ndim = result['ndim']
        self.length_unit = length_unit(unit, ndim)          # e.g. "µm", or "pixels"
        self.per_length_unit = per_length_unit(unit, ndim)  # e.g. "µm⁻¹", or "1/pixel"

        self.controls = ChordDistributionControls(
            pixel_size, unit, ndim, default_max_px=chord_length_quantile(result['chords'])
        )

        # self.fig/self.ax stored as attributes (not local vars) so save_plot() can reach
        # back into this exact figure later - same reason RevPlotWindow does it.
        self.fig, self.ax = plt.subplots(figsize=figure_size(), constrained_layout=True)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addWidget(self.controls)
        layout.addWidget(FigureCanvas(self.fig))
        self.setCentralWidget(central)  # QMainWindow needs exactly ONE central widget

        self.controls.changed.connect(self._redraw)
        self._redraw()
        self._create_menu()

    def _histogram(self):
        """(edges, p_z) of the distribution as currently drawn, in physical units."""
        return physical_histogram(self.result['chords'], self.controls.bin_width_px(),
                                  self.controls.max_length_px(), self.pixel_size)

    def _redraw(self):
        """The histogram + the two methods' mean-chord-length lines, for the current controls."""
        self.ax.clear()

        edges, p_z = self._histogram()
        self.ax.bar(edges[:-1], p_z, width=np.diff(edges), align='edge',
                    alpha=0.7, color='C0', label='Chord-length PDF')

        # Two vertical reference lines, one per method, so the two estimates' agreement
        # is visible at a glance against the actual distribution shape.
        ell_via_s2 = self.result['ell_via_s2'] * self.pixel_size
        ell_direct = self.result['ell_direct'] * self.pixel_size
        self.ax.axvline(ell_via_s2, color='red', ls='--', lw=2,
                        label=f"mean via S2 = {ell_via_s2:.3g} {self.length_unit}")
        self.ax.axvline(ell_direct, color='black', ls='--', lw=2,
                        label=f"mean, direct = {ell_direct:.3g} {self.length_unit}")

        # font sizes come from the shared style in plot_style.py
        self.ax.set_xlabel(f"Chord length z ({self.length_unit})")
        self.ax.set_ylabel(f"Probability density p(z) ({self.per_length_unit})")
        self.ax.set_title(f"Chord Length Distribution (phase={self.result['phase']})")
        self.ax.set_xlim(0, edges[-1])
        self.ax.legend()
        self.ax.grid(True, alpha=0.3)
        self.fig.canvas.draw_idle()

    def _create_menu(self):
        """File menu: Save Plot and Export Data as CSV."""

        menubar = self.menuBar()
        file_menu = menubar.addMenu("&File")

        save_action = file_menu.addAction("&Save plot")
        save_action.setShortcut("Ctrl+S")
        save_action.triggered.connect(self.save_plot)

        export_action = file_menu.addAction("&Export Data as CSV...")
        export_action.setShortcut("Ctrl+E")
        export_action.triggered.connect(self.export_csv)

    def closeEvent(self, event):
        """Release the matplotlib figure when the window closes - without this, repeatedly
        running this feature leaks figures and matplotlib eventually warns about it."""
        plt.close(self.fig)
        return super().closeEvent(event)

    def save_plot(self):
        """Save the plot as PNG, JPEG, or PDF."""

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Chord Length Plot",
            suggested_save_path("chord_length_plot"),  # opens in the last-used save folder
            "PNG Image (*.png);;JPEG Image (*.jpg *.jpeg);;PDF Document (*.pdf);;All Files (*)"
        )

        if file_path:
            try:
                save_figure(self.fig, file_path)
                remember_save_dir(file_path)  # so the next Save dialog opens in this same folder
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to save plot:\n{str(e)}")

    def distribution_table(self) -> pd.DataFrame:
        """The distribution exactly as drawn: one row per bin - where it starts and ends,
        its center, and p(z) - in the units of the plot."""
        edges, p_z = self._histogram()
        u = self.length_unit
        return pd.DataFrame({
            f"chord_length_from ({u})": edges[:-1],
            f"chord_length_to ({u})": edges[1:],
            f"chord_length_center ({u})": 0.5 * (edges[:-1] + edges[1:]),
            f"p_z ({self.per_length_unit})": p_z,
        })

    def export_csv(self):
        """File > Export Data as CSV: the distribution as drawn (see distribution_table),
        ";"-separated like the other exports."""
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Chord Length Distribution as CSV",
            suggested_save_path("chord_length_distribution"),
            "CSV Files (*.csv);;All Files (*)"
        )
        if not file_path:
            return
        if not file_path.endswith('.csv'):
            file_path += '.csv'

        try:
            # 6 significant digits: p(z) per nm can be as small as 1e-5.
            # utf-8-sig: the byte-order mark makes Excel read the units (e.g. µm⁻¹) correctly.
            self.distribution_table().to_csv(file_path, sep=';', index=False,
                                             float_format='%.6g', encoding='utf-8-sig')
            remember_save_dir(file_path)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to export CSV:\n{str(e)}")
