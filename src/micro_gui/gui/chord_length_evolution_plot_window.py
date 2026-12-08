"""
Plot window for Chord Length results across a stack (Z-slices of a volume, or time steps
of an imported time series).
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('QtAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

from PySide6.QtWidgets import (QMainWindow, QFileDialog, QMessageBox, QTabWidget, QWidget, QVBoxLayout,
                               QHBoxLayout, QListWidget, QListWidgetItem, QAbstractItemView)

from PySide6.QtCore import Qt


from ..analysis.smds import chord_length_quantile
from .save_dialog_helper import suggested_save_path, remember_save_dir
from .plot_style import figure_size, save_figure
from .chord_length_display import (
    ChordDistributionControls, length_unit, per_length_unit, physical_histogram
)

class ChordLengthEvolutionPlotWindow(QMainWindow):
    """
    Two tabs:

    - "Mean Chord Length": ell_via_s2 and ell_direct vs slice/time index - always shows
      every computed slice, mirrors SliceEvolutionPlotWindow's Omega tab.
    - "Chord Length Distribution": p(z) of the slices picked in the list on the left,
      with the bin width and the longest chord length shown chosen above the plot
      (ChordDistributionControls). The raw chord lengths of every slice are kept, so
      changing either only re-bins them - nothing is recomputed.

    Everything is shown in the unit chosen in the settings dialog (lengths x pixel size,
    p(z) / pixel size), and exported the same way: Export Data as CSV saves the active
    tab exactly as drawn.
    """

    def __init__(self, slice_indices, results_list, axis_label = "slice",
                 pixel_size: float = 1.0, unit: str = 'pixels/voxels', parent = None):
        super().__init__(parent)

        self.setWindowTitle(f"Chord Length {axis_label.title()} Evolution Results")
        self.setGeometry(150, 150, 1050, 680)

        # Just store what the thread sent us - same as SliceEvolutionPlotWindow.
        self.slice_indices = slice_indices
        self.results_list = results_list
        self.axis_label = axis_label

        # The calculation is in pixels/voxels; lengths are multiplied by pixel_size (and
        # p(z) divided by it) only for display and export.
        self.pixel_size = pixel_size
        self.unit = unit
        ndim = results_list[0]['ndim']
        self.ndim = ndim
        self.length_unit = length_unit(unit, ndim)          # e.g. "µm", or "pixels"
        self.per_length_unit = per_length_unit(unit, ndim)  # e.g. "µm⁻¹", or "1/pixel"

        # {tab_key: matplotlib Figure} - same reason as SliceEvolutionPlotWindow: lets
        # Save/Export find the right figure for whichever tab is active, by key not position.
        self._figures = {}
        self._tab_keys = []   # tab index -> key, in the order tabs get added below

        self.tabs = QTabWidget()

        mean_widget = QWidget()
        mean_layout = QVBoxLayout()
        mean_layout.addWidget(self._build_mean_tab())
        mean_widget.setLayout(mean_layout)
        self.tabs.addTab(mean_widget, "Mean Chord Length")
        self._tab_keys.append('mean')

        distribution_widget = self._build_distribution_tab()
        self.tabs.addTab(distribution_widget, "Chord Length Distribution")
        self._tab_keys.append('distribution')

        self.setCentralWidget(self.tabs)
        self._create_menu()


    def _build_mean_tab(self):
        """ell_via_s2 and ell_direct vs. slice/time index - one line each, both methods together."""

        fig, ax = plt.subplots(figsize=figure_size(), constrained_layout=True)

        # Pull one number out of every slice's result dict - this is exactly the same
        # "list of dicts -> one list per field" extraction _build_omega_tab does with
        # self.omega_dict[name], just without a per-function loop since there's only ever
        # one thing (chord length) here, not several functions to choose from.

        ell_via_s2, ell_direct = self._mean_chord_lengths()

        ax.plot(self.slice_indices, ell_via_s2, marker='o', label='via S2')
        ax.plot(self.slice_indices, ell_direct, marker='s', label='direct')
        ax.set_title(f"Mean Chord Length vs. {self.axis_label.title()}")
        ax.set_xlabel(self.axis_label.title())
        ax.set_ylabel(f"Mean chord length ({self.length_unit})")
        ax.grid(alpha=0.3)
        ax.legend()

        self._figures['mean'] = fig
        return FigureCanvas(fig)

    def _mean_chord_lengths(self):
        """(ell_via_s2, ell_direct) of every slice, in the chosen unit."""
        ell_via_s2 = [r['ell_via_s2'] * self.pixel_size for r in self.results_list]
        ell_direct = [r['ell_direct'] * self.pixel_size for r in self.results_list]
        return ell_via_s2, ell_direct

    def _build_distribution_tab(self):
        """QListWidget picker (left) + the bin width / max length controls above the
        matplotlib axes (right), both redrawing on change."""

        widget = QWidget()
        layout = QHBoxLayout()

        #----picker----
        self.slice_list = QListWidget()
        self.slice_list.setSelectionMode(QAbstractItemView.ExtendedSelection) # ctrl/shift-click multi-select

        for i, idx in enumerate(self.slice_indices):
            item = QListWidgetItem(f"{self.axis_label.title()} {idx}")
            item.setData(Qt.UserRole, i)   # store the RESULTS_LIST position, not the displayed slice number -
                                             # these differ whenever stack_labels renumbers the display
            self.slice_list.addItem(item)

        # --- right side: bin width + max length controls stacked above the plot ---
        right_layout = QVBoxLayout()

        # Default longest length shown: covers 99% of the chords of every slice, so a long,
        # sparse tail doesn't squeeze the meaningful part of the distribution.
        default_max_px = max(chord_length_quantile(r['chords']) for r in self.results_list)
        self.distribution_controls = ChordDistributionControls(
            self.pixel_size, self.unit, self.ndim, default_max_px
        )
        right_layout.addWidget(self.distribution_controls)

        # --- the plot: created BEFORE connecting either signal below, so self.ax_dist already
        # exists by the time the default-selection lines trigger the first redraw ---
        self.fig_dist, self.ax_dist = plt.subplots(figsize=figure_size(), constrained_layout=True)
        self._figures['distribution'] = self.fig_dist
        canvas = FigureCanvas(self.fig_dist)
        right_layout.addWidget(canvas)

        right_widget = QWidget()
        right_widget.setLayout(right_layout)

        layout.addWidget(self.slice_list, stretch=1)
        layout.addWidget(right_widget, stretch=3)

        self.slice_list.itemSelectionChanged.connect(self._redraw_distribution)
        self.distribution_controls.changed.connect(self._redraw_distribution)

         # Pre-select first/middle/last so the tab isn't blank when it first opens. Each
        # setSelected(True) call fires itemSelectionChanged immediately, so _redraw_distribution
        # runs a few times here during setup - harmless, just a touch redundant.
        n = len(self.slice_indices)
        for row in sorted({0, n // 2, n - 1}):
            self.slice_list.item(row).setSelected(True)

        widget.setLayout(layout)
        return widget
    
    def _redraw_distribution(self):
        """Clear and redraw the distribution axes from whatever's currently selected."""
        self.ax_dist.clear()

        selected_items = self.slice_list.selectedItems()
        n_selected = len(selected_items)

        # Nothing selected (e.g. ctrl-clicking the last selected item to deselect it) - draw an
        # empty axes rather than an empty rwidths list feeding into the loop below for nothing.
        if n_selected == 0:
            self.fig_dist.canvas.draw_idle()
            return

        bin_width = self.distribution_controls.bin_width_px() * self.pixel_size  # in the chosen unit

        # "Telescoping" widths, like plt.hist's rwidth: every selected slice shares the SAME
        # bin centers (no offset), but each one gets a narrower bar than the last, from 0.9x
        # down to 0.3x of the bin width. Drawn in that same order (widest first), each
        # narrower bar ends up layered ON TOP of the previous, wider one - that's what
        # creates the nested/concentric look, combined with alpha making the ones underneath
        # still show through.
        if n_selected == 1:
            rwidths = [0.9]
        else:
            rwidths = np.linspace(0.9, 0.3, n_selected)

        for color_i, item in enumerate(selected_items):
            i = item.data(Qt.UserRole)          # position into self.results_list

            # Re-histogram from the raw chords with the SHARED bin width and max length -
            # every selected slice lands on the exact same bins, which is what makes the
            # nested bars below line up.
            edges, p_z = self._histogram(i)
            z = 0.5 * (edges[:-1] + edges[1:])

            self.ax_dist.bar(
                z, p_z, width=rwidths[color_i] * bin_width,
                alpha=0.6, edgecolor='k',
                color=plt.cm.tab10(color_i % 10),  # a small discrete palette - this is a hand-picked
                                                     # SUBSET, unlike the viridis-gradient-over-everything
                                                     # convention used for the "all slices" plots elsewhere
                label=f"{self.axis_label} {self.slice_indices[i]}",
            )

        self.ax_dist.set_title(f"Chord-Length Distribution (selected {self.axis_label}s)")
        self.ax_dist.set_xlabel(f"Chord length z ({self.length_unit})")
        self.ax_dist.set_ylabel(f"Probability density p(z) ({self.per_length_unit})")
        self.ax_dist.set_xlim(0, edges[-1])
        self.ax_dist.grid(alpha=0.3)
        self.ax_dist.legend()

        self.fig_dist.canvas.draw_idle()   # tell Qt to actually repaint - plot()/clear() alone don't

    def _histogram(self, i):
        """(edges, p_z) of slice `i` (position in results_list) as drawn - with the current
        bin width and max length, in the chosen unit."""
        return physical_histogram(self.results_list[i]['chords'],
                                  self.distribution_controls.bin_width_px(),
                                  self.distribution_controls.max_length_px(), self.pixel_size)

    def _selected_positions(self):
        """Positions in results_list of the slices selected in the list, in list order."""
        return sorted(item.data(Qt.UserRole) for item in self.slice_list.selectedItems())

    def mean_table(self) -> pd.DataFrame:
        """The Mean Chord Length tab as a table: one row per slice/time step."""
        ell_via_s2, ell_direct = self._mean_chord_lengths()
        return pd.DataFrame({
            self.axis_label: self.slice_indices,
            f"ell_via_s2 ({self.length_unit})": ell_via_s2,
            f"ell_direct ({self.length_unit})": ell_direct,
        })

    def distribution_table(self) -> pd.DataFrame:
        """
        The Distribution tab exactly as drawn: one row per bin - where it starts and ends
        and its center - then one p(z) column per selected slice/time step. Every selected
        slice uses the same bins, so they share these columns.
        """
        u = self.length_unit
        positions = self._selected_positions()
        if positions:
            edges, _ = self._histogram(positions[0])
        else:  # nothing selected: just the bins
            edges, _ = physical_histogram([], self.distribution_controls.bin_width_px(),
                                          self.distribution_controls.max_length_px(), self.pixel_size)
        table = {
            f"chord_length_from ({u})": edges[:-1],
            f"chord_length_to ({u})": edges[1:],
            f"chord_length_center ({u})": 0.5 * (edges[:-1] + edges[1:]),
        }
        for i in positions:
            table[f"p_z {self.axis_label} {self.slice_indices[i]} ({self.per_length_unit})"] = self._histogram(i)[1]
        return pd.DataFrame(table)



    def _create_menu(self):

        menubar = self.menuBar()

        file_menu = menubar.addMenu("&File")

        save_action = file_menu.addAction("&Save Current Tab Plot")
        save_action.triggered.connect(self.save_plots)

        export_action = file_menu.addAction("&Export Data as CSV")
        export_action.triggered.connect(self.export_csv)

    def _current_tab_key(self):
        return self._tab_keys[self.tabs.currentIndex()]

    def closeEvent(self, event):
        """Release every figure this window created - see SliceEvolutionPlotWindow.closeEvent
        for why this matters (matplotlib's global figure registry doesn't know a Qt window closed)."""
        for fig in self._figures.values():
            plt.close(fig)
        super().closeEvent(event)

    def save_plots(self):
        key = self._current_tab_key()
        fig = self._figures[key]

        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Plot",
            suggested_save_path(f"chord_length_{self.axis_label}_evolution_{key}"),
            "PNG Image (*.png);;JPEG Image (*.jpg *.jpeg);;PDF Document (*.pdf);;All Files (*)"
        )

        if file_path:

            try:
                save_figure(fig, file_path)
                remember_save_dir(file_path)

            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to save plot:\n{str(e)}")

    def export_csv(self):
        """
        File > Export Data as CSV: the active tab exactly as drawn, in the chosen unit -
        the mean chord lengths of every slice (mean_table), or the distributions of the
        selected slices with the current bins (distribution_table).
        """
        key = self._current_tab_key()
        file_path, _ = QFileDialog.getSaveFileName(

            self, "Export CSV",
            suggested_save_path(f"chord_length_{self.axis_label}_evolution_{key}"),
            "CSV Files (*.csv);;All Files (*)"
        )

        if not file_path:
            return
        if not file_path.endswith('.csv'):
            file_path += '.csv'

        try:
            table = self.mean_table() if key == 'mean' else self.distribution_table()
            # 6 significant digits: p(z) per nm can be as small as 1e-5.
            # utf-8-sig: the byte-order mark makes Excel read the units (e.g. µm⁻¹) correctly.
            table.to_csv(file_path, sep=';', index=False, float_format='%.6g', encoding='utf-8-sig')
            remember_save_dir(file_path)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to export CSV:\n{str(e)}")

###===================
#Two things worth noticing:

# item.setData(Qt.UserRole, i) / item.data(Qt.UserRole) is how you attach arbitrary Python data to a Qt list item
#  — Qt.UserRole is just a reserved slot Qt promises never to use for its own built-in item data,
#  so it's safe for you to store whatever you want there.


# _redraw_distribution is connected once, in _build_distribution_tab,
#  but gets called every time the selection, the bin width or the max length changes for the
#  rest of the window's life — that's the whole "interactive, no recomputation" behavior:
# self.results_list already has every slice's raw chord lengths sitting in memory, so toggling
# the picker or the controls only re-bins and re-draws, it never re-runs compute_chord_length_result.

        











        