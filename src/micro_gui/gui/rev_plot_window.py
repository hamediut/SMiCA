"""
Plot window for displaying REV (3D volume) and RES (2D image) analysis results.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('QtAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

from PySide6.QtWidgets import QMainWindow, QFileDialog, QMessageBox, QTabWidget, QWidget, QVBoxLayout

from .save_dialog_helper import suggested_save_path, remember_save_dir
from .plot_style import figure_size, mark_phase_fraction, r_axis_label, save_figure


class RevPlotWindow(QMainWindow):
    """
    Window to display REV (3D) or RES (2D) analysis results.
    Shows the S2 and F2 correlation functions of the whole image and the average over
    random subimages of each size (one tab each), to help determine the REV/RES.

    File menu: for the active tab (S2 or F2), save its plot as an image, or export its
    curves - including the standard deviation per size - to a CSV file (see curves_table).
    """

    def __init__(self, s2_dict, f2_dict, calc_type="REV", parent = None):
        super().__init__(parent)

        self.setWindowTitle(f"{calc_type} Analysis Results")
        self.setGeometry(150, 150, 1000, 700)

        self.s2_dict = s2_dict
        self.f2_dict = f2_dict
        self.calc_type = calc_type
        # RES is always computed on a 2D image, REV on a 3D volume (see REVCalculationThread)
        self.ndim = 2 if calc_type == 'RES' else 3

        # Create tab widget to show S2 and F2 separately
        self.tabs = QTabWidget() # we add self.tabs to access it later to check which tab is currently active

        # S2 Tab
        s2_widget = QWidget()
        s2_layout = QVBoxLayout()
        s2_canvas = self._create_s2_plot()
        s2_layout.addWidget(s2_canvas)
        s2_widget.setLayout(s2_layout)
        self.tabs.addTab(s2_widget, "S2")

        # F2 Tab
        f2_widget = QWidget()
        f2_layout = QVBoxLayout()
        f2_canvas = self._create_f2_plot()
        f2_layout.addWidget(f2_canvas)
        f2_widget.setLayout(f2_layout)
        self.tabs.addTab(f2_widget, "F2")

        self.setCentralWidget(self.tabs)

        # create menu
        self._create_menu()

    def _create_s2_plot(self):
        """ Create the S2 correlation plot."""

        self.fig_s2, self.ax_s2 = plt.subplots(figsize=figure_size())

        # plot each subvolume size
        for key, value in self.s2_dict.items():

            if key == 'original':
                # thicker than the default line width (shared style) so the whole image stands out
                self.ax_s2.plot(value, linewidth = 3, color = 'black', label = 'Original')

            else:
                # subvolumes are Dataframes with mean and std
                self.ax_s2.plot(self.s2_dict[key]['s2']['mean'], label = f'Size {key.split("_")[1]}')

        # phase fraction of the whole image: S2(0) of the 'original' curve (F2 starts at 1, no marker there)
        mark_phase_fraction(self.ax_s2, self.s2_dict['original'][0])

        # font sizes come from the shared style in plot_style.py
        self.ax_s2.set_xlabel(r_axis_label(self.ndim))
        self.ax_s2.set_ylabel('$S_2$')
        self.ax_s2.set_title(f'{self.calc_type} Analysis - S2')
        self.ax_s2.legend()
        self.ax_s2.grid(True, alpha=0.3)
        
        return FigureCanvas(self.fig_s2)

    def _create_f2_plot(self):
        """Create the F2 autocovariance plot."""
        self.fig_f2, self.ax_f2 = plt.subplots(figsize=figure_size())

        # Plot each subvolume size
        for key, value in self.f2_dict.items():
            if key == 'original':
                self.ax_f2.plot(value, linewidth=3, color='black', label='Original')
            else:
                # Subvolumes are DataFrames with mean and std
                self.ax_f2.plot(self.f2_dict[key]['f2']['mean'], label=f'Size {key.split("_")[1]}')

        self.ax_f2.set_xlabel(r_axis_label(self.ndim))
        self.ax_f2.set_ylabel('$F_2$')
        self.ax_f2.set_title(f'{self.calc_type} Analysis - F2')
        self.ax_f2.legend()
        self.ax_f2.grid(True, alpha=0.3)
        
        return FigureCanvas(self.fig_f2)
    
    def _create_menu(self):
        """Create the menu bar."""
        menubar = self.menuBar()
        file_menu = menubar.addMenu("&File")
        
        save_action = file_menu.addAction("&Save Plots...")
        save_action.setShortcut("Ctrl+S")
        save_action.triggered.connect(self.save_plots)

        export_csv_action = file_menu.addAction("&Export Data as CSV...")
        export_csv_action.setShortcut("Ctrl+E")
        export_csv_action.triggered.connect(self.export_csv)

    def closeEvent(self, event):
        """Release both matplotlib figures (S2 + F2 tabs) when this window closes - see
        SliceEvolutionPlotWindow.closeEvent for why this is needed."""
        plt.close(self.fig_s2)
        plt.close(self.fig_f2)
        super().closeEvent(event)

    # def save_plots(self):
    #     """Save both plots."""
    #     # You can implement this similar to PlotWindow.save_plot()
    #     QMessageBox.information(self, "Info", "Save functionality - implement as needed")

    def save_plots(self):
        """Save the currently active plot as PNG, JPEG, or PDF image file."""
        
        # Get which tab is currently selected (0 for S2, 1 for F2)
        current_tab_index = self.tabs.currentIndex()

        # Select the correct figure based on active tab
        if current_tab_index == 0:
            current_fig = self.fig_s2
            plot_name = "S2"
        else:
            current_fig = self.fig_f2
            plot_name = "F2"

        # Open file dialog to select save location and format
        # It returns a tuple (file_path, selected_filter). selected_filter is the file type chosen by user.
        file_path, _ = QFileDialog.getSaveFileName(
            self, # parent (QWidget or QMainWindow)
            f"Save {plot_name} Plot",
            suggested_save_path(f"{self.calc_type.lower()}_{plot_name.lower()}_plot"),  # e.g. "res_s2_plot", in the last-used save folder
            # selected filters (allowed file types)
            "PNG Image (*.png);;JPEG Image (*.jpg *.jpeg);;PDF Document (*.pdf);;All Files (*)"
        )

        if file_path: # If user didn't cancel and selected a file path
            try:
                save_figure(current_fig, file_path)
                remember_save_dir(file_path)  # so the next Save dialog opens in this same folder
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to save plot:\n{str(e)}")

    def _active_function(self) -> str:
        """"S2" or "F2" - the function shown in the active tab (S2 is tab 0, F2 tab 1)."""
        return "S2" if self.tabs.currentIndex() == 0 else "F2"

    def curves_table(self, function: str) -> pd.DataFrame:
        """
        Every curve of one function in one table, one row per r (the index, named "r"):

            S2_original, S2_size32_mean, S2_size32_std, S2_size64_mean, S2_size64_std, ...

        (F2_... for function="F2"). "original" is the whole image; for each subimage size,
        mean and std are taken over the random subimages of that size (the std shows how much
        they differ - a size has reached the REV/RES when its curves hardly vary). Smaller
        sizes have fewer r values, so their columns end earlier (NaN below).

        Args:
            function: "S2" or "F2" - which tab's curves.
        """
        curves, key = {"S2": (self.s2_dict, "s2"), "F2": (self.f2_dict, "f2")}[function]

        # whole image first, then the sizes in the order they were calculated (smallest first)
        columns = {f"{function}_original": pd.Series(np.asarray(curves['original']))}
        for name, table in curves.items():
            if name == 'original':
                continue
            size = name.split("_")[1]  # "sub_32" -> "32"
            columns[f"{function}_size{size}_mean"] = table[key]['mean']  # indexed by r
            columns[f"{function}_size{size}_std"] = table[key]['std']
        # concat lines the columns up by r, leaving NaN where a curve has no value
        result = pd.concat(columns, axis=1)
        result.index.name = "r"
        return result

    def export_csv(self):
        """
        File > Export Data as CSV: save the curves of the active tab - S2 or F2 - to a CSV
        file (see curves_table), ";"-separated like the other exports, so Excel opens it
        with European settings.
        """
        function = self._active_function()
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            f"Export {function} Data as CSV",
            # e.g. "res_s2_curves", in the last-used save folder
            suggested_save_path(f"{self.calc_type.lower()}_{function.lower()}_curves"),
            "CSV Files (*.csv);;All Files (*)"
        )
        if not file_path:
            return
        if not file_path.endswith('.csv'):
            file_path += '.csv'

        try:
            # 6 decimals: S2 of a low-porosity phase sits around 0.001 at large r, where 4
            # decimals would keep only one or two significant digits. Missing values stay empty.
            self.curves_table(function).to_csv(file_path, sep=';', float_format='%.6f', encoding='utf-8')
            remember_save_dir(file_path)  # so the next Save dialog opens in this same folder
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to export CSV:\n{str(e)}")
