"""
Dialog for importing an ordered sequence of images from a folder (e.g. Z-slices of a
3D volume, or 2D/3D images at different time steps), sorted by a number extracted from each
file or subfolder name.
"""

import os
import re

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QFileDialog,
    QComboBox, QTableWidget, QTableWidgetItem, QMessageBox, QRadioButton, QGroupBox,
    QSpinBox, QCheckBox, QWidget, QProgressDialog, QApplication
)

from .save_dialog_helper import suggested_open_dir, remember_open_dir
from ..utils.image_utils import (
    LAST_NUMBER, TIFF_EXTENSIONS, list_tiff_files, list_slice_folders, sort_by_number_in_name, long_path_safe
)


class ImportSequenceDialog(QDialog):

    """
    Lets the user pick a folder of image files and sort them by a number found in each
    filename. The number's POSITION within the filename (1st, 2nd, ..., last) is
    user-selectable, since naming conventions vary between users/datasets - e.g. a filename
    might contain a date AND a slice index, and only one of those should drive the sort.

    Optionally (when `ask_file_type=True`) also lets the user say what each item in the
    folder is - used by the "Import Time Series" entry point, where all three are valid,
    but not by "Import Volume from Slice Folder" (always 2D slices, so that choice is
    hidden there):
        - a single 2D slice (one TIFF file per time step),
        - a full 3D volume (one multi-page TIFF file per time step),
        - a subfolder of 2D slices (one subfolder per time step, its slice files make up
          that step's 3D volume). Then the table lists subfolders instead of files, sorted
          by the number in the subfolder name, and a second "Sort slices by" choice sets
          the Z order of the slices inside each subfolder.
    """

    def __init__(self, ask_file_type: bool = False, parent = None):


        super().__init__(parent)

        self.ask_file_type =  ask_file_type

        self.folder_path = None
        self.sorted_file_paths = None  # list of full paths (files, or subfolders in subfolder mode), in final sort order
        self.sorted_values = None      # the actual numbers extracted from each name, same order as sorted_file_paths
        self.is_3d_volumes = False     # only meaningful if ask_file_type=True: each item is a 3D volume (file or subfolder)
        self.low_memory_mode = False   # only meaningful if is_3d_volumes is True
        self.volume_sources = None     # only set if is_3d_volumes is True - see get_volume_sources()

        self._item_names = []          # names only (no path) of the listed files or subfolders
        # Subfolder mode only: subfolder name -> names of the slice files in it. Listed ONCE
        # when the folder is scanned and reused on OK - listing a subfolder can take about a
        # minute on a slow network share.
        self._slice_names = {}
        self._listing_subfolders = None  # what the table currently lists: True = subfolders, False = files, None = nothing yet
        self._sorted_names_preview = []
        self._sorted_values_preview = []

        self.setWindowTitle("Import Image Sequence")
        self.setModal(True)
        self.setMinimumSize(560, 440)

        self._setup_ui()


    def _setup_ui(self):

        layout = QVBoxLayout(self)

        folder_row = QHBoxLayout()
        self.folder_label = QLabel("No folder selected.")
        self.folder_label.setWordWrap(True)

        browse_button = QPushButton("Browse...")
        browse_button.clicked.connect(self._browse_folder)

        folder_row.addWidget(self.folder_label, stretch=1)
        folder_row.addWidget(browse_button)
        layout.addLayout(folder_row)

        if self.ask_file_type:

            type_group = QGroupBox("Each item in the folder is:")
            type_layout = QHBoxLayout()

            self.radio_2d = QRadioButton("a single 2D slice")
            self.radio_3d = QRadioButton("a full 3D volume")
            self.radio_folders = QRadioButton("a subfolder of 2D slices")
            self.radio_folders.setToolTip(
                "Pick the PARENT folder: each of its subfolders holds the 2D slice files of one "
                "3D volume (one time step), and has the time step number in its name."
            )

            self.radio_2d.setChecked(True)

            type_layout.addWidget(self.radio_2d)
            type_layout.addWidget(self.radio_3d)
            type_layout.addWidget(self.radio_folders)

            type_group.setLayout(type_layout)

            layout.addWidget(type_group)

            for radio in (self.radio_2d, self.radio_3d, self.radio_folders):
                radio.toggled.connect(self._on_item_type_changed)

            self.low_memory_checkbox = QCheckBox(
                "Low-memory mode: don't preload all volumes (recommended for many/large volumes)"
            )

            self.low_memory_checkbox.setToolTip(
                "Only the first volume gets loaded now, for a quick preview. Calculations "
                "(e.g. Minkowski Functionals) still run on every volume - one at a time, "
                "loading and discarding each in turn instead of holding them all in memory."
            )

            self.low_memory_checkbox.setVisible(False)  # only relevant for 3D volumes
            layout.addWidget(self.low_memory_checkbox)



        number_row = QHBoxLayout()
        self.sort_label = QLabel("Sort by:")
        number_row.addWidget(self.sort_label)
        self.number_combo = QComboBox()
        self.number_combo.currentIndexChanged.connect(self._update_preview)
        number_row.addWidget(self.number_combo, stretch = 1)
        layout.addLayout(number_row)

        # Subfolder mode only: the Z order of the slice files INSIDE each subfolder. The
        # options come from the first subfolder's file names - the slices are only listed
        # and sorted for real when OK is clicked (see _collect_slice_paths).
        # Wrapped in a QWidget so the whole row can be shown/hidden in one call.
        self.slice_sort_row = QWidget()
        slice_sort_layout = QHBoxLayout(self.slice_sort_row)
        slice_sort_layout.setContentsMargins(0, 0, 0, 0)
        slice_sort_layout.addWidget(QLabel("Sort slices in each subfolder by:"))
        self.slice_number_combo = QComboBox()
        slice_sort_layout.addWidget(self.slice_number_combo, stretch=1)
        self.slice_sort_row.setVisible(False)
        layout.addWidget(self.slice_sort_row)

        select_row = QHBoxLayout()
        select_all_button = QPushButton("Select All")
        select_all_button.clicked.connect(lambda: self._set_all_checked(True))
        select_none_button = QPushButton("Select None")
        select_none_button.clicked.connect(lambda: self._set_all_checked(False))
        select_row.addWidget(select_all_button)
        select_row.addWidget(select_none_button)

        select_row.addSpacing(20) # # visual gap before the range controls

        select_row.addWidget(QLabel("Range - sort value from:"))
        self.range_from_spin =  QSpinBox()
        self.range_from_spin.setRange(0, 0)
        select_row.addWidget(self.range_from_spin)
        select_row.addWidget(QLabel("to:"))
        self.range_to_spin = QSpinBox()
        self.range_to_spin.setRange(0, 0)
        select_row.addWidget(self.range_to_spin)
        select_range_button = QPushButton("Select Range")
        select_range_button.clicked.connect(self._select_range)
        select_row.addWidget(select_range_button)

        select_row.addStretch()
        layout.addLayout(select_row)


        # Columns are set in _update_preview - subfolder mode adds a "Slices" column.
        self.preview_table = QTableWidget(0, 3)
        self.preview_table.setHorizontalHeaderLabels(["Include" , "File name", "Sort value"])
        self.preview_table.horizontalHeader().setStretchLastSection(True)
        self.preview_table.setColumnWidth(0, 55)
        layout.addWidget(self.preview_table, stretch=1)

        button_layout = QHBoxLayout()
        self.ok_button = QPushButton("OK")
        self.ok_button.clicked.connect(self._accept)
        self.ok_button.setEnabled(False)  # nothing to confirm until a folder is picked

        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)

        button_layout.addStretch()
        button_layout.addWidget(self.ok_button)
        button_layout.addWidget(self.cancel_button)
        layout.addLayout(button_layout)

    def _wants_subfolders(self) -> bool:
        """True if the user chose "a subfolder of 2D slices", i.e. the table should list subfolders."""
        return self.ask_file_type and self.radio_folders.isChecked()

    def _on_item_type_changed(self, checked: bool):
        """
        Show only the options that fit the chosen item type, and re-scan the folder if the
        table now has to list something else (files <-> subfolders).

        Switching between "2D slice" and "3D volume" keeps the table as it is (both list
        the same TIFF files), so the user's checkbox selection isn't lost.
        """
        if not checked:
            return  # the radio being switched OFF fires too - react once, to the one switched ON

        folders = self._wants_subfolders()
        # The low-memory option only makes sense for 3D volumes, not 2D slices.
        self.low_memory_checkbox.setVisible(not self.radio_2d.isChecked())
        self.slice_sort_row.setVisible(folders)
        self.sort_label.setText("Sort subfolders by:" if folders else "Sort by:")

        if self.folder_path is not None and folders != self._listing_subfolders:
            self._scan_folder()

    def _browse_folder(self):


        folder = QFileDialog.getExistingDirectory(self, "Select Folder", suggested_open_dir())
        if not folder:
            return
        remember_open_dir(folder)  # so the next Open/Import dialog starts in this same folder

        self.folder_path = folder

        # A folder with no TIFF files of its own but with subfolders is almost certainly a
        # parent folder of slice subfolders - switch to that mode for the user. Checking the
        # radio button re-scans the folder (see _on_item_type_changed), so it isn't done here.
        if self.ask_file_type and not self._wants_subfolders() and self._looks_like_parent_folder(folder):
            self.radio_folders.setChecked(True)
        else:
            self._scan_folder()

    @staticmethod
    def _looks_like_parent_folder(folder) -> bool:
        """True if `folder` has no TIFF files directly in it, but has at least one subfolder."""
        has_subfolder = False
        with os.scandir(long_path_safe(folder)) as entries:  # one listing, for both checks
            for entry in entries:
                if entry.is_dir():
                    has_subfolder = True
                elif entry.name.lower().endswith(TIFF_EXTENSIONS):
                    return False
        return has_subfolder

    def _list_slice_folders_with_progress(self):
        """
        list_slice_folders() for self.folder_path, behind a progress dialog with a Cancel
        button - on a slow network share this can take minutes.

        Returns:
            list of (subfolder_name, slice_file_names), or None if the user cancelled.
        """
        progress = QProgressDialog("Listing the slice files in each subfolder...", "Cancel", 0, 0, self)
        progress.setWindowTitle("Scanning Folder")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)  # show straight away
        progress.setAutoReset(False)
        progress.setValue(0)
        QApplication.processEvents()  # draw it before the first (slow) folder listing

        def on_progress(done, total):
            progress.setMaximum(total)
            progress.setValue(done)
            progress.setLabelText(f"Listing the slice files in each subfolder: {done} of {total} done")
            QApplication.processEvents()  # keeps both windows responsive, and Cancel clickable

        try:
            return list_slice_folders(self.folder_path, on_progress, progress.wasCanceled)
        finally:
            progress.close()

    def _scan_folder(self):
        """
        (Re)build the list of importable items in self.folder_path for the chosen item type:
        the TIFF files in it, or - in subfolder mode - its subfolders that contain TIFF files.
        """
        self._listing_subfolders = self._wants_subfolders()
        self._slice_names = {}
        kind = "subfolders" if self._listing_subfolders else "files"
        names = []
        problem = None  # why nothing could be listed - shown next to the folder name

        try:
            if self._listing_subfolders:
                folders = self._list_slice_folders_with_progress()
                if folders is None:
                    problem = "scan cancelled - Browse again to retry"
                else:
                    names = [name for name, _ in folders]
                    self._slice_names = dict(folders)
            else:
                names = list_tiff_files(self.folder_path)
        except OSError as e:
            problem = "could not be read"
            QMessageBox.warning(self, "Could Not Read Folder", f"Could not list the folder:\n{e}")

        self._item_names = names
        self.folder_label.setText(f"{self.folder_path} ({problem or f'{len(names)} {kind}'})")

        if not names:
            self._fill_number_combo(self.number_combo, [], "")
            self._update_preview()  # empties the table and disables OK
            if problem is None:
                QMessageBox.warning(self, "No Images Found", f"No {kind} containing tif/tiff files were found in the folder."
                                    if self._listing_subfolders else "No tif/tiff files were found in the folder.")
            return

        name_kind = "folder name" if self._listing_subfolders else "filename"
        max_numbers = self._fill_number_combo(self.number_combo, names, name_kind)

        if self._listing_subfolders:
            # Offer the slice sort options of the first subfolder - slice files are normally
            # named the same way in every subfolder.
            self._fill_number_combo(self.slice_number_combo, self._slice_names[names[0]], "slice filename")

        if max_numbers == 0:
            QMessageBox.warning(self, "No Numbers Found", f"None of the {kind}' names contain a number to sort by.")
        self._update_preview()

    @staticmethod
    def _fill_number_combo(combo: QComboBox, names, name_kind: str) -> int:
        """
        Fill a "sort by" combo with one option per number position found in `names`, plus
        "Last number" when there is more than one. Each option's data is the position to
        pass to sort_by_number_in_name().

        Positions are based on the name with the MOST numbers, so there are always enough
        options - e.g. a folder mixing "img_5.tif" and "img_2024_05.tif" gets up to 2
        positional options plus "Last number".

        Returns:
            the largest number of numbers found in one name (0 = nothing to sort by).
        """
        max_numbers = max((len(re.findall(r'\d+', name)) for name in names), default=0)
        combo.blockSignals(True)
        combo.clear()
        ordinals = ["1st", "2nd", "3rd"] + [f"{i}th" for i in range(4, max_numbers + 1)]
        for i in range(max_numbers):
            combo.addItem(f"{ordinals[i]} number in {name_kind}", i)
        if max_numbers > 1:
            combo.addItem(f"Last number in {name_kind}", LAST_NUMBER)
            combo.setCurrentIndex(combo.count() - 1)  # default: most robust choice
        combo.blockSignals(False)
        return max_numbers

    def _update_preview(self):
        self.preview_table.setRowCount(0)
        self.ok_button.setEnabled(False)  # only re-enabled once a valid sorted list is shown

        position = self.number_combo.currentData()  # None if there is nothing to sort by
        if not self._item_names or position is None:
            return

        rows, missing = sort_by_number_in_name(self._item_names, position)

        if missing:
            kind = "subfolder(s)" if self._listing_subfolders else "file(s)"
            QMessageBox.warning(
                self, "Inconsistent Names",
                f"{len(missing)} {kind} don't have that many numbers in their name, "
                f"e.g.: {missing[0]}\nPick a different sort option, or rename them."
            )
            return

        # Subfolder mode also shows how many slices each subfolder holds, so an incomplete
        # scan (fewer slices than the others) stands out before anything is loaded.
        if self._listing_subfolders:
            headers = ["Include", "Subfolder", "Sort value", "Slices"]
        else:
            headers = ["Include", "File name", "Sort value"]
        self.preview_table.setColumnCount(len(headers))
        self.preview_table.setHorizontalHeaderLabels(headers)

        self.preview_table.setRowCount(len(rows))
        for row_idx, (name, value) in enumerate(rows):
            include_item = QTableWidgetItem()
            include_item.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            include_item.setCheckState(Qt.Checked)  # default: everything selected, same as before this feature existed
            self.preview_table.setItem(row_idx, 0, include_item)

            self.preview_table.setItem(row_idx, 1, QTableWidgetItem(name))
            self.preview_table.setItem(row_idx, 2, QTableWidgetItem(str(value)))
            if self._listing_subfolders:
                self.preview_table.setItem(row_idx, 3, QTableWidgetItem(str(len(self._slice_names[name]))))

        self._sorted_names_preview = [name for name, _ in rows]
        self._sorted_values_preview = [value for _, value in rows]  # the real extracted numbers, same order

        # Keep the range spinboxes in sync with whatever sort values actually exist, and
        # default to the full range - re-runs every time the folder or sort choice changes.
        self.range_from_spin.setRange(min(self._sorted_values_preview), max(self._sorted_values_preview))
        self.range_to_spin.setRange(min(self._sorted_values_preview), max(self._sorted_values_preview))
        self.range_from_spin.setValue(min(self._sorted_values_preview))
        self.range_to_spin.setValue(max(self._sorted_values_preview))

        self.ok_button.setEnabled(True)

    def _set_all_checked(self, checked: bool):
        """Toggle every row's checkbox at once - used by the Select All/None buttons."""

        state = Qt.Checked if checked else Qt.Unchecked
        for row in range(self.preview_table.rowCount()):
            self.preview_table.item(row, 0).setCheckState(state)

    def _select_range(self):
        """Check only the rows whose sort value falls within [from, to] - unchecks everything
        else, so this always sets the selection to exactly that range rather than adding to
        whatever was checked before."""

        lo, hi = self.range_from_spin.value(), self.range_to_spin.value()

        if lo > hi:
            QMessageBox.warning(self, "Invalid Range", " 'From' must be less than or equalto 'To'.")
            return
        for row, value in enumerate(self._sorted_values_preview):
            state = Qt.Checked if lo <= value <= hi else Qt.Unchecked
            self.preview_table.item(row, 0).setCheckState(state)


    def _collect_slice_paths(self, subfolder_paths, low_memory: bool):
        """
        Subfolder mode: sort the slice files of every chosen subfolder. Uses the file names
        listed when the folder was scanned (self._slice_names), so OK lists nothing again.

        Returns:
            one list of slice file paths (in Z order) per subfolder, or None if there is a
            problem - already reported to the user, who can fix it and press OK again.
        """
        position = self.slice_number_combo.currentData()
        if position is None:
            QMessageBox.warning(self, "No Numbers Found",
                                "The slice file names contain no number to sort the slices by.")
            return None

        slice_paths_per_volume = []
        for folder in subfolder_paths:
            rows, missing = sort_by_number_in_name(self._slice_names[os.path.basename(folder)], position)
            if missing:
                QMessageBox.warning(
                    self, "Inconsistent Slice Names",
                    f"In subfolder '{os.path.basename(folder)}', {len(missing)} slice file(s) don't "
                    f"have that many numbers in their name, e.g.: {missing[0]}\n"
                    "Pick a different 'Sort slices' option."
                )
                return None
            slice_paths_per_volume.append([os.path.join(folder, name) for name, _ in rows])

        # Every subfolder becomes one 3D volume, so different slice counts mean volumes of
        # different depths - checked now, before possibly many GB are read.
        counts = [len(paths) for paths in slice_paths_per_volume]
        if min(counts) != max(counts):
            counts_text = (f"The selected subfolders don't all contain the same number of slices "
                           f"({min(counts)} to {max(counts)} - see the 'Slices' column).")
            if not low_memory:
                QMessageBox.warning(
                    self, "Different Slice Counts",
                    counts_text + "\n\nVolumes of different depths can't be combined into one "
                    "dataset. Untick the subfolders that differ, or use low-memory mode."
                )
                return None
            reply = QMessageBox.question(
                self, "Different Slice Counts",
                counts_text + "\n\nIn low-memory mode they can still be imported, but the "
                "volumes will have different depths, so the results compare volumes of "
                "different sizes. Import anyway?",
                QMessageBox.Yes | QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return None

        return slice_paths_per_volume

    def _accept(self):
        checked_rows = [
            row for row in range(self.preview_table.rowCount())
            if self.preview_table.item(row, 0).checkState() == Qt.Checked
        ]
        if not checked_rows:
            QMessageBox.warning(self, "Nothing Selected", "Please check at least one item to import.")
            return

        sorted_paths = [os.path.join(self.folder_path, self._sorted_names_preview[row]) for row in checked_rows]
        sorted_values = [self._sorted_values_preview[row] for row in checked_rows]  # same rows, same order

        if self.ask_file_type:
            is_3d_volumes = not self.radio_2d.isChecked()
            low_memory = is_3d_volumes and self.low_memory_checkbox.isChecked()

            volume_sources = None
            if self._listing_subfolders:
                volume_sources = self._collect_slice_paths(sorted_paths, low_memory)
                if volume_sources is None:
                    return  # problem already shown - keep the dialog open
            elif is_3d_volumes:
                volume_sources = sorted_paths  # one multi-page TIFF per time step

            self.is_3d_volumes = is_3d_volumes
            self.low_memory_mode = low_memory
            self.volume_sources = volume_sources

        self.sorted_file_paths = sorted_paths
        self.sorted_values = sorted_values
        self.accept()


    def get_sorted_file_paths(self):
        """Return the list of full paths (files, or subfolders in subfolder mode), in sorted order, or None if cancelled."""
        return self.sorted_file_paths

    def get_sorted_values(self):
        """Return the actual numbers extracted from each name, in the same order as get_sorted_file_paths()."""
        return self.sorted_values

    def get_is_3d_volumes(self):
        """Only meaningful when ask_file_type=True: True if each item is a 3D volume (a
        multi-page TIFF or a subfolder of slices), False if each is a 2D slice."""
        return self.is_3d_volumes

    def get_low_memory_mode(self):
        """Only meaningful when ask_file_type=True and get_is_3d_volumes() is True."""
        return self.low_memory_mode

    def get_volume_sources(self):
        """
        Only meaningful when get_is_3d_volumes() is True: one entry per time step, in
        sorted order, each a "source" for load_volume() - a multi-page TIFF path, or (in
        subfolder mode) the list of that subfolder's slice paths in Z order.
        """
        return self.volume_sources
