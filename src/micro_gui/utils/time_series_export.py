"""
File > Save As > Time Series: write every time step of a 4D dataset as its own multi-page
TIFF file, with the crop, binarization and speckle removal recorded for the series applied.

Meant for large datasets, e.g. thousands of slice files per time step on a slow network
share: they are read ONCE (only the slices inside the crop), and every later analysis
reads the compact exported files instead - one file per time step, ideally on a local disk.

Next to the volumes an `export_info.json` file records how they were made (source folder,
crop box, binarization, speckle removal), so the export can be traced later, and so an
interrupted export can be continued safely - only into a folder whose earlier export used
the same settings.

GUI-free, so it runs in a background QThread (ExportTimeSeriesThread in image_viewer.py)
and can be tested without Qt.
"""

import dataclasses
import json
import os
from datetime import datetime

from .image_utils import DEFLATE_LEVEL, long_path_safe, save_tiff

EXPORT_INFO_FILE = "export_info.json"

# A volume is written as "<name>.part" first and only renamed to its real name once it is
# complete - so a file with the real name is always a complete volume, even if the export
# was cancelled or crashed half-way through writing it.
PART_SUFFIX = ".part"

# Progress is reported in thousandths of a volume, so it moves while one volume loads.
UNITS_PER_VOLUME = 1000

# The info entries that must match for two exports to share a folder. ("speckles" is
# missing from exports made before Remove Speckles existed - read as None, i.e. none
# removed, which is what they did.)
_SETTING_KEYS = ("source_folder", "crop_box", "binarized", "foreground_value", "speckles",
                 "volume_shape_zyx", "dtype")


def _plain(value):
    """A numpy number (e.g. a pixel value read from an image) as a plain Python one, for JSON."""
    return value.item() if hasattr(value, "item") else value


def make_export_info(source_folder, crop_box, foreground_value, binarized,
                     volume_shape_zyx, dtype, time_steps, speckles=None):
    """
    The contents of export_info.json for one export.

    Args:
        source_folder: the folder the time series was imported from.
        crop_box: the CropBox cut out of every time step, in the coordinates of the
            original volumes (starts inclusive, stops exclusive) - or None.
        foreground_value: Process > Binarize's foreground value for the series, or None.
        binarized: True if the files are written binarized (0/1), False if they keep the
            original labels.
        volume_shape_zyx: shape of every exported volume.
        dtype: data type of the exported volumes.
        time_steps: list of (file_name, source_name, sort_value), one per time step.
        speckles: Process > Remove Speckles' SpeckleSettings for the series, or None.
    """
    return {
        "created_by": "SMiCA - File > Save As > Time Series",
        "created": datetime.now().isoformat(timespec="seconds"),
        "source_folder": os.path.normpath(source_folder),
        "crop_box": None if crop_box is None else {k: int(v) for k, v in dataclasses.asdict(crop_box).items()},
        "binarized": bool(binarized),
        # Only recorded when it was applied to the files - otherwise they keep every label.
        "foreground_value": _plain(foreground_value) if binarized else None,
        # e.g. {"foreground_max_size": 1, "background_max_size": 1, "connectivity": "face"}
        "speckles": None if speckles is None else dataclasses.asdict(speckles),
        "volume_shape_zyx": [int(n) for n in volume_shape_zyx],
        "dtype": str(dtype),
        # Lossless - the files hold exactly the values shown in the viewer.
        "compression": f"deflate (zlib level {DEFLATE_LEVEL})",
        "time_steps": [
            {"file": file_name, "source": source_name, "sort_value": _plain(sort_value)}
            for file_name, source_name, sort_value in time_steps
        ],
    }


def read_export_info(folder):
    """The export_info.json of an earlier export into `folder`, or None if there is none."""
    path = long_path_safe(os.path.join(folder, EXPORT_INFO_FILE))
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_export_info(folder, info):
    with open(long_path_safe(os.path.join(folder, EXPORT_INFO_FILE)), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)


def find_settings_conflict(old_info, new_info):
    """
    The first setting (key of the info dict) in which an earlier export into the same
    folder (old_info) differs from a new one (new_info), or None if they match - i.e. the
    new export may continue the old one, and the files of both belong together.
    """
    for key in _SETTING_KEYS:
        old, new = old_info.get(key), new_info.get(key)
        if key == "source_folder" and old is not None and new is not None:
            old, new = os.path.normcase(os.path.normpath(old)), os.path.normcase(os.path.normpath(new))
        if old != new:
            return key
    return None


def merge_export_info(old_info, new_info):
    """
    new_info, with the time steps of an earlier, matching export into the same folder kept
    in its list - e.g. when the first run exported only some of them.
    """
    steps = {step["file"]: step for step in (old_info or {}).get("time_steps", [])}
    steps.update({step["file"]: step for step in new_info["time_steps"]})
    merged = dict(new_info)
    merged["time_steps"] = sorted(steps.values(), key=lambda step: (step["sort_value"], step["file"]))
    return merged


def export_time_series(folder, file_names, load_time_step,
                       progress_callback=None, should_cancel=None, on_volume_start=None):
    """
    Write time step t as `file_names[t]` into `folder` - one multi-page TIFF, compressed
    losslessly with Deflate (see save_tiff) - for every t whose file isn't there yet, so
    an interrupted export continues where it stopped. See PART_SUFFIX for how
    half-written files are kept apart.

    Args:
        folder: existing output folder.
        file_names: one file name per time step, e.g. "scan_t05.tif".
        load_time_step: function(t, progress_callback, should_cancel) returning the
            (Z, Y, X) volume of time step t, or None if cancelled while loading.
        progress_callback: optional f(done, total), in UNITS_PER_VOLUME per volume still
            to write (time steps that already have a file don't count).
        should_cancel: optional f() -> bool, checked while loading and between volumes.
        on_volume_start: optional f(number, count, file_name), called before each volume,
            with number counting from 1 up to the number of volumes still to write.

    Returns:
        (written, n_skipped, cancelled): the file names written by this call, the number
        of time steps skipped because their file already existed, and whether it stopped
        because should_cancel() returned True.
    """
    to_do = [t for t, name in enumerate(file_names)
             if not os.path.exists(long_path_safe(os.path.join(folder, name)))]
    n_skipped = len(file_names) - len(to_do)
    total = len(to_do) * UNITS_PER_VOLUME
    written = []

    for k, t in enumerate(to_do):
        if should_cancel is not None and should_cancel():
            return written, n_skipped, True

        name = file_names[t]
        if on_volume_start is not None:
            on_volume_start(k + 1, len(to_do), name)

        def on_load_progress(done, n, k=k):
            # Loading is most of the work; the last unit is left for writing the file.
            if progress_callback is not None:
                progress_callback(k * UNITS_PER_VOLUME + done * (UNITS_PER_VOLUME - 1) // max(n, 1), total)

        volume = load_time_step(t, on_load_progress, should_cancel)
        if volume is None:
            return written, n_skipped, True

        final_path = long_path_safe(os.path.join(folder, name))
        part_path = final_path + PART_SUFFIX
        try:
            save_tiff(part_path, volume, compress=True)
            os.replace(part_path, final_path)
        except BaseException:
            if os.path.exists(part_path):
                os.remove(part_path)  # never leave a half-written file behind
            raise
        written.append(name)
        del volume  # free this time step before the next one is loaded

        if progress_callback is not None:
            progress_callback((k + 1) * UNITS_PER_VOLUME, total)

    return written, n_skipped, False
