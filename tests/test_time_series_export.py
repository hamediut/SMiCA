"""
Unit tests for File > Save As > Time Series (utils/time_series_export.py): one multi-page
TIFF per time step, continuing an interrupted export, and export_info.json.
"""

import os

import numpy as np
import pytest
import tifffile

from src.micro_gui.processing.cropping import CropBox
from src.micro_gui.processing.speckles import SpeckleSettings
from src.micro_gui.utils.time_series_export import (
    PART_SUFFIX,
    UNITS_PER_VOLUME,
    export_time_series,
    find_settings_conflict,
    make_export_info,
    merge_export_info,
    read_export_info,
    write_export_info,
)


def make_volumes(n=3, shape=(4, 5, 6)):
    """n small uint8 volumes, every voxel of volume t equal to t + 1."""
    return [np.full(shape, t + 1, dtype=np.uint8) for t in range(n)]


def loader_for(volumes, calls=None):
    """A load_time_step function for export_time_series, recording which steps were loaded."""
    def load(t, progress_callback, should_cancel):
        if calls is not None:
            calls.append(t)
        progress_callback(1, 2)  # half way through "reading"
        return volumes[t]
    return load


def test_writes_one_multipage_tiff_per_time_step(tmp_path):
    volumes = make_volumes()
    names = ["step_00.tif", "step_05.tif", "step_10.tif"]
    progress = []

    written, n_skipped, cancelled = export_time_series(
        tmp_path, names, loader_for(volumes),
        progress_callback=lambda done, total: progress.append((done, total)),
    )

    assert written == names and n_skipped == 0 and not cancelled
    for name, volume in zip(names, volumes):
        read_back = tifffile.imread(tmp_path / name)
        assert read_back.shape == volume.shape and read_back.dtype == np.uint8
        np.testing.assert_array_equal(read_back, volume)
    assert progress[-1] == (3 * UNITS_PER_VOLUME, 3 * UNITS_PER_VOLUME)
    with tifffile.TiffFile(tmp_path / names[0]) as tif:  # compressed, losslessly (checked above)
        assert tif.pages[0].compression == tifffile.COMPRESSION.ADOBE_DEFLATE
    assert not any(name.endswith(PART_SUFFIX) for name in os.listdir(tmp_path))


def test_skips_time_steps_that_are_already_exported(tmp_path):
    volumes = make_volumes()
    names = ["a.tif", "b.tif", "c.tif"]
    tifffile.imwrite(tmp_path / "b.tif", volumes[1], photometric="minisblack")
    calls = []

    written, n_skipped, cancelled = export_time_series(tmp_path, names, loader_for(volumes, calls))

    assert calls == [0, 2]  # "b" was never loaded
    assert written == ["a.tif", "c.tif"] and n_skipped == 1 and not cancelled


def test_cancel_stops_between_volumes_and_keeps_finished_files(tmp_path):
    volumes = make_volumes()
    names = ["a.tif", "b.tif", "c.tif"]
    calls = []
    # Cancel once the first volume has been loaded.
    written, _, cancelled = export_time_series(
        tmp_path, names, loader_for(volumes, calls), should_cancel=lambda: len(calls) >= 1,
    )

    assert cancelled and written == ["a.tif"]
    assert sorted(os.listdir(tmp_path)) == ["a.tif"]

    # Running it again continues with the rest.
    written, n_skipped, cancelled = export_time_series(tmp_path, names, loader_for(volumes))
    assert written == ["b.tif", "c.tif"] and n_skipped == 1 and not cancelled


def test_cancel_while_loading_writes_nothing_for_that_step(tmp_path):
    def load(t, progress_callback, should_cancel):
        return None  # load_volume returns None when cancelled mid-way

    written, _, cancelled = export_time_series(tmp_path, ["a.tif"], load)
    assert cancelled and written == [] and os.listdir(tmp_path) == []


def test_error_while_writing_leaves_no_half_written_file(tmp_path, monkeypatch):
    from src.micro_gui.utils import time_series_export

    def failing_save(path, volume, **kwargs):
        with open(path, "wb") as f:
            f.write(b"half a volume")
        raise OSError("disk full")
    monkeypatch.setattr(time_series_export, "save_tiff", failing_save)

    with pytest.raises(OSError, match="disk full"):
        export_time_series(tmp_path, ["a.tif"], loader_for(make_volumes(1)))
    assert os.listdir(tmp_path) == []  # neither "a.tif" nor "a.tif.part"


# --- export_info.json -------------------------------------------------------------------------

def make_info(crop_box=CropBox(10, 890, 100, 980, 120, 1000), binarized=False, foreground=np.uint8(2),
              steps=(("a.tif", "a", 0), ("b.tif", "b", 5)), speckles=None):
    return make_export_info(
        r"X:\data\scan", crop_box, foreground, binarized,
        volume_shape_zyx=(880, 880, 880), dtype=np.uint8, time_steps=list(steps), speckles=speckles,
    )


def test_export_info_round_trips_through_json(tmp_path):
    info = make_info(binarized=True)
    write_export_info(tmp_path, info)
    read_back = read_export_info(tmp_path)

    assert read_back == info
    assert read_back["crop_box"] == {"z_start": 10, "z_stop": 890, "y_start": 100, "y_stop": 980,
                                     "x_start": 120, "x_stop": 1000}
    assert read_back["foreground_value"] == 2  # a numpy value, stored as a plain number
    assert read_back["compression"].startswith("deflate")


def test_foreground_value_only_recorded_when_applied():
    assert make_info(binarized=False)["foreground_value"] is None
    assert make_info(binarized=True)["foreground_value"] == 2


def test_read_export_info_without_file(tmp_path):
    assert read_export_info(tmp_path) is None


def test_settings_conflict():
    base = make_info()
    assert find_settings_conflict(base, make_info(steps=(("c.tif", "c", 10),))) is None  # other steps: fine
    assert find_settings_conflict(base, make_info(crop_box=CropBox(0, 880, 100, 980, 120, 1000))) == "crop_box"
    assert find_settings_conflict(base, make_info(binarized=True)) == "binarized"

    other_case = dict(base, source_folder=r"x:\DATA\scan")  # same folder on Windows
    if os.name == "nt":
        assert find_settings_conflict(base, other_case) is None


def test_speckle_removal_is_recorded_and_must_match():
    cleaned = make_info(speckles=SpeckleSettings(1, 2, 'face'))
    assert cleaned["speckles"] == {"foreground_max_size": 1, "background_max_size": 2, "connectivity": "face"}
    assert make_info()["speckles"] is None

    assert find_settings_conflict(make_info(), cleaned) == "speckles"
    assert find_settings_conflict(cleaned, make_info(speckles=SpeckleSettings(1, 1, 'face'))) == "speckles"
    # an export made before Remove Speckles existed has no entry: it removed none
    older = make_info()
    del older["speckles"]
    assert find_settings_conflict(older, make_info()) is None
    assert find_settings_conflict(older, cleaned) == "speckles"


def test_merge_keeps_earlier_time_steps():
    old = make_info(steps=(("a.tif", "a", 0), ("b.tif", "b", 5)))
    new = make_info(steps=(("c.tif", "c", 10), ("a.tif", "a", 0)))
    merged = merge_export_info(old, new)
    assert [step["file"] for step in merged["time_steps"]] == ["a.tif", "b.tif", "c.tif"]
