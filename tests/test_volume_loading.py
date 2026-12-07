"""
Unit tests for loading time-step volumes and sorting image files/folders by a number in
their names (utils/image_utils.py) - used by File > Import Time Series.
"""

import numpy as np
import pytest
import tifffile

from src.micro_gui.processing.cropping import CropBox
from src.micro_gui.utils.image_utils import (
    LAST_NUMBER,
    binarize,
    distinct_values,
    list_slice_folders,
    list_tiff_files,
    load_slice_stack,
    load_volume,
    number_in_name,
    run_in_parallel,
    sort_by_number_in_name,
)


def write_slices(folder, values, shape=(4, 5)):
    """Write one uint16 slice file per value into `folder`, named slice_<z>.tif with z
    starting at 1, every pixel equal to that value - so the Z order can be checked after
    loading. Returns the slice paths in Z order."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for z, value in enumerate(values, start=1):
        path = folder / f"slice_{z}.tif"
        tifffile.imwrite(path, np.full(shape, value, dtype=np.uint16))
        paths.append(str(path))
    return paths


# --- number_in_name / sort_by_number_in_name ---------------------------------------------

def test_number_in_name_by_position_and_last():
    name = "scan_2024_t05_z0012.tif"
    assert number_in_name(name, 0) == 2024
    assert number_in_name(name, 1) == 5
    assert number_in_name(name, LAST_NUMBER) == 12
    assert number_in_name(name, 3) is None        # only 3 numbers in the name
    assert number_in_name("no_digits.tif", LAST_NUMBER) is None


def test_sort_by_number_is_numeric_not_alphabetical():
    names = ["slice_10.tif", "slice_2.tif", "slice_1.tif"]
    rows, missing = sort_by_number_in_name(names, LAST_NUMBER)
    assert rows == [("slice_1.tif", 1), ("slice_2.tif", 2), ("slice_10.tif", 10)]
    assert missing == []


def test_sort_by_number_reports_names_without_that_number():
    rows, missing = sort_by_number_in_name(["a_1_7.tif", "b_3.tif"], 1)
    assert rows == [("a_1_7.tif", 7)]
    assert missing == ["b_3.tif"]


# --- listing folders ------------------------------------------------------------------------

def test_list_tiff_files_ignores_other_files(tmp_path):
    for name in ["b.tif", "a.TIFF", "notes.txt", "c.png"]:
        (tmp_path / name).write_bytes(b"")
    assert list_tiff_files(tmp_path) == ["a.TIFF", "b.tif"]


def test_list_slice_folders_lists_slices_and_skips_folders_without_tiffs(tmp_path):
    write_slices(tmp_path / "t_5", [1, 2, 3])
    write_slices(tmp_path / "t_0", [1, 2])
    (tmp_path / "metadata").mkdir()
    (tmp_path / "metadata" / "log.txt").write_text("not an image")
    (tmp_path / "loose_file.tif").write_bytes(b"")  # a file, not a subfolder

    assert list_slice_folders(tmp_path) == [
        ("t_0", ["slice_1.tif", "slice_2.tif"]),
        ("t_5", ["slice_1.tif", "slice_2.tif", "slice_3.tif"]),
    ]


def test_list_slice_folders_reports_progress_and_can_be_cancelled(tmp_path):
    for t in range(5):
        write_slices(tmp_path / f"t_{t}", [1])

    calls = []
    list_slice_folders(tmp_path, progress_callback=lambda done, total: calls.append((done, total)))
    assert calls[-1] == (5, 5)

    assert list_slice_folders(tmp_path, should_cancel=lambda: True) is None


# --- run_in_parallel -------------------------------------------------------------------------

def test_run_in_parallel_keeps_the_input_order():
    import time
    # Later items finish FIRST, so results arrive out of order.
    results = run_in_parallel(lambda i: time.sleep(0.01 * (5 - i)) or i * 10, range(5), max_workers=5)
    assert results == [0, 10, 20, 30, 40]


def test_run_in_parallel_reraises_errors():
    def fail_on_3(i):
        if i == 3:
            raise ValueError("bad item 3")
        return i

    with pytest.raises(ValueError, match="bad item 3"):
        run_in_parallel(fail_on_3, range(10))


def test_run_in_parallel_handles_no_items():
    assert run_in_parallel(lambda i: i, []) == []


# --- loading volumes ------------------------------------------------------------------------

def test_load_slice_stack_keeps_the_given_order(tmp_path):
    paths = write_slices(tmp_path, [10, 20, 30])
    volume = load_slice_stack(paths[::-1])  # reversed on purpose: the list order IS the Z order

    assert volume.shape == (3, 4, 5)
    assert volume.dtype == np.uint16
    assert volume[:, 0, 0].tolist() == [30, 20, 10]


def test_load_slice_stack_many_slices_in_order_with_progress(tmp_path):
    # More slices than threads, so every thread reads several.
    values = list(range(100, 180))
    paths = write_slices(tmp_path, values)

    calls = []
    volume = load_slice_stack(paths, progress_callback=lambda done, total: calls.append((done, total)))

    assert volume[:, 0, 0].tolist() == values
    assert calls[-1] == (80, 80)  # counts the first slice too


def test_load_slice_stack_can_be_cancelled(tmp_path):
    paths = write_slices(tmp_path, [1, 2, 3])
    assert load_slice_stack(paths, should_cancel=lambda: True) is None


def test_load_slice_stack_rejects_mismatched_slices(tmp_path):
    paths = write_slices(tmp_path, [1, 2])
    odd = tmp_path / "odd.tif"
    tifffile.imwrite(odd, np.zeros((7, 7), dtype=np.uint16))

    with pytest.raises(ValueError, match="same shape"):
        load_slice_stack(paths + [str(odd)])


def test_load_volume_reads_both_storage_layouts(tmp_path):
    expected = np.arange(3 * 4 * 5, dtype=np.uint16).reshape(3, 4, 5)

    # One multi-page TIFF per time step.
    tif_path = tmp_path / "volume.tif"
    tifffile.imwrite(tif_path, expected, photometric='minisblack')
    np.testing.assert_array_equal(load_volume(str(tif_path)), expected)

    # One subfolder of slice files per time step.
    slice_paths = []
    for z in range(expected.shape[0]):
        path = tmp_path / f"z_{z}.tif"
        tifffile.imwrite(path, expected[z])
        slice_paths.append(str(path))
    np.testing.assert_array_equal(load_volume(slice_paths), expected)


# --- cropping and binarizing while loading -------------------------------------------------

def write_volume_slices(folder, volume):
    """Write volume[z] as folder/z_<z>.tif; returns the paths in Z order."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for z in range(volume.shape[0]):
        path = folder / f"z_{z}.tif"
        tifffile.imwrite(path, volume[z])
        paths.append(str(path))
    return paths


def test_load_volume_crops_slices_and_reads_only_the_z_range(tmp_path):
    volume = np.arange(6 * 8 * 10, dtype=np.uint16).reshape(6, 8, 10)
    paths = write_volume_slices(tmp_path, volume)
    box = CropBox(z_start=2, z_stop=5, y_start=1, y_stop=7, x_start=3, x_stop=9)

    # Slices outside the Z range must never be opened: replace them by paths that don't exist.
    paths = ["missing_0.tif", "missing_1.tif"] + paths[2:5] + ["missing_5.tif"]
    cropped = load_volume(paths, crop_box=box)

    np.testing.assert_array_equal(cropped, volume[2:5, 1:7, 3:9])


def test_load_volume_crops_a_multipage_tiff(tmp_path):
    volume = np.arange(6 * 8 * 10, dtype=np.uint16).reshape(6, 8, 10)
    path = tmp_path / "volume.tif"
    tifffile.imwrite(path, volume, photometric='minisblack')
    box = CropBox(z_start=1, z_stop=4, y_start=0, y_stop=8, x_start=2, x_stop=5)

    cropped = load_volume(str(path), crop_box=box)

    np.testing.assert_array_equal(cropped, volume[1:4, :, 2:5])
    assert cropped.base is None  # a copy - the uncropped volume can be freed


def test_load_volume_rejects_a_crop_that_does_not_fit(tmp_path):
    paths = write_volume_slices(tmp_path, np.zeros((4, 8, 10), dtype=np.uint8))
    with pytest.raises(ValueError, match="Z range"):
        load_volume(paths, crop_box=CropBox(2, 6, 0, 8, 0, 10))   # only 4 slices
    with pytest.raises(ValueError, match="doesn't fit"):
        load_volume(paths, crop_box=CropBox(0, 4, 0, 8, 0, 11))   # 11 columns, only 10


def test_load_volume_binarizes_after_cropping(tmp_path):
    labels = np.random.default_rng(1).integers(1, 4, size=(5, 6, 7), dtype=np.uint8)  # 1, 2, 3
    paths = write_volume_slices(tmp_path, labels)
    box = CropBox(1, 4, 0, 6, 2, 7)

    result = load_volume(paths, crop_box=box, foreground_value=2)

    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, (labels[1:4, :, 2:7] == 2).astype(np.uint8))


def test_binarize_gives_uint8_zeros_and_ones():
    image = np.array([[1, 2], [3, 2]], dtype=np.uint16)
    result = binarize(image, 2)
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, [[0, 1], [0, 1]])


# --- distinct_values -------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int16, np.float32, bool])
def test_distinct_values_matches_np_unique(dtype):
    rng = np.random.default_rng(0)
    image = rng.integers(0, 4, size=(6, 30, 40)).astype(dtype)
    if dtype == np.uint16:
        image[0, 0, 0] = 65535  # the largest possible value is counted too
    result = distinct_values(image)

    np.testing.assert_array_equal(result, np.unique(image))
    assert result.dtype == image.dtype


def test_distinct_values_counts_every_chunk(monkeypatch):
    # Force several chunks, so values that only occur in a later chunk must still be found.
    from src.micro_gui.utils import image_utils
    monkeypatch.setattr(image_utils, "_DISTINCT_VALUES_CHUNK", 7)
    image = np.zeros((3, 5, 5), dtype=np.uint8)
    image[-1, -1, -1] = 9

    np.testing.assert_array_equal(distinct_values(image), [0, 9])
