"""
Tests for Process > Remove Speckles: the cleaning in processing/speckles.py, its use when a
4D time step is loaded (load_volume), the settings dialog, and the viewer's menu action
(run offscreen, with the dialog and message boxes replaced, never shown).

The cleaning is checked against a plain reference: label the whole image at once with
scipy and keep the objects above the size, first for the foreground, then for the
background of the result.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before the QApplication exists

import numpy as np
import pytest
import tifffile
from PySide6.QtWidgets import QApplication, QDialog
from scipy import ndimage
from skimage.morphology import ball

from src.micro_gui.analysis.minkowski import minkowski_3d
from src.micro_gui.processing import speckles
from src.micro_gui.processing.speckles import SpeckleSettings, remove_speckles
from src.micro_gui.utils.image_utils import load_volume


# --- reference ----------------------------------------------------------------------------

def _reference_specks(phase, max_size, connectivity, planar):
    """Voxels of `phase` (bool) in objects of at most max_size voxels, the whole image at once."""
    if planar:  # each 2D frame on its own
        return np.stack([_reference_specks(frame, max_size, connectivity, False) for frame in phase])
    structure = ndimage.generate_binary_structure(phase.ndim, 1 if connectivity == 'face' else phase.ndim)
    labels, _ = ndimage.label(phase, structure=structure)
    sizes = np.bincount(labels.ravel())
    small = sizes <= max_size
    small[0] = False
    return small[labels]


def reference_clean(image, settings, planar=False):
    out = image.astype(bool)
    other = {'face': 'full', 'full': 'face'}[settings.connectivity]
    if settings.foreground_max_size:
        out &= ~_reference_specks(out, settings.foreground_max_size, settings.connectivity, planar)
    if settings.background_max_size:
        out |= _reference_specks(~out, settings.background_max_size, other, planar)
    return out


def noise(shape, fraction, seed=0):
    """Random 0/1 image with many small objects of both phases."""
    return (np.random.default_rng(seed).random(shape) < fraction).astype(np.uint8)


# --- what is removed and filled ---------------------------------------------------------

def test_single_voxels_of_both_phases_are_cleaned_and_larger_objects_kept():
    volume = np.zeros((20, 20, 20), dtype=np.uint8)
    volume[2:10, 2:10, 2:10] = 1
    volume[6, 6, 6] = 0           # a one-voxel cavity in the cube: filled
    volume[15, 15, 15] = 1        # a one-voxel speck: removed
    volume[15, 3, 3:5] = 1        # two voxels sharing a face: kept

    counts = remove_speckles(volume, SpeckleSettings(1, 1, 'face'))

    assert counts == (1, 1)
    expected = np.zeros_like(volume)
    expected[2:10, 2:10, 2:10] = 1
    expected[15, 3, 3:5] = 1
    np.testing.assert_array_equal(volume, expected)


@pytest.mark.parametrize("max_size, n_left", [(0, 4), (1, 3), (2, 2), (3, 1), (4, 0)])
def test_foreground_specks_up_to_max_size_are_removed(max_size, n_left):
    volume = np.zeros((10, 30, 30), dtype=np.uint8)
    for k, size in enumerate([1, 2, 3, 4]):  # straight rows of 1 to 4 voxels, far apart
        volume[5, 5 + 6 * k, 5:5 + size] = 1

    remove_speckles(volume, SpeckleSettings(max_size, 0))

    assert ndimage.label(volume)[1] == n_left


def test_face_connectivity_separates_voxels_that_only_touch_at_a_corner():
    volume = np.zeros((5, 5, 5), dtype=np.uint8)
    volume[1, 1, 1] = volume[2, 2, 2] = 1

    face = volume.copy()
    assert remove_speckles(face, SpeckleSettings(1, 0, 'face')) == (2, 0)  # two objects of 1 voxel
    assert not face.any()

    full = volume.copy()
    assert remove_speckles(full, SpeckleSettings(1, 0, 'full')) == (0, 0)  # one object of 2 voxels
    np.testing.assert_array_equal(full, volume)


def test_background_uses_the_other_connectivity():
    # Two background voxels inside a solid block, touching only at a corner.
    volume = np.ones((7, 7, 7), dtype=np.uint8)
    volume[2, 2, 2] = volume[3, 3, 3] = 0

    # face foreground: the background is 26-connected, so this is ONE speck of 2 voxels
    kept = volume.copy()
    assert remove_speckles(kept, SpeckleSettings(0, 1, 'face')) == (0, 0)
    assert remove_speckles(kept, SpeckleSettings(0, 2, 'face')) == (0, 2)
    assert kept.all()

    # full foreground: the background is 6-connected - two specks of 1 voxel
    filled = volume.copy()
    assert remove_speckles(filled, SpeckleSettings(0, 1, 'full')) == (0, 2)
    assert filled.all()


def test_foreground_specks_are_removed_before_the_background_is_filled():
    # A 3 x 3 x 3 background pocket inside a solid cube, with one foreground voxel in its
    # middle. Removing that voxel first makes the pocket 27 voxels, which are then filled.
    volume = np.ones((9, 9, 9), dtype=np.uint8)
    volume[3:6, 3:6, 3:6] = 0
    volume[4, 4, 4] = 1

    assert remove_speckles(volume, SpeckleSettings(1, 27)) == (1, 27)
    assert volume.all()


def test_isolated_voxels_at_the_image_border_are_cleaned_too():
    volume = np.zeros((4, 4, 4), dtype=np.uint8)
    volume[0, 0, 0] = 1
    remove_speckles(volume, SpeckleSettings(1, 0))
    assert not volume.any()


# --- exact on volumes of any size ---------------------------------------------------------

SETTINGS = [SpeckleSettings(1, 1, 'face'), SpeckleSettings(1, 1, 'full'), SpeckleSettings(2, 3, 'face'),
            SpeckleSettings(5, 0, 'full'), SpeckleSettings(0, 4, 'face'), SpeckleSettings(7, 7, 'full')]


@pytest.mark.parametrize("settings", SETTINGS)
@pytest.mark.parametrize("block_voxels", [speckles._BLOCK_VOXELS, 1, 3 * 24 * 26])
def test_3d_matches_labelling_the_whole_volume_for_any_block_size(settings, block_voxels, monkeypatch):
    # block_voxels=1: one slice per block (plus the margins); 3 slices; and the whole volume
    monkeypatch.setattr(speckles, "_BLOCK_VOXELS", block_voxels)
    n_changed = 0
    for fraction in (0.25, 0.75):  # mostly background, then mostly foreground
        volume = noise((30, 24, 26), fraction)
        expected = reference_clean(volume, settings)

        n_changed += sum(remove_speckles(volume, settings))

        np.testing.assert_array_equal(volume, expected)
    assert n_changed > 0  # the test images do have specks to clean


@pytest.mark.parametrize("settings", SETTINGS)
def test_2d_image_matches_labelling(settings):
    image = noise((60, 50), 0.4, seed=1)
    expected = reference_clean(image, settings)

    remove_speckles(image, settings)  # a 2D image is changed in place too

    np.testing.assert_array_equal(image, expected)


@pytest.mark.parametrize("settings", SETTINGS)
def test_2d_time_series_cleans_each_frame_on_its_own(settings, monkeypatch):
    monkeypatch.setattr(speckles, "_BLOCK_VOXELS", 2 * 30 * 40)  # two frames per block
    stack = noise((7, 30, 40), 0.4, seed=2)
    expected = reference_clean(stack, settings, planar=True)

    remove_speckles(stack, settings, per_frame_2d=True)

    np.testing.assert_array_equal(stack, expected)


def test_per_frame_and_3d_differ_for_a_pixel_joined_only_through_other_frames():
    stack = np.zeros((3, 9, 9), dtype=np.uint8)
    stack[:, 4, 4] = 1  # one pixel in each frame; in 3D a column of 3 voxels

    as_volume = stack.copy()
    remove_speckles(as_volume, SpeckleSettings(1, 0))
    assert as_volume.sum() == 3

    remove_speckles(stack, SpeckleSettings(1, 0), per_frame_2d=True)
    assert stack.sum() == 0


# --- data types, progress, cancelling -----------------------------------------------------

def test_bool_image_and_counts():
    volume = noise((12, 15, 15), 0.3).astype(bool)
    before = volume.copy()
    removed, filled = remove_speckles(volume, SpeckleSettings(1, 1))
    assert volume.dtype == bool
    assert removed == np.count_nonzero(before & ~volume)
    assert filled == np.count_nonzero(~before & volume)


def test_progress_counts_slices_of_both_steps_and_cancel_stops(monkeypatch):
    monkeypatch.setattr(speckles, "_BLOCK_VOXELS", 1)
    volume = noise((5, 8, 8), 0.3)
    calls = []
    remove_speckles(volume, SpeckleSettings(1, 1), progress_callback=lambda d, t: calls.append((d, t)))
    assert calls == [(d, 10) for d in range(1, 11)]  # 5 slices, twice (foreground, background)

    assert remove_speckles(noise((5, 8, 8), 0.3), SpeckleSettings(1, 1), should_cancel=lambda: True) is None


def test_rejects_wrong_input():
    with pytest.raises(ValueError):
        remove_speckles(np.zeros((2, 2, 2, 2)), SpeckleSettings())
    with pytest.raises(ValueError):
        remove_speckles(np.zeros((4, 4)), SpeckleSettings(), per_frame_2d=True)


# --- settings -------------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs", [dict(foreground_max_size=-1), dict(background_max_size=1.5),
                                    dict(foreground_max_size=True), dict(connectivity='26')])
def test_settings_reject_invalid_values(kwargs):
    with pytest.raises(ValueError):
        SpeckleSettings(**kwargs)


def test_settings_descriptions():
    assert SpeckleSettings(np.int64(2), 2.0).foreground_max_size == 2  # stored as plain ints
    assert SpeckleSettings().describe() == (
        "foreground specks up to 1 voxel removed, background specks up to 1 voxel filled (face connectivity)")
    assert SpeckleSettings(3, 0, 'full').describe("pixel") == "foreground specks up to 3 pixels removed (full connectivity)"
    assert SpeckleSettings(0, 2).short_description() == "specks filled ≤ 2"


# --- why: the Euler characteristic --------------------------------------------------------

def test_cleaning_gives_the_euler_characteristic_of_the_structure_itself():
    """Each speck adds +1: a foreground speck as an object, a background speck as a cavity."""
    volume = np.zeros((40, 40, 40), dtype=np.uint8)
    volume[5:26, 5:26, 5:26] = ball(10)
    for z, y, x in [(30, 30, 30), (34, 8, 30), (8, 34, 34)]:    # 3 isolated pore voxels
        volume[z, y, x] = 1
    for z, y, x in [(15, 15, 15), (12, 15, 18), (18, 12, 15)]:  # 3 one-voxel cavities in the ball
        volume[z, y, x] = 0

    assert minkowski_3d(volume)['euler'] == pytest.approx(1 + 3 + 3)
    remove_speckles(volume, SpeckleSettings(1, 1))
    assert minkowski_3d(volume)['euler'] == pytest.approx(1)


# --- 4D time steps: load_volume -------------------------------------------------------------

def test_load_volume_removes_speckles_after_binarizing(tmp_path):
    labels = np.random.default_rng(3).choice(np.array([0, 2, 5], dtype=np.uint8), size=(10, 12, 14))
    path = str(tmp_path / "t0.tif")
    tifffile.imwrite(path, labels, photometric='minisblack')
    settings = SpeckleSettings(2, 1)

    volume = load_volume(path, foreground_value=2, speckles=settings)

    np.testing.assert_array_equal(volume, reference_clean(labels == 2, settings))


def test_load_volume_cancelled_while_removing_speckles(tmp_path):
    path = str(tmp_path / "t0.tif")
    tifffile.imwrite(path, noise((4, 6, 6), 0.3), photometric='minisblack')
    assert load_volume(path, speckles=SpeckleSettings(), should_cancel=lambda: True) is None


# --- the dialog -------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_dialog_defaults_clean_single_voxels_of_both_phases(qapp):
    from src.micro_gui.gui.speckle_removal_dialog import SpeckleRemovalDialog

    dialog = SpeckleRemovalDialog(is_3d=True)
    assert dialog.foreground_spin.suffix() == " voxel"
    dialog._accept()
    assert dialog.get_settings() == SpeckleSettings(1, 1, 'face')


def test_dialog_choices(qapp):
    from src.micro_gui.gui.speckle_removal_dialog import SpeckleRemovalDialog

    dialog = SpeckleRemovalDialog(is_3d=False, note="Time series of 2D images")
    assert dialog.background_spin.suffix() == " pixel"
    assert dialog.connectivity_combo.itemText(1).startswith("8")

    dialog.foreground_spin.setValue(4)
    assert dialog.foreground_spin.suffix() == " pixels"
    dialog.background_check.setChecked(False)
    assert not dialog.background_spin.isEnabled()
    dialog.connectivity_combo.setCurrentIndex(1)
    dialog._accept()
    assert dialog.get_settings() == SpeckleSettings(4, 0, 'full')

    dialog.foreground_check.setChecked(False)  # neither step: nothing to do
    assert not dialog.ok_button.isEnabled()


# --- the viewer: Process > Remove Speckles... ------------------------------------------------

@pytest.fixture
def viewer(qapp, monkeypatch):
    """An ImageViewer whose Remove Speckles dialog is accepted with `viewer.chosen` and
    whose thread runs at once (no event loop needed); message boxes record their title."""
    from src.micro_gui.gui import image_viewer as iv

    window = iv.ImageViewer()
    window.chosen = SpeckleSettings(1, 1)
    window.messages = []

    class AcceptedDialog:
        def __init__(self, is_3d, note, parent):
            window.dialog_is_3d = is_3d

        def exec(self):
            return QDialog.Accepted

        def get_settings(self):
            return window.chosen

    monkeypatch.setattr(iv, "SpeckleRemovalDialog", AcceptedDialog)
    monkeypatch.setattr(iv.SpeckleRemovalThread, "start", iv.SpeckleRemovalThread.run)
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(iv.QMessageBox, name, lambda parent, title, *args, **kw: window.messages.append(title))
    yield window
    window.close()


def test_viewer_cleans_a_volume_and_says_so_in_the_title(viewer):
    volume = noise((12, 20, 20), 0.3)
    viewer.current_file_path = "sample.tif"
    viewer._finalize_loaded_image(volume, "sample.tif", data_mode='3d_volume')

    viewer.open_remove_speckles_dialog()

    np.testing.assert_array_equal(viewer.current_image_data, reference_clean(volume, viewer.chosen))
    assert viewer.dialog_is_3d
    assert volume is not viewer.current_image_data  # the original array is left as it was
    assert viewer.windowTitle().endswith("sample.tif (specks removed ≤ 1, filled ≤ 1)")
    assert viewer.messages == ["Remove Speckles"]


def test_viewer_cleans_a_2d_time_series_frame_by_frame(viewer):
    stack = noise((4, 20, 20), 0.4)
    viewer._finalize_loaded_image(stack, "frames", data_mode='time_series')

    viewer.open_remove_speckles_dialog()

    assert not viewer.dialog_is_3d
    np.testing.assert_array_equal(viewer.current_image_data, reference_clean(stack, viewer.chosen, planar=True))


def test_viewer_asks_for_binarizing_first(viewer):
    labels = np.random.default_rng(0).choice(np.array([0, 1, 2], dtype=np.uint8), size=(5, 10, 10))
    viewer._finalize_loaded_image(labels, "labels.tif", data_mode='3d_volume', warn_if_not_binary=False)

    viewer.open_remove_speckles_dialog()

    assert viewer.messages == ["Binarization Required"]
    assert viewer.current_image_data is labels


def test_viewer_4d_series_records_the_settings_for_every_time_step(viewer, tmp_path):
    from src.micro_gui.gui import image_viewer as iv

    steps = [noise((10, 16, 18), 0.3, seed=t) for t in range(3)]
    sources = []
    for t, step in enumerate(steps):
        sources.append(str(tmp_path / f"t{t}.tif"))
        tifffile.imwrite(sources[-1], step, photometric='minisblack')
    viewer.current_file_path = str(tmp_path)
    viewer.current_volume_sources = sources
    viewer._finalize_loaded_image(steps[0].copy(), "series", data_mode='4d_time_series_streaming',
                                  stack_labels=[0, 1, 2])

    viewer.open_remove_speckles_dialog()

    assert viewer.series_speckles == viewer.chosen
    np.testing.assert_array_equal(viewer.current_image_data, reference_clean(steps[0], viewer.chosen))
    assert "specks removed" in viewer.windowTitle()

    # every time step is cleaned as it loads - e.g. for the Minkowski evolution
    thread = iv.MinkowskiEvolutionStreamingThread(sources, 1, 1.0, speckles=viewer.series_speckles)
    results = []
    thread.finished.connect(lambda labels, values: results.extend(values))
    thread.run()
    for step, result in zip(steps, results):
        assert result == minkowski_3d(reference_clean(step, viewer.chosen).view(np.uint8))

    # afterwards the series can't be cropped, binarized or cleaned again
    viewer.messages.clear()
    viewer.open_crop_box_dialog()
    viewer.open_binarize_dialog()
    viewer.open_remove_speckles_dialog()
    assert viewer.messages == ["Speckles Already Removed"] * 3


def test_viewer_drops_the_result_if_the_image_changed_meanwhile(viewer, monkeypatch):
    from src.micro_gui.gui import image_viewer as iv

    first = noise((6, 10, 10), 0.3)
    viewer._finalize_loaded_image(first, "first.tif", data_mode='3d_volume')
    second = noise((6, 10, 10), 0.3, seed=1)

    def load_another_image_meanwhile(thread):
        viewer._finalize_loaded_image(second, "second.tif", data_mode='3d_volume')
        iv.SpeckleRemovalThread.run(thread)

    monkeypatch.setattr(iv.SpeckleRemovalThread, "start", load_another_image_meanwhile)
    viewer.open_remove_speckles_dialog()

    assert viewer.current_image_data is second
    assert viewer.messages == ["Image Changed"]
