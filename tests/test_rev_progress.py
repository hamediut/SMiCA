"""
Tests for the REV/RES progress bar: the progress that REV()/RES() and the periodic S2
functions report (analysis/smds.py), the thread that passes it on in thousandths, and
the viewer's status bar while REV runs (offscreen, with the settings dialog replaced).
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before the QApplication exists

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QDialog

from src.micro_gui.analysis import smds
from src.micro_gui.analysis.smds import (
    REV,
    RES,
    calculate_s2_periodic,
    calculate_s2_periodic_3d,
)


def binary_noise(shape, fraction=0.35, seed=0):
    return (np.random.default_rng(seed).random(shape) < fraction).astype(np.uint8)


class Recorder:
    """A progress callback that keeps every (done, total) it gets."""

    def __init__(self):
        self.calls = []

    def __call__(self, done, total):
        self.calls.append((done, total))

    def check_complete(self, total):
        """Progress only goes forward, always out of the same total, and ends at it."""
        done = [d for d, _ in self.calls]
        assert done == sorted(done)
        assert {t for _, t in self.calls} == {total}
        assert done[-1] == total


@pytest.mark.parametrize("shape", [(37, 50), (60, 41), (20, 25, 31), (14, 9, 12)])
@pytest.mark.parametrize("chunk", [2**20, 7])  # a whole image at once / many small chunks
def test_s2_with_progress_is_identical(shape, chunk, monkeypatch):
    """Reporting progress computes S2 a chunk at a time, but adds up the same lines in the
    same order - so the result is exactly the same, not just close."""
    monkeypatch.setattr(smds, "_S2_PROGRESS_CHUNK", chunk)
    image = binary_noise(shape)
    calculate = calculate_s2_periodic if len(shape) == 2 else calculate_s2_periodic_3d
    progress = Recorder()

    with_progress = calculate(image, progress_callback=progress)

    np.testing.assert_array_equal(with_progress, calculate(image))
    progress.check_complete(smds._s2_work(shape))
    if chunk == 7:
        assert len(progress.calls) > len(shape)  # more than one report per axis


def test_s2_work():
    # every pixel/voxel, once per axis, for each of the min(shape) // 2 distances
    assert smds._s2_work((10, 20)) == 2 * 200 * 5
    assert smds._s2_work((8, 6, 7)) == 3 * 336 * 3


def assert_same_results(a, b):
    assert a.keys() == b.keys()
    for key in a:
        np.testing.assert_array_equal(np.asarray(a[key]), np.asarray(b[key]))


def test_rev_reports_progress_and_gives_the_same_result():
    volume = binary_noise((30, 34, 38), 0.3)
    progress = Recorder()

    s2, f2 = REV(volume, [8, 12], 3, progress_callback=progress)

    s2_plain, f2_plain = REV(volume, [8, 12], 3)
    assert_same_results(s2, s2_plain)
    assert_same_results(f2, f2_plain)
    # the subvolumes of each size, then the whole volume - each by its amount of work
    total = 3 * smds._s2_work((8, 8, 8)) + 3 * smds._s2_work((12, 12, 12)) + smds._s2_work(volume.shape)
    progress.check_complete(total)


def test_res_reports_progress_and_gives_the_same_result():
    image = binary_noise((80, 90), 0.3)
    progress = Recorder()

    s2, f2 = RES(image, [16, 32], 4, progress_callback=progress)

    s2_plain, f2_plain = RES(image, [16, 32], 4)
    assert_same_results(s2, s2_plain)
    assert_same_results(f2, f2_plain)
    total = 4 * smds._s2_work((16, 16)) + 4 * smds._s2_work((32, 32)) + smds._s2_work(image.shape)
    progress.check_complete(total)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("shape", [(80, 90), (30, 34, 38)])
def test_thread_emits_each_thousandth_once(qapp, shape):
    from src.micro_gui.gui.image_viewer import REVCalculationThread

    thread = REVCalculationThread(binary_noise(shape), [8, 12], 3)
    emitted, results = [], []
    thread.progress.connect(lambda done, total: emitted.append((done, total)))
    thread.finished.connect(lambda s2, f2: results.append(s2))

    thread.run()  # in this thread, so every signal is delivered at once

    assert len(results) == 1
    steps = [done for done, _ in emitted]
    assert steps == sorted(set(steps))  # only when the number changes
    assert emitted[-1] == (1000, 1000)
    assert {total for _, total in emitted} == {1000}


def test_viewer_shows_rev_progress_in_percent(qapp, monkeypatch):
    from src.micro_gui.gui import image_viewer as iv

    window = iv.ImageViewer()
    messages = []

    class AcceptedDialog:
        def __init__(self, max_size, calc_name, parent):
            pass

        def exec(self):
            return QDialog.Accepted

        def get_values(self):
            return [8, 12], 3

    monkeypatch.setattr(iv, "REVSettingsDialog", AcceptedDialog)
    monkeypatch.setattr(iv.REVCalculationThread, "start", iv.REVCalculationThread.run)
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(iv.QMessageBox, name, lambda parent, title, *args, **kw: messages.append(title))

    # what the user sees at each progress signal
    seen = []

    def record_progress(done, total):
        iv.ImageViewer._on_rev_progress(window, done, total)
        seen.append((window.progress_bar.maximum(), window.progress_bar.value(),
                     window.status_bar.currentMessage()))

    window._on_rev_progress = record_progress  # connected by calculate_rev
    window._finalize_loaded_image(binary_noise((30, 34, 38), 0.3), "sample.tif", data_mode='3d_volume')

    window.calculate_rev()

    assert messages == []
    assert seen[-1][:2] == (1000, 1000)
    assert seen[-1][2].startswith("Calculating REV (3D) with sizes [8, 12], 3 samples: 100%")
    halfway = next(message for _, value, message in seen if value >= 500)
    assert "remaining" in halfway
    # finished: the results window is open and the bar is back to its idle state
    assert isinstance(window.plot_windows[-1], iv.RevPlotWindow)
    assert not window.progress_bar.isVisibleTo(window)
    assert window.progress_bar.maximum() == 0
    assert window.status_bar.currentMessage() == "REV calculation completed"

    for plot_window in window.plot_windows:
        plot_window.close()
    window.close()
