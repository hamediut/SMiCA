"""
Tests for the Minkowski functionals (analysis/minkowski.py) and the labels of the area/volume
fraction in the results table and the evolution plot/CSV (gui/minkowski_*). The windows run
offscreen; the save dialog and the "remember last folder" setting are replaced.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before the QApplication exists

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication
from skimage.morphology import ball, disk

from src.micro_gui.analysis import minkowski
from src.micro_gui.analysis.minkowski import minkowski_2d, minkowski_3d
from src.micro_gui.gui import minkowski_evolution_plot_window
from src.micro_gui.gui.minkowski_evolution_plot_window import MinkowskiEvolutionPlotWindow
from src.micro_gui.gui.minkowski_results_dialog import MinkowskiResultsDialog


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


# ---- area / volume = number of foreground pixels / voxels ----

def test_area_fraction_is_the_phase_fraction_2d():
    image = (np.random.default_rng(0).random((60, 70)) < 0.3).astype(np.uint8)
    result = minkowski_2d(image, res=2.0)
    assert result['area'] == image.sum() * 4.0
    assert result['area_fraction'] == pytest.approx(image.mean())


def test_last_row_and_column_count_too():
    """QuantImPy's own area leaves them out (an all-foreground 40x40 image gave 39x39)."""
    assert minkowski_2d(np.ones((40, 40), np.uint8))['area_fraction'] == 1.0
    image = np.zeros((40, 40), np.uint8)
    image[39, 39] = 1
    assert minkowski_2d(image)['area'] == 1.0
    assert minkowski_3d(np.ones((20, 20, 20), np.uint8))['volume_fraction'] == 1.0


def test_volume_fraction_is_the_phase_fraction_3d():
    volume = (np.random.default_rng(1).random((30, 25, 20)) < 0.4).astype(np.uint8)
    result = minkowski_3d(volume, res=0.5)
    assert result['volume'] == pytest.approx(volume.sum() * 0.125)
    assert result['volume_fraction'] == pytest.approx(volume.mean())


def test_every_nonzero_value_is_foreground():
    image = np.zeros((20, 20), np.uint8)
    image[2:5, 2:5] = 255
    assert minkowski_2d(image)['area'] == 9


def test_perimeter_and_euler_still_come_from_quantimpy():
    image = np.zeros((128, 128), np.uint8)
    image[16:113, 16:113] = disk(48)
    result = minkowski_2d(image)
    assert result['perimeter'] == pytest.approx(2 * np.pi * 48, rel=0.01)
    assert result['euler'] == pytest.approx(1.0)
    image[50:80, 50:80] = 0   # a hole: one object minus one hole
    assert minkowski_2d(image)['euler'] == pytest.approx(0.0, abs=1e-9)


def test_3d_in_chunks_gives_the_whole_volume_result(monkeypatch):
    """QuantImPy crashes above 2**31 voxels, so minkowski_3d passes it Z-chunks that
    share one slice. Forcing 16-slice chunks on a small volume (5 chunks) must give
    the same result as a single QuantImPy call on the whole volume."""
    rng = np.random.default_rng(4)
    volume = np.zeros((70, 40, 40), np.uint8)
    for z, y, x in rng.integers(6, [64, 34, 34], size=(12, 3)):  # 12 overlapping balls
        volume[z - 5:z + 6, y - 5:y + 6, x - 5:x + 6] |= ball(5)
    whole = minkowski_3d(volume, res=0.5)  # 64,000 voxels: one chunk

    monkeypatch.setattr(minkowski, "_MAX_CHUNK_VOXELS", 16 * 40 * 40)
    chunked = minkowski_3d(volume, res=0.5)
    for key, value in whole.items():
        assert chunked[key] == pytest.approx(value, rel=1e-12), key


# ---- 3D mean curvature: convex and concave structures ----
#
# mean_curv is M, the integral of the mean curvature (k1 + k2) / 2 over the
# surface. Exact values: ball 4 pi r, torus 2 pi^2 R (for any tube radius),
# cylinder through the image pi L; the concave version of each (a cavity of that
# shape in a solid) has -M. QuantImPy's own mean curvature gave a huge positive
# number for every concave case (an unsigned integer wrapped around).

N = 72  # test volumes are N x N x N


def _grid():
    return np.ogrid[:N, :N, :N]


def _ball(r, center=(35.7, 35.6, 36.3)):  # off the voxel grid, as in real images
    z, y, x = _grid()
    return (z - center[0]) ** 2 + (y - center[1]) ** 2 + (x - center[2]) ** 2 <= r * r


def _mean_curv(image, res=1.0):
    return minkowski_3d(image.astype(np.uint8), res=res)['mean_curv']


def test_curvature_direction_weights_are_the_spherical_voronoi_areas():
    """Each of the 13 directions stands for the share of the unit sphere closest to it."""
    from scipy.spatial import SphericalVoronoi
    import itertools
    directions = np.array([d for d in itertools.product([-1, 0, 1], repeat=3) if any(d)], float)
    share = SphericalVoronoi(directions / np.linalg.norm(directions, axis=1)[:, None]
                             ).calculate_areas() / (4 * np.pi)
    kind = np.abs(directions).sum(axis=1)  # 1: axis, 2: face diagonal, 3: space diagonal
    for k, gamma in [(1, minkowski._GAMMA_AXIS), (2, minkowski._GAMMA_FACE_DIAGONAL),
                     (3, minkowski._GAMMA_SPACE_DIAGONAL)]:
        np.testing.assert_allclose(share[kind == k], gamma, atol=1e-11)


@pytest.mark.parametrize("r", [8, 15, 25])
def test_ball_and_spherical_cavity(r):
    ball = _ball(r)
    assert _mean_curv(ball) == pytest.approx(4 * np.pi * r, rel=0.02)
    # the cavity: the same surface seen from the other side
    assert _mean_curv(~ball) == pytest.approx(-_mean_curv(ball), rel=1e-12)


def test_grains_and_the_pore_space_around_them():
    """Five separate grains (convex) and the pore space around them (concave)."""
    centers = [(18.2, 18.6, 18.3), (18.4, 52.7, 35.1), (52.9, 18.1, 52.6),
               (52.3, 53.4, 18.8), (35.5, 35.2, 53.7)]
    grains = np.zeros((N, N, N), bool)
    for center in centers:
        grains |= _ball(10, center)
    expected = len(centers) * 4 * np.pi * 10
    assert _mean_curv(grains) == pytest.approx(expected, rel=0.02)
    assert _mean_curv(~grains) == pytest.approx(-expected, rel=0.02)


def test_torus_and_toroidal_cavity():
    """A torus is convex outside and saddle-shaped (negative curvature) inside its hole;
    M = 2 pi^2 R adds up both."""
    z, y, x = _grid()
    torus = (np.hypot(y - 36.0, x - 36.0) - 20) ** 2 + (z - 36.0) ** 2 <= 7 ** 2
    assert _mean_curv(torus) == pytest.approx(2 * np.pi ** 2 * 20, rel=0.03)
    assert _mean_curv(~torus) == pytest.approx(-_mean_curv(torus), rel=1e-12)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_cylinder_and_tunnel_through_the_image(axis):
    """A cylinder lined up with an image axis has M = pi L for any radius. The 13
    directions see it as pi L x 2 * sum(gamma * |cos(angle to the axis)|) over the 26
    directions (exact: 2 * average |cos| = 1): 0.927 pi L. Checking that factor checks
    the weights and all 13 plane directions."""
    coordinates = [c.astype(float) for c in _grid()]
    across = [c for i, c in enumerate(coordinates) if i != axis]
    cylinder = (across[0] - 35.6) ** 2 + (across[1] - 36.3) ** 2 <= 12 ** 2
    cylinder = np.broadcast_to(cylinder, (N, N, N))

    factor = 2 * (2 * minkowski._GAMMA_AXIS + 8 * minkowski._GAMMA_FACE_DIAGONAL / np.sqrt(2)
                  + 8 * minkowski._GAMMA_SPACE_DIAGONAL / np.sqrt(3))
    length = N - 1  # the image border is not surface: only the cells inside count
    assert factor == pytest.approx(0.9267, abs=1e-4)
    assert _mean_curv(cylinder) == pytest.approx(factor * np.pi * length, rel=1e-3)
    assert _mean_curv(~cylinder) == pytest.approx(-_mean_curv(cylinder), rel=1e-12)


def test_foreground_and_background_are_exactly_opposite():
    """Also when the image border cuts the structure (a random porous medium)."""
    from scipy.ndimage import gaussian_filter
    noise = gaussian_filter(np.random.default_rng(5).standard_normal((50, 40, 45)), 2)
    pores = noise > np.quantile(noise, 0.6)
    assert _mean_curv(pores) == pytest.approx(-_mean_curv(~pores), rel=1e-12)


def test_same_as_quantimpy_for_convex_shapes_inside_the_image():
    """QuantImPy was right for these; the new code must give exactly the same."""
    from quantimpy import minkowski as mk
    grains = _ball(20) | _ball(9, (10.4, 60.2, 12.7))
    quantimpy_value = mk.functionals(grains, (0.8, 0.8, 0.8))[2] * 2 * np.pi ** 2
    assert _mean_curv(grains, res=0.8) == pytest.approx(quantimpy_value, rel=1e-9)


def test_mean_curvature_scales_with_voxel_size():
    assert _mean_curv(_ball(15), res=0.5) == pytest.approx(0.5 * _mean_curv(_ball(15)), rel=1e-12)


# ---- labels ----

@pytest.mark.parametrize("is_3d, label", [(False, "Area fraction (phase fraction)"),
                                          (True, "Volume fraction (phase fraction)")])
def test_results_table_says_phase_fraction(qapp, is_3d, label):
    image = np.ones((4, 10, 10), np.uint8) if is_3d else np.eye(10, dtype=np.uint8)
    result = minkowski_3d(image) if is_3d else minkowski_2d(image)
    dialog = MinkowskiResultsDialog(result, "px", is_3d=is_3d)
    labels = [dialog.table.item(row, 0).text() for row in range(dialog.table.rowCount())]
    assert label in labels
    dialog.close()


def _export_evolution_csv(window, csv_path, monkeypatch):
    """File > Export All Data as CSV to csv_path; returns the rows split at ';'."""
    monkeypatch.setattr(minkowski_evolution_plot_window, "suggested_save_path", lambda name: name)
    monkeypatch.setattr(minkowski_evolution_plot_window, "remember_save_dir", lambda path: None)
    monkeypatch.setattr(minkowski_evolution_plot_window.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *args: (str(csv_path), "")))
    window.export_csv()
    return [row.split(";") for row in csv_path.read_text(encoding="utf-8").splitlines()]


def test_evolution_plot_and_csv_say_phase_fraction(qapp, tmp_path, monkeypatch):
    frames = (np.random.default_rng(2).random((3, 30, 30)) < 0.3).astype(np.uint8)
    results = [minkowski_2d(frame) for frame in frames]
    window = MinkowskiEvolutionPlotWindow([0, 1, 2], results, "px", is_3d=False, axis_label="time step")
    try:
        area_figure = window._figures['area']
        assert area_figure.axes[1].get_ylabel() == "Area Fraction (Phase Fraction)"

        rows = _export_evolution_csv(window, tmp_path / "evolution.csv", monkeypatch)
        assert rows[0] == ["time step", "area", "perimeter", "euler",
                           "area_fraction (phase fraction)", "specific_perimeter", "specific_euler"]
        fractions = [float(row[4]) for row in rows[1:]]
        np.testing.assert_allclose(fractions, frames.mean(axis=(1, 2)), atol=1e-6)
    finally:
        window.close()


def test_3d_evolution_plot_and_csv_say_volume_fraction(qapp, tmp_path, monkeypatch):
    volumes = (np.random.default_rng(3).random((2, 12, 12, 12)) < 0.4).astype(np.uint8)
    results = [minkowski_3d(volume) for volume in volumes]
    window = MinkowskiEvolutionPlotWindow([0, 1], results, "px", is_3d=True, axis_label="time step")
    try:
        assert window._figures['volume'].axes[1].get_ylabel() == "Volume Fraction (Phase Fraction)"

        rows = _export_evolution_csv(window, tmp_path / "evolution_3d.csv", monkeypatch)
        assert rows[0] == ["time step", "volume", "surface_area", "mean_curv", "euler",
                           "volume_fraction (phase fraction)", "specific_surface_area",
                           "specific_mean_curv", "specific_euler"]
        fractions = [float(row[5]) for row in rows[1:]]
        np.testing.assert_allclose(fractions, volumes.mean(axis=(1, 2, 3)), atol=1e-6)
    finally:
        window.close()
