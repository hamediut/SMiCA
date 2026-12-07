"""
Tests for drawing, moving and resizing the crop rectangle on the image
(ImageDisplayWidget in gui/widgets.py), with real mouse events, offscreen.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before the QApplication exists

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent, QPixmap
from PySide6.QtWidgets import QApplication

from src.micro_gui.gui.widgets import ImageDisplayWidget


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def widget(qapp):
    """A 100 x 50 image shown at 2 screen pixels per image pixel, filling a 200 x 100 widget."""
    w = ImageDisplayWidget()
    w.resize(200, 100)
    w.set_image_data(np.zeros((50, 100), dtype=np.uint8))
    w.setPixmap(QPixmap(200, 100))
    w.emitted = []
    w.crop_rect_changed.connect(lambda *rect: w.emitted.append(rect))
    return w


def mouse(widget, kind, x, y):
    """Send one mouse event at widget position (x, y) - kind: "press", "move" or "release"."""
    event_type, button, buttons = {
        "press": (QEvent.MouseButtonPress, Qt.LeftButton, Qt.LeftButton),
        "move": (QEvent.MouseMove, Qt.NoButton, Qt.LeftButton),
        "release": (QEvent.MouseButtonRelease, Qt.LeftButton, Qt.NoButton),
    }[kind]
    pos = QPointF(x, y)
    QApplication.sendEvent(widget, QMouseEvent(event_type, pos, pos, button, buttons, Qt.NoModifier))


def drag(widget, start, end):
    mouse(widget, "press", *start)
    mouse(widget, "move", (start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
    mouse(widget, "move", *end)
    mouse(widget, "release", *end)


def test_nothing_happens_unless_editing(widget):
    drag(widget, (20, 10), (60, 40))
    assert widget.emitted == [] and widget.crop_rect is None


def test_draw_a_rectangle(widget):
    widget.set_crop_rect_editing(True)
    drag(widget, (20, 10), (60, 40))      # image pixels (10, 5) to (30, 20), both included
    assert widget.emitted[-1] == (10, 5, 31, 21)
    assert len(widget.emitted) >= 3        # reported while dragging, not only at the end


def test_draw_backwards(widget):
    widget.set_crop_rect_editing(True)
    drag(widget, (60, 40), (20, 10))
    assert widget.emitted[-1] == (10, 5, 31, 21)


def test_drawing_stops_at_the_image_border(widget):
    widget.set_crop_rect_editing(True)
    drag(widget, (150, 50), (400, 300))   # far outside the widget
    assert widget.emitted[-1] == (75, 25, 100, 50)


def test_whole_image_box_draws_a_new_one_inside(widget):
    # When the crop dialog opens, the box is the whole image: dragging inside it must
    # draw a new box (it can't be moved), while its edges can still be dragged inward.
    widget.set_crop_rect((0, 0, 100, 50))
    widget.set_crop_rect_editing(True)
    drag(widget, (20, 10), (60, 40))
    assert widget.emitted[-1] == (10, 5, 31, 21)

    widget.set_crop_rect((0, 0, 100, 50))
    drag(widget, (1, 50), (40, 50))       # the left border, dragged inward
    assert widget.emitted[-1] == (20, 0, 100, 50)


def test_move_the_rectangle(widget):
    widget.set_crop_rect((10, 5, 31, 21))
    widget.set_crop_rect_editing(True)
    drag(widget, (40, 26), (60, 26))      # grab inside, 20 screen px = 10 image px to the right
    assert widget.emitted[-1] == (20, 5, 41, 21)

    drag(widget, (60, 26), (500, 26))     # grab inside again, push against the right border: size kept
    assert widget.emitted[-1] == (79, 5, 100, 21)


def test_resize_by_a_corner_and_an_edge(widget):
    widget.set_crop_rect((10, 5, 31, 21))
    widget.set_crop_rect_editing(True)
    drag(widget, (62, 42), (80, 60))      # bottom-right corner -> image (40, 30)
    assert widget.emitted[-1] == (10, 5, 40, 30)

    drag(widget, (20, 30), (2, 30))       # left edge -> image x = 1
    assert widget.emitted[-1] == (1, 5, 40, 30)


def test_grabbed_part(widget):
    widget.set_crop_rect((10, 5, 31, 21))   # on screen: x 20-62, y 10-42
    part = lambda x, y: widget._grabbed_part(QPointF(x, y))
    assert part(20, 10) == "tl" and part(62, 42) == "br"
    assert part(20, 26) == "l" and part(40, 42) == "b"
    assert part(40, 26) == "inside" and part(150, 80) == "outside"


def test_overlay_paints(widget):
    widget.set_crop_rect((10, 5, 31, 21), dashed=True)
    assert not widget.grab().isNull()     # runs paintEvent with the rectangle
    widget.set_crop_rect(None)
    assert widget.crop_rect is None
