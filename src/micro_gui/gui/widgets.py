"""
Custom Qt widgets for the Micro_GUI application.
"""

from typing import Optional, Tuple

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import QLabel


class ImageDisplayWidget(QLabel):
    """
    Custom QLabel that tracks mouse movement and displays pixel values.

    This widget extends QLabel to provide real-time pixel coordinate and value
    information as the user moves the mouse over the displayed image.

    It can also show a crop rectangle on top of the image (set_crop_rect), with
    everything outside it dimmed. With set_crop_rect_editing(True) the user can draw
    that rectangle with the mouse, move it (drag inside it) and resize it (drag an edge
    or corner); every change is reported through `crop_rect_changed`.

    Attributes:
        image_data (np.ndarray): The raw image data for pixel value lookup
        parent_window: Reference to the parent window for status updates
    """

    # The crop rectangle while the user draws, moves or resizes it (editing mode only):
    # (x_start, y_start, x_stop, y_stop) in image pixels - stops exclusive, like Python
    # slicing, so x_stop - x_start is the width.
    crop_rect_changed = Signal(int, int, int, int)

    # How close (in screen pixels) the mouse must be to an edge of the rectangle to grab it.
    _GRAB_DISTANCE = 6

    def __init__(self, parent=None):
        """
        Initialize the ImageDisplayWidget.

        Args:
            parent: The parent widget (typically the main window)
        """
        super().__init__(parent)
        self.setMouseTracking(True)
        self.image_data = None
        self.parent_window = parent

        # Crop rectangle shown on the image, in image pixels (see crop_rect_changed), or None.
        self.crop_rect: Optional[Tuple[int, int, int, int]] = None
        self.crop_rect_dashed = False
        self._editing = False
        # While the mouse button is held in editing mode: (what is dragged - see _grabbed_part,
        # image point where the drag started, rectangle when it started).
        self._drag = None

    def set_image_data(self, image_data: np.ndarray):
        """
        Store the raw image data for pixel value lookup.

        Args:
            image_data: NumPy array containing the image data
        """
        self.image_data = image_data

    # ------------------------------------------------------------------------------
    # Crop rectangle
    # ------------------------------------------------------------------------------

    def set_crop_rect(self, rect: Optional[Tuple[int, int, int, int]], dashed: bool = False):
        """
        Show a crop rectangle on the image - (x_start, y_start, x_stop, y_stop) in image
        pixels, stops exclusive - or hide it with None. dashed=True draws it dashed, e.g.
        on a slice outside the crop's Z range.
        """
        self.crop_rect = None if rect is None else tuple(int(v) for v in rect)
        self.crop_rect_dashed = dashed
        self.update()

    def set_crop_rect_editing(self, enabled: bool):
        """Let the user draw, move and resize the crop rectangle with the mouse (True), or not."""
        self._editing = enabled
        self._drag = None
        if enabled:
            self.setCursor(Qt.CrossCursor)
        else:
            self.unsetCursor()

    def _geometry(self):
        """
        Where the image is drawn: (x_offset, y_offset, x_scale, y_scale) - the top-left
        corner of the (centered, scaled) pixmap in the widget, and screen pixels per image
        pixel - or None if no image is shown.
        """
        pixmap = self.pixmap()
        if self.image_data is None or pixmap is None or pixmap.isNull():
            return None
        x_offset = (self.width() - pixmap.width()) // 2
        y_offset = (self.height() - pixmap.height()) // 2
        return (x_offset, y_offset,
                pixmap.width() / self.image_data.shape[1], pixmap.height() / self.image_data.shape[0])

    def _to_image(self, pos: QPointF, clamp: bool = False):
        """
        Widget position -> image coordinates (x, y) as floats (pixel i covers i <= x < i + 1).
        None if no image is shown, or - unless clamp=True - if pos is outside the image.
        """
        geometry = self._geometry()
        if geometry is None:
            return None
        x_offset, y_offset, x_scale, y_scale = geometry
        height, width = self.image_data.shape[:2]
        x = (pos.x() - x_offset) / x_scale
        y = (pos.y() - y_offset) / y_scale
        if clamp:
            # just inside the last pixel, so int() of it is still a valid pixel index
            x = min(max(x, 0.0), width - 1e-6)
            y = min(max(y, 0.0), height - 1e-6)
        elif not (0 <= x < width and 0 <= y < height):
            return None
        return x, y

    def _rect_on_screen(self) -> Optional[QRectF]:
        """The crop rectangle in widget coordinates, or None."""
        geometry = self._geometry()
        if geometry is None or self.crop_rect is None:
            return None
        x_offset, y_offset, x_scale, y_scale = geometry
        x0, y0, x1, y1 = self.crop_rect
        return QRectF(x_offset + x0 * x_scale, y_offset + y0 * y_scale,
                      (x1 - x0) * x_scale, (y1 - y0) * y_scale)

    def _grabbed_part(self, pos: QPointF) -> str:
        """
        Which part of the crop rectangle is under the mouse: a corner ("tl", "tr", "bl",
        "br"), an edge ("l", "r", "t", "b"), "inside" or "outside".
        """
        rect = self._rect_on_screen()
        if rect is None:
            return "outside"
        d = self._GRAB_DISTANCE
        x, y = pos.x(), pos.y()
        if not (rect.left() - d <= x <= rect.right() + d and rect.top() - d <= y <= rect.bottom() + d):
            return "outside"
        part = ""
        if abs(y - rect.top()) <= d:
            part += "t"
        elif abs(y - rect.bottom()) <= d:
            part += "b"
        if abs(x - rect.left()) <= d:
            part += "l"
        elif abs(x - rect.right()) <= d:
            part += "r"
        if part:
            return part
        # While the rectangle is still the whole image (nothing cropped yet), it can't be
        # moved - dragging inside it draws a new one instead.
        height, width = self.image_data.shape[:2]
        if self.crop_rect == (0, 0, width, height):
            return "outside"
        return "inside"

    def _dragged_rect(self, point) -> Tuple[int, int, int, int]:
        """The crop rectangle for the current drag, with the mouse at image point `point`."""
        part, (start_x, start_y), start_rect = self._drag
        height, width = self.image_data.shape[:2]
        x, y = point

        if part == "outside":
            # A new rectangle from the pixel where the drag started to the one under the
            # mouse, both included.
            x0, x1 = sorted((int(start_x), int(x)))
            y0, y1 = sorted((int(start_y), int(y)))
            return x0, y0, x1 + 1, y1 + 1

        x0, y0, x1, y1 = start_rect
        if part == "inside":
            # Move it, without letting it leave the image.
            dx = max(-x0, min(round(x - start_x), width - x1))
            dy = max(-y0, min(round(y - start_y), height - y1))
            return x0 + dx, y0 + dy, x1 + dx, y1 + dy

        # Resize: move only the grabbed edge(s), never past the opposite one.
        if "l" in part:
            x0 = min(max(round(x), 0), x1 - 1)
        if "r" in part:
            x1 = max(min(round(x), width), x0 + 1)
        if "t" in part:
            y0 = min(max(round(y), 0), y1 - 1)
        if "b" in part:
            y1 = max(min(round(y), height), y0 + 1)
        return x0, y0, x1, y1

    def _update_cursor(self, pos: QPointF):
        """In editing mode, show what dragging from here would do."""
        cursors = {"tl": Qt.SizeFDiagCursor, "br": Qt.SizeFDiagCursor,
                   "tr": Qt.SizeBDiagCursor, "bl": Qt.SizeBDiagCursor,
                   "l": Qt.SizeHorCursor, "r": Qt.SizeHorCursor,
                   "t": Qt.SizeVerCursor, "b": Qt.SizeVerCursor,
                   "inside": Qt.SizeAllCursor, "outside": Qt.CrossCursor}
        self.setCursor(cursors[self._grabbed_part(pos)])

    def mousePressEvent(self, event: QMouseEvent):
        if self._editing and event.button() == Qt.LeftButton:
            pos = event.position()
            point = self._to_image(pos)
            part = self._grabbed_part(pos)
            # A new rectangle can only start on the image; an existing one can be grabbed
            # by its edge even just outside the image.
            if point is not None or part != "outside":
                self._drag = (part, point or self._to_image(pos, clamp=True), self.crop_rect)
                if part == "outside":
                    self._set_dragged_rect(self._drag[1])
                return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent):
        if self._drag is not None and event.button() == Qt.LeftButton:
            self._set_dragged_rect(self._to_image(event.position(), clamp=True))
            self._drag = None
            return
        super().mouseReleaseEvent(event)

    def _set_dragged_rect(self, point):
        rect = self._dragged_rect(point)
        self.crop_rect = rect
        self.update()
        self.crop_rect_changed.emit(*rect)

    def paintEvent(self, event):
        super().paintEvent(event)  # the image itself
        rect = self._rect_on_screen()
        if rect is None:
            return

        geometry = self._geometry()
        x_offset, y_offset, _, _ = geometry
        pixmap = self.pixmap()
        image_area = QRectF(x_offset, y_offset, pixmap.width(), pixmap.height())

        painter = QPainter(self)
        # Dim everything outside the box - the part that will be cut away.
        shade = QColor(0, 0, 0, 110)
        painter.fillRect(QRectF(image_area.left(), image_area.top(), image_area.width(),
                                rect.top() - image_area.top()), shade)                       # above
        painter.fillRect(QRectF(image_area.left(), rect.bottom(), image_area.width(),
                                image_area.bottom() - rect.bottom()), shade)                 # below
        painter.fillRect(QRectF(image_area.left(), rect.top(),
                                rect.left() - image_area.left(), rect.height()), shade)      # left
        painter.fillRect(QRectF(rect.right(), rect.top(),
                                image_area.right() - rect.right(), rect.height()), shade)    # right

        pen = QPen(QColor(255, 200, 0), 2)
        pen.setStyle(Qt.DashLine if self.crop_rect_dashed else Qt.SolidLine)
        painter.setPen(pen)
        painter.drawRect(rect)
        painter.end()

    # ------------------------------------------------------------------------------

    def mouseMoveEvent(self, event: QMouseEvent):
        """
        Handle mouse movement to display pixel values in the status bar - and, in crop
        rectangle editing mode, to draw, move or resize the rectangle.

        Args:
            event: Mouse event containing position information
        """
        if self._drag is not None:
            self._set_dragged_rect(self._to_image(event.position(), clamp=True))
        elif self._editing:
            self._update_cursor(event.position())

        if self.image_data is not None and self.pixmap() and not self.pixmap().isNull():
            # Get mouse position relative to the label
            pos = event.position()

            # Get the pixmap dimensions
            pixmap_rect = self.pixmap().rect() # actual image dimensions (e.g., 512x512)
            label_rect = self.rect() # the label dimensions (e.g., 800x600)

            # Calculate the offset (centering)
            x_offset = (label_rect.width() - pixmap_rect.width()) // 2
            y_offset = (label_rect.height() - pixmap_rect.height()) // 2

            # Adjust mouse position relative to the pixmap
            adjusted_x = pos.x() - x_offset
            adjusted_y = pos.y() - y_offset

            # Check if mouse is within the pixmap bounds
            if 0 <= adjusted_x < pixmap_rect.width() and 0 <= adjusted_y < pixmap_rect.height(): # Mouse is over the image?
                # Calculate scaling factors
                scale_x = self.image_data.shape[1] / pixmap_rect.width()
                scale_y = self.image_data.shape[0] / pixmap_rect.height()

                # Get the actual pixel coordinates in the original image
                pixel_x = int(adjusted_x * scale_x)
                pixel_y = int(adjusted_y * scale_y)

                # Ensure we're within bounds
                if 0 <= pixel_y < self.image_data.shape[0] and 0 <= pixel_x < self.image_data.shape[1]:
                    pixel_value = self.image_data[pixel_y, pixel_x]
                    if self.parent_window:
                        self.parent_window.update_status(
                            f"Position: ({pixel_x}, {pixel_y}) | Pixel Value: {pixel_value}"
                        )
            else:
                if self.parent_window:
                    self.parent_window.update_status("")

        super().mouseMoveEvent(event)
