"""Small reusable widgets."""
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QFrame, QLabel, QSizePolicy, QVBoxLayout, QWidget

from image_utils import array_to_pixmap


class ImageView(QLabel):
    """Shows a numpy image scaled to the widget size, keeping its aspect ratio."""

    def __init__(self, placeholder_text):
        super().__init__(placeholder_text)
        self._pixmap = None
        self.setAlignment(Qt.AlignCenter)
        self.setFrameShape(QFrame.Box)
        self.setMinimumSize(280, 280)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)

    def show_array(self, array):
        self._pixmap = array_to_pixmap(array)
        self._refresh()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh()

    def _refresh(self):
        if self._pixmap is not None:
            self.setPixmap(self._pixmap.scaled(self.size(), Qt.KeepAspectRatio,
                                               Qt.SmoothTransformation))


class PlaceholderTab(QWidget):
    """Empty tab reserved for a team member's part."""

    def __init__(self, member, title, tasks):
        super().__init__()
        text = f"{member}: {title}\n\n" + "\n".join(f"- {task}" for task in tasks)
        label = QLabel(f"{text}\n\n(not implemented yet)")
        label.setAlignment(Qt.AlignCenter)

        layout = QVBoxLayout(self)
        layout.addWidget(label)
