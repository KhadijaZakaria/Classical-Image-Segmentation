"""Small reusable widgets shared across tabs."""
from pathlib import Path

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (QFileDialog, QFrame, QHBoxLayout, QLabel, QMessageBox,
                             QPushButton, QSizePolicy, QVBoxLayout, QWidget)

from image_utils import array_to_pixmap

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class ImageView(QLabel):
    """Shows a numpy image scaled to the widget size, with drag-and-drop and clear support."""

    image_dropped = pyqtSignal(str)
    content_changed = pyqtSignal(object)
    pixel_clicked = pyqtSignal(int, int)

    def __init__(self, placeholder_text, allow_drop=True):
        super().__init__(placeholder_text)
        self._placeholder_text = placeholder_text
        self._pixmap = None
        self._array = None
        self.setObjectName("imageCanvas")
        self.setAlignment(Qt.AlignCenter)
        self.setFrameShape(QFrame.NoFrame)
        self.setMinimumSize(280, 280)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setAcceptDrops(allow_drop)

    def show_array(self, array):
        self._array = array
        self._pixmap = array_to_pixmap(array)
        self._refresh()
        self.content_changed.emit(array)

    def clear(self):
        self._array = None
        self._pixmap = None
        super().clear()
        self.setText(self._placeholder_text)
        self.content_changed.emit(None)

    def has_image(self):
        return self._pixmap is not None

    def save_image(self, parent=None, default_name="segmented.png"):
        if self._pixmap is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            parent or self,
            "Save Image",
            default_name,
            "PNG Image (*.png);;JPEG Image (*.jpg *.jpeg);;BMP Image (*.bmp)",
        )
        if not path:
            return
        if not self._pixmap.save(path):
            QMessageBox.warning(parent or self, "Error", f"Failed to save image to {path}")

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in IMAGE_EXTENSIONS:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            if url.isLocalFile():
                local_path = url.toLocalFile()
                if Path(local_path).suffix.lower() in IMAGE_EXTENSIONS:
                    self.image_dropped.emit(local_path)
                    event.acceptProposedAction()
                    return
        event.ignore()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._array is not None and self._pixmap is not None:
            displayed = self.pixmap()
            if displayed is not None and not displayed.isNull():
                pw, ph = displayed.width(), displayed.height()
                if pw > 0 and ph > 0:
                    off_x = (self.width() - pw) / 2.0
                    off_y = (self.height() - ph) / 2.0
                    rel_x = event.pos().x() - off_x
                    rel_y = event.pos().y() - off_y
                    if 0 <= rel_x < pw and 0 <= rel_y < ph:
                        img_h, img_w = self._array.shape[:2]
                        ix = min(max(int(rel_x * img_w / pw), 0), img_w - 1)
                        iy = min(max(int(rel_y * img_h / ph), 0), img_h - 1)
                        self.pixel_clicked.emit(iy, ix)
        super().mousePressEvent(event)

    def _refresh(self):
        if self._pixmap is not None:
            self.setPixmap(self._pixmap.scaled(self.size(), Qt.KeepAspectRatio,
                                               Qt.SmoothTransformation))


class ImageCard(QFrame):
    """Canvas card with title, image dimensions badge, and optional Save button."""

    def __init__(self, title, placeholder_text, allow_drop=True, allow_save=False):
        super().__init__()
        self.setObjectName("canvasCard")

        header_title = QLabel(title)
        header_title.setObjectName("canvasHeader")

        self.meta_badge = QLabel("Empty")
        self.meta_badge.setObjectName("mutedBadge")

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.addWidget(header_title)
        header.addStretch()
        header.addWidget(self.meta_badge)

        self.save_button = None
        if allow_save:
            self.save_button = QPushButton("Save")
            self.save_button.setObjectName("smallButton")
            self.save_button.setEnabled(False)
            header.addWidget(self.save_button)

        self.view = ImageView(placeholder_text, allow_drop=allow_drop)
        self.view.content_changed.connect(self._on_content_changed)
        if self.save_button is not None:
            self.save_button.clicked.connect(lambda: self.view.save_image(self))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(8)
        layout.addLayout(header)
        layout.addWidget(self.view, stretch=1)

    def _on_content_changed(self, array):
        if array is None:
            self.meta_badge.setText("Empty")
            if self.save_button is not None:
                self.save_button.setEnabled(False)
            return

        height, width = array.shape[:2]
        channels = "RGB" if array.ndim == 3 else "Grayscale"
        self.meta_badge.setText(f"{width} x {height} · {channels}")
        if self.save_button is not None:
            self.save_button.setEnabled(True)


class PlaceholderTab(QWidget):
    """Styled tab reserved for a team member's part, synced with the shared image."""

    def __init__(self, member, title, tasks):
        super().__init__()
        card = QFrame()
        card.setObjectName("card")
        card.setMaximumWidth(460)

        heading = QLabel(f"{member}: {title}")
        heading.setObjectName("appTitle")
        heading.setAlignment(Qt.AlignCenter)

        task_text = QLabel("\n".join(f"• {task}" for task in tasks))
        task_text.setAlignment(Qt.AlignLeft)

        self.shared_status = QLabel("No shared image loaded yet.")
        self.shared_status.setObjectName("mutedBadge")
        self.shared_status.setAlignment(Qt.AlignCenter)

        note = QLabel("(Implementation pending)")
        note.setAlignment(Qt.AlignCenter)

        card_layout = QVBoxLayout(card)
        card_layout.setSpacing(12)
        card_layout.addWidget(heading)
        card_layout.addWidget(task_text)
        card_layout.addWidget(self.shared_status)
        card_layout.addWidget(note)

        outer = QVBoxLayout(self)
        outer.addStretch()
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(card)
        row.addStretch()
        outer.addLayout(row)
        outer.addStretch()

    def set_image(self, rgb):
        height, width = rgb.shape[:2]
        self.shared_status.setText(f"Shared image ready: {width} x {height} px")

    def reset_result(self):
        pass
