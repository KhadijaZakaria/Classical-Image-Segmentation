"""Helpers shared by every tab: load an image, convert it, show it in Qt."""
import numpy as np
from PyQt5.QtGui import QImage, QPixmap

GRAY_WEIGHTS = np.array([0.299, 0.587, 0.114])


def load_image(path):
    """Read an image file as an RGB uint8 array of shape (H, W, 3)."""
    image = QImage(path)
    if image.isNull():
        raise ValueError(f"Cannot open image: {path}")

    image = image.convertToFormat(QImage.Format_RGB888)
    width, height = image.width(), image.height()
    buffer = image.constBits()
    buffer.setsize(image.sizeInBytes())
    rows = np.frombuffer(buffer, dtype=np.uint8).reshape(height, image.bytesPerLine())
    return rows[:, :width * 3].reshape(height, width, 3).copy()


def to_gray(rgb):
    """RGB (H, W, 3) -> grayscale uint8 (H, W)."""
    return np.rint(rgb @ GRAY_WEIGHTS).astype(np.uint8)


def array_to_pixmap(array):
    """Grayscale (H, W) or RGB (H, W, 3) uint8 array -> QPixmap."""
    array = np.ascontiguousarray(array, dtype=np.uint8)
    height, width = array.shape[:2]
    image_format = QImage.Format_Grayscale8 if array.ndim == 2 else QImage.Format_RGB888
    image = QImage(array.data, width, height, array.strides[0], image_format)
    return QPixmap.fromImage(image)
