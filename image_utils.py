"""Helpers shared by every tab: load an image, convert it, show it in Qt."""
import numpy as np
from PyQt5.QtCore import Qt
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


def resize_for_processing(image, max_dimension):
    """Smoothly downscale a grayscale or RGB image to a maximum side length."""
    if max_dimension < 1:
        raise ValueError("max_dimension must be at least 1.")
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3):
        raise ValueError(f"Expected grayscale or RGB image, got shape {image.shape}.")
    height, width = image.shape[:2]
    if height < 1 or width < 1:
        raise ValueError("Input image is empty.")
    if max(height, width) <= max_dimension:
        return image

    scale = max_dimension / float(max(height, width))
    out_width = max(1, int(round(width * scale)))
    out_height = max(1, int(round(height * scale)))
    source = np.ascontiguousarray(image, dtype=np.uint8)
    image_format = QImage.Format_Grayscale8 if source.ndim == 2 else QImage.Format_RGB888
    source_image = QImage(source.data, width, height, source.strides[0], image_format)
    resized = source_image.scaled(
        out_width, out_height, Qt.IgnoreAspectRatio, Qt.SmoothTransformation
    ).convertToFormat(image_format)
    bits = resized.constBits()
    bits.setsize(resized.sizeInBytes())
    rows = np.frombuffer(bits, dtype=np.uint8).reshape(out_height, resized.bytesPerLine())

    if source.ndim == 2:
        return rows[:, :out_width].copy()
    return rows[:, :out_width * 3].reshape(out_height, out_width, 3).copy()


def array_to_pixmap(array):
    """Grayscale (H, W) or RGB (H, W, 3) uint8 array -> QPixmap."""
    array = np.ascontiguousarray(array, dtype=np.uint8)
    height, width = array.shape[:2]
    image_format = QImage.Format_Grayscale8 if array.ndim == 2 else QImage.Format_RGB888
    image = QImage(array.data, width, height, array.strides[0], image_format)
    return QPixmap.fromImage(image)
