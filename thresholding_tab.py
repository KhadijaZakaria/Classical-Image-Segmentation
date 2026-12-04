"""Member 1 GUI: controls + original / result image views."""
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (QApplication, QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
                             QLabel, QMessageBox, QPushButton, QSpinBox, QVBoxLayout, QWidget)

import thresholding
from widgets import ImageView
from image_utils import load_image, to_gray

GLOBAL, LOCAL = "Global", "Local (sliding window)"


class ThresholdingTab(QWidget):
    image_loaded = pyqtSignal(object, str)

    def __init__(self):
        super().__init__()
        self.gray = None
        self._build_ui()
        self._connect_signals()
        self._update_control_states()

    # ---------- UI ----------
    def _build_ui(self):
        self.load_button = QPushButton("Load Image")
        self.method_box = QComboBox()
        self.method_box.addItems(thresholding.METHODS)
        self.mode_box = QComboBox()
        self.mode_box.addItems([GLOBAL, LOCAL])

        self.classes_spin = QSpinBox()
        self.classes_spin.setRange(3, 6)
        self.window_spin = QSpinBox()
        self.window_spin.setRange(5, 255)
        self.window_spin.setValue(31)
        self.step_spin = QSpinBox()
        self.step_spin.setRange(1, 64)
        self.step_spin.setValue(8)

        self.apply_button = QPushButton("Apply")
        self.apply_button.setObjectName("primaryButton")

        form = QFormLayout()
        form.addRow("Method:", self.method_box)
        form.addRow("Mode:", self.mode_box)
        form.addRow("Classes (spectral):", self.classes_spin)
        form.addRow("Window size (local):", self.window_spin)
        form.addRow("Step (local):", self.step_spin)

        controls = QGroupBox("Thresholding")
        controls_layout = QVBoxLayout(controls)
        controls_layout.addWidget(self.load_button)
        controls_layout.addLayout(form)
        controls_layout.addWidget(self.apply_button)
        controls_layout.addStretch()
        controls.setFixedWidth(260)

        self.original_view = ImageView("Original")
        self.result_view = ImageView("Result", allow_drop=False)
        views = QHBoxLayout()
        views.addWidget(self._titled("Original", self.original_view))
        views.addWidget(self._titled("Result", self.result_view))

        layout = QHBoxLayout(self)
        layout.addWidget(controls)
        layout.addLayout(views, stretch=1)

    @staticmethod
    def _titled(title, view):
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.addWidget(QLabel(title))
        layout.addWidget(view)
        return box

    def _connect_signals(self):
        self.load_button.clicked.connect(self._load_image)
        self.apply_button.clicked.connect(self._apply)
        self.method_box.currentTextChanged.connect(self._update_control_states)
        self.mode_box.currentTextChanged.connect(self._update_control_states)
        self.original_view.image_dropped.connect(self._load_from_path)

    def _update_control_states(self):
        self.classes_spin.setEnabled(self.method_box.currentText() == thresholding.SPECTRAL)
        is_local = self.mode_box.currentText() == LOCAL
        self.window_spin.setEnabled(is_local)
        self.step_spin.setEnabled(is_local)
        self.apply_button.setEnabled(self.gray is not None)

    def set_image(self, rgb):
        """Receive a shared RGB image without re-emitting image_loaded."""
        self.gray = to_gray(rgb)
        self.original_view.show_array(self.gray)
        self.result_view.clear()
        self._update_control_states()

    def reset_result(self):
        """Clear the thresholding result view while keeping the loaded image."""
        self.result_view.clear()

    # ---------- actions ----------
    def _load_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open image", "",
                                              "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if not path:
            return
        self._load_from_path(path)

    def _load_from_path(self, path):
        try:
            rgb = load_image(path)
        except ValueError as error:
            QMessageBox.warning(self, "Error", str(error))
            return
        self.set_image(rgb)
        self.image_loaded.emit(rgb, path)
        self._apply()

    def _apply(self):
        QApplication.setOverrideCursor(Qt.WaitCursor)   # local mode can take a few seconds
        try:
            result = self._run_thresholding()
        finally:
            QApplication.restoreOverrideCursor()
        self.result_view.show_array(result)

    def _run_thresholding(self):
        return thresholding.segment(
            self.gray,
            method=self.method_box.currentText(),
            classes=self.classes_spin.value(),
            local=self.mode_box.currentText() == LOCAL,
            window_size=self.window_spin.value(),
            step=self.step_spin.value(),
        )
