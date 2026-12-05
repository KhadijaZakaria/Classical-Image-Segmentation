"""Member 4 GUI: Studio-styled Agglomerative Clustering tab with linkage choice, cluster palette, and shared image sync."""
import logging
import time

import numpy as np
from PyQt5.QtCore import QObject, QThread, Qt, pyqtSignal, pyqtSlot
from PyQt5.QtWidgets import (QButtonGroup, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                             QFrame, QGroupBox, QHBoxLayout, QLabel, QMessageBox, QPushButton,
                             QScrollArea, QSlider, QSpinBox, QSplitter, QVBoxLayout, QWidget)

import agglomerative
import kmeans
from image_utils import load_image, to_gray
from widgets import ImageCard

COLOR_MODE = "Color (RGB)"
GRAY_MODE = "Grayscale"

logger = logging.getLogger(__name__)


class AgglomerativeWorker(QObject):
    completed = pyqtSignal(int, object, object, object, str)
    failed = pyqtSignal(int, str)

    def __init__(self, request_id, image, options):
        super().__init__()
        self.request_id = request_id
        self.image = image
        self.options = options

    @pyqtSlot()
    def run(self):
        try:
            display, result = agglomerative.segment(self.image, **self.options)
        except Exception as error:
            logger.exception("Agglomerative clustering failed")
            self.failed.emit(self.request_id, f"{type(error).__name__}: {error}")
        else:
            self.completed.emit(
                self.request_id, self.image, display, result, self.options["view"]
            )


class AgglomerativeTab(QWidget):
    image_loaded = pyqtSignal(object, str)

    def __init__(self):
        super().__init__()
        self.rgb = None
        self._last_result = None
        self._last_image = None
        self._run_id = 0
        self._is_running = False
        self._worker_thread = None
        self._worker = None
        self._run_started_at = 0.0
        self._build_ui()
        self._connect_signals()
        self._update_control_states()

    # ---------- UI ----------
    def _build_ui(self):
        # --- Input group ---
        self.load_button = QPushButton("Upload Image")

        self.color_mode_btn = QPushButton(COLOR_MODE)
        self.gray_mode_btn = QPushButton(GRAY_MODE)
        for btn in (self.color_mode_btn, self.gray_mode_btn):
            btn.setCheckable(True)
            btn.setObjectName("segButton")
        self.color_mode_btn.setChecked(True)

        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_group.addButton(self.color_mode_btn)
        self.mode_group.addButton(self.gray_mode_btn)

        mode_row = QHBoxLayout()
        mode_row.setSpacing(6)
        mode_row.addWidget(self.color_mode_btn)
        mode_row.addWidget(self.gray_mode_btn)

        input_group = QGroupBox("Input")
        input_layout = QVBoxLayout(input_group)
        input_layout.setSpacing(8)
        input_layout.addWidget(self.load_button)
        input_layout.addLayout(mode_row)

        # --- Parameters group ---
        self.linkage_box = QComboBox()
        self.linkage_box.addItems(agglomerative.LINKAGES)

        self.k_spin = QSpinBox()
        self.k_spin.setRange(2, 16)
        self.k_spin.setValue(4)
        self.k_slider = QSlider(Qt.Horizontal)
        self.k_slider.setRange(2, 16)
        self.k_slider.setValue(4)

        k_row = QHBoxLayout()
        k_row.addWidget(self.k_slider, stretch=1)
        k_row.addWidget(self.k_spin)

        self.spatial_spin = QDoubleSpinBox()
        self.spatial_spin.setRange(0.0, 2.0)
        self.spatial_spin.setSingleStep(0.1)
        self.spatial_spin.setDecimals(2)
        self.spatial_spin.setValue(0.00)
        self.spatial_slider = QSlider(Qt.Horizontal)
        self.spatial_slider.setRange(0, 200)
        self.spatial_slider.setSingleStep(5)
        self.spatial_slider.setValue(0)

        spatial_row = QHBoxLayout()
        spatial_row.addWidget(self.spatial_slider, stretch=1)
        spatial_row.addWidget(self.spatial_spin)

        self.samples_spin = QSpinBox()
        self.samples_spin.setRange(100, agglomerative.MAX_SAMPLES_LIMIT)
        self.samples_spin.setSingleStep(100)
        self.samples_spin.setValue(agglomerative.DEFAULT_MAX_SAMPLES)
        self.samples_spin.setToolTip(
            "The image is block-averaged to at most this many samples before clustering "
            "(the distance matrix is O(N^2) in memory)."
        )

        params_form = QFormLayout()
        params_form.setSpacing(8)
        params_form.addRow("Linkage:", self.linkage_box)
        params_form.addRow("Clusters (K):", k_row)
        params_form.addRow("Spatial weight:", spatial_row)
        params_form.addRow("Max samples:", self.samples_spin)

        params_group = QGroupBox("Parameters")
        params_group.setLayout(params_form)

        # --- Output & Actions group ---
        self.view_box = QComboBox()
        self.view_box.addItems(agglomerative.VIEW_MODES)

        self.apply_button = QPushButton("Run Agglomerative")
        self.apply_button.setObjectName("primaryButton")

        self.reset_button = QPushButton("Reset Result")

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        btn_row.addWidget(self.apply_button, stretch=2)
        btn_row.addWidget(self.reset_button, stretch=1)

        self.status_label = QLabel("Upload an image to start.")
        self.status_label.setObjectName("mutedBadge")
        self.status_label.setWordWrap(True)

        output_group = QGroupBox("Output")
        output_layout = QVBoxLayout(output_group)
        output_layout.setSpacing(8)
        view_form = QFormLayout()
        view_form.addRow("Display:", self.view_box)
        output_layout.addLayout(view_form)
        output_layout.addLayout(btn_row)
        output_layout.addWidget(self.status_label)

        sidebar_content = QWidget()
        sidebar_layout = QVBoxLayout(sidebar_content)
        sidebar_layout.setContentsMargins(0, 0, 6, 0)
        sidebar_layout.setSpacing(4)
        sidebar_layout.addWidget(input_group)
        sidebar_layout.addWidget(params_group)
        sidebar_layout.addWidget(output_group)
        sidebar_layout.addStretch()

        sidebar_scroll = QScrollArea()
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setWidget(sidebar_content)
        sidebar_scroll.setMinimumWidth(285)
        sidebar_scroll.setMaximumWidth(340)

        # --- Canvas area ---
        self.original_card = ImageCard(
            "Original", "Drop an image here or click Upload Image", allow_drop=True, allow_save=False
        )
        self.result_card = ImageCard(
            "Segmented Result", "Click Run Agglomerative to segment", allow_drop=False, allow_save=True
        )
        self.original_view = self.original_card.view
        self.result_view = self.result_card.view

        cards_row = QHBoxLayout()
        cards_row.setSpacing(12)
        cards_row.addWidget(self.original_card, stretch=1)
        cards_row.addWidget(self.result_card, stretch=1)

        # --- Cluster palette strip ---
        self.palette_card = QFrame()
        self.palette_card.setObjectName("canvasCard")
        palette_outer = QHBoxLayout(self.palette_card)
        palette_outer.setContentsMargins(12, 8, 12, 8)
        palette_title = QLabel("Clusters:")
        palette_title.setObjectName("canvasHeader")
        palette_outer.addWidget(palette_title)

        self.palette_container = QHBoxLayout()
        self.palette_container.setSpacing(8)
        palette_outer.addLayout(self.palette_container, stretch=1)
        self._clear_palette()

        workspace = QWidget()
        workspace_layout = QVBoxLayout(workspace)
        workspace_layout.setContentsMargins(6, 0, 0, 0)
        workspace_layout.setSpacing(10)
        workspace_layout.addLayout(cards_row, stretch=1)
        workspace_layout.addWidget(self.palette_card)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(sidebar_scroll)
        splitter.addWidget(workspace)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(splitter)

    def _connect_signals(self):
        self.load_button.clicked.connect(self._load_image)
        self.apply_button.clicked.connect(self._apply)
        self.reset_button.clicked.connect(self.reset_result)
        self.mode_group.buttonClicked.connect(self._on_image_mode_changed)
        self.view_box.currentIndexChanged.connect(self._on_view_changed)
        self.original_view.image_dropped.connect(self._load_from_path)

        # Sync K slider <-> spinbox
        self.k_slider.valueChanged.connect(self._on_k_slider)
        self.k_spin.valueChanged.connect(self._on_k_spin)

        # Sync spatial slider <-> spinbox
        self.spatial_slider.valueChanged.connect(self._on_spatial_slider)
        self.spatial_spin.valueChanged.connect(self._on_spatial_spin)

    def _on_k_slider(self, value):
        self.k_spin.blockSignals(True)
        self.k_spin.setValue(value)
        self.k_spin.blockSignals(False)

    def _on_k_spin(self, value):
        self.k_slider.blockSignals(True)
        self.k_slider.setValue(value)
        self.k_slider.blockSignals(False)

    def _on_spatial_slider(self, value):
        self.spatial_spin.blockSignals(True)
        self.spatial_spin.setValue(value / 100.0)
        self.spatial_spin.blockSignals(False)

    def _on_spatial_spin(self, value):
        self.spatial_slider.blockSignals(True)
        self.spatial_slider.setValue(int(round(value * 100)))
        self.spatial_slider.blockSignals(False)

    def _update_control_states(self):
        has_img = self.rgb is not None
        is_idle = not self._is_running
        self.apply_button.setEnabled(has_img and is_idle)
        self.reset_button.setEnabled(has_img and self.result_view.has_image() and is_idle)
        for control in (
            self.load_button,
            self.color_mode_btn,
            self.gray_mode_btn,
            self.linkage_box,
            self.k_spin,
            self.k_slider,
            self.spatial_spin,
            self.spatial_slider,
            self.samples_spin,
            self.view_box,
        ):
            control.setEnabled(is_idle)

    def _active_image(self):
        if self.gray_mode_btn.isChecked():
            return to_gray(self.rgb)
        return self.rgb

    # ---------- shared image / reset API ----------
    def set_image(self, rgb):
        """Receive a shared RGB image without re-emitting image_loaded."""
        self.rgb = rgb
        self.original_view.show_array(self._active_image())
        self.reset_result()

    def reset_result(self):
        """Clear segmentation result, metrics, and cluster palette while keeping the image."""
        self._run_id += 1
        self._last_result = None
        self._last_image = None
        self.result_view.clear()
        self._clear_palette()
        self.status_label.setText(
            "Ready — click Run Agglomerative." if self.rgb is not None else "Upload an image to start."
        )
        self._update_control_states()

    # ---------- cluster palette strip ----------
    def _clear_palette(self):
        while self.palette_container.count():
            item = self.palette_container.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        hint = QLabel("Run Agglomerative to view cluster colors and pixel proportions.")
        hint.setStyleSheet("color: #6B7280;")
        self.palette_container.addWidget(hint)
        self.palette_container.addStretch()

    def _update_palette(self, result, is_color, view_mode):
        while self.palette_container.count():
            item = self.palette_container.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()

        labels = result["labels"].ravel()
        k = result["n_clusters"]
        counts = np.bincount(labels, minlength=k)
        total = max(labels.size, 1)

        if view_mode == agglomerative.VIEW_CLUSTER_MAP:
            colors = kmeans._labels_to_palette(np.arange(k, dtype=np.int32), k)
        else:
            centers = np.rint(np.clip(result["centroids"], 0.0, 255.0)).astype(np.uint8)
            colors = centers if is_color else np.repeat(centers, 3, axis=1)

        order = np.argsort(-counts)
        max_chips = 8
        for cluster_id in order[:max_chips]:
            pct = 100.0 * counts[cluster_id] / total
            r, g, b = int(colors[cluster_id, 0]), int(colors[cluster_id, 1]), int(colors[cluster_id, 2])

            chip = QFrame()
            chip.setObjectName("mutedBadge")
            chip_layout = QHBoxLayout(chip)
            chip_layout.setContentsMargins(6, 3, 8, 3)
            chip_layout.setSpacing(6)

            swatch = QLabel()
            swatch.setFixedSize(14, 14)
            swatch.setStyleSheet(
                f"background-color: rgb({r}, {g}, {b}); border: 1px solid #4B5563; border-radius: 3px;"
            )
            text = QLabel(f"{pct:.1f}%")
            chip_layout.addWidget(swatch)
            chip_layout.addWidget(text)
            self.palette_container.addWidget(chip)

        if k > max_chips:
            more = QLabel(f"+{k - max_chips} more")
            more.setObjectName("mutedBadge")
            self.palette_container.addWidget(more)

        self.palette_container.addStretch()

    # ---------- actions ----------
    def _load_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open image", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"
        )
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

    def _on_image_mode_changed(self):
        if self.rgb is None:
            return
        self.original_view.show_array(self._active_image())
        self._apply()

    def _on_view_changed(self):
        if self._last_result is not None and self._last_image is not None:
            view_mode = self.view_box.currentText()
            display = agglomerative.render_segmentation(
                self._last_image, self._last_result, view=view_mode
            )
            self.result_view.show_array(display)
            self._update_palette(
                self._last_result, is_color=(self._last_image.ndim == 3), view_mode=view_mode
            )

    def _apply(self):
        if self.rgb is None or self._is_running:
            return
        image = self._active_image()
        options = {
            "n_clusters": self.k_spin.value(),
            "linkage": self.linkage_box.currentText(),
            "spatial_weight": self.spatial_spin.value(),
            "max_samples": self.samples_spin.value(),
            "view": self.view_box.currentText(),
        }

        self._run_id += 1
        self._run_started_at = time.perf_counter()
        self._is_running = True
        self.status_label.setText("Running Agglomerative...")
        self._update_control_states()

        thread = QThread(self)
        worker = AgglomerativeWorker(self._run_id, image, options)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.completed.connect(self._on_completed)
        worker.failed.connect(self._on_failed)
        worker.completed.connect(thread.quit, Qt.DirectConnection)
        worker.failed.connect(thread.quit, Qt.DirectConnection)
        worker.completed.connect(worker.deleteLater)
        worker.failed.connect(worker.deleteLater)
        thread.finished.connect(self._on_thread_finished)
        thread.finished.connect(thread.deleteLater)
        self._worker_thread = thread
        self._worker = worker
        thread.start()

    def _on_completed(self, request_id, image, display, result, view_mode):
        if request_id != self._run_id:
            return
        self._last_result = result
        self._last_image = image
        self.result_view.show_array(display)
        self._update_palette(result, is_color=(image.ndim == 3), view_mode=view_mode)

        elapsed_ms = (time.perf_counter() - self._run_started_at) * 1000.0
        block = result["block_size"]
        sampling = f"{block}x{block} blocks" if block > 1 else "full res"
        self.status_label.setText(
            f"{result['n_clusters']} clusters · {result['n_samples']} samples ({sampling}) · "
            f"{result['linkage']} · {elapsed_ms:.0f} ms"
        )

    def _on_failed(self, request_id, message):
        if request_id != self._run_id:
            return
        self.status_label.setText("Agglomerative failed.")
        QMessageBox.warning(self, "Agglomerative error", message)

    def _on_thread_finished(self):
        self._worker = None
        self._worker_thread = None
        self._is_running = False
        self._update_control_states()

    def wait_for_worker(self):
        """Wait for an active calculation before the owning window is destroyed."""
        if self._worker_thread is not None and self._worker_thread.isRunning():
            self._worker_thread.wait()
