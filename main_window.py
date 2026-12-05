"""Main window: shared image header + one tab per segmentation method."""
from pathlib import Path
import logging
import re
import threading
import time

import numpy as np
from PyQt5.QtCore import QObject, QThread, Qt, pyqtSignal, pyqtSlot
from PyQt5.QtWidgets import (QApplication, QButtonGroup, QComboBox, QDoubleSpinBox, QFileDialog,
                             QFormLayout, QFrame, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                             QMainWindow, QMessageBox, QPushButton, QScrollArea, QSlider, QSpinBox,
                             QSizePolicy, QSplitter, QTabWidget, QVBoxLayout, QWidget)

import mean_shift as ms
import region_growing as rg
from agglomerative_tab import AgglomerativeTab
from image_utils import load_image, resize_for_processing, to_gray
from kmeans_tab import KMeansTab
from thresholding_tab import ThresholdingTab
from widgets import ImageCard

COLOR_MODE = "Color (RGB)"
GRAY_MODE = "Grayscale"
MEAN_SHIFT_MAX_DIMENSION = 512

logger = logging.getLogger(__name__)


def _resize_nearest(image, output_shape):
    """Resize a label map or preview image using nearest-neighbor sampling."""
    out_height, out_width = output_shape
    in_height, in_width = image.shape[:2]
    if (in_height, in_width) == (out_height, out_width):
        return image
    y_indices = np.minimum(np.arange(out_height) * in_height // out_height, in_height - 1)
    x_indices = np.minimum(np.arange(out_width) * in_width // out_width, in_width - 1)
    return image[y_indices[:, None], x_indices[None, :]]


class MeanShiftWorker(QObject):
    completed = pyqtSignal(int, object, object, object, object, str)
    failed = pyqtSignal(int, str)
    cancelled = pyqtSignal(int)

    def __init__(self, request_id, image, options, cancel_event, max_dimension):
        super().__init__()
        self.request_id = request_id
        self.image = image
        self.options = options
        self.cancel_event = cancel_event
        self.max_dimension = max_dimension

    @pyqtSlot()
    def run(self):
        try:
            if self.cancel_event.is_set():
                raise ms.MeanShiftCancelled("Mean Shift was cancelled.")
            processing_image = resize_for_processing(self.image, self.max_dimension)
            if self.cancel_event.is_set():
                raise ms.MeanShiftCancelled("Mean Shift was cancelled.")
            display, result = ms.segment(
                processing_image, cancel_event=self.cancel_event, **self.options
            )
        except ms.MeanShiftCancelled:
            self.cancelled.emit(self.request_id)
        except Exception as error:
            logger.exception("Mean Shift processing failed")
            self.failed.emit(self.request_id, f"{type(error).__name__}: {error}")
        else:
            self.completed.emit(
                self.request_id,
                self.image,
                processing_image,
                display,
                result,
                self.options["view"],
            )


class RegionGrowingTab(QWidget):
    image_loaded = pyqtSignal(object, str)

    def __init__(self):
        super().__init__()
        self.rgb = None
        self._last_result = None
        self._last_image = None
        self._manual_seeds = []
        self._build_ui()
        self._connect_signals()
        self._update_control_states()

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

        mode_row = QVBoxLayout()
        mode_row.setSpacing(6)
        mode_row.addWidget(self.color_mode_btn)
        mode_row.addWidget(self.gray_mode_btn)

        input_group = QGroupBox("Input")
        input_layout = QVBoxLayout(input_group)
        input_layout.setSpacing(8)
        input_layout.addWidget(self.load_button)
        input_layout.addLayout(mode_row)

        # --- Seed selection group ---
        self.seed_mode_box = QComboBox()
        self.seed_mode_box.addItems(rg.SEED_MODES)
        self.seed_mode_box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)

        self.num_seeds_spin = QSpinBox()
        self.num_seeds_spin.setRange(1, 16)
        self.num_seeds_spin.setValue(4)

        self.peak_dist_spin = QSpinBox()
        self.peak_dist_spin.setRange(1, 150)
        self.peak_dist_spin.setValue(20)

        self.smooth_spin = QDoubleSpinBox()
        self.smooth_spin.setRange(0.0, 8.0)
        self.smooth_spin.setSingleStep(0.5)
        self.smooth_spin.setDecimals(1)
        self.smooth_spin.setValue(2.0)

        self.seeds_edit = QLineEdit()
        self.seeds_edit.setPlaceholderText("y,x; y,x  (or click Original image)")
        self.seeds_edit.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.clear_seeds_btn = QPushButton("Clear")
        self.clear_seeds_btn.setObjectName("smallButton")

        manual_row = QHBoxLayout()
        manual_row.setSpacing(6)
        manual_row.addWidget(self.seeds_edit, stretch=1)
        manual_row.addWidget(self.clear_seeds_btn)

        self.seed_hint_label = QLabel("Auto selects seeds from histogram peaks.")
        self.seed_hint_label.setStyleSheet("color: #9CA3AF; font-size: 8.5pt;")
        self.seed_hint_label.setWordWrap(True)

        seed_form = QFormLayout()
        seed_form.setSpacing(8)
        seed_form.setRowWrapPolicy(QFormLayout.WrapAllRows)
        seed_form.addRow("Seed mode:", self.seed_mode_box)
        seed_form.addRow("Num seeds:", self.num_seeds_spin)
        seed_form.addRow("Peak distance:", self.peak_dist_spin)
        seed_form.addRow("Hist smooth:", self.smooth_spin)
        seed_form.addRow("Coords (y,x):", manual_row)

        seed_group = QGroupBox("Seed Selection")
        seed_layout = QVBoxLayout(seed_group)
        seed_layout.setSpacing(6)
        seed_layout.addLayout(seed_form)
        seed_layout.addWidget(self.seed_hint_label)

        # --- Region growing parameters group ---
        self.criterion_box = QComboBox()
        self.criterion_box.addItems(rg.CRITERIA)
        self.criterion_box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.criterion_box.setCurrentText(rg.CRIT_MEAN_DIFF)

        self.thresh_spin = QDoubleSpinBox()
        self.thresh_spin.setRange(0.0, 150.0)
        self.thresh_spin.setSingleStep(1.0)
        self.thresh_spin.setDecimals(1)
        self.thresh_spin.setValue(20.0)

        self.thresh_slider = QSlider(Qt.Horizontal)
        self.thresh_slider.setRange(0, 1500)
        self.thresh_slider.setSingleStep(10)
        self.thresh_slider.setValue(200)

        thresh_row = QHBoxLayout()
        thresh_row.addWidget(self.thresh_slider, stretch=1)
        thresh_row.addWidget(self.thresh_spin)

        self.conn4_btn = QPushButton("4-connected")
        self.conn8_btn = QPushButton("8-connected")
        for btn in (self.conn4_btn, self.conn8_btn):
            btn.setCheckable(True)
            btn.setObjectName("segButton")
        self.conn4_btn.setChecked(True)

        self.conn_group = QButtonGroup(self)
        self.conn_group.setExclusive(True)
        self.conn_group.addButton(self.conn4_btn)
        self.conn_group.addButton(self.conn8_btn)

        conn_row = QVBoxLayout()
        conn_row.setSpacing(6)
        conn_row.addWidget(self.conn4_btn)
        conn_row.addWidget(self.conn8_btn)

        self.max_iter_spin = QSpinBox()
        self.max_iter_spin.setRange(1, 20000)
        self.max_iter_spin.setSingleStep(100)
        self.max_iter_spin.setValue(5000)

        params_form = QFormLayout()
        params_form.setSpacing(8)
        params_form.setRowWrapPolicy(QFormLayout.WrapAllRows)
        params_form.addRow("Criterion:", self.criterion_box)
        params_form.addRow("Threshold:", thresh_row)
        params_form.addRow("Connectivity:", conn_row)
        params_form.addRow("Max iterations:", self.max_iter_spin)

        params_group = QGroupBox("Parameters")
        params_group.setLayout(params_form)

        # --- Output & Actions group ---
        self.view_box = QComboBox()
        self.view_box.addItems(rg.VIEW_MODES)
        self.view_box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)

        self.apply_button = QPushButton("Run Region Growing")
        self.apply_button.setObjectName("primaryButton")
        self.reset_button = QPushButton("Reset Result")

        btn_row = QVBoxLayout()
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
        sidebar_content.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        sidebar_layout = QVBoxLayout(sidebar_content)
        sidebar_layout.setContentsMargins(0, 0, 6, 0)
        sidebar_layout.setSpacing(4)
        sidebar_layout.addWidget(input_group)
        sidebar_layout.addWidget(seed_group)
        sidebar_layout.addWidget(params_group)
        sidebar_layout.addWidget(output_group)
        sidebar_layout.addStretch()

        sidebar_scroll = QScrollArea()
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sidebar_scroll.setWidget(sidebar_content)
        sidebar_scroll.setMinimumWidth(295)
        sidebar_scroll.setMaximumWidth(350)

        # --- Canvas area ---
        self.original_card = ImageCard(
            "Original", "Drop an image here or click Upload Image", allow_drop=True, allow_save=False
        )
        self.result_card = ImageCard(
            "Segmented Result", "Click Run Region Growing to segment", allow_drop=False, allow_save=True
        )
        self.original_view = self.original_card.view
        self.result_view = self.result_card.view

        cards_row = QHBoxLayout()
        cards_row.setSpacing(12)
        cards_row.addWidget(self.original_card, stretch=1)
        cards_row.addWidget(self.result_card, stretch=1)

        # --- Region palette strip ---
        self.palette_card = QFrame()
        self.palette_card.setObjectName("canvasCard")
        palette_outer = QHBoxLayout(self.palette_card)
        palette_outer.setContentsMargins(12, 8, 12, 8)
        palette_title = QLabel("Regions:")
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
        self.seed_mode_box.currentTextChanged.connect(self._on_seed_mode_changed)
        self.clear_seeds_btn.clicked.connect(self._clear_manual_seeds)
        self.seeds_edit.editingFinished.connect(self._on_seeds_text_edited)
        self.view_box.currentTextChanged.connect(self._on_view_changed)
        self.original_view.image_dropped.connect(self._load_from_path)
        self.original_view.pixel_clicked.connect(self._on_pixel_clicked)

        self.thresh_slider.valueChanged.connect(self._on_thresh_slider)
        self.thresh_spin.valueChanged.connect(self._on_thresh_spin)

    def _on_thresh_slider(self, value):
        self.thresh_spin.blockSignals(True)
        self.thresh_spin.setValue(value / 10.0)
        self.thresh_spin.blockSignals(False)

    def _on_thresh_spin(self, value):
        self.thresh_slider.blockSignals(True)
        self.thresh_slider.setValue(int(round(value * 10.0)))
        self.thresh_slider.blockSignals(False)

    def _update_control_states(self):
        has_img = self.rgb is not None
        is_manual = self.seed_mode_box.currentText() == rg.SEED_MANUAL
        is_color = self.color_mode_btn.isChecked()

        self.num_seeds_spin.setEnabled(not is_manual)
        self.peak_dist_spin.setEnabled(not is_manual)
        self.smooth_spin.setEnabled(not is_manual)
        self.seeds_edit.setEnabled(is_manual)
        self.clear_seeds_btn.setEnabled(is_manual)

        if is_manual:
            self.seed_hint_label.setText("Click Original image to add (y, x) seeds, or type y,x; y,x.")
        else:
            self.seed_hint_label.setText("Auto selects seeds from image histogram peaks.")

        color_idx = self.criterion_box.findText(rg.CRIT_COLOR_RGB)
        if color_idx >= 0:
            item = self.criterion_box.model().item(color_idx)
            if item is not None:
                item.setEnabled(is_color)
            if not is_color and self.criterion_box.currentText() == rg.CRIT_COLOR_RGB:
                self.criterion_box.setCurrentText(rg.CRIT_MEAN_DIFF)

        self.apply_button.setEnabled(has_img)
        self.reset_button.setEnabled(has_img and self.result_view.has_image())

    def _active_image(self):
        if self.gray_mode_btn.isChecked():
            return to_gray(self.rgb)
        return self.rgb

    def _refresh_original_preview(self):
        if self.rgb is None:
            return
        base = self._active_image()
        if self.seed_mode_box.currentText() == rg.SEED_MANUAL and self._manual_seeds:
            preview = self._draw_seed_markers(base, self._manual_seeds)
            self.original_view.show_array(preview)
        else:
            self.original_view.show_array(base)

    @staticmethod
    def _draw_seed_markers(image, seeds):
        if image.ndim == 2:
            canvas = np.repeat(image[:, :, None], 3, axis=2).copy()
        else:
            canvas = image.copy()
        h, w = canvas.shape[:2]
        for sy, sx in seeds:
            if 0 <= sy < h and 0 <= sx < w:
                for dy in range(-4, 5):
                    for dx in range(-4, 5):
                        ny, nx = sy + dy, sx + dx
                        if 0 <= ny < h and 0 <= nx < w:
                            if abs(dy) <= 1 and abs(dx) <= 1:
                                canvas[ny, nx] = (255, 68, 68)
                            elif dy == 0 or dx == 0:
                                canvas[ny, nx] = (255, 255, 255)
        return canvas

    def set_image(self, rgb):
        """Receive a shared RGB image without re-emitting image_loaded."""
        self.rgb = rgb
        self._manual_seeds = []
        self.seeds_edit.clear()
        self._refresh_original_preview()
        self.reset_result()

    def reset_result(self):
        """Clear segmentation result, metrics, and region palette while keeping the image."""
        self._last_result = None
        self._last_image = None
        self.result_view.clear()
        self._clear_palette()
        self.status_label.setText(
            "Ready — click Run Region Growing." if self.rgb is not None else "Upload an image to start."
        )
        self._update_control_states()

    def _clear_palette(self):
        while self.palette_container.count():
            item = self.palette_container.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        hint = QLabel("Run Region Growing to view region colors and coverage.")
        hint.setStyleSheet("color: #6B7280;")
        self.palette_container.addWidget(hint)
        self.palette_container.addStretch()

    def _update_palette(self, result, is_color, view_mode):
        while self.palette_container.count():
            item = self.palette_container.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()

        labels = result["labels"]
        total = max(labels.size, 1)
        num_regions = result["num_regions"]
        sizes = result["region_sizes"]
        means = result["region_means"]

        if view_mode == rg.VIEW_LABELS:
            label_row = np.arange(num_regions + 1, dtype=np.int32).reshape(1, -1)
            pal = rg._labels_to_palette(label_row, num_regions)[0]
        else:
            pal = None

        sorted_ids = sorted(sizes.keys(), key=lambda rid: sizes[rid], reverse=True)
        max_chips = 8
        for rid in sorted_ids[:max_chips]:
            pct = 100.0 * sizes[rid] / total
            if pal is not None:
                r, g, b = int(pal[rid, 0]), int(pal[rid, 1]), int(pal[rid, 2])
            elif is_color:
                m = np.rint(np.clip(means[rid], 0.0, 255.0)).astype(np.uint8)
                r, g, b = int(m[0]), int(m[1]), int(m[2])
            else:
                v = int(round(min(max(means[rid], 0.0), 255.0)))
                r, g, b = v, v, v
            self._add_chip(f"R{rid}: {pct:.1f}%", (r, g, b))

        if len(sorted_ids) > max_chips:
            more = QLabel(f"+{len(sorted_ids) - max_chips} more")
            more.setObjectName("mutedBadge")
            self.palette_container.addWidget(more)

        unassigned = result["unassigned_pixels"]
        if unassigned > 0:
            pct = 100.0 * unassigned / total
            self._add_chip(f"Unassigned: {pct:.1f}%", (18, 20, 26))

        self.palette_container.addStretch()

    def _add_chip(self, label_text, rgb_tuple):
        r, g, b = rgb_tuple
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
        text = QLabel(label_text)
        chip_layout.addWidget(swatch)
        chip_layout.addWidget(text)
        self.palette_container.addWidget(chip)

    def _parse_seeds_text(self, height, width):
        text = self.seeds_edit.text().strip()
        if not text:
            raise ValueError("Enter at least one seed coordinate (y, x) or click the Original image.")
        pairs = re.findall(r"(-?\d+)\s*,\s*(-?\d+)", text)
        if not pairs:
            raise ValueError("Invalid seed format. Use 'y,x; y,x' (for example: 40,50; 120,140).")
        seeds = []
        for ys, xs in pairs:
            y, x = int(ys), int(xs)
            if not (0 <= y < height and 0 <= x < width):
                raise ValueError(f"Seed ({y}, {x}) is outside image bounds ({height}x{width}).")
            if (y, x) not in seeds:
                seeds.append((y, x))
        return seeds

    def _on_seed_mode_changed(self):
        self._update_control_states()
        self._refresh_original_preview()

    def _clear_manual_seeds(self):
        self._manual_seeds = []
        self.seeds_edit.clear()
        self._refresh_original_preview()

    def _on_seeds_text_edited(self):
        if self.rgb is None:
            return
        h, w = self.rgb.shape[:2]
        try:
            self._manual_seeds = self._parse_seeds_text(h, w)
        except ValueError:
            return
        self._refresh_original_preview()

    def _on_pixel_clicked(self, y, x):
        if self.rgb is None or self.seed_mode_box.currentText() != rg.SEED_MANUAL:
            return
        if (y, x) not in self._manual_seeds:
            self._manual_seeds.append((y, x))
        self.seeds_edit.setText("; ".join(f"{sy},{sx}" for sy, sx in self._manual_seeds))
        self._refresh_original_preview()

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
        self._update_control_states()
        if self.rgb is None:
            return
        self._refresh_original_preview()
        self._apply()

    def _on_view_changed(self):
        if self._last_result is not None and self._last_image is not None:
            view_mode = self.view_box.currentText()
            display = rg.render_segmentation(self._last_image, self._last_result, view=view_mode)
            self.result_view.show_array(display)
            self._update_palette(self._last_result, is_color=(self._last_image.ndim == 3), view_mode=view_mode)

    def _apply(self):
        if self.rgb is None:
            return
        image = self._active_image()
        h, w = image.shape[:2]
        is_manual = self.seed_mode_box.currentText() == rg.SEED_MANUAL

        if is_manual:
            try:
                seeds = self._parse_seeds_text(h, w)
            except ValueError as error:
                QMessageBox.warning(self, "Invalid Seeds", str(error))
                return
            self._manual_seeds = seeds
        else:
            seeds = None

        connectivity = rg.CONN_4 if self.conn4_btn.isChecked() else rg.CONN_8
        view_mode = self.view_box.currentText()

        QApplication.setOverrideCursor(Qt.WaitCursor)
        start = time.perf_counter()
        try:
            display, result = rg.segment(
                image,
                seeds=seeds,
                threshold=self.thresh_spin.value(),
                connectivity=connectivity,
                criterion=self.criterion_box.currentText(),
                max_iter=self.max_iter_spin.value(),
                num_seeds=self.num_seeds_spin.value(),
                min_peak_distance=self.peak_dist_spin.value(),
                smooth_sigma=self.smooth_spin.value(),
                view=view_mode,
            )
        except ValueError as error:
            QMessageBox.warning(self, "Error", str(error))
            return
        finally:
            QApplication.restoreOverrideCursor()

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self._last_result = result
        self._last_image = image
        self.result_view.show_array(display)
        self._update_palette(result, is_color=(image.ndim == 3), view_mode=view_mode)

        total_px = max(h * w, 1)
        coverage = 100.0 * result["assigned_pixels"] / total_px
        seed_str = ", ".join(f"({sy},{sx})" for sy, sx in result["seeds"][:4])
        if len(result["seeds"]) > 4:
            seed_str += f", +{len(result['seeds']) - 4}"
        stop_note = " (max iter)" if result["stopped_by_max_iter"] else ""

        self.status_label.setText(
            f"{result['num_regions']} regions · {coverage:.1f}% covered · "
            f"{result['iterations']} waves{stop_note} · {elapsed_ms:.1f} ms\n"
            f"Seeds: {seed_str}"
        )
        self._update_control_states()


class MeanShiftTab(QWidget):
    image_loaded = pyqtSignal(object, str)
    worker_stopped = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.rgb = None
        self._last_result = None
        self._last_image = None
        self._run_id = 0
        self._is_running = False
        self._worker_thread = None
        self._worker = None
        self._cancel_event = None
        self._cancel_requested = False
        self._run_started_at = 0.0
        self._build_ui()
        self._connect_signals()
        self._update_control_states()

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

        mode_row = QVBoxLayout()
        mode_row.setSpacing(6)
        mode_row.addWidget(self.color_mode_btn)
        mode_row.addWidget(self.gray_mode_btn)

        input_group = QGroupBox("Input")
        input_layout = QVBoxLayout(input_group)
        input_layout.setSpacing(8)
        input_layout.addWidget(self.load_button)
        input_layout.addLayout(mode_row)

        # --- Parameters group ---
        self.method_box = QComboBox()
        self.method_box.addItems(ms.METHODS)
        self.method_box.setCurrentText(ms.METHOD_OPTIMIZED)
        self.method_box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)

        self.kernel_box = QComboBox()
        self.kernel_box.addItems(ms.KERNELS)
        self.kernel_box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)

        self.spatial_on_btn = QPushButton("Spatial + Color")
        self.spatial_off_btn = QPushButton("Color only")
        for btn in (self.spatial_on_btn, self.spatial_off_btn):
            btn.setCheckable(True)
            btn.setObjectName("segButton")
        self.spatial_on_btn.setChecked(True)

        self.feature_group = QButtonGroup(self)
        self.feature_group.setExclusive(True)
        self.feature_group.addButton(self.spatial_on_btn)
        self.feature_group.addButton(self.spatial_off_btn)

        feat_row = QVBoxLayout()
        feat_row.setSpacing(6)
        feat_row.addWidget(self.spatial_on_btn)
        feat_row.addWidget(self.spatial_off_btn)

        self.hs_spin = QDoubleSpinBox()
        self.hs_spin.setRange(1.0, 40.0)
        self.hs_spin.setSingleStep(1.0)
        self.hs_spin.setDecimals(1)
        self.hs_spin.setValue(4.0)
        self.hs_slider = QSlider(Qt.Horizontal)
        self.hs_slider.setRange(10, 400)
        self.hs_slider.setSingleStep(10)
        self.hs_slider.setValue(40)

        hs_row = QHBoxLayout()
        hs_row.addWidget(self.hs_slider, stretch=1)
        hs_row.addWidget(self.hs_spin)

        self.hr_spin = QDoubleSpinBox()
        self.hr_spin.setRange(1.0, 100.0)
        self.hr_spin.setSingleStep(1.0)
        self.hr_spin.setDecimals(1)
        self.hr_spin.setValue(20.0)
        self.hr_slider = QSlider(Qt.Horizontal)
        self.hr_slider.setRange(10, 1000)
        self.hr_slider.setSingleStep(10)
        self.hr_slider.setValue(200)

        hr_row = QHBoxLayout()
        hr_row.addWidget(self.hr_slider, stretch=1)
        hr_row.addWidget(self.hr_spin)

        self.tol_spin = QDoubleSpinBox()
        self.tol_spin.setRange(0.05, 10.0)
        self.tol_spin.setSingleStep(0.1)
        self.tol_spin.setDecimals(2)
        self.tol_spin.setValue(2.50)

        self.max_iter_spin = QSpinBox()
        self.max_iter_spin.setRange(1, 100)
        self.max_iter_spin.setValue(10)

        self.merge_spin = QDoubleSpinBox()
        self.merge_spin.setRange(0.0, 100.0)
        self.merge_spin.setSingleStep(1.0)
        self.merge_spin.setDecimals(1)
        self.merge_spin.setValue(15.0)
        self.merge_slider = QSlider(Qt.Horizontal)
        self.merge_slider.setRange(0, 1000)
        self.merge_slider.setSingleStep(10)
        self.merge_slider.setValue(150)

        merge_row = QHBoxLayout()
        merge_row.addWidget(self.merge_slider, stretch=1)
        merge_row.addWidget(self.merge_spin)

        params_form = QFormLayout()
        params_form.setSpacing(8)
        params_form.setRowWrapPolicy(QFormLayout.WrapAllRows)
        params_form.addRow("Engine:", self.method_box)
        params_form.addRow("Kernel:", self.kernel_box)
        params_form.addRow("Features:", feat_row)
        params_form.addRow("Spatial bw (Ks):", hs_row)
        params_form.addRow("Color bw (Kf):", hr_row)
        params_form.addRow("Tolerance:", self.tol_spin)
        params_form.addRow("Max iterations:", self.max_iter_spin)
        params_form.addRow("Merge thresh:", merge_row)

        params_group = QGroupBox("Parameters")
        params_group.setLayout(params_form)

        # --- Output & Actions group ---
        self.view_box = QComboBox()
        self.view_box.addItems(ms.VIEW_MODES)
        self.view_box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)

        self.apply_button = QPushButton("Run Mean Shift")
        self.apply_button.setObjectName("primaryButton")
        self.reset_button = QPushButton("Reset Result")

        btn_row = QVBoxLayout()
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
        sidebar_content.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        sidebar_layout = QVBoxLayout(sidebar_content)
        sidebar_layout.setContentsMargins(0, 0, 6, 0)
        sidebar_layout.setSpacing(4)
        sidebar_layout.addWidget(input_group)
        sidebar_layout.addWidget(params_group)
        sidebar_layout.addWidget(output_group)
        sidebar_layout.addStretch()

        sidebar_scroll = QScrollArea()
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sidebar_scroll.setWidget(sidebar_content)
        sidebar_scroll.setMinimumWidth(295)
        sidebar_scroll.setMaximumWidth(350)

        # --- Canvas area ---
        self.original_card = ImageCard(
            "Original", "Drop an image here or click Upload Image", allow_drop=True, allow_save=False
        )
        self.result_card = ImageCard(
            "Segmented Result", "Click Run Mean Shift to segment", allow_drop=False, allow_save=True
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
        self.feature_group.buttonClicked.connect(self._update_control_states)
        self.view_box.currentTextChanged.connect(self._on_view_changed)
        self.original_view.image_dropped.connect(self._load_from_path)

        self.hs_slider.valueChanged.connect(lambda v: self._sync_spin(self.hs_spin, v / 10.0))
        self.hs_spin.valueChanged.connect(lambda v: self._sync_slider(self.hs_slider, int(round(v * 10.0))))

        self.hr_slider.valueChanged.connect(lambda v: self._sync_spin(self.hr_spin, v / 10.0))
        self.hr_spin.valueChanged.connect(lambda v: self._sync_slider(self.hr_slider, int(round(v * 10.0))))

        self.merge_slider.valueChanged.connect(lambda v: self._sync_spin(self.merge_spin, v / 10.0))
        self.merge_spin.valueChanged.connect(lambda v: self._sync_slider(self.merge_slider, int(round(v * 10.0))))

    @staticmethod
    def _sync_spin(spin, value):
        spin.blockSignals(True)
        spin.setValue(value)
        spin.blockSignals(False)

    @staticmethod
    def _sync_slider(slider, value):
        slider.blockSignals(True)
        slider.setValue(value)
        slider.blockSignals(False)

    def _update_control_states(self):
        has_img = self.rgb is not None
        is_idle = not self._is_running
        use_spatial = self.spatial_on_btn.isChecked()
        self.hs_spin.setEnabled(is_idle and use_spatial)
        self.hs_slider.setEnabled(is_idle and use_spatial)
        self.apply_button.setEnabled(has_img and is_idle)
        self.reset_button.setEnabled(has_img and self.result_view.has_image() and is_idle)
        for control in (
            self.load_button,
            self.color_mode_btn,
            self.gray_mode_btn,
            self.method_box,
            self.kernel_box,
            self.spatial_on_btn,
            self.spatial_off_btn,
            self.hr_spin,
            self.hr_slider,
            self.tol_spin,
            self.max_iter_spin,
            self.merge_spin,
            self.merge_slider,
            self.view_box,
        ):
            control.setEnabled(is_idle)

    def _active_image(self):
        if self.gray_mode_btn.isChecked():
            return to_gray(self.rgb)
        return self.rgb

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
            "Ready — click Run Mean Shift." if self.rgb is not None else "Upload an image to start."
        )
        self._update_control_states()
        if self._is_running:
            self.cancel_worker()

    def cancel_worker(self):
        if self._cancel_event is not None and not self._cancel_event.is_set():
            self._cancel_requested = True
            self._cancel_event.set()
            self.status_label.setText("Cancelling Mean Shift...")

    def _clear_palette(self):
        while self.palette_container.count():
            item = self.palette_container.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        hint = QLabel("Run Mean Shift to view cluster modes and proportions.")
        hint.setStyleSheet("color: #6B7280;")
        self.palette_container.addWidget(hint)
        self.palette_container.addStretch()

    def _update_palette(self, result, is_color, view_mode, use_spatial):
        while self.palette_container.count():
            item = self.palette_container.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()

        labels = result["labels"].ravel()
        k = result["num_clusters"]
        counts = np.bincount(labels, minlength=k)
        total = max(labels.size, 1)

        if view_mode == ms.VIEW_CLUSTER_MAP:
            colors = ms._labels_to_palette(np.arange(k, dtype=np.int32), k)
        else:
            color_start = 2 if use_spatial else 0
            centers = np.rint(np.clip(result["cluster_centers"][:, color_start:], 0.0, 255.0)).astype(np.uint8)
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

    def _on_image_mode_changed(self):
        if self.rgb is None:
            return
        self.original_view.show_array(self._active_image())

    def _on_view_changed(self):
        if self._last_result is not None and self._last_image is not None:
            view_mode = self.view_box.currentText()
            display = ms.render_segmentation(self._last_image, self._last_result, view=view_mode)
            self.result_view.show_array(display)
            use_spatial = self._last_result["modes"].shape[2] > (3 if self._last_image.ndim == 3 else 1)
            self._update_palette(
                self._last_result,
                is_color=(self._last_image.ndim == 3),
                view_mode=view_mode,
                use_spatial=use_spatial,
            )

    def _apply(self):
        if self.rgb is None or self._is_running:
            return
        image = self._active_image()
        view_mode = self.view_box.currentText()
        options = {
            "spatial_bandwidth": self.hs_spin.value(),
            "color_bandwidth": self.hr_spin.value(),
            "tol": self.tol_spin.value(),
            "max_iter": self.max_iter_spin.value(),
            "merge_threshold": self.merge_spin.value(),
            "kernel": self.kernel_box.currentText(),
            "use_spatial": self.spatial_on_btn.isChecked(),
            "method": self.method_box.currentText(),
            "view": view_mode,
        }

        self._run_id += 1
        self._cancel_event = threading.Event()
        self._cancel_requested = False
        self._run_started_at = time.perf_counter()
        self._is_running = True
        self.status_label.setText("Mean Shift running in background...")
        self._update_control_states()

        thread = QThread(self)
        worker = MeanShiftWorker(
            self._run_id,
            image,
            options,
            self._cancel_event,
            MEAN_SHIFT_MAX_DIMENSION,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.completed.connect(self._on_mean_shift_completed)
        worker.failed.connect(self._on_mean_shift_failed)
        worker.cancelled.connect(self._on_mean_shift_cancelled)
        worker.completed.connect(thread.quit, Qt.DirectConnection)
        worker.failed.connect(thread.quit, Qt.DirectConnection)
        worker.cancelled.connect(thread.quit, Qt.DirectConnection)
        worker.completed.connect(worker.deleteLater)
        worker.failed.connect(worker.deleteLater)
        worker.cancelled.connect(worker.deleteLater)
        thread.finished.connect(self._on_mean_shift_thread_finished)
        thread.finished.connect(thread.deleteLater)
        self._worker_thread = thread
        self._worker = worker
        thread.start()

    def _on_mean_shift_completed(
        self, request_id, image, processing_image, display, result, view_mode
    ):
        if request_id != self._run_id:
            return
        output_shape = image.shape[:2]
        if processing_image.shape[:2] != output_shape:
            result = dict(result)
            result["labels"] = _resize_nearest(result["labels"], output_shape)
            result["segmented"] = _resize_nearest(result["segmented"], output_shape)
            display = (
                result["segmented"]
                if view_mode == ms.VIEW_MODE_COLORS
                else _resize_nearest(display, output_shape)
            )
        use_spatial = result["modes"].shape[2] > (3 if image.ndim == 3 else 1)
        self._last_result = result
        self._last_image = image
        self.result_view.show_array(display)
        self._update_palette(result, is_color=(image.ndim == 3), view_mode=view_mode, use_spatial=use_spatial)

        engine_tag = "Opt" if result["method"] == ms.METHOD_OPTIMIZED else "Base"
        elapsed_ms = (time.perf_counter() - self._run_started_at) * 1000.0
        preview_note = (
            " · downscaled preview"
            if processing_image.shape[:2] != output_shape
            else ""
        )
        self.status_label.setText(
            f"{result['num_clusters']} clusters · avg {result['mean_iterations']:.1f} iters · "
            f"{engine_tag} · {elapsed_ms:.0f} ms{preview_note}"
        )

    def _on_mean_shift_failed(self, request_id, message):
        if request_id != self._run_id:
            return
        self.status_label.setText("Mean Shift failed.")
        QMessageBox.warning(self, "Mean Shift error", message)

    def _on_mean_shift_cancelled(self, request_id):
        if request_id == self._run_id:
            self.status_label.setText("Mean Shift cancelled.")

    def _on_mean_shift_thread_finished(self):
        self._worker = None
        self._worker_thread = None
        self._cancel_event = None
        self._is_running = False
        if self._cancel_requested and self._last_result is None:
            self.status_label.setText(
                "Ready — click Run Mean Shift." if self.rgb is not None else "Upload an image to start."
            )
        self._cancel_requested = False
        self._update_control_states()
        self.worker_stopped.emit()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Image Segmentation Studio")
        self.resize(1240, 740)
        self.shared_rgb = None
        self._close_pending = False

        # --- Top shared workspace bar ---
        top_bar = QFrame()
        top_bar.setObjectName("topBar")
        title = QLabel("Image Segmentation Studio")
        title.setObjectName("appTitle")

        self.image_badge = QLabel("No shared image loaded")
        self.image_badge.setObjectName("mutedBadge")

        self.upload_btn = QPushButton("Upload Shared Image")
        self.upload_btn.setObjectName("primaryButton")
        self.reset_all_btn = QPushButton("Reset Results")
        self.reset_all_btn.setEnabled(False)

        bar_layout = QHBoxLayout(top_bar)
        bar_layout.setContentsMargins(14, 10, 14, 10)
        bar_layout.setSpacing(10)
        bar_layout.addWidget(title)
        bar_layout.addStretch()
        bar_layout.addWidget(self.image_badge)
        bar_layout.addWidget(self.upload_btn)
        bar_layout.addWidget(self.reset_all_btn)

        # --- Member tabs ---
        self.threshold_tab = ThresholdingTab()
        self.kmeans_tab = KMeansTab()
        self.region_growing_tab = RegionGrowingTab()
        self.mean_shift_tab = MeanShiftTab()
        self.agglomerative_tab = AgglomerativeTab()

        self.tabs = QTabWidget()
        self.tabs.addTab(self.threshold_tab, "Thresholding")
        self.tabs.addTab(self.kmeans_tab, "K-means")
        self.tabs.addTab(self.region_growing_tab, "Region Growing")
        self.tabs.addTab(self.mean_shift_tab, "Mean Shift")
        self.tabs.addTab(self.agglomerative_tab, "Agglomerative")
        self._all_tabs = [
            self.threshold_tab,
            self.kmeans_tab,
            self.region_growing_tab,
            self.mean_shift_tab,
            self.agglomerative_tab,
        ]

        central = QWidget()
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(10)
        root_layout.addWidget(top_bar)
        root_layout.addWidget(self.tabs, stretch=1)
        self.setCentralWidget(central)

        self.upload_btn.clicked.connect(self._upload_shared_image)
        self.reset_all_btn.clicked.connect(self._reset_all_results)
        self.threshold_tab.image_loaded.connect(
            lambda rgb, path: self._share_image(rgb, path, source=self.threshold_tab)
        )
        self.kmeans_tab.image_loaded.connect(
            lambda rgb, path: self._share_image(rgb, path, source=self.kmeans_tab)
        )
        self.region_growing_tab.image_loaded.connect(
            lambda rgb, path: self._share_image(rgb, path, source=self.region_growing_tab)
        )
        self.mean_shift_tab.image_loaded.connect(
            lambda rgb, path: self._share_image(rgb, path, source=self.mean_shift_tab)
        )
        self.agglomerative_tab.image_loaded.connect(
            lambda rgb, path: self._share_image(rgb, path, source=self.agglomerative_tab)
        )
        self.mean_shift_tab.worker_stopped.connect(self._on_mean_shift_worker_stopped)

    def closeEvent(self, event):
        if self.mean_shift_tab._is_running:
            self._close_pending = True
            self.mean_shift_tab.cancel_worker()
            event.ignore()
            return

        self.mean_shift_tab.wait_for_worker()
        self.agglomerative_tab.wait_for_worker()
        super().closeEvent(event)

    def _on_mean_shift_worker_stopped(self):
        if self._close_pending:
            self.close()

    def _upload_shared_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open shared image", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"
        )
        if not path:
            return
        try:
            rgb = load_image(path)
        except ValueError as error:
            QMessageBox.warning(self, "Error", str(error))
            return

        self._share_image(rgb, path, source=None)
        current = self.tabs.currentWidget()
        if current is not self.mean_shift_tab and hasattr(current, "_apply"):
            current._apply()

    def _share_image(self, rgb, path, source=None):
        self.shared_rgb = rgb
        height, width = rgb.shape[:2]
        name = Path(path).name if path else "image"
        self.image_badge.setText(f"{name} · {width} x {height} px")
        self.reset_all_btn.setEnabled(True)

        for tab in self._all_tabs:
            if tab is not source:
                tab.set_image(rgb)

    def _reset_all_results(self):
        for tab in self._all_tabs:
            tab.reset_result()
