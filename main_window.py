"""Main window: shared image header + one tab per team member."""
from pathlib import Path

from PyQt5.QtWidgets import (QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
                             QPushButton, QTabWidget, QVBoxLayout, QWidget)

from image_utils import load_image
from kmeans_tab import KMeansTab
from thresholding_tab import ThresholdingTab
from widgets import PlaceholderTab


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Image Segmentation Studio")
        self.resize(1240, 740)
        self.shared_rgb = None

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
        self.region_tab = PlaceholderTab(
            "Member 3", "Region Growing + Mean Shift",
            ["Region growing (seeds, expansion)", "Mean Shift (kernel, bandwidth, clustering)"])
        self.agglomerative_tab = PlaceholderTab(
            "Member 4", "Agglomerative Clustering",
            ["Hierarchical clustering from scratch", "Linkage: single, complete, average",
             "Different cluster counts"])

        self.tabs = QTabWidget()
        self.tabs.addTab(self.threshold_tab, "Thresholding")
        self.tabs.addTab(self.kmeans_tab, "K-means")
        self.tabs.addTab(self.region_tab, "Region Growing / Mean Shift")
        self.tabs.addTab(self.agglomerative_tab, "Agglomerative")
        self._all_tabs = [self.threshold_tab, self.kmeans_tab, self.region_tab, self.agglomerative_tab]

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
        if hasattr(current, "_apply"):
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
