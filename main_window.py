"""Main window: one tab per team member."""
from PyQt5.QtWidgets import QMainWindow, QTabWidget

from thresholding_tab import ThresholdingTab
from widgets import PlaceholderTab


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Image Segmentation")
        self.resize(1100, 650)

        tabs = QTabWidget()
        tabs.addTab(ThresholdingTab(), "Thresholding")
        tabs.addTab(PlaceholderTab(
            "Member 2", "K-means Clustering",
            ["K-means from scratch", "Grayscale and color images", "Different K values / parameters"]),
            "K-means")
        tabs.addTab(PlaceholderTab(
            "Member 3", "Region Growing + Mean Shift",
            ["Region growing (seeds, expansion)", "Mean Shift (kernel, bandwidth, clustering)"]),
            "Region Growing / Mean Shift")
        tabs.addTab(PlaceholderTab(
            "Member 4", "Agglomerative Clustering",
            ["Hierarchical clustering from scratch", "Linkage: single, complete, average",
             "Different cluster counts"]),
            "Agglomerative")
        self.setCentralWidget(tabs)
