"""Dark studio theme and shared QSS stylesheet for the application."""
from PyQt5.QtGui import QFont

STYLESHEET = """
QMainWindow, QWidget {
    background-color: #14161B;
    color: #E5E7EB;
    font-family: "Segoe UI", sans-serif;
    font-size: 10pt;
}

#topBar {
    background-color: #1B1E26;
    border: 1px solid #2A2F3A;
    border-radius: 10px;
}

#appTitle {
    font-size: 12.5pt;
    font-weight: 600;
    color: #F9FAFB;
}

#mutedBadge {
    background-color: #14161B;
    border: 1px solid #2A2F3A;
    border-radius: 6px;
    padding: 4px 10px;
    color: #9CA3AF;
    font-size: 9pt;
}

QTabWidget::pane {
    border: none;
    margin-top: 6px;
}

QTabBar::tab {
    background-color: transparent;
    color: #9CA3AF;
    padding: 9px 18px;
    margin-right: 4px;
    border-bottom: 2px solid transparent;
    font-weight: 500;
}

QTabBar::tab:hover {
    color: #E5E7EB;
    background-color: #1C1F26;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
}

QTabBar::tab:selected {
    color: #FFFFFF;
    border-bottom: 2px solid #3B82F6;
}

QGroupBox, #card {
    background-color: #1B1E26;
    border: 1px solid #2A2F3A;
    border-radius: 10px;
    margin-top: 12px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
    color: #D1D5DB;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 0 6px;
    color: #93C5FD;
    font-size: 9.5pt;
}

#canvasCard {
    background-color: #1B1E26;
    border: 1px solid #2A2F3A;
    border-radius: 10px;
}

#canvasHeader {
    font-weight: 600;
    color: #F3F4F6;
    font-size: 10pt;
}

#imageCanvas {
    background-color: #0E1014;
    border: 1px dashed #2E3442;
    border-radius: 8px;
    color: #6B7280;
    padding: 6px;
}

QLabel {
    background-color: transparent;
    font-weight: 400;
}

QPushButton {
    background-color: #252A36;
    color: #E5E7EB;
    border: 1px solid #343B4B;
    border-radius: 6px;
    padding: 7px 14px;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #2E3544;
    border-color: #4B5563;
}

QPushButton:pressed {
    background-color: #1F242E;
}

QPushButton:disabled {
    background-color: #1B1E26;
    color: #525866;
    border-color: #252A36;
}

QPushButton#primaryButton {
    background-color: #3B82F6;
    color: #FFFFFF;
    border: 1px solid #3B82F6;
    font-weight: 600;
}

QPushButton#primaryButton:hover {
    background-color: #2563EB;
    border-color: #2563EB;
}

QPushButton#primaryButton:disabled {
    background-color: #1E3A5F;
    color: #6B7280;
    border-color: #1E3A5F;
}

QPushButton#segButton {
    background-color: #14161B;
    color: #9CA3AF;
    border: 1px solid #2A2F3A;
    padding: 6px 10px;
}

QPushButton#segButton:checked {
    background-color: #2563EB;
    color: #FFFFFF;
    border-color: #3B82F6;
    font-weight: 600;
}

QPushButton#smallButton {
    padding: 4px 10px;
    font-size: 9pt;
}

QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
    background-color: #14161B;
    color: #E5E7EB;
    border: 1px solid #2E3442;
    border-radius: 6px;
    padding: 5px 8px;
    min-height: 20px;
}

QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:hover {
    border-color: #4B5563;
}

QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {
    border-color: #3B82F6;
}

QComboBox::drop-down {
    border: none;
    width: 22px;
}

QComboBox QAbstractItemView {
    background-color: #1B1E26;
    color: #E5E7EB;
    border: 1px solid #343B4B;
    selection-background-color: #2563EB;
}

QSlider::groove:horizontal {
    height: 6px;
    background: #2A2F3A;
    border-radius: 3px;
}

QSlider::sub-page:horizontal {
    background: #3B82F6;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: #93C5FD;
    border: 2px solid #2563EB;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 8px;
}

QScrollArea {
    border: none;
    background-color: transparent;
}

QSplitter::handle {
    background-color: #252A36;
    width: 3px;
    margin: 6px 2px;
    border-radius: 1px;
}

QSplitter::handle:hover {
    background-color: #3B82F6;
}
"""


def apply_theme(app):
    """Apply the dark Fusion studio theme to the QApplication."""
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))
    app.setStyleSheet(STYLESHEET)
