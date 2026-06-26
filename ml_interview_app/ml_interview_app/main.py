#!/usr/bin/env python3
"""
ML Mülakat Hazırlık Uygulaması
230+ ML/AI Interview Questions | PyQt5 Desktop App
"""
import sys
import os

# Ensure correct path
APP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP_DIR)

from PyQt5.QtWidgets import QApplication, QSplashScreen, QLabel
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont, QPixmap, QColor, QPainter

from ui.main_window import MainWindow
from assets.styles import DARK_STYLE


def make_splash():
    """Create a simple splash screen."""
    px = QPixmap(500, 300)
    px.fill(QColor("#0d1117"))
    painter = QPainter(px)
    painter.setPen(QColor("#e6edf3"))
    painter.setFont(QFont("Segoe UI", 28, QFont.Bold))
    painter.drawText(px.rect(), Qt.AlignCenter, "🤖 ML Mülakat Hazırlık")
    painter.setFont(QFont("Segoe UI", 13))
    painter.setPen(QColor("#8b949e"))
    painter.drawText(0, 200, 500, 40, Qt.AlignCenter, "230+ Soru | 17 Bölüm | Yükleniyor...")
    painter.end()
    return px


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("ML Mülakat Hazırlık")
    app.setApplicationVersion("2.0")
    app.setStyle("Fusion")

    # Font
    font = QFont("Segoe UI", 10)
    app.setFont(font)

    # Splash
    splash_px = make_splash()
    splash = QSplashScreen(splash_px, Qt.WindowStaysOnTopHint)
    splash.show()
    app.processEvents()

    # Main window
    window = MainWindow()

    def show_main():
        splash.finish(window)
        window.show()

    QTimer.singleShot(1200, show_main)

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
