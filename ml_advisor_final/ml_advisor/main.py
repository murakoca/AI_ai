"""
Main Window — ML Advisor
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QTabWidget,
    QStatusBar, QLabel, QApplication
)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont

from assets.style import STYLE
from tabs.data_tab import DataTab
from tabs.algo_tab import AlgorithmTab
from tabs.param_tab import ParamTab
from tabs.recommendation_tab import RecommendationTab


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🤖 ML Advisor — Veri Analizi & Algoritma Danışmanı")
        self.setMinimumSize(1280, 800)
        self.resize(1440, 900)
        self.setStyleSheet(STYLE)
        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.tabs = QTabWidget()
        self.tabs.setTabPosition(QTabWidget.North)

        # ── Tab 1: Veri Analizi
        self.data_tab = DataTab()
        self.data_tab.data_ready.connect(self._on_data_ready)
        self.tabs.addTab(self.data_tab, "  📊 Veri Analizi  ")

        # ── Tab 2: Algoritma
        self.algo_tab = AlgorithmTab()
        self.algo_tab.algo_selected.connect(self._on_algo_selected)
        self.tabs.addTab(self.algo_tab, "  🤖 Algoritma  ")

        # ── Tab 3: Parametre Etkisi
        self.param_tab = ParamTab()
        self.tabs.addTab(self.param_tab, "  ⚙ Parametre Etkisi  ")

        # ── Tab 4: Öneri
        self.rec_tab = RecommendationTab()
        self.tabs.addTab(self.rec_tab, "  💡 Öneri  ")

        self.tabs.currentChanged.connect(self._on_tab_changed)
        layout.addWidget(self.tabs, 1)

        # Status bar
        sb = self.statusBar()
        self.status_data = QLabel("Veri: —")
        self.status_algo = QLabel("Algoritma: —")
        self.status_model = QLabel("Model: —")
        for w in [self.status_data, self.status_algo, self.status_model]:
            w.setStyleSheet("color: #8b949e; font-size: 12px; padding: 0 12px;")
        sb.addWidget(self.status_data)
        sb.addWidget(QLabel("|"))
        sb.addWidget(self.status_algo)
        sb.addWidget(QLabel("|"))
        sb.addWidget(self.status_model)

    def _on_data_ready(self, df, target_col):
        """Veri yüklenince diğer sekmelere ilet."""
        self.algo_tab.set_data(df, target_col)
        self.param_tab.set_data(df, target_col)
        self.rec_tab.update_data(df, target_col)

        self.status_data.setText(
            f"Veri: {len(df)} satır × {len(df.columns)} sütun"
            + (f"  |  Hedef: {target_col}" if target_col else "")
        )
        # Auto-switch to algo tab
        QTimer.singleShot(300, lambda: self.tabs.setCurrentIndex(1))

    def _on_algo_selected(self, algo_name):
        """Algoritma seçilince parametre ve öneri sekmelerini güncelle."""
        self.param_tab.set_algorithm(algo_name)
        self.rec_tab.update_algo(algo_name)
        self.status_algo.setText(f"Algoritma: {algo_name}")
        # Auto-switch to param tab
        QTimer.singleShot(200, lambda: self.tabs.setCurrentIndex(2))

    def _on_tab_changed(self, idx):
        """Öneri sekmesine geçince sonuçları güncelle."""
        if idx == 3:
            result = getattr(self.param_tab, "_last_result", None)
            if result:
                self.rec_tab.update_result(result)

    def update_model_status(self, result: dict):
        if result.get("success"):
            self.status_model.setText(
                f"Test: {result.get('test_score', 0):.4f}  "
                f"CV: {result.get('cv_mean', 0):.4f}"
            )
            self.rec_tab.update_result(result)


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))

    # Splash
    from PyQt5.QtWidgets import QSplashScreen
    from PyQt5.QtGui import QPixmap, QPainter, QColor
    from PyQt5.QtCore import Qt

    px = QPixmap(520, 280)
    px.fill(QColor("#0d1117"))
    p = QPainter(px)
    p.setPen(QColor("#e6edf3"))
    p.setFont(QFont("Segoe UI", 26, QFont.Bold))
    p.drawText(px.rect(), Qt.AlignCenter, "🤖 ML Advisor")
    p.setFont(QFont("Segoe UI", 12))
    p.setPen(QColor("#8b949e"))
    p.drawText(0, 200, 520, 40, Qt.AlignCenter,
               "Veri Analizi · Algoritma Tanı · Parametre Etkisi · Öneri")
    p.end()

    splash = QSplashScreen(px, Qt.WindowStaysOnTopHint)
    splash.show()
    app.processEvents()

    win = MainWindow()

    # Wire param_tab result → main window
    orig_done = win.param_tab._on_model_done
    def patched_done(result):
        orig_done(result)
        win.param_tab._last_result = result
        win.update_model_status(result)
    win.param_tab._on_model_done = patched_done

    def show_main():
        splash.finish(win)
        win.show()

    QTimer.singleShot(1000, show_main)
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
