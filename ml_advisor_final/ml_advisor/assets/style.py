STYLE = """
QMainWindow, QDialog { background: #0d1117; color: #e6edf3; }
QWidget { background: #0d1117; color: #e6edf3; font-family: 'Segoe UI', sans-serif; font-size: 13px; }

QTabWidget::pane { border: 1px solid #30363d; border-radius: 6px; background: #161b22; }
QTabBar::tab { background: #21262d; color: #8b949e; border: 1px solid #30363d; padding: 8px 20px; border-radius: 4px 4px 0 0; margin-right: 2px; }
QTabBar::tab:selected { background: #161b22; color: #58a6ff; border-color: #1f6feb; }
QTabBar::tab:hover { background: #30363d; color: #e6edf3; }

QFrame#card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; }
QFrame#panel { background: #161b22; border-right: 1px solid #30363d; }

QPushButton { background: #21262d; color: #c9d1d9; border: 1px solid #30363d; border-radius: 6px; padding: 7px 18px; }
QPushButton:hover { background: #30363d; color: #e6edf3; }
QPushButton#primary { background: #1f6feb; color: #fff; border: none; font-weight: bold; }
QPushButton#primary:hover { background: #388bfd; }
QPushButton#success { background: #238636; color: #fff; border: none; }
QPushButton#success:hover { background: #2ea043; }
QPushButton#warning { background: #9e6a03; color: #fff; border: none; }
QPushButton#danger { background: #da3633; color: #fff; border: none; }

QComboBox { background: #21262d; color: #c9d1d9; border: 1px solid #30363d; border-radius: 6px; padding: 6px 12px; }
QComboBox::drop-down { border: none; }
QComboBox QAbstractItemView { background: #21262d; color: #c9d1d9; border: 1px solid #30363d; selection-background-color: #1f6feb; }

QLineEdit { background: #21262d; color: #c9d1d9; border: 1px solid #30363d; border-radius: 6px; padding: 7px 12px; }
QLineEdit:focus { border-color: #1f6feb; }

QTextEdit { background: #161b22; color: #c9d1d9; border: 1px solid #30363d; border-radius: 6px; padding: 8px; }

QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { background: #161b22; width: 8px; border: none; }
QScrollBar::handle:vertical { background: #30363d; border-radius: 4px; min-height: 20px; }
QScrollBar::handle:vertical:hover { background: #484f58; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal { background: #161b22; height: 8px; border: none; }
QScrollBar::handle:horizontal { background: #30363d; border-radius: 4px; }

QSlider::groove:horizontal { background: #30363d; height: 6px; border-radius: 3px; }
QSlider::handle:horizontal { background: #1f6feb; width: 16px; height: 16px; margin: -5px 0; border-radius: 8px; }
QSlider::handle:horizontal:hover { background: #388bfd; }
QSlider::sub-page:horizontal { background: #1f6feb; border-radius: 3px; }

QLabel#title { color: #e6edf3; font-size: 20px; font-weight: bold; }
QLabel#subtitle { color: #8b949e; font-size: 12px; }
QLabel#section { color: #58a6ff; font-size: 14px; font-weight: bold; }
QLabel#metric_val { color: #3fb950; font-size: 22px; font-weight: bold; }
QLabel#metric_bad { color: #f85149; font-size: 22px; font-weight: bold; }
QLabel#metric_warn { color: #d29922; font-size: 22px; font-weight: bold; }

QProgressBar { background: #21262d; border: none; border-radius: 4px; height: 10px; }
QProgressBar::chunk { background: #1f6feb; border-radius: 4px; }
QProgressBar#good::chunk { background: #238636; }
QProgressBar#bad::chunk { background: #da3633; }

QTableWidget { background: #161b22; color: #c9d1d9; border: 1px solid #30363d; gridline-color: #30363d; border-radius: 6px; }
QTableWidget::item:selected { background: #1f6feb33; }
QHeaderView::section { background: #21262d; color: #8b949e; border: none; border-bottom: 1px solid #30363d; padding: 6px; }

QStatusBar { background: #161b22; color: #8b949e; border-top: 1px solid #30363d; }
QMenuBar { background: #161b22; color: #e6edf3; border-bottom: 1px solid #30363d; }
QMenuBar::item:selected { background: #21262d; }
QMenu { background: #21262d; color: #c9d1d9; border: 1px solid #30363d; }
QMenu::item:selected { background: #1f6feb; color: white; }

QSplitter::handle { background: #30363d; }
QSplitter::handle:horizontal { width: 3px; }
QToolTip { background: #21262d; color: #c9d1d9; border: 1px solid #30363d; padding: 4px 8px; border-radius: 4px; }
"""
