"""
Styles - Dark theme for ML Interview Prep App
"""

DARK_STYLE = """
QMainWindow, QDialog {
    background-color: #0d1117;
    color: #e6edf3;
}

QWidget {
    background-color: #0d1117;
    color: #e6edf3;
    font-family: 'Segoe UI', 'SF Pro Display', sans-serif;
}

/* Sidebar */
#sidebar {
    background-color: #161b22;
    border-right: 1px solid #30363d;
    min-width: 220px;
    max-width: 220px;
}

#sidebar QPushButton {
    background-color: transparent;
    color: #8b949e;
    border: none;
    text-align: left;
    padding: 10px 16px;
    font-size: 13px;
    border-radius: 6px;
    margin: 1px 8px;
}

#sidebar QPushButton:hover {
    background-color: #21262d;
    color: #e6edf3;
}

#sidebar QPushButton:checked {
    background-color: #1f6feb;
    color: #ffffff;
    font-weight: bold;
}

/* Main content */
#content {
    background-color: #0d1117;
}

/* Cards */
QFrame#card {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 12px;
}

QFrame#card:hover {
    border-color: #1f6feb;
}

/* Section title buttons */
QPushButton#section_btn {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 14px 16px;
    text-align: left;
    font-size: 14px;
    color: #e6edf3;
}

QPushButton#section_btn:hover {
    border-color: #58a6ff;
    background-color: #1c2128;
}

/* Topic button */
QPushButton#topic_btn {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 10px 14px;
    text-align: left;
    font-size: 13px;
    color: #c9d1d9;
}

QPushButton#topic_btn:hover {
    background-color: #30363d;
    color: #e6edf3;
}

QPushButton#topic_btn:checked {
    background-color: #0d2340;
    border-color: #1f6feb;
    color: #58a6ff;
}

/* Primary button */
QPushButton#primary {
    background-color: #1f6feb;
    color: #ffffff;
    border: none;
    border-radius: 6px;
    padding: 8px 20px;
    font-size: 13px;
    font-weight: bold;
}

QPushButton#primary:hover {
    background-color: #388bfd;
}

QPushButton#primary:pressed {
    background-color: #1158c7;
}

/* Secondary button */
QPushButton#secondary {
    background-color: #21262d;
    color: #c9d1d9;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 8px 20px;
    font-size: 13px;
}

QPushButton#secondary:hover {
    background-color: #30363d;
    color: #e6edf3;
}

/* Success button */
QPushButton#success {
    background-color: #238636;
    color: #ffffff;
    border: none;
    border-radius: 6px;
    padding: 8px 20px;
    font-size: 13px;
    font-weight: bold;
}

QPushButton#success:hover {
    background-color: #2ea043;
}

/* Danger button */
QPushButton#danger {
    background-color: #da3633;
    color: #ffffff;
    border: none;
    border-radius: 6px;
    padding: 8px 20px;
    font-size: 13px;
    font-weight: bold;
}

QPushButton#danger:hover {
    background-color: #f85149;
}

/* Text display */
QTextEdit {
    background-color: #161b22;
    color: #c9d1d9;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 10px;
    font-size: 13px;
    selection-background-color: #1f6feb;
}

QTextEdit#theory_box {
    background-color: #0d2340;
    border: 1px solid #1f6feb40;
    font-size: 13px;
    line-height: 1.6;
}

QTextEdit#answer_box {
    background-color: #0f2d1a;
    border: 1px solid #23863640;
    color: #3fb950;
    font-size: 13px;
}

/* Labels */
QLabel#title {
    color: #e6edf3;
    font-size: 22px;
    font-weight: bold;
}

QLabel#subtitle {
    color: #8b949e;
    font-size: 13px;
}

QLabel#section_title {
    color: #58a6ff;
    font-size: 16px;
    font-weight: bold;
}

QLabel#difficulty_easy {
    color: #3fb950;
    background-color: #0f2d1a;
    border: 1px solid #23863640;
    border-radius: 10px;
    padding: 2px 10px;
    font-size: 11px;
}

QLabel#difficulty_medium {
    color: #d29922;
    background-color: #2d1f00;
    border: 1px solid #9e6a0340;
    border-radius: 10px;
    padding: 2px 10px;
    font-size: 11px;
}

QLabel#difficulty_hard {
    color: #f85149;
    background-color: #2d0f0e;
    border: 1px solid #da363340;
    border-radius: 10px;
    padding: 2px 10px;
    font-size: 11px;
}

/* Progress bar */
QProgressBar {
    background-color: #21262d;
    border: none;
    border-radius: 4px;
    height: 8px;
    text-align: center;
    color: transparent;
}

QProgressBar::chunk {
    background-color: #1f6feb;
    border-radius: 4px;
}

QProgressBar#success_bar::chunk {
    background-color: #238636;
}

/* Scroll area */
QScrollArea {
    border: none;
    background-color: transparent;
}

QScrollBar:vertical {
    background-color: #161b22;
    width: 8px;
    border: none;
}

QScrollBar::handle:vertical {
    background-color: #30363d;
    border-radius: 4px;
    min-height: 20px;
}

QScrollBar::handle:vertical:hover {
    background-color: #484f58;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    border: none;
    background: none;
    height: 0px;
}

QScrollBar:horizontal {
    background-color: #161b22;
    height: 8px;
    border: none;
}

QScrollBar::handle:horizontal {
    background-color: #30363d;
    border-radius: 4px;
}

/* Tab widget */
QTabWidget::pane {
    border: 1px solid #30363d;
    border-radius: 6px;
    background-color: #161b22;
}

QTabBar::tab {
    background-color: #21262d;
    color: #8b949e;
    border: 1px solid #30363d;
    border-bottom: none;
    padding: 8px 16px;
    font-size: 13px;
    border-radius: 4px 4px 0 0;
    margin-right: 2px;
}

QTabBar::tab:selected {
    background-color: #161b22;
    color: #58a6ff;
    border-color: #1f6feb;
}

QTabBar::tab:hover {
    background-color: #30363d;
    color: #e6edf3;
}

/* Line edit */
QLineEdit {
    background-color: #21262d;
    color: #c9d1d9;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 8px 12px;
    font-size: 13px;
}

QLineEdit:focus {
    border-color: #1f6feb;
}

/* Combo box */
QComboBox {
    background-color: #21262d;
    color: #c9d1d9;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 6px 12px;
    font-size: 13px;
}

QComboBox::drop-down {
    border: none;
    padding-right: 8px;
}

QComboBox QAbstractItemView {
    background-color: #21262d;
    color: #c9d1d9;
    border: 1px solid #30363d;
    selection-background-color: #1f6feb;
}

/* Splitter */
QSplitter::handle {
    background-color: #30363d;
}

/* Tooltip */
QToolTip {
    background-color: #21262d;
    color: #c9d1d9;
    border: 1px solid #30363d;
    border-radius: 4px;
    padding: 4px 8px;
    font-size: 12px;
}

/* Status bar */
QStatusBar {
    background-color: #161b22;
    color: #8b949e;
    border-top: 1px solid #30363d;
    font-size: 12px;
}

/* Menu */
QMenuBar {
    background-color: #161b22;
    color: #e6edf3;
    border-bottom: 1px solid #30363d;
}

QMenuBar::item:selected {
    background-color: #21262d;
}

QMenu {
    background-color: #21262d;
    color: #c9d1d9;
    border: 1px solid #30363d;
}

QMenu::item:selected {
    background-color: #1f6feb;
    color: white;
}

/* CheckBox */
QCheckBox {
    color: #c9d1d9;
    font-size: 13px;
    spacing: 8px;
}

QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border: 1px solid #30363d;
    border-radius: 3px;
    background-color: #21262d;
}

QCheckBox::indicator:checked {
    background-color: #1f6feb;
    border-color: #1f6feb;
}

/* Splitter */
QSplitter::handle:vertical {
    height: 4px;
    background-color: #30363d;
}

QSplitter::handle:horizontal {
    width: 4px;
    background-color: #30363d;
}
"""


SECTION_COLORS = {
    "foundations": "#6C63FF",
    "regression": "#FF6B6B",
    "classification": "#4ECDC4",
    "trees_ensemble": "#45B7D1",
    "svm": "#F7B731",
    "deep_learning": "#A55EEA",
    "cnn": "#2BCBBA",
    "rnn": "#FC5C65",
    "transformers": "#FD9644",
    "unsupervised": "#26de81",
    "feature_engineering": "#0fb9b1",
    "evaluation": "#4b7bec",
    "bayesian": "#8854d0",
    "nlp": "#fd9644",
    "reinforcement": "#45aaf2",
    "mlops": "#20bf6b",
    "explainability": "#eb3b5a",
}

DIFFICULTY_COLORS = {
    "Temel": "#3fb950",
    "Orta": "#d29922",
    "İleri": "#f85149",
}
