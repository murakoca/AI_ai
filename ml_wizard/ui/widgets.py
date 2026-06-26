"""
Reusable UI widgets for ML Wizard.
"""
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSlider, QSpinBox,
    QDoubleSpinBox, QGroupBox, QTextEdit, QFrame, QPushButton,
    QSizePolicy, QScrollArea, QComboBox, QLineEdit, QToolTip
)
from PyQt6.QtCore import Qt, pyqtSignal, QTimer
from PyQt6.QtGui import QFont, QTextCursor, QColor, QPalette, QSyntaxHighlighter, QTextCharFormat

# ── Color palette ─────────────────────────────────────────────────────────────
COLORS = {
    "bg":        "#0f1117",
    "surface":   "#1a1d27",
    "surface2":  "#252836",
    "border":    "#2e3250",
    "accent":    "#6c63ff",
    "accent2":   "#ff6584",
    "green":     "#43e97b",
    "yellow":    "#ffd700",
    "text":      "#e8eaf6",
    "text_muted":"#8892b0",
    "red":       "#ff4757",
}

STYLESHEET = f"""
QWidget {{
    background-color: {COLORS['bg']};
    color: {COLORS['text']};
    font-family: 'Segoe UI', 'SF Pro Display', sans-serif;
    font-size: 13px;
}}
QGroupBox {{
    border: 1px solid {COLORS['border']};
    border-radius: 8px;
    margin-top: 16px;
    padding-top: 8px;
    font-weight: bold;
    color: {COLORS['accent']};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}}
QPushButton {{
    background-color: {COLORS['surface2']};
    border: 1px solid {COLORS['border']};
    border-radius: 6px;
    padding: 8px 16px;
    color: {COLORS['text']};
    font-weight: 500;
}}
QPushButton:hover {{
    background-color: {COLORS['accent']};
    border-color: {COLORS['accent']};
    color: white;
}}
QPushButton:pressed {{
    background-color: #5550cc;
}}
QPushButton:disabled {{
    background-color: {COLORS['surface']};
    color: {COLORS['text_muted']};
    border-color: {COLORS['border']};
}}
QPushButton#primary {{
    background-color: {COLORS['accent']};
    border-color: {COLORS['accent']};
    color: white;
    font-weight: bold;
    padding: 10px 24px;
}}
QPushButton#primary:hover {{
    background-color: #7c73ff;
}}
QPushButton#danger {{
    background-color: {COLORS['red']};
    border-color: {COLORS['red']};
    color: white;
}}
QPushButton#success {{
    background-color: {COLORS['green']};
    border-color: {COLORS['green']};
    color: #0f1117;
    font-weight: bold;
}}
QTextEdit, QPlainTextEdit {{
    background-color: {COLORS['surface']};
    border: 1px solid {COLORS['border']};
    border-radius: 6px;
    padding: 8px;
    color: {COLORS['text']};
    font-family: 'JetBrains Mono', 'Consolas', 'Courier New', monospace;
    font-size: 12px;
}}
QLineEdit {{
    background-color: {COLORS['surface2']};
    border: 1px solid {COLORS['border']};
    border-radius: 6px;
    padding: 6px 10px;
    color: {COLORS['text']};
}}
QLineEdit:focus {{
    border-color: {COLORS['accent']};
}}
QComboBox {{
    background-color: {COLORS['surface2']};
    border: 1px solid {COLORS['border']};
    border-radius: 6px;
    padding: 6px 10px;
    color: {COLORS['text']};
    min-width: 120px;
}}
QComboBox::drop-down {{
    border: none;
    width: 24px;
}}
QComboBox QAbstractItemView {{
    background-color: {COLORS['surface2']};
    border: 1px solid {COLORS['border']};
    selection-background-color: {COLORS['accent']};
    color: {COLORS['text']};
}}
QSlider::groove:horizontal {{
    height: 6px;
    background: {COLORS['surface2']};
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    background: {COLORS['accent']};
    border: 2px solid {COLORS['accent']};
    width: 16px;
    height: 16px;
    border-radius: 8px;
    margin: -5px 0;
}}
QSlider::sub-page:horizontal {{
    background: {COLORS['accent']};
    border-radius: 3px;
}}
QScrollBar:vertical {{
    background: {COLORS['surface']};
    width: 8px;
    border-radius: 4px;
}}
QScrollBar::handle:vertical {{
    background: {COLORS['border']};
    border-radius: 4px;
    min-height: 20px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}
QLabel#title {{
    font-size: 22px;
    font-weight: bold;
    color: {COLORS['accent']};
}}
QLabel#subtitle {{
    font-size: 14px;
    color: {COLORS['text_muted']};
}}
QLabel#metric_value {{
    font-size: 20px;
    font-weight: bold;
    color: {COLORS['green']};
}}
QLabel#metric_label {{
    font-size: 11px;
    color: {COLORS['text_muted']};
}}
QFrame#separator {{
    background-color: {COLORS['border']};
    max-height: 1px;
}}
QTabWidget::pane {{
    border: 1px solid {COLORS['border']};
    border-radius: 6px;
    background: {COLORS['surface']};
}}
QTabBar::tab {{
    background: {COLORS['surface2']};
    border: 1px solid {COLORS['border']};
    padding: 8px 16px;
    margin-right: 2px;
    border-radius: 6px 6px 0 0;
}}
QTabBar::tab:selected {{
    background: {COLORS['accent']};
    color: white;
}}
QProgressBar {{
    border: 1px solid {COLORS['border']};
    border-radius: 6px;
    text-align: center;
    background: {COLORS['surface2']};
    color: {COLORS['text']};
    height: 20px;
}}
QProgressBar::chunk {{
    background-color: {COLORS['accent']};
    border-radius: 5px;
}}
QCheckBox {{
    spacing: 8px;
    color: {COLORS['text']};
}}
QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 2px solid {COLORS['border']};
    background: {COLORS['surface2']};
}}
QCheckBox::indicator:checked {{
    background: {COLORS['accent']};
    border-color: {COLORS['accent']};
}}
QSpinBox, QDoubleSpinBox {{
    background-color: {COLORS['surface2']};
    border: 1px solid {COLORS['border']};
    border-radius: 6px;
    padding: 4px 8px;
    color: {COLORS['text']};
}}
"""


class PythonHighlighter(QSyntaxHighlighter):
    """Simple Python syntax highlighter."""
    def __init__(self, parent):
        super().__init__(parent)
        self.rules = []
        kw_fmt = QTextCharFormat()
        kw_fmt.setForeground(QColor("#c792ea"))
        kw_fmt.setFontWeight(QFont.Weight.Bold)
        keywords = ["def", "class", "import", "from", "return", "if", "else", "elif",
                    "for", "while", "in", "not", "and", "or", "True", "False", "None",
                    "with", "as", "try", "except", "finally", "raise", "yield", "lambda"]
        import re
        for kw in keywords:
            self.rules.append((re.compile(r'\b' + kw + r'\b'), kw_fmt))

        str_fmt = QTextCharFormat()
        str_fmt.setForeground(QColor("#c3e88d"))
        self.rules.append((re.compile(r'\".*?\"|\'.*?\''), str_fmt))

        comment_fmt = QTextCharFormat()
        comment_fmt.setForeground(QColor("#546e7a"))
        comment_fmt.setFontItalic(True)
        self.rules.append((re.compile(r'#.*'), comment_fmt))

        num_fmt = QTextCharFormat()
        num_fmt.setForeground(QColor("#f78c6c"))
        self.rules.append((re.compile(r'\b\d+\.?\d*\b'), num_fmt))

        func_fmt = QTextCharFormat()
        func_fmt.setForeground(QColor("#82aaff"))
        self.rules.append((re.compile(r'\b[A-Za-z_]\w*(?=\s*\()'), func_fmt))

    def highlightBlock(self, text):
        for pattern, fmt in self.rules:
            for m in pattern.finditer(text):
                self.setFormat(m.start(), m.end() - m.start(), fmt)


class CodeEditor(QTextEdit):
    """Syntax-highlighted Python code editor."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.highlighter = PythonHighlighter(self.document())
        self.setFont(QFont("Consolas", 11))
        self.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)

    def set_code(self, code: str):
        self.setPlainText(code)
        cursor = self.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.Start)
        self.setTextCursor(cursor)

    def get_code(self) -> str:
        return self.toPlainText()


class MarkdownViewer(QTextEdit):
    """Read-only text display for markdown-like content."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setFont(QFont("Segoe UI", 13))

    def set_markdown(self, text: str):
        """Render simple markdown as HTML."""
        html = _md_to_html(text)
        self.setHtml(html)


def _md_to_html(text: str) -> str:
    import re
    html = text
    html = re.sub(r'^### (.+)$', r'<h3 style="color:#6c63ff">\1</h3>', html, flags=re.MULTILINE)
    html = re.sub(r'^## (.+)$', r'<h2 style="color:#6c63ff">\1</h2>', html, flags=re.MULTILINE)
    html = re.sub(r'^# (.+)$', r'<h1 style="color:#6c63ff">\1</h1>', html, flags=re.MULTILINE)
    html = re.sub(r'\*\*(.+?)\*\*', r'<b style="color:#e8eaf6">\1</b>', html)
    html = re.sub(r'`(.+?)`', r'<code style="background:#252836;padding:2px 4px;border-radius:3px;color:#c3e88d">\1</code>', html)
    html = re.sub(r'^- (.+)$', r'<li>\1</li>', html, flags=re.MULTILINE)
    html = re.sub(r'\n', '<br>', html)
    return f'<div style="color:#e8eaf6;background:#1a1d27;padding:16px;font-family:Segoe UI,sans-serif;font-size:13px">{html}</div>'


class LabeledSlider(QWidget):
    """A slider with label, value display, and optional tooltip explaining the effect."""
    valueChanged = pyqtSignal(float)

    def __init__(self, label: str, min_val: float, max_val: float, default: float,
                 step: float = 0.01, tooltip: str = "", integer: bool = False, parent=None):
        super().__init__(parent)
        self.min_val = min_val
        self.max_val = max_val
        self.step = step
        self.integer = integer
        self._scale = 1 if integer else int(1 / step)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setSpacing(4)

        # Header row
        hdr = QHBoxLayout()
        self.lbl = QLabel(label)
        self.lbl.setStyleSheet(f"color: {COLORS['text']}; font-weight: 500;")
        self.val_lbl = QLabel(self._fmt(default))
        self.val_lbl.setStyleSheet(f"color: {COLORS['accent']}; font-weight: bold; min-width: 60px;")
        self.val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
        hdr.addWidget(self.lbl)
        hdr.addStretch()
        hdr.addWidget(self.val_lbl)
        layout.addLayout(hdr)

        # Slider
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setMinimum(int(min_val * self._scale))
        self.slider.setMaximum(int(max_val * self._scale))
        self.slider.setValue(int(default * self._scale))
        self.slider.valueChanged.connect(self._on_change)
        layout.addWidget(self.slider)

        # Tooltip effect label
        if tooltip:
            self.tip_lbl = QLabel(tooltip)
            self.tip_lbl.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 11px; font-style: italic;")
            self.tip_lbl.setWordWrap(True)
            layout.addWidget(self.tip_lbl)
        else:
            self.tip_lbl = None

        # Range labels
        range_row = QHBoxLayout()
        mn = QLabel(self._fmt(min_val))
        mn.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 10px;")
        mx = QLabel(self._fmt(max_val))
        mx.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 10px;")
        range_row.addWidget(mn)
        range_row.addStretch()
        range_row.addWidget(mx)
        layout.addLayout(range_row)

    def _fmt(self, v):
        return str(int(v)) if self.integer else f"{v:.4g}"

    def _on_change(self, int_val):
        v = int_val / self._scale
        self.val_lbl.setText(self._fmt(v))
        self.valueChanged.emit(v)

    def value(self) -> float:
        return self.slider.value() / self._scale

    def set_value(self, v: float):
        self.slider.setValue(int(v * self._scale))

    def update_tooltip(self, text: str):
        if self.tip_lbl:
            self.tip_lbl.setText(text)


class MetricCard(QFrame):
    """A metric display card."""
    def __init__(self, label: str, value: str = "—", color: str = None, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.Box)
        self.setStyleSheet(f"""
            QFrame {{
                background: {COLORS['surface2']};
                border: 1px solid {COLORS['border']};
                border-radius: 8px;
                padding: 8px;
            }}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(2)
        self.val_label = QLabel(value)
        c = color or COLORS['green']
        self.val_label.setStyleSheet(f"font-size: 22px; font-weight: bold; color: {c}; border: none;")
        self.val_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.name_label = QLabel(label)
        self.name_label.setStyleSheet(f"font-size: 11px; color: {COLORS['text_muted']}; border: none;")
        self.name_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.val_label)
        layout.addWidget(self.name_label)

    def set_value(self, v):
        self.val_label.setText(str(v))


class InfoBanner(QFrame):
    """A colored info/warning/error banner."""
    def __init__(self, text: str, kind: str = "info", parent=None):
        super().__init__(parent)
        color_map = {
            "info": (COLORS['accent'], "#1a1f3a"),
            "warning": (COLORS['yellow'], "#2a2500"),
            "error": (COLORS['red'], "#2a0a0a"),
            "success": (COLORS['green'], "#0a2a1a"),
        }
        border_c, bg_c = color_map.get(kind, color_map["info"])
        self.setStyleSheet(f"""
            QFrame {{
                background: {bg_c};
                border-left: 3px solid {border_c};
                border-radius: 4px;
                padding: 4px;
            }}
        """)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        icons = {"info": "ℹ️", "warning": "⚠️", "error": "❌", "success": "✅"}
        lbl = QLabel(f"{icons.get(kind, '')} {text}")
        lbl.setWordWrap(True)
        lbl.setStyleSheet(f"color: {COLORS['text']}; border: none; background: transparent;")
        layout.addWidget(lbl)

    def set_text(self, text: str):
        self.findChild(QLabel).setText(text)


class SectionHeader(QWidget):
    """A styled section header with optional subtitle."""
    def __init__(self, title: str, subtitle: str = "", parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 8)
        layout.setSpacing(2)
        t = QLabel(title)
        t.setObjectName("title")
        t.setStyleSheet(f"font-size: 20px; font-weight: bold; color: {COLORS['accent']};")
        layout.addWidget(t)
        if subtitle:
            s = QLabel(subtitle)
            s.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 13px;")
            layout.addWidget(s)
        sep = QFrame()
        sep.setObjectName("separator")
        sep.setStyleSheet(f"background: {COLORS['border']}; max-height: 1px;")
        sep.setFrameShape(QFrame.Shape.HLine)
        layout.addWidget(sep)


class OptionCard(QPushButton):
    """Clickable card for selection UIs."""
    def __init__(self, title: str, description: str = "", icon: str = "", parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self._selected = False
        self._title = title
        self._desc = description
        self.setMinimumHeight(70)
        self.setStyleSheet(self._get_style(False))
        txt = f"<b>{icon} {title}</b>"
        if description:
            txt += f"<br><span style='font-size:11px;color:{COLORS['text_muted']}'>{description}</span>"
        self.setText("")
        self._lbl = QLabel(txt)
        self._lbl.setWordWrap(True)
        self._lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.addWidget(self._lbl)
        self.toggled.connect(self._on_toggle)

    def _on_toggle(self, checked):
        self.setStyleSheet(self._get_style(checked))

    def _get_style(self, selected: bool) -> str:
        if selected:
            return f"""
                QPushButton {{
                    background: linear-gradient(135deg, {COLORS['accent']}33, {COLORS['surface2']});
                    border: 2px solid {COLORS['accent']};
                    border-radius: 8px;
                    color: {COLORS['text']};
                    text-align: left;
                }}
            """
        return f"""
            QPushButton {{
                background: {COLORS['surface2']};
                border: 1px solid {COLORS['border']};
                border-radius: 8px;
                color: {COLORS['text']};
                text-align: left;
            }}
            QPushButton:hover {{
                border-color: {COLORS['accent']};
                background: {COLORS['surface']};
            }}
        """
