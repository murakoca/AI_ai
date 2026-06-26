"""
Main Window - Primary application window with sidebar navigation
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QFrame, QScrollArea, QStackedWidget, QSplitter,
    QStatusBar, QMenuBar, QMenu, QAction, QSizePolicy, QApplication,
    QProgressBar
)
from PyQt5.QtCore import Qt, QSize, pyqtSignal
from PyQt5.QtGui import QFont, QIcon

from assets.styles import DARK_STYLE, SECTION_COLORS
from core.session_manager import SessionManager
from data.questions_db import SECTIONS, QUICK_QUESTIONS
from modules.topic_panel import TopicPanel
from modules.quiz_module import QuizWidget
from modules.quick_drill import QuickDrillWidget
from modules.stats_panel import StatsWidget
from modules.bookmarks_search import SearchAndBookmarksWidget
from modules.export_dialog import ExportDialog


class SidebarButton(QPushButton):
    def __init__(self, icon: str, text: str, parent=None):
        super().__init__(f"  {icon}  {text}", parent)
        self.setCheckable(True)
        self.setFixedHeight(38)


class SectionListPanel(QWidget):
    """Left panel showing all sections and their topics."""

    topic_selected = pyqtSignal(str, str)  # section_key, topic_id

    def __init__(self, sections: dict, session_mgr, parent=None):
        super().__init__(parent)
        self.sections = sections
        self.session_mgr = session_mgr
        self.expanded_sections = set()
        self.topic_buttons = {}
        self._build_ui()

    def _build_ui(self):
        self.setObjectName("sidebar")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 8)
        layout.setSpacing(0)

        # Logo / title
        logo_frame = QFrame()
        logo_frame.setStyleSheet("padding: 8px 16px 12px 16px;")
        logo_layout = QVBoxLayout(logo_frame)
        logo_layout.setContentsMargins(0, 0, 0, 0)
        logo_layout.setSpacing(2)

        logo_lbl = QLabel("🤖 ML Mülakat")
        logo_lbl.setStyleSheet("color: #e6edf3; font-size: 15px; font-weight: bold;")
        logo_layout.addWidget(logo_lbl)

        sub_lbl = QLabel("230+ Soru")
        sub_lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
        logo_layout.addWidget(sub_lbl)

        layout.addWidget(logo_frame)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("background-color: #30363d; margin: 0 8px;")
        sep.setFixedHeight(1)
        layout.addWidget(sep)

        # Scrollable topic list
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet("border: none; background: transparent;")

        container = QWidget()
        container.setStyleSheet("background: transparent;")
        self.list_layout = QVBoxLayout(container)
        self.list_layout.setContentsMargins(0, 4, 0, 4)
        self.list_layout.setSpacing(1)

        for sec_key, section in self.sections.items():
            self._add_section(sec_key, section)

        self.list_layout.addStretch()
        scroll.setWidget(container)
        layout.addWidget(scroll, 1)

        # Bottom progress
        bottom = QFrame()
        bottom.setStyleSheet("padding: 8px 12px; border-top: 1px solid #30363d;")
        bottom_layout = QVBoxLayout(bottom)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.setSpacing(4)

        total_topics = sum(len(s.get("topics", [])) for s in self.sections.values())
        completed = len(self.session_mgr.data.get("completed_topics", []))
        pct = int(completed / total_topics * 100) if total_topics else 0

        prog_lbl = QLabel(f"İlerleme: {completed}/{total_topics}")
        prog_lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
        bottom_layout.addWidget(prog_lbl)

        prog_bar = QProgressBar()
        prog_bar.setMaximum(100)
        prog_bar.setValue(pct)
        prog_bar.setFixedHeight(6)
        prog_bar.setTextVisible(False)
        prog_bar.setStyleSheet("""
            QProgressBar { background: #21262d; border: none; border-radius: 3px; }
            QProgressBar::chunk { background: #1f6feb; border-radius: 3px; }
        """)
        bottom_layout.addWidget(prog_bar)
        layout.addWidget(bottom)

    def _add_section(self, sec_key: str, section: dict):
        color = section.get("color", "#1f6feb")

        # Section header button
        sec_btn = QPushButton(f"  {section['icon']}  {section['title']}")
        sec_btn.setFixedHeight(34)
        sec_btn.setStyleSheet(f"""
            QPushButton {{
                background: transparent;
                color: #c9d1d9;
                border: none;
                text-align: left;
                padding: 0 12px;
                font-size: 12px;
                font-weight: 600;
                border-left: 2px solid transparent;
            }}
            QPushButton:hover {{
                background: #21262d;
                color: {color};
                border-left: 2px solid {color};
            }}
        """)
        sec_btn.clicked.connect(lambda checked, k=sec_key: self._toggle_section(k))
        self.list_layout.addWidget(sec_btn)

        # Topics container (hidden initially)
        topics_container = QWidget()
        topics_container.setStyleSheet("background: transparent;")
        topics_layout = QVBoxLayout(topics_container)
        topics_layout.setContentsMargins(0, 0, 0, 0)
        topics_layout.setSpacing(0)

        for topic in section.get("topics", []):
            topic_id = topic["id"]
            is_done = self.session_mgr.is_topic_completed(topic_id)
            checkmark = "✓ " if is_done else "  "

            t_btn = QPushButton(f"    {checkmark}{topic['title']}")
            t_btn.setFixedHeight(30)
            t_btn.setCheckable(True)
            t_btn.setStyleSheet(f"""
                QPushButton {{
                    background: transparent;
                    color: {'#3fb950' if is_done else '#8b949e'};
                    border: none;
                    text-align: left;
                    padding: 0 12px;
                    font-size: 11px;
                }}
                QPushButton:hover {{
                    background: #21262d;
                    color: {color};
                }}
                QPushButton:checked {{
                    background: #0d2340;
                    color: {color};
                    border-left: 2px solid {color};
                }}
            """)
            t_btn.clicked.connect(
                lambda checked, sk=sec_key, tid=topic_id: self.topic_selected.emit(sk, tid)
            )
            topics_layout.addWidget(t_btn)
            self.topic_buttons[topic_id] = t_btn

        topics_container.setVisible(False)
        self.list_layout.addWidget(topics_container)

        # Store reference
        sec_btn._topics_container = topics_container
        sec_btn._sec_key = sec_key

    def _toggle_section(self, sec_key: str):
        # Find and toggle
        for i in range(self.list_layout.count()):
            item = self.list_layout.itemAt(i)
            if item and item.widget():
                w = item.widget()
                if isinstance(w, QPushButton) and hasattr(w, '_sec_key') and w._sec_key == sec_key:
                    container = w._topics_container
                    container.setVisible(not container.isVisible())
                    break

    def update_topic_state(self, topic_id: str):
        """Refresh a topic button after completion status change."""
        if topic_id in self.topic_buttons:
            btn = self.topic_buttons[topic_id]
            is_done = self.session_mgr.is_topic_completed(topic_id)
            old_text = btn.text().strip()
            # Remove old checkmark
            clean = old_text.lstrip("✓ ").strip()
            checkmark = "✓ " if is_done else "  "
            btn.setText(f"    {checkmark}{clean}")

    def select_topic_btn(self, topic_id: str):
        """Visually select a topic button."""
        for tid, btn in self.topic_buttons.items():
            btn.setChecked(tid == topic_id)


class ContentArea(QStackedWidget):
    """Main content stack for different views."""

    def __init__(self, parent=None):
        super().__init__(parent)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.session_mgr = SessionManager()
        self.setWindowTitle("🤖 ML Mülakat Hazırlık — 230+ Soru")
        self.setMinimumSize(1200, 750)
        self.resize(1400, 860)

        self._build_menu()
        self._build_ui()
        self._build_status_bar()
        self.setStyleSheet(DARK_STYLE)

    def _build_menu(self):
        menubar = self.menuBar()

        # File menu
        file_menu = menubar.addMenu("Dosya")

        export_action = QAction("📤 Dışa Aktar...", self)
        export_action.setShortcut("Ctrl+E")
        export_action.triggered.connect(self._open_export)
        file_menu.addAction(export_action)

        file_menu.addSeparator()

        quit_action = QAction("Çıkış", self)
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        # View menu
        view_menu = menubar.addMenu("Görünüm")

        study_action = QAction("📖 Çalışma Modu", self)
        study_action.triggered.connect(lambda: self._switch_mode("study"))
        view_menu.addAction(study_action)

        quiz_action = QAction("🎯 Quiz Modu", self)
        quiz_action.triggered.connect(lambda: self._switch_mode("quiz"))
        view_menu.addAction(quiz_action)

        drill_action = QAction("⚡ Hızlı Drill", self)
        drill_action.triggered.connect(lambda: self._switch_mode("drill"))
        view_menu.addAction(drill_action)

        stats_action = QAction("📊 İstatistikler", self)
        stats_action.triggered.connect(lambda: self._switch_mode("stats"))
        view_menu.addAction(stats_action)

        # Help menu
        help_menu = menubar.addMenu("Yardım")
        about_action = QAction("Hakkında", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Left panel: nav sidebar + section tree
        left_panel = QWidget()
        left_panel.setFixedWidth(240)
        left_panel.setStyleSheet("background-color: #161b22; border-right: 1px solid #30363d;")
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)

        # Top navigation
        nav_frame = QFrame()
        nav_frame.setStyleSheet("background: #0d1117; border-bottom: 1px solid #30363d;")
        nav_layout = QVBoxLayout(nav_frame)
        nav_layout.setContentsMargins(8, 10, 8, 10)
        nav_layout.setSpacing(3)

        nav_title = QLabel("🤖 ML Mülakat Hazırlık")
        nav_title.setStyleSheet("color: #e6edf3; font-size: 13px; font-weight: bold; padding: 4px 8px;")
        nav_layout.addWidget(nav_title)

        self.nav_buttons = {}
        nav_items = [
            ("study", "📖", "Çalışma Modu"),
            ("quiz", "🎯", "Quiz"),
            ("drill", "⚡", "Hızlı Drill"),
            ("search", "🔍", "Ara & Yer İşaretleri"),
            ("stats", "📊", "İstatistikler"),
        ]

        for mode, icon, label in nav_items:
            btn = SidebarButton(icon, label)
            btn.setStyleSheet("""
                QPushButton {
                    background: transparent;
                    color: #8b949e;
                    border: none;
                    text-align: left;
                    padding: 6px 12px;
                    font-size: 13px;
                    border-radius: 5px;
                }
                QPushButton:hover {
                    background: #21262d;
                    color: #e6edf3;
                }
                QPushButton:checked {
                    background: #1f6feb;
                    color: #ffffff;
                    font-weight: bold;
                }
            """)
            btn.clicked.connect(lambda checked, m=mode: self._switch_mode(m))
            nav_layout.addWidget(btn)
            self.nav_buttons[mode] = btn

        left_layout.addWidget(nav_frame)

        # Section tree (only visible in study mode)
        self.section_panel = SectionListPanel(SECTIONS, self.session_mgr)
        self.section_panel.topic_selected.connect(self._on_topic_selected)
        left_layout.addWidget(self.section_panel, 1)

        main_layout.addWidget(left_panel)

        # Right: content area
        self.content_stack = QStackedWidget()
        main_layout.addWidget(self.content_stack, 1)

        # Build content pages
        self._build_study_page()
        self._build_quiz_page()
        self._build_drill_page()
        self._build_search_page()
        self._build_stats_page()

        # Default view
        self._switch_mode("study")

    def _build_study_page(self):
        """Study mode: welcome + topic panel."""
        self.study_stack = QStackedWidget()

        # Welcome panel
        welcome = QWidget()
        w_layout = QVBoxLayout(welcome)
        w_layout.setContentsMargins(40, 60, 40, 40)
        w_layout.setSpacing(20)
        w_layout.addStretch()

        emoji = QLabel("🤖")
        emoji.setStyleSheet("font-size: 60px;")
        emoji.setAlignment(Qt.AlignCenter)
        w_layout.addWidget(emoji)

        title = QLabel("ML Mülakat Hazırlık")
        title.setStyleSheet("color: #e6edf3; font-size: 28px; font-weight: bold;")
        title.setAlignment(Qt.AlignCenter)
        w_layout.addWidget(title)

        subtitle = QLabel("230+ soru | 17 bölüm | Quiz, Drill, İstatistik")
        subtitle.setStyleSheet("color: #8b949e; font-size: 15px;")
        subtitle.setAlignment(Qt.AlignCenter)
        w_layout.addWidget(subtitle)

        # Stats summary
        total_topics = sum(len(s.get("topics", [])) for s in SECTIONS.values())
        completed = len(self.session_mgr.data.get("completed_topics", []))
        total_q = self.session_mgr.stats.get("total_questions_seen", 0)

        stats_frame = QFrame()
        stats_frame.setObjectName("card")
        stats_frame.setMaximumWidth(500)
        stats_layout = QHBoxLayout(stats_frame)
        stats_layout.setContentsMargins(24, 16, 24, 16)

        for value, label, color in [
            (f"{completed}/{total_topics}", "Konu Tamamlandı", "#1f6feb"),
            (str(len(QUICK_QUESTIONS)), "Hızlı Soru", "#238636"),
            (str(total_q), "Görülen Soru", "#d29922"),
        ]:
            col = QVBoxLayout()
            val_lbl = QLabel(value)
            val_lbl.setStyleSheet(f"color: {color}; font-size: 22px; font-weight: bold;")
            val_lbl.setAlignment(Qt.AlignCenter)
            col.addWidget(val_lbl)

            lbl = QLabel(label)
            lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
            lbl.setAlignment(Qt.AlignCenter)
            col.addWidget(lbl)

            stats_layout.addLayout(col)
            if label != "Görülen Soru":
                sep = QFrame()
                sep.setFrameShape(QFrame.VLine)
                sep.setStyleSheet("color: #30363d;")
                stats_layout.addWidget(sep)

        # Center frame
        center_container = QHBoxLayout()
        center_container.addStretch()
        center_container.addWidget(stats_frame)
        center_container.addStretch()
        w_layout.addLayout(center_container)

        hint = QLabel("← Sol menüden bir konu seçin veya Quiz/Drill modlarını deneyin")
        hint.setStyleSheet("color: #8b949e; font-size: 13px;")
        hint.setAlignment(Qt.AlignCenter)
        w_layout.addWidget(hint)

        # Quick start buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch()

        quiz_start = QPushButton("🎯 Quiz Başlat")
        quiz_start.setObjectName("primary")
        quiz_start.setFixedHeight(40)
        quiz_start.clicked.connect(lambda: self._switch_mode("quiz"))
        btn_row.addWidget(quiz_start)

        drill_start = QPushButton("⚡ Hızlı Drill")
        drill_start.setObjectName("secondary")
        drill_start.setFixedHeight(40)
        drill_start.clicked.connect(lambda: self._switch_mode("drill"))
        btn_row.addWidget(drill_start)

        btn_row.addStretch()
        w_layout.addLayout(btn_row)

        w_layout.addStretch()
        self.study_stack.addWidget(welcome)  # index 0
        self.content_stack.addWidget(self.study_stack)

    def _build_quiz_page(self):
        self.quiz_widget = QuizWidget(SECTIONS, QUICK_QUESTIONS, self.session_mgr)
        self.content_stack.addWidget(self.quiz_widget)

    def _build_drill_page(self):
        self.drill_widget = QuickDrillWidget(QUICK_QUESTIONS, self.session_mgr)
        self.content_stack.addWidget(self.drill_widget)

    def _build_search_page(self):
        self.search_widget = SearchAndBookmarksWidget(SECTIONS, QUICK_QUESTIONS, self.session_mgr)
        self.content_stack.addWidget(self.search_widget)

    def _build_stats_page(self):
        self.stats_widget = StatsWidget(SECTIONS, self.session_mgr)
        self.content_stack.addWidget(self.stats_widget)

    def _switch_mode(self, mode: str):
        mode_to_idx = {
            "study": 0,
            "quiz": 1,
            "drill": 2,
            "search": 3,
            "stats": 4,
        }

        # Update nav buttons
        for m, btn in self.nav_buttons.items():
            btn.setChecked(m == mode)

        # Show/hide section panel
        self.section_panel.setVisible(mode == "study")

        # Switch content
        idx = mode_to_idx.get(mode, 0)
        self.content_stack.setCurrentIndex(idx)

        self._update_status(mode)

    def _on_topic_selected(self, sec_key: str, topic_id: str):
        """Load and display a specific topic."""
        section = SECTIONS.get(sec_key)
        if not section:
            return

        topic = next((t for t in section.get("topics", []) if t["id"] == topic_id), None)
        if not topic:
            return

        # Update sidebar selection
        self.section_panel.select_topic_btn(topic_id)

        # Remove old topic panels (index > 0)
        while self.study_stack.count() > 1:
            w = self.study_stack.widget(1)
            self.study_stack.removeWidget(w)
            w.deleteLater()

        # Create and show topic panel
        panel = TopicPanel(topic, self.session_mgr)
        panel.mark_completed.connect(self._on_topic_completed)
        self.study_stack.addWidget(panel)
        self.study_stack.setCurrentIndex(1)

        color = section.get("color", "#1f6feb")
        self.statusBar().showMessage(
            f"  {section['icon']} {section['title']} → {topic['title']}  |  Zorluk: {topic['difficulty']}"
        )

    def _on_topic_completed(self, topic_id: str):
        self.section_panel.update_topic_state(topic_id)
        self._update_status("study")

    def _build_status_bar(self):
        sb = self.statusBar()
        sb.showMessage("  Hazır — Sol menüden konu seçin veya Quiz başlatın.")

    def _update_status(self, mode: str):
        total_topics = sum(len(s.get("topics", [])) for s in SECTIONS.values())
        completed = len(self.session_mgr.data.get("completed_topics", []))
        acc = self.session_mgr.get_accuracy()
        self.statusBar().showMessage(
            f"  Mod: {mode.upper()}  |  Tamamlanan: {completed}/{total_topics}  |  "
            f"Genel Doğruluk: %{acc:.0f}  |  Yer İşaretleri: {len(self.session_mgr.data.get('bookmarks', []))}"
        )

    def _open_export(self):
        dlg = ExportDialog(SECTIONS, self.session_mgr, self)
        dlg.exec_()

    def _show_about(self):
        from PyQt5.QtWidgets import QMessageBox
        QMessageBox.information(
            self,
            "Hakkında",
            "🤖 ML Mülakat Hazırlık\n\n"
            "230+ ML/AI mülakat sorusu\n"
            "17 bölüm | Quiz | Drill | İstatistik\n\n"
            "Machine Learning Engineer, Data Scientist,\n"
            "AI Engineer ve MLOps Engineer pozisyonları için.\n\n"
            "Kayıt: ~/.ml_interview_prep/",
        )

    def closeEvent(self, event):
        self.session_mgr.save()
        super().closeEvent(event)
