"""
Topic Panel - Detailed view for each ML topic with theory and Q&A
"""
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTextEdit, QScrollArea, QFrame, QSizePolicy, QSplitter
)
from PyQt5.QtCore import Qt, pyqtSignal, QPropertyAnimation, QEasingCurve
from PyQt5.QtGui import QFont, QColor


class QuestionCard(QFrame):
    """Individual question/answer card with reveal functionality."""

    def __init__(self, number: int, question_data: dict, session_mgr, parent=None):
        super().__init__(parent)
        self.q_data = question_data
        self.session_mgr = session_mgr
        self.q_id = f"{number}_{question_data['q'][:20]}"
        self.revealed = False
        self.setObjectName("card")
        self.setFrameStyle(QFrame.StyledPanel)
        self._build_ui(number)

    def _build_ui(self, number: int):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        # Header row
        header = QHBoxLayout()

        num_label = QLabel(f"S{number}")
        num_label.setStyleSheet("""
            background-color: #1f6feb;
            color: white;
            border-radius: 10px;
            padding: 2px 8px;
            font-size: 11px;
            font-weight: bold;
        """)
        num_label.setFixedWidth(32)
        num_label.setAlignment(Qt.AlignCenter)
        header.addWidget(num_label)

        # Question type badge
        q_type = self.q_data.get("type", "conceptual")
        type_colors = {
            "conceptual": "#6C63FF",
            "mathematical": "#FF6B6B",
            "practical": "#4ECDC4",
            "applied": "#45B7D1",
            "comparative": "#F7B731",
            "advanced": "#A55EEA",
            "diagnostic": "#2BCBBA",
            "technique": "#FC5C65",
            "hyperparameter": "#FD9644",
            "architectural": "#26de81",
            "statistical": "#4b7bec",
            "algorithmic": "#0fb9b1",
            "metric": "#8854d0",
            "tooling": "#20bf6b",
            "pitfall": "#eb3b5a",
            "problem-solving": "#45aaf2",
            "optimization": "#fd9644",
            "fundamental": "#3fb950",
            "connection": "#d29922",
            "theoretical": "#f85149",
            "interpretation": "#58a6ff",
        }
        type_color = type_colors.get(q_type, "#8b949e")
        type_badge = QLabel(q_type.title())
        type_badge.setStyleSheet(f"""
            background-color: {type_color}22;
            color: {type_color};
            border: 1px solid {type_color}44;
            border-radius: 8px;
            padding: 1px 8px;
            font-size: 10px;
        """)
        header.addWidget(type_badge)
        header.addStretch()

        # Bookmark button
        self.bookmark_btn = QPushButton("🔖")
        self.bookmark_btn.setFixedSize(28, 28)
        self.bookmark_btn.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                border: none;
                font-size: 14px;
                color: #8b949e;
            }
            QPushButton:hover { color: #e6edf3; }
        """)
        self.bookmark_btn.clicked.connect(self._toggle_bookmark)
        header.addWidget(self.bookmark_btn)
        layout.addLayout(header)

        # Question text
        self.q_label = QLabel(self.q_data["q"])
        self.q_label.setWordWrap(True)
        self.q_label.setStyleSheet("""
            color: #e6edf3;
            font-size: 14px;
            font-weight: 500;
            line-height: 1.5;
            padding: 4px 0;
        """)
        layout.addWidget(self.q_label)

        # Answer area (hidden initially)
        self.answer_container = QFrame()
        self.answer_container.setStyleSheet("""
            background-color: #0f2d1a;
            border: 1px solid #23863640;
            border-radius: 6px;
            padding: 2px;
        """)
        ans_layout = QVBoxLayout(self.answer_container)
        ans_layout.setContentsMargins(10, 8, 10, 8)

        ans_header = QLabel("💡 Cevap:")
        ans_header.setStyleSheet("color: #3fb950; font-weight: bold; font-size: 11px;")
        ans_layout.addWidget(ans_header)

        self.answer_label = QLabel(self.q_data["a"])
        self.answer_label.setWordWrap(True)
        self.answer_label.setStyleSheet("""
            color: #3fb950;
            font-size: 13px;
            line-height: 1.6;
        """)
        ans_layout.addWidget(self.answer_label)
        self.answer_container.setVisible(False)
        layout.addWidget(self.answer_container)

        # Reveal button
        btn_row = QHBoxLayout()
        self.reveal_btn = QPushButton("👁 Cevabı Göster")
        self.reveal_btn.setObjectName("secondary")
        self.reveal_btn.setFixedHeight(32)
        self.reveal_btn.clicked.connect(self._toggle_reveal)
        btn_row.addWidget(self.reveal_btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)

    def _toggle_reveal(self):
        self.revealed = not self.revealed
        self.answer_container.setVisible(self.revealed)
        if self.revealed:
            self.reveal_btn.setText("🙈 Cevabı Gizle")
            self.reveal_btn.setObjectName("success")
        else:
            self.reveal_btn.setText("👁 Cevabı Göster")
            self.reveal_btn.setObjectName("secondary")
        self.reveal_btn.setStyle(self.reveal_btn.style())

    def _toggle_bookmark(self):
        self.session_mgr.toggle_bookmark(self.q_id)
        if self.session_mgr.is_bookmarked(self.q_id):
            self.bookmark_btn.setText("⭐")
        else:
            self.bookmark_btn.setText("🔖")


class TopicPanel(QWidget):
    """Full topic panel with theory + questions."""

    mark_completed = pyqtSignal(str)  # topic_id

    def __init__(self, topic_data: dict, session_mgr, parent=None):
        super().__init__(parent)
        self.topic = topic_data
        self.session_mgr = session_mgr
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        content_widget = QWidget()
        content_layout = QVBoxLayout(content_widget)
        content_layout.setContentsMargins(20, 20, 20, 20)
        content_layout.setSpacing(16)

        # Topic header
        header_frame = QFrame()
        header_frame.setObjectName("card")
        header_layout = QVBoxLayout(header_frame)
        header_layout.setContentsMargins(16, 14, 16, 14)

        title_row = QHBoxLayout()
        topic_id = QLabel(f"[{self.topic['id']}]")
        topic_id.setStyleSheet("color: #1f6feb; font-size: 13px; font-weight: bold;")
        title_row.addWidget(topic_id)

        title_lbl = QLabel(self.topic["title"])
        title_lbl.setStyleSheet("color: #e6edf3; font-size: 18px; font-weight: bold;")
        title_row.addWidget(title_lbl)
        title_row.addStretch()

        # Difficulty badge
        diff = self.topic["difficulty"]
        diff_colors = {"Temel": "#3fb950", "Orta": "#d29922", "İleri": "#f85149"}
        diff_bg = {"Temel": "#0f2d1a", "Orta": "#2d1f00", "İleri": "#2d0f0e"}
        diff_color = diff_colors.get(diff, "#8b949e")
        diff_label = QLabel(diff)
        diff_label.setStyleSheet(f"""
            background-color: {diff_bg.get(diff, '#21262d')};
            color: {diff_color};
            border: 1px solid {diff_color}40;
            border-radius: 10px;
            padding: 3px 12px;
            font-size: 12px;
            font-weight: bold;
        """)
        title_row.addWidget(diff_label)
        header_layout.addLayout(title_row)

        # Tags
        tags_row = QHBoxLayout()
        for tag in self.topic.get("tags", []):
            tag_label = QLabel(f"#{tag}")
            tag_label.setStyleSheet("""
                color: #58a6ff;
                background-color: #0d2340;
                border-radius: 8px;
                padding: 2px 8px;
                font-size: 11px;
            """)
            tags_row.addWidget(tag_label)
        tags_row.addStretch()
        header_layout.addLayout(tags_row)

        # Completed checkbox
        btn_row = QHBoxLayout()
        self.completed_btn = QPushButton()
        is_done = self.session_mgr.is_topic_completed(self.topic["id"])
        self._update_completed_btn(is_done)
        self.completed_btn.clicked.connect(self._toggle_completed)
        btn_row.addStretch()
        btn_row.addWidget(self.completed_btn)
        header_layout.addLayout(btn_row)

        content_layout.addWidget(header_frame)

        # Theory section
        theory_section = QFrame()
        theory_section.setObjectName("card")
        theory_layout = QVBoxLayout(theory_section)
        theory_layout.setContentsMargins(16, 14, 16, 14)
        theory_layout.setSpacing(8)

        theory_title = QLabel("📚 Teori & Konsept")
        theory_title.setStyleSheet("""
            color: #58a6ff;
            font-size: 15px;
            font-weight: bold;
        """)
        theory_layout.addWidget(theory_title)

        theory_text = QTextEdit()
        theory_text.setObjectName("theory_box")
        theory_text.setReadOnly(True)
        theory_text.setPlainText(self.topic.get("theory", ""))
        theory_text.setMinimumHeight(160)
        theory_text.setMaximumHeight(300)
        theory_layout.addWidget(theory_text)
        content_layout.addWidget(theory_section)

        # Notes section
        notes_section = QFrame()
        notes_section.setObjectName("card")
        notes_layout = QVBoxLayout(notes_section)
        notes_layout.setContentsMargins(16, 14, 16, 14)
        notes_layout.setSpacing(8)

        notes_header = QHBoxLayout()
        notes_title = QLabel("📝 Kişisel Notlarım")
        notes_title.setStyleSheet("color: #d29922; font-size: 14px; font-weight: bold;")
        notes_header.addWidget(notes_title)
        notes_header.addStretch()
        save_note_btn = QPushButton("💾 Kaydet")
        save_note_btn.setObjectName("secondary")
        save_note_btn.setFixedHeight(28)
        save_note_btn.clicked.connect(self._save_note)
        notes_header.addWidget(save_note_btn)
        notes_layout.addLayout(notes_header)

        self.notes_edit = QTextEdit()
        self.notes_edit.setPlaceholderText("Bu konu hakkında notlarınızı buraya yazın...")
        self.notes_edit.setMinimumHeight(80)
        self.notes_edit.setMaximumHeight(150)
        existing_note = self.session_mgr.get_note(self.topic["id"])
        if existing_note:
            self.notes_edit.setPlainText(existing_note)
        notes_layout.addWidget(self.notes_edit)
        content_layout.addWidget(notes_section)

        # Questions
        questions_title = QLabel(f"❓ Mülakat Soruları ({len(self.topic.get('questions', []))} soru)")
        questions_title.setStyleSheet("""
            color: #e6edf3;
            font-size: 15px;
            font-weight: bold;
            padding: 4px 0;
        """)
        content_layout.addWidget(questions_title)

        for i, q_data in enumerate(self.topic.get("questions", []), 1):
            card = QuestionCard(i, q_data, self.session_mgr)
            content_layout.addWidget(card)

        content_layout.addStretch()
        scroll.setWidget(content_widget)
        layout.addWidget(scroll)

    def _update_completed_btn(self, is_done: bool):
        if is_done:
            self.completed_btn.setText("✅ Tamamlandı")
            self.completed_btn.setObjectName("success")
        else:
            self.completed_btn.setText("☐ Tamamlandı İşaretle")
            self.completed_btn.setObjectName("secondary")
        self.completed_btn.setFixedHeight(32)
        self.completed_btn.setStyle(self.completed_btn.style())

    def _toggle_completed(self):
        topic_id = self.topic["id"]
        if self.session_mgr.is_topic_completed(topic_id):
            self.session_mgr.data["completed_topics"].remove(topic_id)
            self.session_mgr.save()
            self._update_completed_btn(False)
        else:
            self.session_mgr.mark_topic_completed(topic_id)
            self._update_completed_btn(True)
            self.mark_completed.emit(topic_id)

    def _save_note(self):
        note = self.notes_edit.toPlainText()
        self.session_mgr.save_note(self.topic["id"], note)
