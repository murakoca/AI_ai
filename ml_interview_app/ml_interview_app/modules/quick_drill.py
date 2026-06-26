"""
Quick Drill Panel - Fast Q&A practice mode
"""
import random
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFrame, QScrollArea, QLineEdit, QComboBox, QSizePolicy
)
from PyQt5.QtCore import Qt, pyqtSignal, QTimer


class QuickDrillWidget(QWidget):
    def __init__(self, quick_questions: list, session_mgr, parent=None):
        super().__init__(parent)
        self.all_qs = quick_questions
        self.session_mgr = session_mgr
        self.filtered_qs = list(quick_questions)
        self.current_idx = 0
        self.revealed = False
        self._build_ui()
        self._shuffle_and_start()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(14)

        # Header
        header = QHBoxLayout()
        title = QLabel("⚡ Hızlı Drill (Q&A)")
        title.setObjectName("title")
        header.addWidget(title)
        header.addStretch()

        # Category filter
        filter_lbl = QLabel("Kategori:")
        filter_lbl.setStyleSheet("color: #8b949e; font-size: 13px;")
        header.addWidget(filter_lbl)

        self.cat_filter = QComboBox()
        cats = ["Tümü"] + sorted(set(q["cat"] for q in self.all_qs))
        self.cat_filter.addItems(cats)
        self.cat_filter.currentTextChanged.connect(self._filter_by_cat)
        header.addWidget(self.cat_filter)

        shuffle_btn = QPushButton("🔀 Karıştır")
        shuffle_btn.setObjectName("secondary")
        shuffle_btn.clicked.connect(self._shuffle_and_start)
        header.addWidget(shuffle_btn)
        layout.addLayout(header)

        # Search
        search_row = QHBoxLayout()
        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("🔍 Soru ara...")
        self.search_box.textChanged.connect(self._search)
        search_row.addWidget(self.search_box)
        layout.addLayout(search_row)

        # Counter
        self.counter_label = QLabel()
        self.counter_label.setStyleSheet("color: #8b949e; font-size: 12px;")
        layout.addWidget(self.counter_label)

        # Main card
        self.main_card = QFrame()
        self.main_card.setObjectName("card")
        card_layout = QVBoxLayout(self.main_card)
        card_layout.setContentsMargins(24, 20, 24, 20)
        card_layout.setSpacing(14)

        # ID + Category row
        meta_row = QHBoxLayout()
        self.id_label = QLabel()
        self.id_label.setStyleSheet("""
            background-color: #21262d;
            color: #58a6ff;
            border-radius: 8px;
            padding: 2px 10px;
            font-size: 11px;
            font-weight: bold;
        """)
        meta_row.addWidget(self.id_label)

        self.cat_label = QLabel()
        self.cat_label.setStyleSheet("""
            background-color: #1f6feb22;
            color: #58a6ff;
            border: 1px solid #1f6feb44;
            border-radius: 8px;
            padding: 2px 10px;
            font-size: 11px;
        """)
        meta_row.addWidget(self.cat_label)
        meta_row.addStretch()

        self.bookmark_btn = QPushButton("🔖")
        self.bookmark_btn.setFixedSize(30, 30)
        self.bookmark_btn.setStyleSheet("""
            QPushButton {
                background: transparent;
                border: none;
                font-size: 16px;
                color: #8b949e;
            }
            QPushButton:hover { color: #e6edf3; }
        """)
        self.bookmark_btn.clicked.connect(self._toggle_bookmark)
        meta_row.addWidget(self.bookmark_btn)
        card_layout.addLayout(meta_row)

        # Question
        self.q_label = QLabel()
        self.q_label.setWordWrap(True)
        self.q_label.setStyleSheet("""
            color: #e6edf3;
            font-size: 18px;
            font-weight: 600;
            line-height: 1.5;
            min-height: 60px;
        """)
        self.q_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        card_layout.addWidget(self.q_label)

        # Answer (hidden)
        self.answer_frame = QFrame()
        self.answer_frame.setStyleSheet("""
            background-color: #0f2d1a;
            border: 1px solid #23863660;
            border-radius: 8px;
        """)
        ans_layout = QVBoxLayout(self.answer_frame)
        ans_layout.setContentsMargins(14, 10, 14, 10)

        ans_header = QLabel("💡 Cevap:")
        ans_header.setStyleSheet("color: #3fb950; font-size: 12px; font-weight: bold;")
        ans_layout.addWidget(ans_header)

        self.a_label = QLabel()
        self.a_label.setWordWrap(True)
        self.a_label.setStyleSheet("""
            color: #3fb950;
            font-size: 14px;
            line-height: 1.6;
        """)
        ans_layout.addWidget(self.a_label)
        self.answer_frame.setVisible(False)
        card_layout.addWidget(self.answer_frame)

        layout.addWidget(self.main_card, 1)

        # Action buttons
        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        self.prev_btn = QPushButton("◀ Önceki")
        self.prev_btn.setObjectName("secondary")
        self.prev_btn.setFixedHeight(40)
        self.prev_btn.clicked.connect(self._prev)
        btn_row.addWidget(self.prev_btn)

        self.reveal_btn = QPushButton("👁 Cevabı Göster / Gizle")
        self.reveal_btn.setObjectName("primary")
        self.reveal_btn.setFixedHeight(40)
        self.reveal_btn.clicked.connect(self._toggle_reveal)
        btn_row.addWidget(self.reveal_btn)

        self.next_btn = QPushButton("Sonraki ▶")
        self.next_btn.setObjectName("secondary")
        self.next_btn.setFixedHeight(40)
        self.next_btn.clicked.connect(self._next)
        btn_row.addWidget(self.next_btn)

        layout.addLayout(btn_row)

        # Self-evaluation (visible after reveal)
        self.eval_frame = QFrame()
        eval_layout = QHBoxLayout(self.eval_frame)
        eval_layout.setContentsMargins(0, 0, 0, 0)
        eval_layout.setSpacing(8)

        eval_lbl = QLabel("Kendinizi değerlendirin:")
        eval_lbl.setStyleSheet("color: #8b949e; font-size: 12px;")
        eval_layout.addWidget(eval_lbl)

        knew_btn = QPushButton("✅ Bildim")
        knew_btn.setObjectName("success")
        knew_btn.setFixedHeight(32)
        knew_btn.clicked.connect(lambda: self._record(True))
        eval_layout.addWidget(knew_btn)

        missed_btn = QPushButton("❌ Bilemedim")
        missed_btn.setObjectName("danger")
        missed_btn.setFixedHeight(32)
        missed_btn.clicked.connect(lambda: self._record(False))
        eval_layout.addWidget(missed_btn)

        eval_layout.addStretch()
        self.eval_frame.setVisible(False)
        layout.addWidget(self.eval_frame)

        # Bottom stats strip
        self.stats_label = QLabel()
        self.stats_label.setStyleSheet("color: #8b949e; font-size: 12px;")
        self.stats_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.stats_label)

        # Session tracking
        self.session_correct = 0
        self.session_total = 0

    def _shuffle_and_start(self):
        cat = self.cat_filter.currentText() if hasattr(self, 'cat_filter') else "Tümü"
        if cat == "Tümü":
            self.filtered_qs = list(self.all_qs)
        else:
            self.filtered_qs = [q for q in self.all_qs if q["cat"] == cat]
        random.shuffle(self.filtered_qs)
        self.current_idx = 0
        self.session_correct = 0
        self.session_total = 0
        self._show_current()

    def _filter_by_cat(self, cat: str):
        self._shuffle_and_start()

    def _search(self, text: str):
        if not text.strip():
            self._filter_by_cat(self.cat_filter.currentText())
            return
        text = text.lower()
        base = self.all_qs
        self.filtered_qs = [
            q for q in base
            if text in q["q"].lower() or text in q["a"].lower()
        ]
        self.current_idx = 0
        self._show_current()

    def _show_current(self):
        if not self.filtered_qs:
            self.q_label.setText("Soru bulunamadı.")
            self.counter_label.setText("0/0")
            return

        self.current_idx = self.current_idx % len(self.filtered_qs)
        q = self.filtered_qs[self.current_idx]

        self.id_label.setText(q.get("id", ""))
        self.cat_label.setText(q.get("cat", ""))
        self.q_label.setText(q["q"])
        self.a_label.setText(q["a"])
        self.answer_frame.setVisible(False)
        self.eval_frame.setVisible(False)
        self.revealed = False

        # Bookmark
        q_id = q.get("id", "")
        if self.session_mgr.is_bookmarked(q_id):
            self.bookmark_btn.setText("⭐")
        else:
            self.bookmark_btn.setText("🔖")

        total = len(self.filtered_qs)
        self.counter_label.setText(f"Soru {self.current_idx + 1} / {total}")

        acc = self.session_correct / self.session_total * 100 if self.session_total > 0 else 0
        self.stats_label.setText(
            f"Bu oturum: ✅ {self.session_correct} / {self.session_total} (%{acc:.0f})"
        )

    def _toggle_reveal(self):
        self.revealed = not self.revealed
        self.answer_frame.setVisible(self.revealed)
        self.eval_frame.setVisible(self.revealed)

    def _prev(self):
        if self.filtered_qs:
            self.current_idx = (self.current_idx - 1) % len(self.filtered_qs)
            self._show_current()

    def _next(self):
        if self.filtered_qs:
            self.current_idx = (self.current_idx + 1) % len(self.filtered_qs)
            self._show_current()

    def _record(self, correct: bool):
        self.session_total += 1
        if correct:
            self.session_correct += 1
        self._next()

    def _toggle_bookmark(self):
        if not self.filtered_qs:
            return
        q = self.filtered_qs[self.current_idx]
        q_id = q.get("id", "")
        self.session_mgr.toggle_bookmark(q_id)
        if self.session_mgr.is_bookmarked(q_id):
            self.bookmark_btn.setText("⭐")
        else:
            self.bookmark_btn.setText("🔖")
