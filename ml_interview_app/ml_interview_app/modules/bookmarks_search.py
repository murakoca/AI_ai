"""
Bookmarks & Search Panel
"""
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFrame, QScrollArea, QLineEdit, QTextEdit, QSizePolicy
)
from PyQt5.QtCore import Qt, pyqtSignal


class BookmarkCard(QFrame):
    removed = pyqtSignal(str)

    def __init__(self, q_data: dict, session_mgr, parent=None):
        super().__init__(parent)
        self.q_data = q_data
        self.session_mgr = session_mgr
        self.setObjectName("card")
        self._build()

    def _build(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(6)

        header = QHBoxLayout()
        id_lbl = QLabel(self.q_data.get("id", ""))
        id_lbl.setStyleSheet("color: #58a6ff; font-size: 11px; font-weight: bold;")
        header.addWidget(id_lbl)

        cat_lbl = QLabel(self.q_data.get("cat", ""))
        cat_lbl.setStyleSheet("""
            background-color: #21262d;
            color: #8b949e;
            border-radius: 6px;
            padding: 1px 8px;
            font-size: 11px;
        """)
        header.addWidget(cat_lbl)
        header.addStretch()

        remove_btn = QPushButton("✕")
        remove_btn.setFixedSize(24, 24)
        remove_btn.setStyleSheet("""
            QPushButton {
                background: transparent;
                border: none;
                color: #8b949e;
                font-size: 12px;
            }
            QPushButton:hover { color: #f85149; }
        """)
        remove_btn.clicked.connect(self._remove)
        header.addWidget(remove_btn)
        layout.addLayout(header)

        q_lbl = QLabel(self.q_data.get("q", ""))
        q_lbl.setWordWrap(True)
        q_lbl.setStyleSheet("color: #e6edf3; font-size: 13px; font-weight: 500;")
        layout.addWidget(q_lbl)

        a_lbl = QLabel(self.q_data.get("a", ""))
        a_lbl.setWordWrap(True)
        a_lbl.setStyleSheet("color: #8b949e; font-size: 12px;")
        layout.addWidget(a_lbl)

    def _remove(self):
        q_id = self.q_data.get("id", "")
        self.session_mgr.toggle_bookmark(q_id)
        self.removed.emit(q_id)
        self.deleteLater()


class SearchAndBookmarksWidget(QWidget):
    def __init__(self, sections: dict, quick_qs: list, session_mgr, parent=None):
        super().__init__(parent)
        self.sections = sections
        self.quick_qs = quick_qs
        self.session_mgr = session_mgr
        self._build_all_questions()
        self._build_ui()

    def _build_all_questions(self):
        """Index all questions for search."""
        self.all_questions = []

        for sec_key, section in self.sections.items():
            for topic in section.get("topics", []):
                for q in topic.get("questions", []):
                    self.all_questions.append({
                        "id": topic["id"],
                        "cat": section["title"],
                        "section": sec_key,
                        "topic_title": topic["title"],
                        "q": q["q"],
                        "a": q["a"],
                        "source": "deep",
                    })

        for qq in self.quick_qs:
            self.all_questions.append({
                "id": qq["id"],
                "cat": qq["cat"],
                "section": qq["cat"],
                "topic_title": qq.get("cat", ""),
                "q": qq["q"],
                "a": qq["a"],
                "source": "quick",
            })

    def _build_ui(self):
        from PyQt5.QtWidgets import QTabWidget

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(14)

        title = QLabel("🔍 Ara & Yer İşaretleri")
        title.setObjectName("title")
        layout.addWidget(title)

        tabs = QTabWidget()

        # Search tab
        search_tab = QWidget()
        search_layout = QVBoxLayout(search_tab)
        search_layout.setContentsMargins(12, 12, 12, 12)
        search_layout.setSpacing(10)

        search_row = QHBoxLayout()
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("🔍 Soru veya cevap içinde ara... (en az 3 karakter)")
        self.search_input.textChanged.connect(self._do_search)
        search_row.addWidget(self.search_input)

        clear_btn = QPushButton("✕")
        clear_btn.setFixedSize(32, 32)
        clear_btn.setObjectName("secondary")
        clear_btn.clicked.connect(lambda: self.search_input.clear())
        search_row.addWidget(clear_btn)
        search_layout.addLayout(search_row)

        self.search_results_label = QLabel("Aramak için yazmaya başlayın...")
        self.search_results_label.setStyleSheet("color: #8b949e; font-size: 12px;")
        search_layout.addWidget(self.search_results_label)

        search_scroll = QScrollArea()
        search_scroll.setWidgetResizable(True)
        search_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self.search_results_container = QWidget()
        self.search_results_layout = QVBoxLayout(self.search_results_container)
        self.search_results_layout.setContentsMargins(0, 0, 8, 0)
        self.search_results_layout.setSpacing(8)
        self.search_results_layout.addStretch()
        search_scroll.setWidget(self.search_results_container)
        search_layout.addWidget(search_scroll)
        tabs.addTab(search_tab, "🔍 Arama")

        # Bookmarks tab
        bm_tab = QWidget()
        bm_layout = QVBoxLayout(bm_tab)
        bm_layout.setContentsMargins(12, 12, 12, 12)
        bm_layout.setSpacing(10)

        bm_header = QHBoxLayout()
        self.bm_count_label = QLabel()
        self.bm_count_label.setStyleSheet("color: #8b949e; font-size: 12px;")
        bm_header.addWidget(self.bm_count_label)
        bm_header.addStretch()

        refresh_bm = QPushButton("🔄 Yenile")
        refresh_bm.setObjectName("secondary")
        refresh_bm.clicked.connect(self._load_bookmarks)
        bm_header.addWidget(refresh_bm)
        bm_layout.addLayout(bm_header)

        bm_scroll = QScrollArea()
        bm_scroll.setWidgetResizable(True)
        bm_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self.bm_container = QWidget()
        self.bm_layout_inner = QVBoxLayout(self.bm_container)
        self.bm_layout_inner.setContentsMargins(0, 0, 8, 0)
        self.bm_layout_inner.setSpacing(8)
        bm_scroll.setWidget(self.bm_container)
        bm_layout.addWidget(bm_scroll)
        tabs.addTab(bm_tab, "⭐ Yer İşaretleri")

        # Notes tab
        notes_tab = QWidget()
        notes_layout = QVBoxLayout(notes_tab)
        notes_layout.setContentsMargins(12, 12, 12, 12)
        notes_layout.setSpacing(10)

        notes_header = QLabel("📝 Kişisel Notlarım")
        notes_header.setStyleSheet("color: #e6edf3; font-size: 15px; font-weight: bold;")
        notes_layout.addWidget(notes_header)

        notes_scroll = QScrollArea()
        notes_scroll.setWidgetResizable(True)

        self.notes_container = QWidget()
        self.notes_inner = QVBoxLayout(self.notes_container)
        self.notes_inner.setContentsMargins(0, 0, 8, 0)
        self.notes_inner.setSpacing(8)
        notes_scroll.setWidget(self.notes_container)
        notes_layout.addWidget(notes_scroll)
        tabs.addTab(notes_tab, "📝 Notlarım")

        layout.addWidget(tabs)

        # Load initial data
        self._load_bookmarks()
        self._load_notes()

    def _do_search(self, text: str):
        # Clear old results
        while self.search_results_layout.count() > 1:
            item = self.search_results_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if len(text.strip()) < 3:
            self.search_results_label.setText("Aramak için en az 3 karakter girin.")
            return

        text = text.lower()
        results = [
            q for q in self.all_questions
            if text in q["q"].lower() or text in q["a"].lower()
              or text in q.get("topic_title", "").lower()
        ][:50]

        self.search_results_label.setText(f"{len(results)} sonuç bulundu")

        for q in results:
            card = self._make_result_card(q, text)
            self.search_results_layout.insertWidget(
                self.search_results_layout.count() - 1, card
            )

    def _make_result_card(self, q: dict, highlight: str) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(5)

        meta_row = QHBoxLayout()
        id_lbl = QLabel(q.get("id", ""))
        id_lbl.setStyleSheet("color: #58a6ff; font-size: 11px; font-weight: bold;")
        meta_row.addWidget(id_lbl)

        src_lbl = QLabel("📚 Derin" if q.get("source") == "deep" else "⚡ Hızlı")
        src_lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
        meta_row.addWidget(src_lbl)

        cat_lbl = QLabel(q.get("cat", "")[:30])
        cat_lbl.setStyleSheet("""
            background-color: #21262d;
            color: #8b949e;
            border-radius: 6px;
            padding: 1px 8px;
            font-size: 11px;
        """)
        meta_row.addWidget(cat_lbl)
        meta_row.addStretch()
        layout.addLayout(meta_row)

        q_lbl = QLabel(q["q"])
        q_lbl.setWordWrap(True)
        q_lbl.setStyleSheet("color: #e6edf3; font-size: 13px; font-weight: 500;")
        layout.addWidget(q_lbl)

        a_lbl = QLabel(q["a"])
        a_lbl.setWordWrap(True)
        a_lbl.setStyleSheet("color: #8b949e; font-size: 12px;")
        layout.addWidget(a_lbl)

        return card

    def _load_bookmarks(self):
        # Clear
        while self.bm_layout_inner.count():
            item = self.bm_layout_inner.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        bookmarks = self.session_mgr.data.get("bookmarks", [])
        self.bm_count_label.setText(f"⭐ {len(bookmarks)} yer işareti")

        if not bookmarks:
            no_bm = QLabel("Henüz yer işareti eklenmedi.\nSorulardaki 🔖 simgesine tıklayarak ekleyebilirsiniz.")
            no_bm.setStyleSheet("color: #8b949e; font-size: 13px;")
            no_bm.setAlignment(Qt.AlignCenter)
            self.bm_layout_inner.addWidget(no_bm)
            self.bm_layout_inner.addStretch()
            return

        # Find matching questions
        bm_set = set(bookmarks)
        found = [q for q in self.all_questions if q.get("id", "") in bm_set]

        for q in found:
            card = BookmarkCard(q, self.session_mgr)
            card.removed.connect(lambda qid: self._load_bookmarks())
            self.bm_layout_inner.addWidget(card)

        self.bm_layout_inner.addStretch()

    def _load_notes(self):
        while self.notes_inner.count():
            item = self.notes_inner.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        notes = self.session_mgr.data.get("custom_notes", {})
        if not notes:
            no_note = QLabel("Henüz not eklenmedi.\nKonu panellerindeki 'Kişisel Notlarım' bölümünden ekleyebilirsiniz.")
            no_note.setStyleSheet("color: #8b949e; font-size: 13px;")
            no_note.setAlignment(Qt.AlignCenter)
            self.notes_inner.addWidget(no_note)
        else:
            for topic_id, note_text in notes.items():
                if not note_text.strip():
                    continue
                note_card = QFrame()
                note_card.setObjectName("card")
                nc_layout = QVBoxLayout(note_card)
                nc_layout.setContentsMargins(12, 10, 12, 10)

                hdr = QHBoxLayout()
                id_lbl = QLabel(f"📌 {topic_id}")
                id_lbl.setStyleSheet("color: #d29922; font-size: 12px; font-weight: bold;")
                hdr.addWidget(id_lbl)
                hdr.addStretch()
                nc_layout.addLayout(hdr)

                note_lbl = QLabel(note_text)
                note_lbl.setWordWrap(True)
                note_lbl.setStyleSheet("color: #c9d1d9; font-size: 13px;")
                nc_layout.addWidget(note_lbl)
                self.notes_inner.addWidget(note_card)

        self.notes_inner.addStretch()
