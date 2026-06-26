"""
Quiz Module - Interactive quiz with scoring and review
"""
import random
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTextEdit, QFrame, QScrollArea, QComboBox, QProgressBar,
    QSizePolicy
)
from PyQt5.QtCore import Qt, pyqtSignal, QTimer
from PyQt5.QtGui import QFont


class QuizWidget(QWidget):
    """Full-featured quiz mode."""

    quiz_finished = pyqtSignal(list)  # results

    def __init__(self, sections: dict, quick_questions: list, session_mgr, parent=None):
        super().__init__(parent)
        self.sections = sections
        self.quick_qs = quick_questions
        self.session_mgr = session_mgr
        self.questions = []
        self.current_idx = 0
        self.results = []
        self.answered = False
        self._build_ui()
        self._load_questions()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(16)

        # Header
        header = QHBoxLayout()
        title = QLabel("🎯 Quiz Modu")
        title.setObjectName("title")
        header.addWidget(title)
        header.addStretch()

        # Settings
        self.mode_combo = QComboBox()
        self.mode_combo.addItems([
            "Tüm Sorular",
            "Hızlı Sorular (Q&A Drill)",
            "Foundations",
            "Regression",
            "Classification",
            "Decision Trees & Ensemble",
            "SVM",
            "Deep Learning",
            "CNN",
            "RNN & LSTM",
            "Transformers",
            "Unsupervised",
            "Feature Engineering",
            "Model Evaluation",
            "NLP",
            "Reinforcement Learning",
            "MLOps",
            "Explainability",
        ])
        self.mode_combo.currentIndexChanged.connect(self._load_questions)
        header.addWidget(self.mode_combo)

        count_label = QLabel("Soru sayısı:")
        count_label.setStyleSheet("color: #8b949e; font-size: 13px;")
        header.addWidget(count_label)

        self.count_combo = QComboBox()
        self.count_combo.addItems(["10", "20", "30", "50", "Tümü"])
        header.addWidget(self.count_combo)

        start_btn = QPushButton("▶ Başlat")
        start_btn.setObjectName("primary")
        start_btn.clicked.connect(self._start_quiz)
        header.addWidget(start_btn)
        layout.addLayout(header)

        # Progress bar
        progress_container = QFrame()
        prog_layout = QVBoxLayout(progress_container)
        prog_layout.setContentsMargins(0, 0, 0, 0)
        prog_layout.setSpacing(4)

        prog_header = QHBoxLayout()
        self.progress_label = QLabel("Soru: 0/0")
        self.progress_label.setStyleSheet("color: #8b949e; font-size: 12px;")
        prog_header.addWidget(self.progress_label)
        prog_header.addStretch()

        self.score_label = QLabel("Doğru: 0 | Yanlış: 0")
        self.score_label.setStyleSheet("color: #8b949e; font-size: 12px;")
        prog_header.addWidget(self.score_label)
        prog_layout.addLayout(prog_header)

        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedHeight(8)
        self.progress_bar.setObjectName("success_bar")
        prog_layout.addWidget(self.progress_bar)
        layout.addWidget(progress_container)

        # Quiz area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self.quiz_container = QWidget()
        self.quiz_layout = QVBoxLayout(self.quiz_container)
        self.quiz_layout.setContentsMargins(0, 0, 10, 0)
        self.quiz_layout.setSpacing(16)

        # Question card
        self.q_card = QFrame()
        self.q_card.setObjectName("card")
        q_card_layout = QVBoxLayout(self.q_card)
        q_card_layout.setContentsMargins(20, 18, 20, 18)
        q_card_layout.setSpacing(12)

        # Category badge
        self.cat_label = QLabel()
        self.cat_label.setStyleSheet("""
            background-color: #1f6feb22;
            color: #58a6ff;
            border: 1px solid #1f6feb44;
            border-radius: 8px;
            padding: 2px 10px;
            font-size: 11px;
        """)
        self.cat_label.setFixedWidth(120)
        q_card_layout.addWidget(self.cat_label)

        self.question_label = QLabel("Quiz'i başlatmak için yukarıdaki ▶ Başlat butonuna tıklayın.")
        self.question_label.setWordWrap(True)
        self.question_label.setStyleSheet("""
            color: #e6edf3;
            font-size: 17px;
            font-weight: 500;
            line-height: 1.6;
            min-height: 60px;
        """)
        q_card_layout.addWidget(self.question_label)
        self.quiz_layout.addWidget(self.q_card)

        # Answer section
        self.answer_section = QFrame()
        self.answer_section.setObjectName("card")
        ans_layout = QVBoxLayout(self.answer_section)
        ans_layout.setContentsMargins(20, 16, 20, 16)
        ans_layout.setSpacing(10)

        ans_header = QHBoxLayout()
        ans_title = QLabel("📝 Cevabınız:")
        ans_title.setStyleSheet("color: #d29922; font-size: 14px; font-weight: bold;")
        ans_header.addWidget(ans_title)
        ans_header.addStretch()
        ans_layout.addLayout(ans_header)

        self.user_answer = QTextEdit()
        self.user_answer.setPlaceholderText("Cevabınızı buraya yazın... (veya düşündükten sonra doğru cevabı görmek için 'Cevabı Göster'e basın)")
        self.user_answer.setMinimumHeight(100)
        self.user_answer.setMaximumHeight(150)
        ans_layout.addWidget(self.user_answer)

        btn_row = QHBoxLayout()
        self.show_answer_btn = QPushButton("👁 Cevabı Göster")
        self.show_answer_btn.setObjectName("primary")
        self.show_answer_btn.setFixedHeight(36)
        self.show_answer_btn.clicked.connect(self._show_answer)
        self.show_answer_btn.setEnabled(False)
        btn_row.addWidget(self.show_answer_btn)
        btn_row.addStretch()
        ans_layout.addLayout(btn_row)
        self.quiz_layout.addWidget(self.answer_section)

        # Correct answer reveal
        self.correct_answer_frame = QFrame()
        self.correct_answer_frame.setStyleSheet("""
            background-color: #0f2d1a;
            border: 1px solid #23863640;
            border-radius: 8px;
        """)
        correct_layout = QVBoxLayout(self.correct_answer_frame)
        correct_layout.setContentsMargins(16, 14, 16, 14)
        correct_layout.setSpacing(8)

        correct_title = QLabel("✅ Doğru Cevap:")
        correct_title.setStyleSheet("color: #3fb950; font-size: 14px; font-weight: bold;")
        correct_layout.addWidget(correct_title)

        self.correct_answer_label = QLabel()
        self.correct_answer_label.setWordWrap(True)
        self.correct_answer_label.setStyleSheet("""
            color: #3fb950;
            font-size: 14px;
            line-height: 1.6;
        """)
        correct_layout.addWidget(self.correct_answer_label)

        # Self-evaluation buttons
        eval_title = QLabel("Kendinizi değerlendirin:")
        eval_title.setStyleSheet("color: #8b949e; font-size: 12px; margin-top: 8px;")
        correct_layout.addWidget(eval_title)

        eval_btns = QHBoxLayout()
        self.knew_it_btn = QPushButton("✅ Bildim")
        self.knew_it_btn.setObjectName("success")
        self.knew_it_btn.setFixedHeight(36)
        self.knew_it_btn.clicked.connect(lambda: self._evaluate(True))

        self.missed_it_btn = QPushButton("❌ Bilemedim")
        self.missed_it_btn.setObjectName("danger")
        self.missed_it_btn.setFixedHeight(36)
        self.missed_it_btn.clicked.connect(lambda: self._evaluate(False))

        self.skip_btn = QPushButton("⏭ Atla")
        self.skip_btn.setObjectName("secondary")
        self.skip_btn.setFixedHeight(36)
        self.skip_btn.clicked.connect(lambda: self._evaluate(None))

        eval_btns.addWidget(self.knew_it_btn)
        eval_btns.addWidget(self.missed_it_btn)
        eval_btns.addWidget(self.skip_btn)
        eval_btns.addStretch()
        correct_layout.addLayout(eval_btns)
        self.correct_answer_frame.setVisible(False)
        self.quiz_layout.addWidget(self.correct_answer_frame)

        self.quiz_layout.addStretch()
        scroll.setWidget(self.quiz_container)
        layout.addWidget(scroll)

        # Info panel
        self.info_label = QLabel("Kategori seçin ve Quiz'i başlatın.")
        self.info_label.setAlignment(Qt.AlignCenter)
        self.info_label.setStyleSheet("color: #8b949e; font-size: 13px; padding: 8px;")
        layout.addWidget(self.info_label)

    def _load_questions(self):
        """Load questions based on selected mode."""
        mode = self.mode_combo.currentText()
        all_qs = []

        section_map = {
            "Foundations": "foundations",
            "Regression": "regression",
            "Classification": "classification",
            "Decision Trees & Ensemble": "trees_ensemble",
            "SVM": "svm",
            "Deep Learning": "deep_learning",
            "CNN": "cnn",
            "RNN & LSTM": "rnn",
            "Transformers": "transformers",
            "Unsupervised": "unsupervised",
            "Feature Engineering": "feature_engineering",
            "Model Evaluation": "evaluation",
            "NLP": "nlp",
            "Reinforcement Learning": "reinforcement",
            "MLOps": "mlops",
            "Explainability": "explainability",
        }

        if mode == "Hızlı Sorular (Q&A Drill)":
            for qq in self.quick_qs:
                all_qs.append({
                    "id": qq["id"],
                    "cat": qq["cat"],
                    "q": qq["q"],
                    "a": qq["a"],
                    "source": "quick",
                })
        elif mode == "Tüm Sorular":
            # Deep questions
            for sec_key, section in self.sections.items():
                for topic in section.get("topics", []):
                    for q in topic.get("questions", []):
                        all_qs.append({
                            "id": topic["id"],
                            "cat": section["title"],
                            "q": q["q"],
                            "a": q["a"],
                            "source": "deep",
                        })
            # Quick questions
            for qq in self.quick_qs:
                all_qs.append({
                    "id": qq["id"],
                    "cat": qq["cat"],
                    "q": qq["q"],
                    "a": qq["a"],
                    "source": "quick",
                })
        else:
            sec_key = section_map.get(mode)
            if sec_key and sec_key in self.sections:
                section = self.sections[sec_key]
                for topic in section.get("topics", []):
                    for q in topic.get("questions", []):
                        all_qs.append({
                            "id": topic["id"],
                            "cat": section["title"],
                            "q": q["q"],
                            "a": q["a"],
                            "source": "deep",
                        })

        random.shuffle(all_qs)
        self.all_questions = all_qs
        self.info_label.setText(f"📊 {len(all_qs)} soru hazır. Başlatmak için ▶ Başlat'a basın.")

    def _start_quiz(self):
        """Start/restart quiz."""
        count_text = self.count_combo.currentText()
        if count_text == "Tümü":
            count = len(self.all_questions)
        else:
            count = min(int(count_text), len(self.all_questions))

        self.questions = self.all_questions[:count]
        random.shuffle(self.questions)
        self.current_idx = 0
        self.results = []
        self.correct_count = 0
        self.wrong_count = 0

        self.progress_bar.setMaximum(len(self.questions))
        self._show_question()

    def _show_question(self):
        """Display current question."""
        if self.current_idx >= len(self.questions):
            self._show_results()
            return

        q = self.questions[self.current_idx]
        self.cat_label.setText(q.get("cat", ""))
        self.question_label.setText(q["q"])
        self.user_answer.clear()
        self.correct_answer_frame.setVisible(False)
        self.show_answer_btn.setEnabled(True)
        self.answered = False

        self.progress_label.setText(f"Soru: {self.current_idx + 1}/{len(self.questions)}")
        self.score_label.setText(f"✅ {self.correct_count} | ❌ {self.wrong_count}")
        self.progress_bar.setValue(self.current_idx)
        self.info_label.setText(f"Cevabı düşündükten sonra 'Cevabı Göster'e basın.")

    def _show_answer(self):
        """Reveal correct answer."""
        if self.answered:
            return
        q = self.questions[self.current_idx]
        self.correct_answer_label.setText(q["a"])
        self.correct_answer_frame.setVisible(True)
        self.show_answer_btn.setEnabled(False)
        self.answered = True

    def _evaluate(self, correct: bool):
        """Record result and move to next."""
        q = self.questions[self.current_idx]
        if correct is True:
            self.correct_count += 1
        elif correct is False:
            self.wrong_count += 1

        self.results.append({
            "question": q["q"],
            "answer": q["a"],
            "correct": correct,
        })

        self.current_idx += 1
        self._show_question()

    def _show_results(self):
        """Show quiz completion summary."""
        total = len(self.results)
        correct = sum(1 for r in self.results if r["correct"] is True)
        wrong = sum(1 for r in self.results if r["correct"] is False)
        skipped = sum(1 for r in self.results if r["correct"] is None)
        pct = correct / total * 100 if total > 0 else 0

        emoji = "🏆" if pct >= 80 else "👍" if pct >= 60 else "📚"
        self.question_label.setText(f"{emoji} Quiz Tamamlandı!\n\nToplamı {total} soru")
        self.cat_label.setText("SONUÇ")
        self.info_label.setText(
            f"✅ Doğru: {correct} ({pct:.0f}%)  ❌ Yanlış: {wrong}  ⏭ Atlanan: {skipped}"
        )
        self.progress_bar.setValue(total)
        self.score_label.setText(f"Başarı: %{pct:.0f}")

        # Save to session
        section = self.mode_combo.currentText()
        self.session_mgr.add_quiz_result(section, correct, total)

        self.correct_answer_frame.setVisible(False)
        self.show_answer_btn.setEnabled(False)
        self.quiz_finished.emit(self.results)
