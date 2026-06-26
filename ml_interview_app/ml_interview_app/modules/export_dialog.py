"""
Export Dialog - Generate PDF, DOCX, TXT study materials
"""
import os
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QCheckBox, QFileDialog, QFrame, QProgressBar,
    QTextEdit, QLineEdit
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal


class ExportWorker(QThread):
    finished = pyqtSignal(bool, str)

    def __init__(self, export_fn, *args):
        super().__init__()
        self.export_fn = export_fn
        self.args = args

    def run(self):
        try:
            result = self.export_fn(*self.args)
            self.finished.emit(result, "")
        except Exception as e:
            self.finished.emit(False, str(e))


class ExportDialog(QDialog):
    def __init__(self, sections: dict, session_mgr, parent=None):
        super().__init__(parent)
        self.sections = sections
        self.session_mgr = session_mgr
        self.setWindowTitle("📤 Dışa Aktar")
        self.setMinimumWidth(500)
        self.setMinimumHeight(400)
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(14)

        title = QLabel("📤 Çalışma Materyali Dışa Aktar")
        title.setStyleSheet("color: #e6edf3; font-size: 18px; font-weight: bold;")
        layout.addWidget(title)

        subtitle = QLabel("Seçtiğiniz bölümü ve formatı belirleyin.")
        subtitle.setStyleSheet("color: #8b949e; font-size: 13px;")
        layout.addWidget(subtitle)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #30363d;")
        layout.addWidget(sep)

        # Section selector
        sec_row = QHBoxLayout()
        sec_lbl = QLabel("Bölüm:")
        sec_lbl.setStyleSheet("color: #c9d1d9; font-size: 13px;")
        sec_lbl.setFixedWidth(100)
        sec_row.addWidget(sec_lbl)

        self.section_combo = QComboBox()
        self.section_combo.addItem("📚 Tümü", None)
        for key, sec in self.sections.items():
            self.section_combo.addItem(f"{sec['icon']} {sec['title']}", key)
        sec_row.addWidget(self.section_combo)
        layout.addLayout(sec_row)

        # Format selector
        fmt_row = QHBoxLayout()
        fmt_lbl = QLabel("Format:")
        fmt_lbl.setStyleSheet("color: #c9d1d9; font-size: 13px;")
        fmt_lbl.setFixedWidth(100)
        fmt_row.addWidget(fmt_lbl)

        self.format_combo = QComboBox()
        self.format_combo.addItems([
            "📄 TXT (Text)",
            "📝 DOCX (Word)",
        ])
        fmt_row.addWidget(self.format_combo)
        layout.addLayout(fmt_row)

        # Output path
        path_row = QHBoxLayout()
        path_lbl = QLabel("Kayıt Yeri:")
        path_lbl.setStyleSheet("color: #c9d1d9; font-size: 13px;")
        path_lbl.setFixedWidth(100)
        path_row.addWidget(path_lbl)

        self.path_input = QLineEdit()
        self.path_input.setPlaceholderText("Dosya kayıt yolunu seçin...")
        home = os.path.expanduser("~")
        self.path_input.setText(os.path.join(home, "ml_interview_study.txt"))
        path_row.addWidget(self.path_input)

        browse_btn = QPushButton("📁 Gözat")
        browse_btn.setObjectName("secondary")
        browse_btn.clicked.connect(self._browse)
        path_row.addWidget(browse_btn)
        layout.addLayout(path_row)

        # What to include
        inc_frame = QFrame()
        inc_frame.setObjectName("card")
        inc_layout = QVBoxLayout(inc_frame)
        inc_layout.setContentsMargins(12, 10, 12, 10)

        inc_title = QLabel("İçerik:")
        inc_title.setStyleSheet("color: #c9d1d9; font-size: 13px; font-weight: bold;")
        inc_layout.addWidget(inc_title)

        self.incl_theory = QCheckBox("Teori & Konsept açıklamaları")
        self.incl_theory.setChecked(True)
        inc_layout.addWidget(self.incl_theory)

        self.incl_questions = QCheckBox("Mülakat soruları ve cevapları")
        self.incl_questions.setChecked(True)
        inc_layout.addWidget(self.incl_questions)

        layout.addWidget(inc_frame)

        # Status
        self.status_label = QLabel("")
        self.status_label.setStyleSheet("color: #8b949e; font-size: 12px;")
        layout.addWidget(self.status_label)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedHeight(6)
        self.progress.setVisible(False)
        layout.addWidget(self.progress)

        layout.addStretch()

        # Buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch()

        cancel_btn = QPushButton("İptal")
        cancel_btn.setObjectName("secondary")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        self.export_btn = QPushButton("📤 Dışa Aktar")
        self.export_btn.setObjectName("primary")
        self.export_btn.clicked.connect(self._do_export)
        btn_row.addWidget(self.export_btn)

        layout.addLayout(btn_row)

    def _browse(self):
        fmt = self.format_combo.currentText()
        if "DOCX" in fmt:
            ext = "Word Documents (*.docx)"
            default_name = "ml_interview_study.docx"
        else:
            ext = "Text Files (*.txt)"
            default_name = "ml_interview_study.txt"

        home = os.path.expanduser("~")
        filepath, _ = QFileDialog.getSaveFileName(
            self, "Dosya Kaydet", os.path.join(home, default_name), ext
        )
        if filepath:
            self.path_input.setText(filepath)

    def _do_export(self):
        from core.export_manager import export_to_txt, export_to_docx

        filepath = self.path_input.text().strip()
        if not filepath:
            self.status_label.setText("⚠ Lütfen bir dosya yolu seçin.")
            return

        selected_section = self.section_combo.currentData()
        fmt = self.format_combo.currentText()

        self.export_btn.setEnabled(False)
        self.progress.setVisible(True)
        self.status_label.setText("Dışa aktarılıyor...")

        if "DOCX" in fmt:
            if not filepath.endswith(".docx"):
                filepath += ".docx"
            self.worker = ExportWorker(export_to_docx, self.sections, filepath, selected_section)
        else:
            if not filepath.endswith(".txt"):
                filepath += ".txt"
            self.worker = ExportWorker(export_to_txt, self.sections, filepath, selected_section)

        self.worker.finished.connect(self._on_export_done)
        self.worker.start()

    def _on_export_done(self, success: bool, error: str):
        self.progress.setVisible(False)
        self.export_btn.setEnabled(True)

        if success:
            self.status_label.setText(f"✅ Başarıyla kaydedildi: {self.path_input.text()}")
            self.status_label.setStyleSheet("color: #3fb950; font-size: 12px;")
        else:
            self.status_label.setText(f"❌ Hata: {error}")
            self.status_label.setStyleSheet("color: #f85149; font-size: 12px;")
