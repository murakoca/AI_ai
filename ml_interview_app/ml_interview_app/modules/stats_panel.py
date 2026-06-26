"""
Stats Panel - Progress dashboard with matplotlib charts
"""
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFrame, QScrollArea, QProgressBar, QGridLayout, QSizePolicy
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import numpy as np


class StatsWidget(QWidget):
    def __init__(self, sections: dict, session_mgr, parent=None):
        super().__init__(parent)
        self.sections = sections
        self.session_mgr = session_mgr
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(16)

        # Header
        header = QHBoxLayout()
        title = QLabel("📊 İlerleme & İstatistikler")
        title.setObjectName("title")
        header.addWidget(title)
        header.addStretch()

        refresh_btn = QPushButton("🔄 Yenile")
        refresh_btn.setObjectName("secondary")
        refresh_btn.clicked.connect(self._refresh)
        header.addWidget(refresh_btn)

        reset_btn = QPushButton("🗑 Sıfırla")
        reset_btn.setObjectName("danger")
        reset_btn.clicked.connect(self._confirm_reset)
        header.addWidget(reset_btn)
        layout.addLayout(header)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self.content = QWidget()
        self.content_layout = QVBoxLayout(self.content)
        self.content_layout.setContentsMargins(0, 0, 10, 0)
        self.content_layout.setSpacing(16)

        self._build_content()
        scroll.setWidget(self.content)
        layout.addWidget(scroll)

    def _build_content(self):
        """Build stats content."""
        stats = self.session_mgr.stats
        data = self.session_mgr.data

        # Top metric cards
        metrics_row = QHBoxLayout()
        metrics_row.setSpacing(12)

        total_topics = sum(len(s.get("topics", [])) for s in self.sections.values())
        completed = len(data.get("completed_topics", []))
        progress_pct = completed / total_topics * 100 if total_topics else 0

        total_q = stats.get("total_questions_seen", 0)
        correct_q = stats.get("correct_answers", 0)
        accuracy = correct_q / total_q * 100 if total_q > 0 else 0

        bookmarks = len(data.get("bookmarks", []))
        streak = stats.get("streak_days", 0)

        card_data = [
            ("📚", "Konu İlerlemesi", f"{completed}/{total_topics}", f"%{progress_pct:.0f}", "#1f6feb"),
            ("🎯", "Doğruluk", f"{correct_q}/{total_q}", f"%{accuracy:.0f}", "#238636"),
            ("🔖", "Yer İşaretleri", str(bookmarks), "soru", "#d29922"),
            ("🔥", "Çalışma Serisi", str(streak), "gün", "#eb3b5a"),
        ]

        for icon, label, value, sub, color in card_data:
            card = self._make_metric_card(icon, label, value, sub, color)
            metrics_row.addWidget(card)

        self.content_layout.addLayout(metrics_row)

        # Overall progress bar
        overall_frame = QFrame()
        overall_frame.setObjectName("card")
        ov_layout = QVBoxLayout(overall_frame)
        ov_layout.setContentsMargins(16, 14, 16, 14)
        ov_layout.setSpacing(8)

        ov_title = QLabel("📈 Genel İlerleme")
        ov_title.setStyleSheet("color: #e6edf3; font-size: 15px; font-weight: bold;")
        ov_layout.addWidget(ov_title)

        ov_bar = QProgressBar()
        ov_bar.setMaximum(100)
        ov_bar.setValue(int(progress_pct))
        ov_bar.setFixedHeight(12)
        ov_bar.setFormat(f"%{progress_pct:.1f} tamamlandı")
        ov_bar.setStyleSheet("""
            QProgressBar { background: #21262d; border: none; border-radius: 6px; }
            QProgressBar::chunk { background: #1f6feb; border-radius: 6px; }
        """)
        ov_layout.addWidget(ov_bar)
        self.content_layout.addWidget(overall_frame)

        # Section progress
        section_frame = QFrame()
        section_frame.setObjectName("card")
        sec_layout = QVBoxLayout(section_frame)
        sec_layout.setContentsMargins(16, 14, 16, 14)
        sec_layout.setSpacing(10)

        sec_title = QLabel("📋 Bölüm İlerlemesi")
        sec_title.setStyleSheet("color: #e6edf3; font-size: 15px; font-weight: bold;")
        sec_layout.addWidget(sec_title)

        for sec_key, section in self.sections.items():
            topics = section.get("topics", [])
            n_total = len(topics)
            n_done = sum(1 for t in topics if self.session_mgr.is_topic_completed(t["id"]))
            pct = n_done / n_total * 100 if n_total > 0 else 0
            color = section.get("color", "#1f6feb")

            row = QHBoxLayout()
            icon_lbl = QLabel(f"{section['icon']} {section['title']}")
            icon_lbl.setStyleSheet("color: #c9d1d9; font-size: 13px;")
            icon_lbl.setFixedWidth(250)
            row.addWidget(icon_lbl)

            bar = QProgressBar()
            bar.setMaximum(100)
            bar.setValue(int(pct))
            bar.setFixedHeight(8)
            bar.setTextVisible(False)
            bar.setStyleSheet(f"""
                QProgressBar {{ background: #21262d; border: none; border-radius: 4px; }}
                QProgressBar::chunk {{ background: {color}; border-radius: 4px; }}
            """)
            row.addWidget(bar)

            pct_lbl = QLabel(f"{n_done}/{n_total}")
            pct_lbl.setStyleSheet(f"color: {color}; font-size: 12px; min-width: 40px;")
            pct_lbl.setAlignment(Qt.AlignRight)
            row.addWidget(pct_lbl)
            sec_layout.addLayout(row)

        self.content_layout.addWidget(section_frame)

        # Chart - section accuracy
        if stats.get("section_scores"):
            chart_frame = QFrame()
            chart_frame.setObjectName("card")
            chart_layout = QVBoxLayout(chart_frame)
            chart_layout.setContentsMargins(16, 14, 16, 14)

            chart_title = QLabel("🎯 Bölüm Başarı Oranları")
            chart_title.setStyleSheet("color: #e6edf3; font-size: 15px; font-weight: bold;")
            chart_layout.addWidget(chart_title)

            canvas = self._make_accuracy_chart()
            chart_layout.addWidget(canvas)
            self.content_layout.addWidget(chart_frame)

        # Recent sessions
        sessions = stats.get("sessions", [])[-10:]
        if sessions:
            sess_frame = QFrame()
            sess_frame.setObjectName("card")
            sess_layout = QVBoxLayout(sess_frame)
            sess_layout.setContentsMargins(16, 14, 16, 14)
            sess_layout.setSpacing(6)

            sess_title = QLabel("📅 Son Çalışmalar")
            sess_title.setStyleSheet("color: #e6edf3; font-size: 15px; font-weight: bold;")
            sess_layout.addWidget(sess_title)

            for s in reversed(sessions):
                pct = s['correct'] / s['total'] * 100 if s['total'] > 0 else 0
                color = "#3fb950" if pct >= 70 else "#d29922" if pct >= 50 else "#f85149"
                date_str = s['date'][:10]
                row_lbl = QLabel(
                    f"  {date_str}  |  {s['section']}  |  "
                    f"<span style='color:{color}'>%{pct:.0f}</span> ({s['correct']}/{s['total']})"
                )
                row_lbl.setStyleSheet("color: #8b949e; font-size: 12px; padding: 2px 0;")
                sess_layout.addWidget(row_lbl)

            self.content_layout.addWidget(sess_frame)

        self.content_layout.addStretch()

    def _make_metric_card(self, icon, label, value, sub, color):
        card = QFrame()
        card.setObjectName("card")
        card.setFixedHeight(110)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(4)

        top = QHBoxLayout()
        icon_lbl = QLabel(icon)
        icon_lbl.setStyleSheet("font-size: 20px;")
        top.addWidget(icon_lbl)
        top.addStretch()
        layout.addLayout(top)

        val_lbl = QLabel(value)
        val_lbl.setStyleSheet(f"color: {color}; font-size: 22px; font-weight: bold;")
        layout.addWidget(val_lbl)

        sub_lbl = QLabel(f"{label} · {sub}")
        sub_lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
        layout.addWidget(sub_lbl)

        return card

    def _make_accuracy_chart(self):
        """Create bar chart for section accuracy."""
        fig = Figure(figsize=(8, 3), facecolor="#161b22")
        ax = fig.add_subplot(111)
        ax.set_facecolor("#161b22")

        scores = self.session_mgr.stats.get("section_scores", {})
        labels = []
        values = []
        colors_list = []

        for sec, sc in scores.items():
            pct = sc['correct'] / sc['total'] * 100 if sc['total'] > 0 else 0
            labels.append(sec[:15])
            values.append(pct)
            colors_list.append("#3fb950" if pct >= 70 else "#d29922" if pct >= 50 else "#f85149")

        if labels:
            bars = ax.bar(range(len(labels)), values, color=colors_list, alpha=0.8, edgecolor="none")
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=30, ha='right', color="#8b949e", fontsize=9)
            ax.set_ylim(0, 100)
            ax.set_ylabel("%", color="#8b949e", fontsize=10)
            ax.axhline(y=70, color="#1f6feb", linestyle="--", alpha=0.5, linewidth=1)
            ax.tick_params(colors="#8b949e")
            for spine in ax.spines.values():
                spine.set_color("#30363d")
            fig.tight_layout()

        canvas = FigureCanvas(fig)
        canvas.setFixedHeight(200)
        return canvas

    def _refresh(self):
        """Refresh the stats display."""
        # Clear and rebuild
        while self.content_layout.count():
            item = self.content_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._build_content()

    def _confirm_reset(self):
        """Confirm and reset progress."""
        from PyQt5.QtWidgets import QMessageBox
        reply = QMessageBox.question(
            self, "Sıfırla",
            "Tüm ilerlemenizi ve quiz geçmişinizi silmek istediğinizden emin misiniz?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            self.session_mgr.reset_progress()
            self._refresh()
