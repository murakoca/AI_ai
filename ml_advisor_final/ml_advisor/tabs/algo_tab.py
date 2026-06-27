"""
Tab 2 — Algoritma Seçimi & Tanı
Algoritmayı seç → veri uyumluluk analizi → tanı mesajları
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFrame, QScrollArea, QComboBox, QSizePolicy, QTextEdit
)
from PyQt5.QtCore import Qt, pyqtSignal
from core.algorithms import ALGORITHMS
from core.analyzer import analyze_dataset


class AlgoCard(QFrame):
    selected = pyqtSignal(str)

    def __init__(self, name: str, info: dict, parent=None):
        super().__init__(parent)
        self.name = name
        self.setObjectName("card")
        self.setCursor(Qt.PointingHandCursor)
        self._build(name, info)

    def _build(self, name, info):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(6)

        header = QHBoxLayout()
        group_colors = {
            "Regression": "#FF6B6B",
            "Classification": "#4ECDC4",
            "Classification / Regression": "#45B7D1",
            "Clustering": "#26de81",
        }
        color = group_colors.get(info["group"], "#8b949e")

        name_lbl = QLabel(name)
        name_lbl.setStyleSheet(f"color: #e6edf3; font-size: 14px; font-weight: bold;")
        header.addWidget(name_lbl)
        header.addStretch()

        group_lbl = QLabel(info["group"])
        group_lbl.setStyleSheet(f"""
            background: {color}22; color: {color};
            border: 1px solid {color}44;
            border-radius: 8px; padding: 2px 8px; font-size: 11px;
        """)
        header.addWidget(group_lbl)
        layout.addLayout(header)

        desc = QLabel(info["description"])
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #8b949e; font-size: 12px;")
        layout.addWidget(desc)

        param_count = len(info.get("params", {}))
        footer = QLabel(f"⚙ {param_count} parametre")
        footer.setStyleSheet("color: #30363d; font-size: 11px;")
        layout.addWidget(footer)

        self.setFixedHeight(120)

    def mousePressEvent(self, event):
        self.selected.emit(self.name)
        super().mousePressEvent(event)


class AlgorithmTab(QWidget):
    algo_selected = pyqtSignal(str)  # algo name

    def __init__(self, parent=None):
        super().__init__(parent)
        self.df = None
        self.target_col = None
        self.current_algo = None
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        hdr = QHBoxLayout()
        t = QLabel("🤖 Algoritma Seçimi")
        t.setObjectName("title")
        hdr.addWidget(t)
        hdr.addStretch()

        # Group filter
        self.group_combo = QComboBox()
        self.group_combo.addItems(["Tümü", "Regression", "Classification", "Clustering"])
        self.group_combo.currentTextChanged.connect(self._filter_cards)
        hdr.addWidget(self.group_combo)
        layout.addLayout(hdr)

        # Data status banner
        self.data_banner = QLabel("⚠ Önce 'Veri Analizi' sekmesinden veri yükleyin ve 'Algoritmaya Gönder'e basın.")
        self.data_banner.setStyleSheet("""
            background: #2d1f00; color: #d29922;
            border: 1px solid #9e6a0344;
            border-radius: 6px; padding: 8px 14px; font-size: 12px;
        """)
        layout.addWidget(self.data_banner)

        main = QHBoxLayout()
        main.setSpacing(12)

        # ── SOL: Algoritma kartları
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFixedWidth(380)

        self.cards_widget = QWidget()
        self.cards_layout = QVBoxLayout(self.cards_widget)
        self.cards_layout.setContentsMargins(0, 0, 8, 0)
        self.cards_layout.setSpacing(8)
        self._populate_cards()
        self.cards_layout.addStretch()
        left_scroll.setWidget(self.cards_widget)
        main.addWidget(left_scroll)

        # ── SAĞ: Tanı paneli
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)

        self.diag_widget = QWidget()
        self.diag_layout = QVBoxLayout(self.diag_widget)
        self.diag_layout.setContentsMargins(0, 0, 0, 0)
        self.diag_layout.setSpacing(10)
        self._build_diag_placeholder()
        right_scroll.setWidget(self.diag_widget)
        main.addWidget(right_scroll, 1)

        layout.addLayout(main, 1)

    def _populate_cards(self, group_filter="Tümü"):
        while self.cards_layout.count() > 1:
            item = self.cards_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        idx = 0
        for name, info in ALGORITHMS.items():
            if group_filter != "Tümü" and group_filter not in info["group"]:
                continue
            card = AlgoCard(name, info)
            card.selected.connect(self._on_algo_selected)
            self.cards_layout.insertWidget(idx, card)
            idx += 1

    def _filter_cards(self, group):
        self._populate_cards(group)

    def _build_diag_placeholder(self):
        ph = QLabel("← Bir algoritma seçin\n\nSeçtiğiniz algoritmanın veriye\nuyumluluk analizi burada görünür.")
        ph.setAlignment(Qt.AlignCenter)
        ph.setStyleSheet("color: #30363d; font-size: 15px; padding: 60px;")
        self.diag_layout.addWidget(ph)
        self.diag_layout.addStretch()

    def _clear_diag(self):
        while self.diag_layout.count():
            item = self.diag_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _on_algo_selected(self, name: str):
        self.current_algo = name
        self._run_diagnostics(name)
        self.algo_selected.emit(name)

    def set_data(self, df: pd.DataFrame, target_col: str):
        self.df = df
        self.target_col = target_col if target_col else None
        self.data_banner.setText(
            f"✅ Veri: {len(df)} satır × {len(df.columns)} sütun  |  "
            f"Hedef: {target_col if target_col else 'Seçilmedi'}"
        )
        self.data_banner.setStyleSheet("""
            background: #0f2d1a; color: #3fb950;
            border: 1px solid #23863644;
            border-radius: 6px; padding: 8px 14px; font-size: 12px;
        """)
        if self.current_algo:
            self._run_diagnostics(self.current_algo)

    def _run_diagnostics(self, algo_name: str):
        self._clear_diag()

        algo_info = ALGORITHMS.get(algo_name)
        if not algo_info:
            return

        # Algo header
        hdr_frame = QFrame()
        hdr_frame.setObjectName("card")
        hdr_l = QVBoxLayout(hdr_frame)
        hdr_l.setContentsMargins(16, 14, 16, 14)

        top = QHBoxLayout()
        name_lbl = QLabel(algo_name)
        name_lbl.setStyleSheet("color: #e6edf3; font-size: 17px; font-weight: bold;")
        top.addWidget(name_lbl)
        top.addStretch()
        hdr_l.addLayout(top)

        desc = QLabel(algo_info["description"])
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #8b949e; font-size: 13px;")
        hdr_l.addWidget(desc)
        self.diag_layout.addWidget(hdr_frame)

        # Veri gereksinimleri
        req = algo_info.get("data_requirements", {})
        req_frame = QFrame()
        req_frame.setObjectName("card")
        rl = QVBoxLayout(req_frame)
        rl.setContentsMargins(14, 12, 14, 12)
        rl.setSpacing(6)

        req_title = QLabel("📋 Veri Gereksinimleri")
        req_title.setObjectName("section")
        rl.addWidget(req_title)

        requirements = [
            ("Min. satır sayısı", str(req.get("min_rows", "—"))),
            ("Sayısal özellik zorunlu", "Evet" if req.get("numeric_features") else "Hayır"),
            ("Eksik veri kabul eder", "Evet" if req.get("handles_missing") else "Hayır"),
            ("Kategorik veri kabul eder", "Evet" if req.get("handles_categorical") else "Hayır"),
            ("Ölçeğe duyarlı", "Evet" if req.get("scale_sensitive") else "Hayır"),
            ("Aykırı değere duyarlı", "Evet" if req.get("outlier_sensitive") else "Hayır"),
            ("Çoklu bağlantıya duyarlı", "Evet" if req.get("multicollinearity_sensitive") else "Hayır"),
        ]
        for label, val in requirements:
            row = QHBoxLayout()
            lbl = QLabel(f"  {label}:")
            lbl.setStyleSheet("color: #8b949e; font-size: 12px;")
            lbl.setFixedWidth(220)
            row.addWidget(lbl)
            is_negative = val in ("Evet",) and label in (
                "Ölçeğe duyarlı", "Aykırı değere duyarlı", "Çoklu bağlantıya duyarlı"
            )
            color = "#f85149" if is_negative else "#3fb950" if val == "Evet" else "#8b949e"
            val_lbl = QLabel(val)
            val_lbl.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: bold;")
            row.addWidget(val_lbl)
            row.addStretch()
            rl.addLayout(row)

        self.diag_layout.addWidget(req_frame)

        # Tanı sonuçları (veri varsa)
        if self.df is not None:
            info = analyze_dataset(self.df, self.target_col)
            diagnostics = algo_info.get("diagnostics", [])

            errors = []
            warnings_list = []

            for diag in diagnostics:
                try:
                    if diag["check"](info):
                        msg = diag["message"](info)
                        fix = diag.get("fix", "")
                        if diag["severity"] == "error":
                            errors.append((msg, fix))
                        else:
                            warnings_list.append((msg, fix))
                except Exception:
                    pass

            diag_frame = QFrame()
            diag_frame.setObjectName("card")
            dl = QVBoxLayout(diag_frame)
            dl.setContentsMargins(14, 12, 14, 12)
            dl.setSpacing(8)

            diag_title = QLabel("🔍 Veri Uyumluluk Analizi")
            diag_title.setObjectName("section")
            dl.addWidget(diag_title)

            if not errors and not warnings_list:
                ok = QLabel("✅ Veri bu algoritma için uygun görünüyor!")
                ok.setStyleSheet("color: #3fb950; font-size: 13px; font-weight: bold; padding: 6px 0;")
                dl.addWidget(ok)
            else:
                for msg, fix in errors:
                    self._add_diag_item(dl, msg, fix, "error")
                for msg, fix in warnings_list:
                    self._add_diag_item(dl, msg, fix, "warning")

            self.diag_layout.addWidget(diag_frame)

        else:
            no_data = QLabel("ℹ Veri yüklendiğinde uyumluluk analizi burada görünecek.")
            no_data.setStyleSheet("color: #8b949e; font-size: 12px; padding: 8px;")
            self.diag_layout.addWidget(no_data)

        # Param etkileri özeti
        effects = algo_info.get("param_effects", {})
        if effects:
            eff_frame = QFrame()
            eff_frame.setObjectName("card")
            el = QVBoxLayout(eff_frame)
            el.setContentsMargins(14, 12, 14, 12)
            el.setSpacing(6)
            eff_title = QLabel("⚙ Parametre Etkileri Özeti")
            eff_title.setObjectName("section")
            el.addWidget(eff_title)
            for param, effect in effects.items():
                p_lbl = QLabel(f"  • {param}:")
                p_lbl.setStyleSheet("color: #58a6ff; font-size: 12px; font-weight: bold;")
                el.addWidget(p_lbl)
                e_lbl = QLabel(f"    {effect}")
                e_lbl.setWordWrap(True)
                e_lbl.setStyleSheet("color: #8b949e; font-size: 12px;")
                el.addWidget(e_lbl)
            self.diag_layout.addWidget(eff_frame)

        # Algoritmaya git butonu
        go_btn = QPushButton(f"▶ '{algo_name}' ile Devam Et →")
        go_btn.setObjectName("primary")
        go_btn.setFixedHeight(40)
        go_btn.clicked.connect(lambda: self.algo_selected.emit(algo_name))
        self.diag_layout.addWidget(go_btn)
        self.diag_layout.addStretch()

    def _add_diag_item(self, parent_layout, msg: str, fix: str, severity: str):
        item_frame = QFrame()
        bg = "#2d0f0e" if severity == "error" else "#2d1f00"
        border = "#da363344" if severity == "error" else "#9e6a0344"
        item_frame.setStyleSheet(f"background: {bg}; border: 1px solid {border}; border-radius: 6px;")
        il = QVBoxLayout(item_frame)
        il.setContentsMargins(12, 8, 12, 8)
        il.setSpacing(4)

        msg_lbl = QLabel(msg)
        msg_lbl.setWordWrap(True)
        msg_lbl.setStyleSheet("color: #e6edf3; font-size: 12px;")
        il.addWidget(msg_lbl)

        if fix:
            fix_lbl = QLabel(f"💡 Çözüm: {fix}")
            fix_lbl.setWordWrap(True)
            fix_lbl.setStyleSheet("color: #3fb950; font-size: 11px;")
            il.addWidget(fix_lbl)

        parent_layout.addWidget(item_frame)
