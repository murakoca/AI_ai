"""
Tab 1 — Veri Analizi
CSV/Excel yükle veya demo seç → profil, kalite skoru, otomatik düzelt
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFrame, QScrollArea, QComboBox, QFileDialog, QTableWidget,
    QTableWidgetItem, QProgressBar, QTextEdit, QSplitter, QSizePolicy,
    QHeaderView
)
from PyQt5.QtCore import Qt, pyqtSignal, QThread
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.analyzer import analyze_dataset, suggest_fixes, get_data_quality_score
from core.algorithms import DEMO_DATASETS


class DataLoadThread(QThread):
    """
    Desteklenen formatlar: CSV, TSV, Excel, Parquet, JSON, JSONL, SQLite/DB
    """
    finished = pyqtSignal(object, str)  # df, error

    def __init__(self, path):
        super().__init__()
        self.path = path

    def run(self):
        try:
            p = self.path.lower()
            if p.endswith(".csv"):
                df = pd.read_csv(self.path)
            elif p.endswith(".tsv") or p.endswith(".txt"):
                df = pd.read_csv(self.path, sep="\t")
            elif p.endswith((".xlsx", ".xls", ".xlsm")):
                df = pd.read_excel(self.path)
            elif p.endswith(".parquet"):
                df = pd.read_parquet(self.path)
            elif p.endswith(".jsonl") or p.endswith(".ndjson"):
                df = pd.read_json(self.path, lines=True)
            elif p.endswith(".json"):
                df = pd.read_json(self.path)
            elif p.endswith((".db", ".sqlite", ".sqlite3")):
                import sqlite3
                con = sqlite3.connect(self.path)
                tables = pd.read_sql("SELECT name FROM sqlite_master WHERE type='table'", con)
                if len(tables) == 0:
                    self.finished.emit(None, "SQLite dosyasında tablo bulunamadı.")
                    return
                table = tables["name"].iloc[0]
                df = pd.read_sql(f"SELECT * FROM '{table}'", con)
                con.close()
            else:
                ext = os.path.splitext(self.path)[1]
                self.finished.emit(None,
                    f"Desteklenmeyen format: {ext}\n"
                    "Desteklenenler: .csv .tsv .xlsx .xls .parquet .json .jsonl .db .sqlite")
                return
            self.finished.emit(df, "")
        except Exception as e:
            self.finished.emit(None, str(e))


class DataTab(QWidget):
    data_ready = pyqtSignal(object, str)  # df, target_col

    def __init__(self, parent=None):
        super().__init__(parent)
        self.df = None
        self.df_fixed = None
        self.target_col = None
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # ── Başlık
        hdr = QHBoxLayout()
        t = QLabel("📊 Veri Analizi")
        t.setObjectName("title")
        hdr.addWidget(t)
        hdr.addStretch()
        layout.addLayout(hdr)

        splitter = QSplitter(Qt.Horizontal)

        # ── SOL: Yükleme + kontroller
        left = QFrame()
        left.setObjectName("panel")
        left.setFixedWidth(300)
        ll = QVBoxLayout(left)
        ll.setContentsMargins(12, 12, 12, 12)
        ll.setSpacing(10)

        # Demo seçimi
        demo_lbl = QLabel("🎓 Demo Veri Seti")
        demo_lbl.setObjectName("section")
        ll.addWidget(demo_lbl)

        self.demo_combo = QComboBox()
        self.demo_combo.addItem("— Seçin —")
        for name in DEMO_DATASETS:
            self.demo_combo.addItem(name)
        ll.addWidget(self.demo_combo)

        load_demo_btn = QPushButton("▶ Demo Yükle")
        load_demo_btn.setObjectName("primary")
        load_demo_btn.clicked.connect(self._load_demo)
        ll.addWidget(load_demo_btn)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #30363d;")
        ll.addWidget(sep)

        # Dosya yükleme
        file_lbl = QLabel("📁 Dosya Yükle (CSV/Excel/Parquet/JSON/SQLite)")
        file_lbl.setObjectName("section")
        ll.addWidget(file_lbl)

        upload_btn = QPushButton("📂 Dosya Seç")
        upload_btn.clicked.connect(self._browse_file)
        ll.addWidget(upload_btn)

        self.file_label = QLabel("Dosya seçilmedi")
        self.file_label.setStyleSheet("color: #8b949e; font-size: 11px;")
        self.file_label.setWordWrap(True)
        ll.addWidget(self.file_label)

        sep2 = QFrame()
        sep2.setFrameShape(QFrame.HLine)
        sep2.setStyleSheet("color: #30363d;")
        ll.addWidget(sep2)

        # Hedef sütun
        target_lbl = QLabel("🎯 Hedef Sütun (Y)")
        target_lbl.setObjectName("section")
        ll.addWidget(target_lbl)

        self.target_combo = QComboBox()
        self.target_combo.addItem("— Seçin —")
        self.target_combo.currentTextChanged.connect(self._on_target_changed)
        ll.addWidget(self.target_combo)

        target_hint = QLabel("Clustering algoritmalarında hedef seçmeyin.")
        target_hint.setStyleSheet("color: #8b949e; font-size: 11px;")
        target_hint.setWordWrap(True)
        ll.addWidget(target_hint)

        sep3 = QFrame()
        sep3.setFrameShape(QFrame.HLine)
        sep3.setStyleSheet("color: #30363d;")
        ll.addWidget(sep3)

        # Otomatik düzelt
        fix_lbl = QLabel("🔧 Otomatik Düzeltme")
        fix_lbl.setObjectName("section")
        ll.addWidget(fix_lbl)

        self.fix_btn = QPushButton("⚡ Otomatik Düzelt")
        self.fix_btn.setObjectName("success")
        self.fix_btn.setEnabled(False)
        self.fix_btn.clicked.connect(self._auto_fix)
        ll.addWidget(self.fix_btn)

        self.fix_log = QTextEdit()
        self.fix_log.setReadOnly(True)
        self.fix_log.setMaximumHeight(120)
        self.fix_log.setPlaceholderText("Düzeltme raporu burada görünür...")
        ll.addWidget(self.fix_log)

        ll.addStretch()

        # Algoritmaya gönder butonu
        self.send_btn = QPushButton("➡ Algoritmaya Gönder")
        self.send_btn.setObjectName("primary")
        self.send_btn.setEnabled(False)
        self.send_btn.clicked.connect(self._send_to_algo)
        ll.addWidget(self.send_btn)

        splitter.addWidget(left)

        # ── SAĞ: Profil + tablo
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)

        self.right = QWidget()
        self.right_layout = QVBoxLayout(self.right)
        self.right_layout.setContentsMargins(12, 0, 0, 0)
        self.right_layout.setSpacing(12)

        self._build_placeholder()
        right_scroll.setWidget(self.right)
        splitter.addWidget(right_scroll)
        splitter.setSizes([300, 900])

        layout.addWidget(splitter, 1)

        # Status
        self.status_lbl = QLabel("Veri yükleyin veya demo seçin.")
        self.status_lbl.setStyleSheet("color: #8b949e; font-size: 12px;")
        layout.addWidget(self.status_lbl)

    def _build_placeholder(self):
        ph = QLabel("📊 Veri yüklendiğinde burada analiz gösterilecek")
        ph.setAlignment(Qt.AlignCenter)
        ph.setStyleSheet("color: #30363d; font-size: 16px; padding: 60px;")
        self.right_layout.addWidget(ph)

    def _clear_right(self):
        while self.right_layout.count():
            item = self.right_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _load_demo(self):
        name = self.demo_combo.currentText()
        if name == "— Seçin —":
            return
        info = DEMO_DATASETS[name]
        try:
            loader_str = info["loader"]
            module_path, fn_name = loader_str.rsplit(".", 1)
            import importlib
            mod = importlib.import_module(module_path)
            fn = getattr(mod, fn_name)
            dataset = fn()
            df = pd.DataFrame(dataset.data, columns=dataset.feature_names if hasattr(dataset, "feature_names") else None)
            if hasattr(dataset, "target"):
                target_name = "target"
                df[target_name] = dataset.target
            self.df = df
            self.df_fixed = None
            self._on_data_loaded(name)
        except Exception as e:
            self.status_lbl.setText(f"❌ Demo yüklenemedi: {e}")

    def _browse_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Veri Dosyası Seç", "", "Veri Dosyaları (*.csv *.xlsx *.xls)"
        )
        if not path:
            return
        self.file_label.setText(os.path.basename(path))
        self.status_lbl.setText("⏳ Yükleniyor...")
        self._load_thread = DataLoadThread(path)
        self._load_thread.finished.connect(self._on_file_loaded)
        self._load_thread.start()

    def _on_file_loaded(self, df, error):
        if error:
            self.status_lbl.setText(f"❌ {error}")
            return
        self.df = df
        self.df_fixed = None
        self._on_data_loaded("yüklenen dosya")

    def _on_data_loaded(self, source: str):
        df = self.df
        # Populate target combo
        self.target_combo.blockSignals(True)
        self.target_combo.clear()
        self.target_combo.addItem("— Seçin —")
        for col in df.columns:
            self.target_combo.addItem(col)
        # Auto-select last column as default target
        if len(df.columns) > 0:
            self.target_combo.setCurrentText(df.columns[-1])
        self.target_combo.blockSignals(False)
        self.target_col = df.columns[-1] if len(df.columns) > 0 else None

        self.fix_btn.setEnabled(True)
        self.send_btn.setEnabled(True)
        self.status_lbl.setText(f"✅ {source}: {len(df)} satır × {len(df.columns)} sütun yüklendi.")
        self._build_profile()

    def _on_target_changed(self, col):
        if col == "— Seçin —":
            self.target_col = None
        else:
            self.target_col = col
        if self.df is not None:
            self._build_profile()

    def _build_profile(self):
        self._clear_right()
        df = self.df_fixed if self.df_fixed is not None else self.df
        info = analyze_dataset(df, self.target_col)
        scores = get_data_quality_score(info)

        # ── Kalite skoru kartları
        score_frame = QFrame()
        score_frame.setObjectName("card")
        sf_layout = QVBoxLayout(score_frame)
        sf_layout.setContentsMargins(14, 12, 14, 12)
        sf_layout.setSpacing(8)

        sh = QHBoxLayout()
        sl = QLabel("🏆 Veri Kalite Skoru")
        sl.setObjectName("section")
        sh.addWidget(sl)
        overall_lbl = QLabel(f"{scores['overall']}/100")
        color = "#3fb950" if scores["overall"] >= 70 else "#d29922" if scores["overall"] >= 50 else "#f85149"
        overall_lbl.setStyleSheet(f"color: {color}; font-size: 18px; font-weight: bold;")
        sh.addStretch()
        sh.addWidget(overall_lbl)
        sf_layout.addLayout(sh)

        score_items = [
            ("Eksiksizlik", scores["completeness"]),
            ("Veri Hacmi", scores["volume"]),
            ("Ölçek Tutarlılığı", scores["scale_consistency"]),
            ("Çoklu Bağlantı", scores["collinearity"]),
            ("Aykırı Değer Temizliği", scores["outlier_cleanliness"]),
        ]
        for name, val in score_items:
            row = QHBoxLayout()
            lbl = QLabel(name)
            lbl.setStyleSheet("color: #8b949e; font-size: 12px;")
            lbl.setFixedWidth(200)
            row.addWidget(lbl)
            bar = QProgressBar()
            bar.setMaximum(100)
            bar.setValue(int(val))
            bar.setFixedHeight(7)
            bar.setTextVisible(False)
            c = "#238636" if val >= 70 else "#9e6a03" if val >= 50 else "#da3633"
            bar.setStyleSheet(f"QProgressBar{{background:#21262d;border:none;border-radius:3px;}} QProgressBar::chunk{{background:{c};border-radius:3px;}}")
            row.addWidget(bar)
            val_lbl = QLabel(f"{int(val)}")
            val_lbl.setStyleSheet(f"color: {c}; font-size: 11px; min-width: 28px;")
            val_lbl.setAlignment(Qt.AlignRight)
            row.addWidget(val_lbl)
            sf_layout.addLayout(row)

        self.right_layout.addWidget(score_frame)

        # ── Özet istatistik kartları
        stat_row = QHBoxLayout()
        stat_row.setSpacing(10)

        for icon, val, lbl_text, color in [
            ("📐", f"{info['n_rows']}", "Satır", "#1f6feb"),
            ("📋", f"{info['n_features']}", "Özellik", "#8854d0"),
            ("⚠", f"%{info['missing_pct']:.1f}", "Eksik", "#da3633" if info["missing_pct"] > 5 else "#3fb950"),
            ("🔢", f"{info['dtype_summary']['numeric']}", "Sayısal", "#2BCBBA"),
            ("🔤", f"{info['cat_cols']}", "Kategorik", "#FD9644"),
            ("📍", f"%{info.get('outlier_pct',0):.1f}", "Aykırı", "#d29922" if info.get("outlier_pct",0) > 3 else "#3fb950"),
        ]:
            card = QFrame()
            card.setObjectName("card")
            card.setFixedHeight(80)
            cl = QVBoxLayout(card)
            cl.setContentsMargins(10, 8, 10, 8)
            v = QLabel(val)
            v.setStyleSheet(f"color: {color}; font-size: 18px; font-weight: bold;")
            v.setAlignment(Qt.AlignCenter)
            cl.addWidget(v)
            l = QLabel(f"{icon} {lbl_text}")
            l.setStyleSheet("color: #8b949e; font-size: 11px;")
            l.setAlignment(Qt.AlignCenter)
            cl.addWidget(l)
            stat_row.addWidget(card)

        self.right_layout.addLayout(stat_row)

        # ── Hedef analizi
        if self.target_col and self.target_col in df.columns:
            tgt_frame = QFrame()
            tgt_frame.setObjectName("card")
            tl = QVBoxLayout(tgt_frame)
            tl.setContentsMargins(14, 10, 14, 10)
            tgt_title = QLabel(f"🎯 Hedef: {self.target_col}")
            tgt_title.setObjectName("section")
            tl.addWidget(tgt_title)

            if info.get("target_type") == "categorical":
                cc = info.get("class_counts", {})
                imb = info.get("class_imbalance", 1)
                row = QHBoxLayout()
                row.addWidget(QLabel(f"Sınıf sayısı: {info.get('n_classes', '?')}"))
                imb_lbl = QLabel(f"Dengesizlik oranı: {imb:.1f}x")
                imb_lbl.setStyleSheet(f"color: {'#f85149' if imb > 5 else '#d29922' if imb > 2 else '#3fb950'};")
                row.addWidget(imb_lbl)
                row.addStretch()
                tl.addLayout(row)
                dist_str = "  ".join([f"{k}: {v}" for k, v in list(cc.items())[:8]])
                tl.addWidget(QLabel(dist_str))
            else:
                row = QHBoxLayout()
                for lbl, val in [("Ort:", f"{info.get('target_mean',0):.3g}"),
                                   ("Std:", f"{info.get('target_std',0):.3g}"),
                                   ("Çarpıklık:", f"{info.get('target_skew',0):.2f}")]:
                    row.addWidget(QLabel(f"{lbl} {val}"))
                    row.addSpacing(16)
                row.addStretch()
                tl.addLayout(row)
            self.right_layout.addWidget(tgt_frame)

        # ── Yüksek korelasyon uyarısı
        if info.get("high_corr_pairs"):
            corr_frame = QFrame()
            corr_frame.setObjectName("card")
            corrl = QVBoxLayout(corr_frame)
            corrl.setContentsMargins(14, 10, 14, 10)
            corrl.addWidget(QLabel("⚠ Yüksek Korelasyonlu Çiftler (>0.7):"))
            for a, b, v in info["high_corr_pairs"][:3]:
                lbl = QLabel(f"  • {a}  ↔  {b}  →  {v:.3f}")
                lbl.setStyleSheet("color: #d29922; font-size: 12px;")
                corrl.addWidget(lbl)
            self.right_layout.addWidget(corr_frame)

        # ── Dağılım grafiği
        self._add_distribution_chart(df, info)

        # ── Veri önizleme tablosu
        self._add_preview_table(df)

        self.right_layout.addStretch()

    def _add_distribution_chart(self, df, info):
        num_cols = info["num_cols"][:6]  # max 6
        if not num_cols:
            return

        fig = Figure(figsize=(8, 2.5), facecolor="#161b22")
        n = len(num_cols)
        for i, col in enumerate(num_cols):
            ax = fig.add_subplot(1, n, i + 1)
            ax.set_facecolor("#161b22")
            data = df[col].dropna()
            ax.hist(data, bins=20, color="#1f6feb", alpha=0.8, edgecolor="none")
            ax.set_title(col[:14], color="#8b949e", fontsize=9)
            ax.tick_params(colors="#8b949e", labelsize=7)
            for spine in ax.spines.values():
                spine.set_color("#30363d")
        fig.tight_layout(pad=0.5)

        canvas = FigureCanvas(fig)
        canvas.setFixedHeight(180)

        chart_frame = QFrame()
        chart_frame.setObjectName("card")
        cl = QVBoxLayout(chart_frame)
        cl.setContentsMargins(10, 8, 10, 8)
        lbl = QLabel("📈 Özellik Dağılımları")
        lbl.setObjectName("section")
        cl.addWidget(lbl)
        cl.addWidget(canvas)
        self.right_layout.addWidget(chart_frame)

    def _add_preview_table(self, df):
        frame = QFrame()
        frame.setObjectName("card")
        fl = QVBoxLayout(frame)
        fl.setContentsMargins(10, 8, 10, 8)
        fl.setSpacing(6)
        lbl = QLabel(f"📋 Veri Önizleme (ilk 5 satır) — {len(df)} satır × {len(df.columns)} sütun")
        lbl.setObjectName("section")
        fl.addWidget(lbl)

        preview = df.head(5)
        table = QTableWidget(len(preview), len(preview.columns))
        table.setHorizontalHeaderLabels(list(preview.columns))
        table.setFixedHeight(160)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)

        for r in range(len(preview)):
            for c, col in enumerate(preview.columns):
                val = str(preview.iloc[r, c])
                item = QTableWidgetItem(val)
                if col == self.target_col:
                    item.setBackground(__import__("PyQt5.QtGui", fromlist=["QColor"]).QColor("#1f6feb22"))
                table.setItem(r, c, item)

        fl.addWidget(table)
        self.right_layout.addWidget(frame)

    def _auto_fix(self):
        if self.df is None:
            return
        df_fixed, fixes = suggest_fixes(self.df, self.target_col)
        self.df_fixed = df_fixed
        self.fix_log.setPlainText("\n".join(fixes) if fixes else "✅ Düzeltme gerektiren sorun bulunamadı.")
        self.status_lbl.setText(f"✅ Otomatik düzeltme tamamlandı — {len(fixes)} işlem yapıldı.")
        self._build_profile()

    def _send_to_algo(self):
        df = self.df_fixed if self.df_fixed is not None else self.df
        if df is not None:
            self.data_ready.emit(df, self.target_col or "")
