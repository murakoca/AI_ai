"""
Step panel widgets — one class per ML pipeline step.
Each panel emits step_completed when ready to proceed.
"""
import os
from typing import Optional

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QScrollArea, QButtonGroup, QLineEdit, QFileDialog,
    QGroupBox, QCheckBox, QComboBox, QSplitter, QSpinBox,
    QDoubleSpinBox, QListWidget, QListWidgetItem, QTabWidget,
    QProgressBar, QTextEdit, QFrame, QGridLayout
)
from PyQt6.QtCore import Qt, pyqtSignal, QThread, pyqtSlot
from PyQt6.QtGui import QFont

from core.state_manager import (StateManager, ProjectStep, MLTask, Framework,
                                 DataConfig, ModelConfig, TrainingConfig)
from core.code_generator import CodeGenerator
from core.step_explainer import get_step_explanation, get_step_summary
from ui.widgets import (COLORS, STYLESHEET, CodeEditor, MarkdownViewer,
                        LabeledSlider, MetricCard, InfoBanner, SectionHeader, OptionCard)


# ── Base Panel ────────────────────────────────────────────────────────────────

class BasePanel(QWidget):
    step_completed = pyqtSignal()
    request_next   = pyqtSignal()

    def __init__(self, step: ProjectStep, parent=None):
        super().__init__(parent)
        self.step = step
        self.sm = StateManager()
        self._build_ui()

    def _build_ui(self):
        """Override in subclasses."""
        pass

    def refresh(self):
        """Called when panel becomes active."""
        pass


# ── Welcome Panel ─────────────────────────────────────────────────────────────

class WelcomePanel(BasePanel):
    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(20)

        icon = QLabel("🧠")
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon.setStyleSheet("font-size: 64px;")
        layout.addWidget(icon)

        title = QLabel("ML Wizard")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet(f"font-size: 36px; font-weight: bold; color: {COLORS['accent']};")
        layout.addWidget(title)

        sub = QLabel("Adım adım makine öğrenmesi projesi oluşturucu\nscikit-learn · PyTorch · TensorFlow")
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 15px;")
        layout.addWidget(sub)

        # Feature pills
        feats = QHBoxLayout()
        feats.setAlignment(Qt.AlignmentFlag.AlignCenter)
        for feat in ["🎯 Görev Seçimi", "📂 Veri Yükleme", "🏗️ Model Tasarımı",
                     "🚂 Eğitim", "🔧 Fine-Tuning", "🔬 HPO"]:
            pill = QLabel(feat)
            pill.setStyleSheet(f"""
                background: {COLORS['surface2']}; border: 1px solid {COLORS['border']};
                border-radius: 12px; padding: 4px 12px;
                color: {COLORS['text_muted']}; font-size: 12px;
            """)
            feats.addWidget(pill)
        layout.addLayout(feats)

        # Project name
        name_box = QGroupBox("Proje Adı")
        name_box.setMaximumWidth(400)
        name_lay = QVBoxLayout(name_box)
        self.project_name = QLineEdit("ml_project")
        self.project_name.setPlaceholderText("Projenize bir ad verin")
        name_lay.addWidget(self.project_name)
        layout.addWidget(name_box, alignment=Qt.AlignmentFlag.AlignCenter)

        start_btn = QPushButton("🚀  Projeye Başla")
        start_btn.setObjectName("primary")
        start_btn.setMinimumHeight(48)
        start_btn.setMaximumWidth(300)
        start_btn.clicked.connect(self._start)
        layout.addWidget(start_btn, alignment=Qt.AlignmentFlag.AlignCenter)

    def _start(self):
        self.sm.update(project_name=self.project_name.text() or "ml_project")
        self.step_completed.emit()


# ── Task Selection Panel ───────────────────────────────────────────────────────

class TaskSelectionPanel(BasePanel):
    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: options
        left = QWidget()
        left_lay = QVBoxLayout(left)
        left_lay.setContentsMargins(0, 0, 8, 0)

        left_lay.addWidget(SectionHeader("🎯 Görev Seçimi",
                                          "Çözmek istediğiniz ML problemini seçin"))

        self.btn_group = QButtonGroup(self)
        self.btn_group.setExclusive(True)

        tasks = [
            (MLTask.REGRESSION,               "📈", "Regression",
             "Sürekli sayısal değer tahmini (fiyat, sıcaklık, satış)"),
            (MLTask.BINARY_CLASSIFICATION,    "🔵", "Binary Classification",
             "İki sınıf arasında karar (spam/değil, hasta/sağlıklı)"),
            (MLTask.MULTICLASS_CLASSIFICATION,"🎨", "Multiclass Classification",
             "Birden fazla kategori (el yazısı, tür tanıma)"),
            (MLTask.CLUSTERING,               "🔮", "Clustering",
             "Etiketsiz gruplama (müşteri segmentasyonu)"),
            (MLTask.IMAGE_CLASSIFICATION,     "🖼️", "Image Classification",
             "Görüntü sınıflandırma (CNN önerilir)"),
            (MLTask.NLP_TEXT_CLASSIFICATION,  "📝", "NLP / Text Classification",
             "Duygu analizi, konu sınıflandırma"),
            (MLTask.TIME_SERIES,              "⏱️", "Time Series",
             "Zaman serisi tahmini (LSTM, Prophet)"),
        ]
        self._task_btns = {}
        for task, icon, name, desc in tasks:
            btn = OptionCard(name, desc, icon)
            btn.clicked.connect(lambda checked, t=task: self._on_task_select(t))
            self.btn_group.addButton(btn)
            left_lay.addWidget(btn)
            self._task_btns[task] = btn

        left_lay.addStretch()

        self.next_btn = QPushButton("Devam →")
        self.next_btn.setObjectName("primary")
        self.next_btn.setEnabled(False)
        self.next_btn.clicked.connect(self.step_completed.emit)
        left_lay.addWidget(self.next_btn)

        # Right: explanation
        right = QWidget()
        right_lay = QVBoxLayout(right)
        right_lay.setContentsMargins(8, 0, 0, 0)
        self.explanation = MarkdownViewer()
        self.explanation.set_markdown(get_step_explanation(ProjectStep.TASK_SELECTION))
        right_lay.addWidget(self.explanation)

        self.splitter.addWidget(left)
        self.splitter.addWidget(right)
        self.splitter.setSizes([380, 500])
        layout.addWidget(self.splitter)

    def _on_task_select(self, task: MLTask):
        self.sm.update(task=task)
        self.next_btn.setEnabled(True)
        # Show task-specific note
        notes = {
            MLTask.IMAGE_CLASSIFICATION:    "⚠️ Görüntü sınıflandırma için PyTorch veya TensorFlow önerilir.",
            MLTask.NLP_TEXT_CLASSIFICATION: "⚠️ NLP için PyTorch + Transformers veya TF önerilir.",
            MLTask.TIME_SERIES:             "⚠️ Zaman serisi için PyTorch (LSTM) önerilir.",
        }
        if task in notes:
            self.explanation.set_markdown(get_step_explanation(ProjectStep.TASK_SELECTION) +
                                          f"\n\n> **Not**: {notes[task]}")


# ── Framework Selection Panel ──────────────────────────────────────────────────

class FrameworkSelectionPanel(BasePanel):
    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        left = QWidget()
        left_lay = QVBoxLayout(left)
        left_lay.setContentsMargins(0, 0, 8, 0)
        left_lay.addWidget(SectionHeader("⚙️ Framework Seçimi",
                                          "Hangi kütüphane ile proje oluşturulsun?"))

        self.btn_group = QButtonGroup(self)
        self.btn_group.setExclusive(True)
        frameworks = [
            (Framework.SKLEARN,     "🔧", "scikit-learn",
             "Klasik ML • Küçük-orta veri • Hızlı prototip"),
            (Framework.PYTORCH,     "🔥", "PyTorch",
             "Derin öğrenme • Araştırma • GPU desteği • Esnek"),
            (Framework.TENSORFLOW,  "🌊", "TensorFlow / Keras",
             "Üretim • Dağıtım • TensorBoard • TFLite"),
        ]
        self._fw_btns = {}
        for fw, icon, name, desc in frameworks:
            btn = OptionCard(name, desc, icon)
            btn.clicked.connect(lambda checked, f=fw: self._on_fw_select(f))
            self.btn_group.addButton(btn)
            left_lay.addWidget(btn)
            self._fw_btns[fw] = btn

        left_lay.addStretch()
        self.next_btn = QPushButton("Devam →")
        self.next_btn.setObjectName("primary")
        self.next_btn.setEnabled(False)
        self.next_btn.clicked.connect(self.step_completed.emit)
        left_lay.addWidget(self.next_btn)

        right = QWidget()
        right_lay = QVBoxLayout(right)
        right_lay.setContentsMargins(8, 0, 0, 0)
        self.explanation = MarkdownViewer()
        self.explanation.set_markdown(get_step_explanation(ProjectStep.FRAMEWORK_SELECTION))
        right_lay.addWidget(self.explanation)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([350, 530])
        layout.addWidget(splitter)

    def _on_fw_select(self, fw: Framework):
        self.sm.update(framework=fw)
        self.next_btn.setEnabled(True)
        # Compatibility warning
        task = self.sm.state.task
        if task == MLTask.IMAGE_CLASSIFICATION and fw == Framework.SKLEARN:
            self.explanation.set_markdown(
                get_step_explanation(ProjectStep.FRAMEWORK_SELECTION) +
                "\n\n> ⚠️ **Uyarı**: Görüntü sınıflandırma için scikit-learn sınırlı destek sunar. PyTorch veya TF önerilir.")

    def refresh(self):
        task = self.sm.state.task
        if task:
            # Auto-highlight recommended
            if task in (MLTask.IMAGE_CLASSIFICATION, MLTask.NLP_TEXT_CLASSIFICATION, MLTask.TIME_SERIES):
                self._fw_btns[Framework.PYTORCH].setChecked(True)
                self._on_fw_select(Framework.PYTORCH)


# ── Data Loading Panel ─────────────────────────────────────────────────────────

class DataLoadingPanel(BasePanel):
    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.addWidget(SectionHeader("📂 Veri Yükleme",
                                        "Veri dosyanızı ve hedef sütunu belirtin"))

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: data inputs
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_w = QWidget()
        left_lay = QVBoxLayout(left_w)
        left_lay.setSpacing(10)

        # File selector
        file_box = QGroupBox("Veri Dosyası")
        file_lay = QHBoxLayout(file_box)
        self.file_path_edit = QLineEdit()
        self.file_path_edit.setPlaceholderText("CSV / Excel / JSON dosya yolu...")
        browse_btn = QPushButton("📁 Gözat")
        browse_btn.clicked.connect(self._browse_file)
        file_lay.addWidget(self.file_path_edit)
        file_lay.addWidget(browse_btn)
        left_lay.addWidget(file_box)

        # Load button
        load_btn = QPushButton("📊 Veriyi Yükle ve Analiz Et")
        load_btn.setObjectName("primary")
        load_btn.clicked.connect(self._load_data)
        left_lay.addWidget(load_btn)

        # Data info
        self.data_info = InfoBanner("Henüz dosya seçilmedi.", "info")
        left_lay.addWidget(self.data_info)

        # Column selector
        col_box = QGroupBox("Sütun Seçimi")
        col_lay = QVBoxLayout(col_box)

        lbl_row = QHBoxLayout()
        lbl_row.addWidget(QLabel("Hedef Sütun (Label):"))
        self.label_combo = QComboBox()
        lbl_row.addWidget(self.label_combo)
        col_lay.addLayout(lbl_row)

        col_lay.addWidget(QLabel("Özellik Sütunları (Feature):"))
        self.feature_list = QListWidget()
        self.feature_list.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        self.feature_list.setMaximumHeight(180)
        col_lay.addWidget(self.feature_list)

        sel_row = QHBoxLayout()
        sel_all = QPushButton("Tümünü Seç")
        sel_all.clicked.connect(self.feature_list.selectAll)
        desel_all = QPushButton("Seçimi Kaldır")
        desel_all.clicked.connect(self.feature_list.clearSelection)
        sel_row.addWidget(sel_all)
        sel_row.addWidget(desel_all)
        col_lay.addLayout(sel_row)
        left_lay.addWidget(col_box)

        # Dtype warnings
        self.dtype_box = QGroupBox("Veri Tipi Analizi")
        self.dtype_lay = QVBoxLayout(self.dtype_box)
        self.dtype_box.setVisible(False)
        left_lay.addWidget(self.dtype_box)

        # Missing value handling
        miss_box = QGroupBox("Eksik Değer Stratejisi")
        miss_lay = QHBoxLayout(miss_box)
        miss_lay.addWidget(QLabel("Strateji:"))
        self.missing_combo = QComboBox()
        self.missing_combo.addItems(["mean", "median", "mode", "drop_rows", "zero", "forward_fill"])
        miss_lay.addWidget(self.missing_combo)
        left_lay.addWidget(miss_box)

        left_lay.addStretch()

        self.next_btn = QPushButton("Devam →")
        self.next_btn.setObjectName("primary")
        self.next_btn.setEnabled(False)
        self.next_btn.clicked.connect(self._confirm_data)
        left_lay.addWidget(self.next_btn)

        left_scroll.setWidget(left_w)

        # Right: explanation + data preview
        right = QWidget()
        right_lay = QVBoxLayout(right)
        right_lay.setContentsMargins(8, 0, 0, 0)

        tabs = QTabWidget()
        self.explanation_view = MarkdownViewer()
        self.explanation_view.set_markdown(get_step_explanation(ProjectStep.DATA_LOADING))
        tabs.addTab(self.explanation_view, "📖 Açıklama")

        self.preview_edit = QTextEdit()
        self.preview_edit.setReadOnly(True)
        self.preview_edit.setFont(QFont("Consolas", 10))
        tabs.addTab(self.preview_edit, "👁️ Önizleme")

        self.code_view = CodeEditor()
        tabs.addTab(self.code_view, "💻 Üretilen Kod")

        right_lay.addWidget(tabs)
        self.tabs = tabs

        splitter.addWidget(left_scroll)
        splitter.addWidget(right)
        splitter.setSizes([380, 500])
        layout.addWidget(splitter)

        self._df = None

    def _browse_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Veri Dosyası Seç", "",
            "Veri Dosyaları (*.csv *.xlsx *.xls *.json *.parquet);;Tümü (*)"
        )
        if path:
            self.file_path_edit.setText(path)

    def _load_data(self):
        path = self.file_path_edit.text().strip()
        if not path or not os.path.exists(path):
            self.data_info.findChild(QLabel).setText("❌ Geçersiz dosya yolu!")
            return
        try:
            import pandas as pd
            if path.endswith(".csv"):
                df = pd.read_csv(path)
            elif path.endswith((".xlsx", ".xls")):
                df = pd.read_excel(path)
            elif path.endswith(".json"):
                df = pd.read_json(path)
            elif path.endswith(".parquet"):
                df = pd.read_parquet(path)
            else:
                df = pd.read_csv(path)

            self._df = df
            self._populate_columns(df)
            self._analyze_dtypes(df)

            # Update info
            missing = df.isnull().sum().sum()
            miss_pct = missing / (df.shape[0] * df.shape[1]) * 100
            info_text = (f"✅ Yüklendi: {df.shape[0]:,} satır, {df.shape[1]} sütun | "
                         f"Eksik: {missing} (%{miss_pct:.1f})")
            self.data_info.findChild(QLabel).setText(info_text)

            # Preview
            self.preview_edit.setPlainText(
                f"Şekil: {df.shape}\n\n"
                f"Sütunlar: {list(df.columns)}\n\n"
                f"İlk 5 satır:\n{df.head().to_string()}\n\n"
                f"İstatistikler:\n{df.describe().to_string()}"
            )
            self.tabs.setCurrentIndex(1)
            self.next_btn.setEnabled(True)

            # Update state
            dc = self.sm.state.data_config
            dc.file_path = path
            dc.n_samples = df.shape[0]
            dc.n_features = df.shape[1]

        except Exception as e:
            self.data_info.findChild(QLabel).setText(f"❌ Hata: {e}")

    def _populate_columns(self, df):
        self.label_combo.clear()
        self.feature_list.clear()
        for col in df.columns:
            self.label_combo.addItem(col)
            item = QListWidgetItem(f"{col}  [{df[col].dtype}]")
            item.setData(Qt.ItemDataRole.UserRole, col)
            self.feature_list.addItem(item)
        # Select last column as label by default
        self.label_combo.setCurrentIndex(len(df.columns) - 1)
        self.feature_list.selectAll()

    def _analyze_dtypes(self, df):
        # Clear
        for i in reversed(range(self.dtype_lay.count())):
            self.dtype_lay.itemAt(i).widget().deleteLater()

        import pandas as pd
        cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        num_cols = df.select_dtypes(include='number').columns.tolist()
        high_card = [c for c in cat_cols if df[c].nunique() > 20]
        imbalanced = []
        label = self.label_combo.currentText()
        if label in df.columns and df[label].dtype == 'object':
            vc = df[label].value_counts(normalize=True)
            if vc.iloc[0] > 0.8:
                imbalanced.append(label)

        if cat_cols:
            self.dtype_lay.addWidget(InfoBanner(
                f"Kategorik sütunlar tespit edildi: {', '.join(cat_cols[:5])} — Encoding uygulanacak", "warning"))
        if high_card:
            self.dtype_lay.addWidget(InfoBanner(
                f"Yüksek kardinaliteli sütunlar: {', '.join(high_card)} — Dikkatli olun!", "warning"))
        if imbalanced:
            self.dtype_lay.addWidget(InfoBanner(
                f"Dengesiz sınıf tespit edildi: {label} — Class weights veya oversampling önerilebilir", "error"))
        if not cat_cols and not high_card and not imbalanced:
            self.dtype_lay.addWidget(InfoBanner("Veri tipi analizi: Sorun tespit edilmedi ✅", "success"))

        self.dtype_box.setVisible(True)

    def _confirm_data(self):
        if self._df is None:
            return
        label = self.label_combo.currentText()
        features = []
        for item in self.feature_list.selectedItems():
            col = item.data(Qt.ItemDataRole.UserRole)
            if col != label:
                features.append(col)

        dc = self.sm.state.data_config
        dc.label_column = label
        dc.feature_columns = features
        dc.n_features = len(features)
        dc.detected_dtypes = {col: str(self._df[col].dtype) for col in self._df.columns}

        code = CodeGenerator.generate_data_loading(self.sm.state)
        self.code_view.set_code(code)
        self.tabs.setCurrentIndex(2)
        self.sm.state.generated_code["data_loading"] = code
        self.step_completed.emit()


# ── Data Split Panel ──────────────────────────────────────────────────────────

class DataSplitPanel(BasePanel):
    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.addWidget(SectionHeader("✂️ Veri Bölme",
                                        "Train / Validation / Test oranlarını ayarlayın"))

        splitter = QSplitter(Qt.Orientation.Horizontal)

        left = QWidget()
        left_lay = QVBoxLayout(left)
        left_lay.setContentsMargins(0, 0, 8, 0)

        # Summary card
        self.summary_box = QGroupBox("Veri Özeti")
        sum_lay = QGridLayout(self.summary_box)
        self.card_total  = MetricCard("Toplam", "—")
        self.card_train  = MetricCard("Train",  "—", COLORS['green'])
        self.card_val    = MetricCard("Val",    "—", COLORS['yellow'])
        self.card_test   = MetricCard("Test",   "—", COLORS['accent2'])
        sum_lay.addWidget(self.card_total, 0, 0)
        sum_lay.addWidget(self.card_train, 0, 1)
        sum_lay.addWidget(self.card_val,   0, 2)
        sum_lay.addWidget(self.card_test,  0, 3)
        left_lay.addWidget(self.summary_box)

        # Sliders
        slider_box = QGroupBox("Oran Ayarı")
        slider_lay = QVBoxLayout(slider_box)

        self.train_slider = LabeledSlider(
            "Train Oranı", 0.5, 0.95, 0.80, step=0.01,
            tooltip="Artırınca model daha fazla veriden öğrenir; çok artırınca test/val azalır.",
            integer=False)
        self.val_slider = LabeledSlider(
            "Validation Oranı", 0.02, 0.30, 0.10, step=0.01,
            tooltip="Eğitim sırasında izleme için ayrılır. Early stopping için gereklidir.",
            integer=False)
        self.test_slider = LabeledSlider(
            "Test Oranı (otomatik)", 0.02, 0.30, 0.10, step=0.01,
            tooltip="Nihai tarafsız değerlendirme için. Eğitim sırasında kesinlikle görülmez.",
            integer=False)
        self.test_slider.slider.setEnabled(False)

        self.train_slider.valueChanged.connect(self._update_split)
        self.val_slider.valueChanged.connect(self._update_split)
        slider_lay.addWidget(self.train_slider)
        slider_lay.addWidget(self.val_slider)
        slider_lay.addWidget(self.test_slider)

        # Warning
        self.split_warning = InfoBanner("", "warning")
        self.split_warning.setVisible(False)
        slider_lay.addWidget(self.split_warning)
        left_lay.addWidget(slider_box)

        # Options
        opt_box = QGroupBox("Seçenekler")
        opt_lay = QVBoxLayout(opt_box)
        self.stratify_chk = QCheckBox("Sınıf dağılımını koru (Stratified Split)")
        self.stratify_chk.setChecked(True)
        self.shuffle_chk = QCheckBox("Karıştır (Shuffle)")
        self.shuffle_chk.setChecked(True)
        self.random_seed = QSpinBox()
        self.random_seed.setRange(0, 9999)
        self.random_seed.setValue(42)
        seed_row = QHBoxLayout()
        seed_row.addWidget(QLabel("Random Seed:"))
        seed_row.addWidget(self.random_seed)
        opt_lay.addWidget(self.stratify_chk)
        opt_lay.addWidget(self.shuffle_chk)
        opt_lay.addLayout(seed_row)
        left_lay.addWidget(opt_box)

        left_lay.addStretch()
        next_btn = QPushButton("Devam →")
        next_btn.setObjectName("primary")
        next_btn.clicked.connect(self._confirm)
        left_lay.addWidget(next_btn)

        right = QWidget()
        right_lay = QVBoxLayout(right)
        right_lay.setContentsMargins(8, 0, 0, 0)
        self.explanation = MarkdownViewer()
        self.explanation.set_markdown(get_step_explanation(ProjectStep.DATA_SPLIT))
        right_lay.addWidget(self.explanation)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([380, 500])
        layout.addWidget(splitter)

    def refresh(self):
        n = self.sm.state.data_config.n_samples
        self._update_split()
        if n:
            self.card_total.set_value(f"{n:,}")

    def _update_split(self):
        train = self.train_slider.value()
        val   = self.val_slider.value()
        test  = max(0, round(1.0 - train - val, 4))

        # Clamp: test must be >= 0.02
        if test < 0.02:
            excess = 0.02 - test
            val = max(0.02, val - excess)
            test = round(1.0 - train - val, 4)

        self.test_slider.set_value(test)

        n = self.sm.state.data_config.n_samples or 1000
        self.card_train.set_value(f"{int(n*train):,}")
        self.card_val.set_value(f"{int(n*val):,}")
        self.card_test.set_value(f"{int(n*test):,}")

        warn = ""
        if int(n * test) < 30:
            warn = "⚠️ Test seti çok küçük (<30 örnek) — güvenilir değerlendirme için artırın."
        elif train > 0.92:
            warn = "⚠️ Train oranı çok yüksek — validation seti erken durdurmak için yetersiz kalabilir."
        if warn:
            self.split_warning.findChild(QLabel).setText(warn)
            self.split_warning.setVisible(True)
        else:
            self.split_warning.setVisible(False)

    def _confirm(self):
        train = self.train_slider.value()
        val   = self.val_slider.value()
        test  = round(1.0 - train - val, 4)
        dc = self.sm.state.data_config
        dc.train_ratio = train
        dc.val_ratio   = val
        dc.test_ratio  = test
        self.step_completed.emit()


# ── Model Design Panel ─────────────────────────────────────────────────────────

class ModelDesignPanel(BasePanel):
    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.addWidget(SectionHeader("🏗️ Model Tasarımı",
                                        "Mimari ve hiperparametreler"))

        tabs = QTabWidget()

        # Tab 1: Architecture
        arch_tab = QWidget()
        arch_lay = QVBoxLayout(arch_tab)
        arch_lay.setSpacing(8)

        self.arch_label = QLabel("Algoritma / Mimari:")
        arch_lay.addWidget(self.arch_label)
        self.arch_combo = QComboBox()
        self.arch_combo.currentTextChanged.connect(self._on_arch_change)
        arch_lay.addWidget(self.arch_combo)

        self.arch_info = InfoBanner("Mimari seçin", "info")
        arch_lay.addWidget(self.arch_info)

        # Layer builder (for DL frameworks)
        self.layer_box = QGroupBox("Katman Yapılandırması")
        layer_lay = QVBoxLayout(self.layer_box)
        self.layers_text = QTextEdit()
        self.layers_text.setMaximumHeight(120)
        self.layers_text.setPlaceholderText('Örnek:\n128\n64\n32')
        self.layers_text.setPlainText("128\n64\n32")
        layer_lay.addWidget(QLabel("Katman boyutları (her satır = 1 katman):"))
        layer_lay.addWidget(self.layers_text)
        arch_lay.addWidget(self.layer_box)
        arch_lay.addStretch()
        tabs.addTab(arch_tab, "🏗️ Mimari")

        # Tab 2: Hyperparams
        hp_tab = QScrollArea()
        hp_tab.setWidgetResizable(True)
        hp_w = QWidget()
        hp_lay = QVBoxLayout(hp_w)
        hp_lay.setSpacing(8)

        self.lr_slider = LabeledSlider("Learning Rate", 0.00001, 0.1, 0.001, step=0.00001,
            tooltip="Düşük → yavaş öğrenir ama stabil. Yüksek → hızlı öğrenir ama salınabilir.")
        self.batch_slider = LabeledSlider("Batch Size", 8, 512, 32, step=1, integer=True,
            tooltip="Büyük batch → hızlı ama bellek yoğun, genelleme azalabilir.")
        self.epoch_slider = LabeledSlider("Epochs", 5, 500, 50, step=1, integer=True,
            tooltip="Erken durdurmayı açarsanız yüksek değer güvenlidir.")
        self.dropout_slider = LabeledSlider("Dropout Oranı", 0.0, 0.7, 0.2, step=0.01,
            tooltip="0=yok, 0.2-0.5 tipik. Yüksek overfitting önler ama underfitting riski artar.")

        hp_lay.addWidget(self.lr_slider)
        hp_lay.addWidget(self.batch_slider)
        hp_lay.addWidget(self.epoch_slider)
        hp_lay.addWidget(self.dropout_slider)

        # Optimizer
        opt_row = QHBoxLayout()
        opt_row.addWidget(QLabel("Optimizer:"))
        self.opt_combo = QComboBox()
        self.opt_combo.addItems(["adam", "sgd", "rmsprop", "adamw"])
        self.opt_combo.currentTextChanged.connect(self._on_optimizer_change)
        opt_row.addWidget(self.opt_combo)
        hp_lay.addLayout(opt_row)
        self.opt_info = QLabel("")
        self.opt_info.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 11px;")
        self.opt_info.setWordWrap(True)
        hp_lay.addWidget(self.opt_info)
        self._on_optimizer_change("adam")

        # Regularization
        reg_row = QHBoxLayout()
        reg_row.addWidget(QLabel("Regularization:"))
        self.reg_combo = QComboBox()
        self.reg_combo.addItems(["none", "l1", "l2", "l1_l2"])
        self.reg_combo.currentTextChanged.connect(self._on_reg_change)
        reg_row.addWidget(self.reg_combo)
        hp_lay.addLayout(reg_row)

        self.reg_lambda_slider = LabeledSlider("Lambda (Reg. Gücü)", 0.0001, 0.1, 0.001, step=0.0001,
            tooltip="Yüksek → ağırlıklar küçülür, overfitting azalır ama underfitting riski artar.")
        self.reg_lambda_slider.setVisible(False)
        hp_lay.addWidget(self.reg_lambda_slider)
        hp_lay.addStretch()

        hp_tab.setWidget(hp_w)
        tabs.addTab(hp_tab, "⚙️ Hiperparametreler")

        # Tab 3: Training options
        tr_tab = QScrollArea()
        tr_tab.setWidgetResizable(True)
        tr_w = QWidget()
        tr_lay = QVBoxLayout(tr_w)
        tr_lay.setSpacing(8)

        self.early_stop_chk = QCheckBox("Early Stopping")
        self.early_stop_chk.setChecked(True)
        tr_lay.addWidget(self.early_stop_chk)

        self.patience_slider = LabeledSlider("Patience", 3, 50, 10, step=1, integer=True,
            tooltip="Kaç epoch iyileşmezse dur. Yüksek → daha çok bekle, daha iyi bulabilir.")
        tr_lay.addWidget(self.patience_slider)

        self.save_best_chk = QCheckBox("En İyi Modeli Kaydet")
        self.save_best_chk.setChecked(True)
        tr_lay.addWidget(self.save_best_chk)

        self.lr_sched_chk = QCheckBox("LR Scheduler Kullan")
        self.lr_sched_chk.setChecked(False)
        tr_lay.addWidget(self.lr_sched_chk)

        lr_sched_row = QHBoxLayout()
        lr_sched_row.addWidget(QLabel("Scheduler:"))
        self.lr_sched_combo = QComboBox()
        self.lr_sched_combo.addItems(["step", "cosine", "exponential", "plateau"])
        lr_sched_row.addWidget(self.lr_sched_combo)
        tr_lay.addLayout(lr_sched_row)

        self.class_w_chk = QCheckBox("Sınıf Ağırlıkları (Imbalanced)")
        tr_lay.addWidget(self.class_w_chk)
        tr_lay.addStretch()
        tr_tab.setWidget(tr_w)
        tabs.addTab(tr_tab, "🚂 Eğitim Ayarları")

        # Tab 4: Code preview
        self.code_view = CodeEditor()
        tabs.addTab(self.code_view, "💻 Kod Önizleme")

        layout.addWidget(tabs)
        self.tabs = tabs

        # Nav row
        nav = QHBoxLayout()
        preview_btn = QPushButton("🔍 Kodu Önizle")
        preview_btn.clicked.connect(self._preview_code)
        self.next_btn = QPushButton("Devam →")
        self.next_btn.setObjectName("primary")
        self.next_btn.clicked.connect(self._confirm)
        nav.addWidget(preview_btn)
        nav.addStretch()
        nav.addWidget(self.next_btn)
        layout.addLayout(nav)

    def refresh(self):
        fw = self.sm.state.framework
        task = self.sm.state.task
        self.arch_combo.blockSignals(True)
        self.arch_combo.clear()
        if fw == Framework.SKLEARN:
            self.layer_box.setVisible(False)
            if task == MLTask.REGRESSION:
                self.arch_combo.addItems(["RandomForest", "GradientBoosting", "Ridge",
                                           "Lasso", "ElasticNet", "LinearRegression", "SVR"])
            elif task in (MLTask.BINARY_CLASSIFICATION, MLTask.MULTICLASS_CLASSIFICATION):
                self.arch_combo.addItems(["RandomForest", "GradientBoosting",
                                           "LogisticRegression", "SVC"])
            elif task == MLTask.CLUSTERING:
                self.arch_combo.addItems(["KMeans", "DBSCAN", "AgglomerativeClustering"])
        else:
            self.layer_box.setVisible(True)
            self.arch_combo.addItems(["MLP (Çok Katmanlı Perceptron)", "ResNet-like", "Custom"])
        self.arch_combo.blockSignals(False)
        self._on_arch_change(self.arch_combo.currentText())

    def _on_arch_change(self, arch: str):
        info_map = {
            "RandomForest":         "🌲 Birden fazla karar ağacının ensemble'ı. Robust, az tuning gerektirir.",
            "GradientBoosting":     "⚡ Sıralı ağaçlar. Genellikle en iyi sklearn performansı.",
            "Ridge":                "📐 L2 regularizasyonlu linear model. Çok özellikli veride iyi.",
            "Lasso":                "✂️ L1 regularizasyon → özellik seçimi yapar.",
            "ElasticNet":           "🔀 L1+L2 karışımı. Ridge ve Lasso'nun avantajlarını birleştirir.",
            "LinearRegression":     "📊 Basit lineer. Baseline olarak başlangıç için ideal.",
            "SVR":                  "🔵 Support Vector Regression. Küçük/orta veride güçlü.",
            "LogisticRegression":   "📐 Hızlı, açıklanabilir. İyi bir baseline.",
            "SVC":                  "🔵 Support Vector Classifier. Küçük/orta veride güçlü.",
            "KMeans":               "🎯 k merkez etrafında kümeleme. Küme sayısı belirtilmeli.",
            "DBSCAN":               "🔮 Yoğunluk bazlı. Küme sayısı otomatik, gürültü robust.",
            "MLP (Çok Katmanlı Perceptron)": "🧠 Fully connected derin ağ. Genel amaçlı.",
        }
        info = info_map.get(arch, "Seçilen mimari için açıklama yok.")
        self.arch_info.findChild(QLabel).setText(f"ℹ️ {info}")

    def _on_optimizer_change(self, opt: str):
        tips = {
            "adam":    "Adam: Adaptif LR, çoğu durumda iyi başlangıç. LR=1e-3 tipik.",
            "sgd":     "SGD: Momentum ile birlikte güçlü. LR ayarı kritik. LR=0.01-0.1.",
            "rmsprop": "RMSprop: RNN'ler için popüler. LR=1e-4 tipik.",
            "adamw":   "AdamW: Adam + weight decay. Transformers için standart.",
        }
        self.opt_info.setText(tips.get(opt, ""))

    def _on_reg_change(self, reg: str):
        self.reg_lambda_slider.setVisible(reg != "none")

    def _preview_code(self):
        self._save_to_state()
        code = CodeGenerator.generate_model(self.sm.state)
        self.code_view.set_code(code)
        self.tabs.setCurrentIndex(3)

    def _save_to_state(self):
        mc = self.sm.state.model_config
        mc.architecture   = self.arch_combo.currentText()
        mc.learning_rate  = self.lr_slider.value()
        mc.batch_size     = int(self.batch_slider.value())
        mc.epochs         = int(self.epoch_slider.value())
        mc.dropout_rate   = self.dropout_slider.value()
        mc.optimizer      = self.opt_combo.currentText()
        mc.regularization = self.reg_combo.currentText()
        mc.reg_lambda     = self.reg_lambda_slider.value()

        # Parse layer sizes
        lines = self.layers_text.toPlainText().strip().split("\n")
        mc.layers = []
        for line in lines:
            line = line.strip()
            if line.isdigit():
                mc.layers.append({"type": "linear", "units": int(line)})

        tc = self.sm.state.training_config
        tc.early_stopping = self.early_stop_chk.isChecked()
        tc.patience        = int(self.patience_slider.value())
        tc.save_best       = self.save_best_chk.isChecked()
        tc.use_lr_scheduler= self.lr_sched_chk.isChecked()
        tc.lr_scheduler    = self.lr_sched_combo.currentText()
        tc.class_weights   = self.class_w_chk.isChecked()

    def _confirm(self):
        self._save_to_state()
        code = CodeGenerator.generate_model(self.sm.state)
        self.sm.state.generated_code["model"] = code
        self.step_completed.emit()


# ── Training Panel ─────────────────────────────────────────────────────────────

class TrainingPanel(BasePanel):
    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.addWidget(SectionHeader("🚂 Eğitim", "Modeli eğitin ve süreci izleyin"))

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: control + summary
        left = QWidget()
        left_lay = QVBoxLayout(left)
        left_lay.setContentsMargins(0, 0, 8, 0)

        self.summary_view = MarkdownViewer()
        left_lay.addWidget(self.summary_view)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        left_lay.addWidget(self.progress)

        self.status_lbl = QLabel("Hazır")
        self.status_lbl.setStyleSheet(f"color: {COLORS['text_muted']};")
        left_lay.addWidget(self.status_lbl)

        btn_row = QHBoxLayout()
        self.train_btn = QPushButton("▶️ Eğitimi Başlat (Kod Üret)")
        self.train_btn.setObjectName("success")
        self.train_btn.clicked.connect(self._generate_training_code)
        btn_row.addWidget(self.train_btn)
        left_lay.addLayout(btn_row)

        left_lay.addStretch()
        self.next_btn = QPushButton("Değerlendirmeye Geç →")
        self.next_btn.setObjectName("primary")
        self.next_btn.clicked.connect(self.step_completed.emit)
        left_lay.addWidget(self.next_btn)

        # Right: code + log
        right = QWidget()
        right_lay = QVBoxLayout(right)
        right_lay.setContentsMargins(8, 0, 0, 0)
        tabs = QTabWidget()

        self.code_view = CodeEditor()
        tabs.addTab(self.code_view, "💻 Eğitim Kodu")

        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setFont(QFont("Consolas", 11))
        self.log_view.setPlaceholderText("Eğitim logları burada görünecek...")
        tabs.addTab(self.log_view, "📋 Log")

        right_lay.addWidget(tabs)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([340, 540])
        layout.addWidget(splitter)

    def refresh(self):
        self.summary_view.set_markdown(
            get_step_explanation(ProjectStep.TRAINING) + "\n\n" +
            get_step_summary(self.sm.state))

    def _generate_training_code(self):
        self.status_lbl.setText("⚙️ Eğitim kodu üretiliyor...")
        full = (CodeGenerator.get_imports(self.sm.state.framework, self.sm.state.task) + "\n\n" +
                CodeGenerator.generate_data_loading(self.sm.state) + "\n\n" +
                CodeGenerator.generate_model(self.sm.state) + "\n\n" +
                CodeGenerator.generate_training(self.sm.state))
        self.code_view.set_code(full)
        self.sm.state.generated_code["train"] = full
        self.status_lbl.setText("✅ Kod üretildi! Kopyalayıp çalıştırabilirsiniz.")
        self.progress.setValue(100)
        self.log_view.setPlainText(
            "# Eğitim kodu hazır.\n"
            "# Bu kodu terminalde çalıştırın:\n"
            "#   python train.py\n\n"
            "# Eğitim tamamlanınca metrikleri aşağıya girebilirsiniz."
        )


# ── Evaluation Panel ──────────────────────────────────────────────────────────

class EvaluationPanel(BasePanel):
    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.addWidget(SectionHeader("📊 Değerlendirme", "Model metriklerini inceleyin"))

        splitter = QSplitter(Qt.Orientation.Horizontal)

        left = QWidget()
        left_lay = QVBoxLayout(left)
        left_lay.setContentsMargins(0, 0, 8, 0)

        self.metrics_box = QGroupBox("Metrik Girişi")
        self.metrics_lay = QGridLayout(self.metrics_box)
        self._metric_inputs = {}
        left_lay.addWidget(self.metrics_box)

        # Eval code
        eval_btn = QPushButton("💻 Değerlendirme Kodunu Üret")
        eval_btn.clicked.connect(self._gen_eval_code)
        left_lay.addWidget(eval_btn)

        left_lay.addStretch()
        nav = QHBoxLayout()
        ft_btn = QPushButton("🔧 Fine-Tuning'e Geç")
        ft_btn.clicked.connect(lambda: self.request_next.emit())
        hpo_btn = QPushButton("🔬 HPO'ya Geç")
        hpo_btn.clicked.connect(lambda: self.request_next.emit())
        export_btn = QPushButton("💾 Projeyi Dışa Aktar →")
        export_btn.setObjectName("primary")
        export_btn.clicked.connect(self.step_completed.emit)
        nav.addWidget(ft_btn)
        nav.addWidget(hpo_btn)
        nav.addWidget(export_btn)
        left_lay.addLayout(nav)

        right = QWidget()
        right_lay = QVBoxLayout(right)
        right_lay.setContentsMargins(8, 0, 0, 0)

        tabs = QTabWidget()
        self.code_view = CodeEditor()
        tabs.addTab(self.code_view, "💻 Değerlendirme Kodu")
        self.metric_summary = MarkdownViewer()
        tabs.addTab(self.metric_summary, "📊 Özet")
        right_lay.addWidget(tabs)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([340, 540])
        layout.addWidget(splitter)

    def refresh(self):
        self._rebuild_metric_inputs()
        self._gen_eval_code()

    def _rebuild_metric_inputs(self):
        # Clear
        for i in reversed(range(self.metrics_lay.count())):
            w = self.metrics_lay.itemAt(i).widget()
            if w:
                w.deleteLater()
        self._metric_inputs.clear()

        task = self.sm.state.task
        if task == MLTask.REGRESSION:
            metrics = [("MSE", ""), ("RMSE", ""), ("MAE", ""), ("R²", ""), ("MAPE (%)", "")]
        elif task in (MLTask.BINARY_CLASSIFICATION, MLTask.MULTICLASS_CLASSIFICATION):
            metrics = [("Accuracy", ""), ("Precision", ""), ("Recall", ""), ("F1-Score", ""), ("AUC-ROC", "")]
        elif task == MLTask.CLUSTERING:
            metrics = [("Silhouette", ""), ("Davies-Bouldin", ""), ("Calinski-Harabasz", "")]
        else:
            metrics = [("Loss", ""), ("Accuracy", "")]

        for i, (name, val) in enumerate(metrics):
            lbl = QLabel(name + ":")
            inp = QDoubleSpinBox()
            inp.setRange(-1e9, 1e9)
            inp.setDecimals(6)
            inp.setSingleStep(0.0001)
            inp.valueChanged.connect(self._update_summary)
            self.metrics_lay.addWidget(lbl, i, 0)
            self.metrics_lay.addWidget(inp, i, 1)
            self._metric_inputs[name] = inp

    def _update_summary(self):
        results = {k: v.value() for k, v in self._metric_inputs.items()}
        self.sm.state.evaluation_results = results
        md = "## 📊 Değerlendirme Sonuçları\n\n"
        for k, v in results.items():
            color = COLORS['green']
            if k in ("MSE", "RMSE", "MAE", "MAPE (%)") and v > 0:
                color = COLORS['yellow']
            md += f"- **{k}**: `{v:.6f}`\n"
        self.metric_summary.set_markdown(md)

    def _gen_eval_code(self):
        code = (CodeGenerator.get_imports(self.sm.state.framework, self.sm.state.task) + "\n\n" +
                CodeGenerator.generate_evaluation(self.sm.state))
        self.code_view.set_code(code)
        self.sm.state.generated_code["evaluation"] = code


# ── Fine-Tuning Panel ─────────────────────────────────────────────────────────

class FineTuningPanel(BasePanel):
    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.addWidget(SectionHeader("🔧 Fine-Tuning", "Mevcut modeli yeni veriye uyarlayın"))

        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_w = QWidget()
        left_lay = QVBoxLayout(left_w)
        left_lay.setSpacing(8)

        # Base model path
        bm_box = QGroupBox("Temel Model")
        bm_lay = QHBoxLayout(bm_box)
        self.bm_path = QLineEdit()
        self.bm_path.setPlaceholderText("Eğitilmiş model dosyası (.pt / .h5 / .pkl)...")
        bm_browse = QPushButton("📁")
        bm_browse.clicked.connect(self._browse_model)
        bm_lay.addWidget(self.bm_path)
        bm_lay.addWidget(bm_browse)
        left_lay.addWidget(bm_box)

        # Layer sliders
        self.layer_box = QGroupBox("Katman Ağırlık Çarpanları (Learning Rate Multiplier)")
        self.layer_lay = QVBoxLayout(self.layer_box)
        self.layer_lay.addWidget(InfoBanner(
            "Her katmanın öğrenme hızını bağımsız olarak ayarlayın.\n"
            "0 = dondur, 1 = normal LR, >1 = daha hızlı güncelle", "info"))
        self._layer_sliders = []
        for i, name in enumerate(["Giriş Katmanı (layer_0)", "Gizli Katman 1 (layer_1)",
                                   "Gizli Katman 2 (layer_2)", "Çıkış Katmanı (output)"]):
            default = 0.0 if i == 0 else (1.0 if i < 3 else 2.0)
            s = LabeledSlider(name, 0.0, 5.0, default, step=0.1,
                tooltip=f"0=dondurulmuş, 1=normal, >1=bu katmana odaklan.")
            s.valueChanged.connect(lambda v, n=name: self._on_lr_mult_change(n, v))
            self.layer_lay.addWidget(s)
            self._layer_sliders.append((name, s))
        left_lay.addWidget(self.layer_box)

        # Fine-tune params
        params_box = QGroupBox("Fine-Tuning Parametreleri")
        params_lay = QVBoxLayout(params_box)
        self.ft_lr = LabeledSlider("Fine-Tune LR", 1e-6, 1e-2, 1e-4, step=1e-6,
            tooltip="Ana eğitimden 10-100x küçük olmalı. Orijinal ağırlıklar bozulmasın.")
        self.unfreeze_after = LabeledSlider("Unfreeze Epoch", 1, 30, 5, step=1, integer=True,
            tooltip="Bu epoch'tan sonra tüm katmanlar açılır ve end-to-end eğitim başlar.")
        params_lay.addWidget(self.ft_lr)
        params_lay.addWidget(self.unfreeze_after)
        left_lay.addWidget(params_box)

        left_lay.addStretch()

        nav = QHBoxLayout()
        gen_btn = QPushButton("💻 Fine-Tune Kodunu Üret")
        gen_btn.clicked.connect(self._gen_code)
        nav.addWidget(gen_btn)
        next_btn = QPushButton("Devam →")
        next_btn.setObjectName("primary")
        next_btn.clicked.connect(self.step_completed.emit)
        nav.addWidget(next_btn)
        left_lay.addLayout(nav)

        left_scroll.setWidget(left_w)

        right = QWidget()
        right_lay = QVBoxLayout(right)
        right_lay.setContentsMargins(8, 0, 0, 0)
        tabs = QTabWidget()
        self.exp_view = MarkdownViewer()
        self.exp_view.set_markdown(get_step_explanation(ProjectStep.FINE_TUNING))
        tabs.addTab(self.exp_view, "📖 Açıklama")
        self.code_view = CodeEditor()
        tabs.addTab(self.code_view, "💻 Kod")
        right_lay.addWidget(tabs)

        splitter.addWidget(left_scroll)
        splitter.addWidget(right)
        splitter.setSizes([380, 500])
        layout.addWidget(splitter)

    def _browse_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "Model Seç", "",
            "Model Dosyaları (*.pt *.pth *.h5 *.pkl *.joblib);;Tümü (*)")
        if path:
            self.bm_path.setText(path)

    def _on_lr_mult_change(self, name: str, val: float):
        effects = {
            0.0: "Bu katman DONDURULDU — güncellenmeyecek",
            0.5: "Bu katman yavaşça güncelleniyor (0.5x LR)",
            1.0: "Bu katman normal hızda güncelleniyor",
            2.0: "Bu katman hızlı güncelleniyor (2x LR) — dikkat!",
        }
        closest = min(effects.keys(), key=lambda k: abs(k - val))
        # Show as tooltip effect

    def _gen_code(self):
        ftc = self.sm.state.fine_tune_config
        ftc.base_model_path = self.bm_path.text()
        ftc.fine_tune_lr = self.ft_lr.value()
        ftc.unfreeze_after_epochs = int(self.unfreeze_after.value())
        ftc.layer_lr_multipliers = {name: s.value() for name, s in self._layer_sliders}
        ftc.freeze_layers = [name for name, s in self._layer_sliders if s.value() < 0.01]

        code = (CodeGenerator.get_imports(self.sm.state.framework, self.sm.state.task) + "\n\n" +
                CodeGenerator.generate_fine_tuning(self.sm.state))
        self.code_view.set_code(code)
        self.sm.state.generated_code["fine_tune"] = code


# ── HPO Panel ─────────────────────────────────────────────────────────────────

class HPOPanel(BasePanel):
    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.addWidget(SectionHeader("🔬 Hiperparametre Optimizasyonu",
                                        "En iyi konfigürasyonu otomatik olarak bul"))

        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_w = QWidget()
        left_lay = QVBoxLayout(left_w)
        left_lay.setSpacing(8)

        # Method
        method_box = QGroupBox("Yöntem")
        method_lay = QVBoxLayout(method_box)
        self.method_combo = QComboBox()
        self.method_combo.addItems(["grid", "random", "bayesian"])
        self.method_combo.currentTextChanged.connect(self._on_method_change)
        method_lay.addWidget(self.method_combo)
        self.method_info = InfoBanner("Grid search: tüm kombinasyonlar", "info")
        method_lay.addWidget(self.method_info)
        left_lay.addWidget(method_box)

        # Trials
        self.trials_slider = LabeledSlider("Deneme Sayısı (n_trials)", 5, 200, 20, step=1, integer=True,
            tooltip="Bayesian'da 20-50 yeterli. Grid search'te kombinasyon sayısından bağımsız.")
        left_lay.addWidget(self.trials_slider)

        # Search space
        space_box = QGroupBox("Arama Uzayı")
        space_lay = QVBoxLayout(space_box)
        self.lr_range = LabeledSlider("Max LR", 0.0001, 0.5, 0.1, step=0.0001,
            tooltip="LR arama üst sınırı.")
        self.lr_min_range = LabeledSlider("Min LR", 0.000001, 0.01, 0.00001, step=0.000001,
            tooltip="LR arama alt sınırı.")
        self.n_layers_max = LabeledSlider("Max Katman", 1, 8, 4, step=1, integer=True,
            tooltip="Kaç katmana kadar aransın.")
        self.dropout_max = LabeledSlider("Max Dropout", 0.0, 0.8, 0.5, step=0.01,
            tooltip="Dropout arama üst sınırı.")

        space_lay.addWidget(self.lr_min_range)
        space_lay.addWidget(self.lr_range)
        space_lay.addWidget(self.n_layers_max)
        space_lay.addWidget(self.dropout_max)
        left_lay.addWidget(space_box)

        # Direction
        dir_row = QHBoxLayout()
        dir_row.addWidget(QLabel("Optimizasyon Yönü:"))
        self.dir_combo = QComboBox()
        self.dir_combo.addItems(["minimize", "maximize"])
        dir_row.addWidget(self.dir_combo)
        left_lay.addLayout(dir_row)

        left_lay.addStretch()
        nav = QHBoxLayout()
        gen_btn = QPushButton("💻 HPO Kodunu Üret")
        gen_btn.clicked.connect(self._gen_code)
        nav.addWidget(gen_btn)
        next_btn = QPushButton("Projeyi Dışa Aktar →")
        next_btn.setObjectName("primary")
        next_btn.clicked.connect(self.step_completed.emit)
        nav.addWidget(next_btn)
        left_lay.addLayout(nav)
        left_scroll.setWidget(left_w)

        right = QWidget()
        right_lay = QVBoxLayout(right)
        right_lay.setContentsMargins(8, 0, 0, 0)
        tabs = QTabWidget()
        self.exp_view = MarkdownViewer()
        self.exp_view.set_markdown(get_step_explanation(ProjectStep.HYPERPARAMETER_OPT))
        tabs.addTab(self.exp_view, "📖 Açıklama")
        self.code_view = CodeEditor()
        tabs.addTab(self.code_view, "💻 Kod")
        right_lay.addWidget(tabs)

        splitter.addWidget(left_scroll)
        splitter.addWidget(right)
        splitter.setSizes([380, 500])
        layout.addWidget(splitter)

    def _on_method_change(self, method: str):
        tips = {
            "grid":     "Grid Search: tüm kombinasyonları dener. Az parametre için idealdir. O(n^k) maliyet.",
            "random":   "Random Search: rastgele örnekleme. Orta büyüklükte uzaylar için grid'den verimli.",
            "bayesian": "Bayesian (Optuna): geçmiş denemelerden öğrenir. En az denemede en iyi sonuç.",
        }
        self.method_info.findChild(QLabel).setText(tips.get(method, ""))

    def _gen_code(self):
        hpo = self.sm.state.hpo_config
        hpo.method    = self.method_combo.currentText()
        hpo.n_trials  = int(self.trials_slider.value())
        hpo.direction = self.dir_combo.currentText()
        hpo.param_grid = {
            "lr":       [self.lr_min_range.value(), self.lr_range.value()],
            "n_layers": list(range(1, int(self.n_layers_max.value()) + 1)),
            "dropout":  [0.0, self.dropout_max.value()],
        }
        code = (CodeGenerator.get_imports(self.sm.state.framework, self.sm.state.task) + "\n\n" +
                CodeGenerator.generate_hpo(self.sm.state))
        self.code_view.set_code(code)
        self.sm.state.generated_code["hpo"] = code


# ── Export Panel ──────────────────────────────────────────────────────────────

class ExportPanel(BasePanel):
    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.addWidget(SectionHeader("💾 Proje Dışa Aktarma", "Tüm dosyaları kaydedin"))

        self.summary_view = MarkdownViewer()
        layout.addWidget(self.summary_view)

        dir_box = QGroupBox("Çıktı Klasörü")
        dir_lay = QHBoxLayout(dir_box)
        self.out_dir = QLineEdit("./ml_project_output")
        dir_browse = QPushButton("📁 Seç")
        dir_browse.clicked.connect(self._browse_dir)
        dir_lay.addWidget(self.out_dir)
        dir_lay.addWidget(dir_browse)
        layout.addWidget(dir_box)

        export_btn = QPushButton("💾 Tüm Dosyaları Dışa Aktar")
        export_btn.setObjectName("success")
        export_btn.setMinimumHeight(44)
        export_btn.clicked.connect(self._export)
        layout.addWidget(export_btn)

        self.result_view = MarkdownViewer()
        layout.addWidget(self.result_view)

    def refresh(self):
        self.summary_view.set_markdown(
            get_step_explanation(ProjectStep.EXPORT) + "\n\n" +
            get_step_summary(self.sm.state))

    def _browse_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Çıktı Klasörü Seç")
        if d:
            self.out_dir.setText(d)

    def _export(self):
        import os
        out = self.out_dir.text() or "./ml_project_output"
        os.makedirs(out, exist_ok=True)
        files = CodeGenerator.generate_full_project(self.sm.state)
        saved = []
        for fname, code in files.items():
            fpath = os.path.join(out, fname)
            with open(fpath, "w", encoding="utf-8") as f:
                f.write(code)
            saved.append(fpath)

        # requirements.txt
        fw = self.sm.state.framework
        reqs = ["numpy", "pandas", "scikit-learn", "matplotlib", "seaborn"]
        if fw == Framework.PYTORCH:
            reqs += ["torch", "torchvision"]
        elif fw == Framework.TENSORFLOW:
            reqs += ["tensorflow"]
        reqs_path = os.path.join(out, "requirements.txt")
        with open(reqs_path, "w") as f:
            f.write("\n".join(reqs))
        saved.append(reqs_path)

        # README
        readme = f"""# {self.sm.state.project_name}

## Proje Yapısı
{chr(10).join(f'- `{os.path.basename(p)}`' for p in saved)}

## Kullanım
```bash
pip install -r requirements.txt
python train.py
```

## Framework: {self.sm.state.framework.value if self.sm.state.framework else 'N/A'}
## Görev: {self.sm.state.task.value if self.sm.state.task else 'N/A'}
"""
        readme_path = os.path.join(out, "README.md")
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write(readme)
        saved.append(readme_path)

        result_md = "## ✅ Dışa Aktarma Tamamlandı!\n\n"
        result_md += f"**Klasör**: `{out}`\n\n"
        result_md += "**Oluşturulan Dosyalar**:\n"
        for p in saved:
            result_md += f"- `{os.path.basename(p)}`\n"
        result_md += "\n**Başlatmak için**:\n```bash\npip install -r requirements.txt\npython train.py\n```"
        self.result_view.set_markdown(result_md)
