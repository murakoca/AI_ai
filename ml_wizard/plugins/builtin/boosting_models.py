"""
Plugin: Boosting Models
XGBoost · LightGBM · CatBoost · Random Forest · Sklearn GBM · TabNet
Karşılaştırma tablosu + akıllı öneri + her model için özel slider seti.
"""
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QComboBox, QLabel,
    QGroupBox, QTabWidget, QScrollArea, QFrame, QGridLayout,
    QPushButton, QSizePolicy
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont

from plugins.base import MLPlugin, PluginMeta
from ui.widgets import (CodeEditor, InfoBanner, SectionHeader,
                        LabeledSlider, MetricCard, COLORS)


# ── Model metadata table ───────────────────────────────────────────────────────

MODELS = {
    "XGBoost": {
        "icon": "🚀",
        "pip": "xgboost",
        "tagline": "Endüstri standardı. Orta-büyük veri, yüksek doğruluk.",
        "speed": "★★★☆☆",
        "accuracy": "★★★★★",
        "memory": "★★★☆☆",
        "categorical": "❌ Manuel encoding gerekir",
        "best_for": "Orta-büyük veri (10K–10M satır), Kaggle yarışmaları",
        "worst_for": "Çok büyük veri (>100M), az RAM",
        "params": {
            "n_estimators":    (50,  1000, 300,  10,  True,  "Ağaç sayısı. Artırınca doğruluk artar ama yavaşlar. Early stopping ile güvenle yükseğe alın."),
            "learning_rate":   (0.001, 0.5, 0.05, 0.001, False, "Düşük LR = yavaş ama daha iyi genelleme. n_estimators ile ters orantılı dengede tutun."),
            "max_depth":       (1,   15,   6,    1,  True,  "Ağaç derinliği. Yüksek = güçlü ama overfitting riski. 4-8 tipik aralık."),
            "subsample":       (0.3,  1.0, 0.8,  0.05, False, "Her ağaç için örnekleme oranı. <1 = stochastic boosting → overfitting azalır."),
            "colsample_bytree":(0.3,  1.0, 0.8,  0.05, False, "Her ağaç için özellik örnekleme oranı. Kovaryantı yüksek özellikler varsa düşürün."),
            "reg_alpha":       (0.0,  5.0, 0.0,  0.1, False,  "L1 regularizasyon. Artırınca seyrek ağırlıklar → özellik seçimi etkisi."),
            "reg_lambda":      (0.0,  10.0, 1.0,  0.1, False, "L2 regularizasyon. Varsayılan 1. Overfitting durumunda artırın."),
            "min_child_weight":(1,   20,   1,    1,  True,  "Yaprak düğümündeki minimum örnek ağırlığı. Artırınca daha konservatif bölme."),
        }
    },
    "LightGBM": {
        "icon": "⚡",
        "pip": "lightgbm",
        "tagline": "XGBoost'tan ~10x hızlı, düşük RAM. Devasa veri için ideal.",
        "speed": "★★★★★",
        "accuracy": "★★★★★",
        "memory": "★★★★★",
        "categorical": "✅ Otomatik (cat_features parametresi)",
        "best_for": "Devasa veri (>1M satır), kısıtlı donanım, hız kritik",
        "worst_for": "Çok küçük veri (<1K), aşırı gürültülü veri",
        "params": {
            "n_estimators":    (50,  2000, 300,  10,  True,  "Ağaç sayısı. LightGBM XGBoost'tan çok daha hızlı olduğu için yüksek tutabilirsiniz."),
            "learning_rate":   (0.001, 0.5, 0.05, 0.001, False, "Düşük LR ile daha fazla ağaç daha iyi sonuç verir. 0.01-0.1 tipik."),
            "max_depth":       (-1,  20,  -1,   1,  True,  "-1 = sınırsız, num_leaves ile kontrol edin. Sınırsız bırakmak genelde iyidir."),
            "num_leaves":      (4,   512, 31,   4,  True,  "Ana karmaşıklık parametresi. max_depth^2'den küçük tutun. 31-127 tipik."),
            "min_child_samples":(5, 200, 20,   5,  True,  "Yapraktaki minimum örnek. Küçük veri setinde artırın → overfitting önlenir."),
            "subsample":       (0.3,  1.0, 0.8,  0.05, False, "Satır örnekleme oranı. <1 = her iterasyonda farklı satır → genelleme artar."),
            "colsample_bytree":(0.3,  1.0, 0.8,  0.05, False, "Özellik örnekleme oranı. Yüksek boyutlu veride 0.5-0.8 önerilir."),
            "reg_alpha":       (0.0,  5.0, 0.0,  0.1, False,  "L1 regularizasyon. Kategorik verili modellerde artırmak faydalı olabilir."),
        }
    },
    "CatBoost": {
        "icon": "🐱",
        "pip": "catboost",
        "tagline": "Kategorik verileri otomatik işler. Overfitting'e çok dirençli.",
        "speed": "★★★☆☆",
        "accuracy": "★★★★★",
        "memory": "★★★★☆",
        "categorical": "✅ Otomatik (en güçlü)",
        "best_for": "Kategorik sütun ağırlıklı veri, az ön işleme istendiğinde",
        "worst_for": "Çok küçük veri, GPU yoksa büyük veride yavaş",
        "params": {
            "iterations":      (50,  2000, 300,  10,  True,  "Ağaç sayısı (=n_estimators). Overfitting yoksa yüksek tutabilirsiniz."),
            "learning_rate":   (0.001, 0.5, 0.05, 0.001, False, "Düşük LR + çok iterasyon genelde en iyi sonucu verir."),
            "depth":           (1,   16,   6,    1,  True,  "CatBoost için max_depth. 4-10 tipik aralık. Kategorik veride 6-8 genellikle yeterli."),
            "l2_leaf_reg":     (0.1, 10.0, 3.0,  0.1, False, "L2 regularizasyon (CatBoost'ta 3 varsayılan). Overfitting → artırın."),
            "border_count":    (1,  255, 254,   1,  True,  "Sayısal özelliklerde bölme noktası sayısı. Yüksek = daha ince bölme, yavaş."),
            "bagging_temperature":(0.0, 2.0, 1.0, 0.1, False, "Stochastic boosting gücü. 0=deterministik, 1=standart, >1=daha agresif."),
            "random_strength": (0.0, 5.0, 1.0,  0.1, False, "Bölme skorlarına eklenen gürültü. Overfitting varsa artırın."),
        }
    },
    "Random Forest": {
        "icon": "🌲",
        "pip": "scikit-learn",
        "tagline": "Tuning gerektirmez. Kutudan çıktığı gibi kararlı. Paralel.",
        "speed": "★★★★☆",
        "accuracy": "★★★★☆",
        "memory": "★★★☆☆",
        "categorical": "❌ Manuel encoding gerekir",
        "best_for": "Hızlı baseline, yorumlanabilirlik, küçük-orta veri",
        "worst_for": "Çok büyük veri (bellek), boosting modellerinin gerisinde kalır",
        "params": {
            "n_estimators":    (10,  1000, 100,  10,  True,  "Ağaç sayısı. 100-500 tipik. Paralel çalışır, bellek izleyin."),
            "max_depth":       (1,   50,   20,   1,  True,  "None bırakılırsa tam büyür. Sınırlamak hız sağlar ama doğruluk düşebilir."),
            "min_samples_split":(2,  50,   2,    1,  True,  "Bölünmek için gereken minimum örnek. Artırınca daha konservatif ağaçlar."),
            "min_samples_leaf":(1,   50,   1,    1,  True,  "Yaprak için minimum örnek. Artırınca smoothing etkisi → gürültülü veride iyi."),
            "max_features":    (0.1, 1.0, 0.333, 0.05, False, "Her bölmede denenecek özellik oranı. sqrt(n) ≈ 0.33 classification için standarttır."),
            "bootstrap":       (0,   1,   1,    1,  True,  "1=Bootstrap sampling (bagging). 0=tüm veri her ağaçta → daha yüksek varyans."),
        }
    },
    "Sklearn GBM": {
        "icon": "📦",
        "pip": "scikit-learn",
        "tagline": "Ek kurulum yok. Küçük-orta projeler için ideal temel model.",
        "speed": "★★☆☆☆",
        "accuracy": "★★★★☆",
        "memory": "★★★★☆",
        "categorical": "❌ Manuel encoding gerekir",
        "best_for": "Kütüphane kısıtı, küçük veri, hızlı deneme",
        "worst_for": "Büyük veri (çok yavaş), XGBoost/LGB varken tercih edilmez",
        "params": {
            "n_estimators":    (50,  500, 100,  10,  True,  "Artırınca doğruluk artar ama yavaşlar. Sklearn GBM paralel çalışmaz."),
            "learning_rate":   (0.001, 0.5, 0.1, 0.001, False, "Shrinkage parametresi. Düşük LR + çok ağaç kombinasyonu genellikle kazanır."),
            "max_depth":       (1,   10,   3,    1,  True,  "Sklearn GBM için 3-5 tipik. XGBoost gibi çok derin ağaçlara gerek yok."),
            "subsample":       (0.3,  1.0, 1.0,  0.05, False, "Stochastic gradient boosting. <1 = her iterasyonda rastgele örnekleme."),
            "min_samples_split":(2,  50,   2,    1,  True,  "Bölünmek için minimum örnek sayısı."),
            "max_features":    (0.1, 1.0, 1.0,  0.05, False, "Her bölmede özellik örnekleme oranı."),
        }
    },
    "TabNet": {
        "icon": "🧠",
        "pip": "pytorch-tabnet",
        "tagline": "Attention tabanlı derin öğrenme. Çok büyük veride güçlü.",
        "speed": "★★☆☆☆",
        "accuracy": "★★★★★",
        "memory": "★★★☆☆",
        "categorical": "✅ Embedding ile",
        "best_for": "Çok büyük veri (>1M), karmaşık örüntüler, GPU mevcut",
        "worst_for": "Küçük veri (<10K), hız kritik, GPU yoksa",
        "params": {
            "n_d":             (4,   128, 32,   4,  True,  "Decision step boyutu. Artırınca model kapasitesi artar. 8-64 tipik."),
            "n_a":             (4,   128, 32,   4,  True,  "Attention embedding boyutu. n_d ile aynı tutmak genellikle iyidir."),
            "n_steps":         (1,   10,  3,    1,  True,  "Karar adımı sayısı. 3-10 tipik. Artırınca overfitting riski artar."),
            "gamma":           (1.0, 2.0, 1.3,  0.05, False,"Özellik tekrar kullanım katsayısı. 1=tüm özellikler, 2=farklı özellikler tercih."),
            "momentum":        (0.01, 0.4, 0.02, 0.01, False,"Batch normalization momentumu. Küçük değer önerilir."),
            "mask_type":       (0,   1,   0,    1,  True,  "0=sparsemax (seyrek attention), 1=entmax (daha yumuşak). Genellikle 0 daha iyi."),
        }
    },
}


# ── Plugin ─────────────────────────────────────────────────────────────────────

class BoostingModelsPlugin(MLPlugin):

    @property
    def meta(self) -> PluginMeta:
        return PluginMeta(
            id="boosting_models",
            name="Boosting Models",
            description="XGBoost · LightGBM · CatBoost · Random Forest · GBM · TabNet karşılaştırma & ayar",
            icon="🚀",
            adds_wizard_step=True,
        )

    def activate(self, state) -> None:
        self._state = state
        self._current_model = "XGBoost"
        self._slider_values = {}   # model → {param → value}

    def build_panel(self) -> QWidget:
        w = QWidget()
        main_lay = QVBoxLayout(w)
        main_lay.setSpacing(10)
        main_lay.addWidget(SectionHeader(
            "🚀 Boosting Models",
            "Gradient boosting ve ensemble modellerini karşılaştırın ve ayarlayın"))

        tabs = QTabWidget()

        # ── Tab 1: Karşılaştırma ───────────────────────────────────────────
        cmp_tab = self._build_comparison_tab()
        tabs.addTab(cmp_tab, "📊 Karşılaştırma")

        # ── Tab 2: Model Ayarları ─────────────────────────────────────────
        tune_tab = self._build_tuning_tab()
        tabs.addTab(tune_tab, "⚙️ Parametre Ayarı")

        # ── Tab 3: Öneri Motoru ───────────────────────────────────────────
        rec_tab = self._build_recommendation_tab()
        tabs.addTab(rec_tab, "💡 Akıllı Öneri")

        # ── Tab 4: Üretilen Kod ───────────────────────────────────────────
        self._code_view = CodeEditor()
        tabs.addTab(self._code_view, "💻 Kod")

        main_lay.addWidget(tabs)
        return w

    # ── Comparison tab ─────────────────────────────────────────────────────────

    def _build_comparison_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        lay = QVBoxLayout(container)
        lay.setSpacing(8)

        lay.addWidget(InfoBanner(
            "Her modelin güçlü/zayıf yönlerini karşılaştırın. "
            "Verilerinize göre en uygun seçimi yapın.", "info"))

        # Header row
        grid = QGridLayout()
        grid.setSpacing(6)
        headers = ["Model", "Hız", "Doğruluk", "RAM", "Kategorik", "En İyi Kullanım"]
        for col, h in enumerate(headers):
            lbl = QLabel(f"<b>{h}</b>")
            lbl.setStyleSheet(f"color: {COLORS['accent']}; padding: 4px; "
                               f"background: {COLORS['surface2']}; border-radius: 4px;")
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(lbl, 0, col)

        for row, (name, info) in enumerate(MODELS.items(), start=1):
            # model name
            name_lbl = QLabel(f"{info['icon']} <b>{name}</b>")
            name_lbl.setStyleSheet(f"color: {COLORS['text']}; padding: 6px;")
            grid.addWidget(name_lbl, row, 0)

            for col, key in enumerate(["speed", "accuracy", "memory"], start=1):
                lbl = QLabel(info[key])
                lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                lbl.setStyleSheet(f"color: {COLORS['yellow']}; font-size: 11px;")
                grid.addWidget(lbl, row, col)

            cat_lbl = QLabel(info["categorical"])
            cat_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cat_lbl.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 11px;")
            grid.addWidget(cat_lbl, row, 4)

            best_lbl = QLabel(info["best_for"])
            best_lbl.setWordWrap(True)
            best_lbl.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 11px; padding: 2px;")
            grid.addWidget(best_lbl, row, 5)

            # separator
            sep = QFrame()
            sep.setFrameShape(QFrame.Shape.HLine)
            sep.setStyleSheet(f"background: {COLORS['border']}; max-height: 1px;")
            lay.addLayout(grid if row == 1 else QGridLayout())

        lay.addLayout(grid)

        # When to NOT use each model
        lay.addWidget(QLabel(""))
        avoid_box = QGroupBox("⚠️ Her Modelin Zayıf Noktası")
        avoid_lay = QVBoxLayout(avoid_box)
        for name, info in MODELS.items():
            lbl = QLabel(f"<b>{info['icon']} {name}</b>: {info['worst_for']}")
            lbl.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 12px;")
            lbl.setWordWrap(True)
            avoid_lay.addWidget(lbl)
        lay.addWidget(avoid_box)

        scroll.setWidget(container)
        return scroll

    # ── Tuning tab ─────────────────────────────────────────────────────────────

    def _build_tuning_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(8)

        # Model selector
        sel_row = QHBoxLayout()
        sel_row.addWidget(QLabel("Model Seç:"))
        self._model_combo = QComboBox()
        self._model_combo.addItems(list(MODELS.keys()))
        self._model_combo.currentTextChanged.connect(self._on_model_change)
        sel_row.addWidget(self._model_combo)
        sel_row.addStretch()
        lay.addLayout(sel_row)

        # Tagline
        self._tagline = InfoBanner(MODELS["XGBoost"]["tagline"], "info")
        lay.addWidget(self._tagline)

        # Install hint
        self._install_hint = InfoBanner("", "warning")
        self._install_hint.setVisible(False)
        lay.addWidget(self._install_hint)

        # Sliders scroll area
        slider_scroll = QScrollArea()
        slider_scroll.setWidgetResizable(True)
        self._slider_container = QWidget()
        self._slider_lay = QVBoxLayout(self._slider_container)
        slider_scroll.setWidget(self._slider_container)
        lay.addWidget(slider_scroll)

        # Code gen button
        gen_btn = QPushButton("💻 Kodu Üret")
        gen_btn.setObjectName("primary")
        gen_btn.clicked.connect(self._gen_code)
        lay.addWidget(gen_btn)

        # Build initial sliders
        self._build_sliders("XGBoost")
        return w

    def _on_model_change(self, model_name: str):
        self._current_model = model_name
        info = MODELS[model_name]

        self._tagline.findChild(QLabel).setText(
            f"{info['icon']}  {info['tagline']}")

        pkg = info["pip"]
        if pkg not in ("scikit-learn",):
            self._install_hint.findChild(QLabel).setText(
                f"⚙️ Kurulum gerekli: pip install {pkg}")
            self._install_hint.setVisible(True)
        else:
            self._install_hint.setVisible(False)

        self._build_sliders(model_name)
        self._gen_code()

    def _build_sliders(self, model_name: str):
        # Clear existing
        while self._slider_lay.count():
            item = self._slider_lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if model_name not in self._slider_values:
            self._slider_values[model_name] = {}

        params = MODELS[model_name]["params"]
        for param_name, (mn, mx, default, step, integer, tooltip) in params.items():
            current = self._slider_values[model_name].get(param_name, default)
            slider = LabeledSlider(
                param_name, mn, mx, current,
                step=step, integer=integer, tooltip=tooltip)
            slider.valueChanged.connect(
                lambda v, p=param_name, m=model_name: self._on_slider_change(m, p, v))
            self._slider_lay.addWidget(slider)

        self._slider_lay.addStretch()

    def _on_slider_change(self, model: str, param: str, val: float):
        if model not in self._slider_values:
            self._slider_values[model] = {}
        self._slider_values[model][param] = val
        self._gen_code()

    # ── Recommendation tab ─────────────────────────────────────────────────────

    def _build_recommendation_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(10)

        lay.addWidget(InfoBanner(
            "Veri setinizin özelliklerini girin — hangi modeli kullanmanız gerektiğini söyleyelim.", "info"))

        # Inputs
        inp_box = QGroupBox("Veri Seti Özellikleri")
        inp_lay = QVBoxLayout(inp_box)

        self._n_rows = LabeledSlider("Satır sayısı (bin)", 0.1, 100000, 10, step=0.1,
            tooltip="Veri setinizdeki örnek sayısı (bin cinsinden). Büyük veri → LightGBM öne çıkar.")
        self._n_cols = LabeledSlider("Özellik sayısı", 1, 5000, 20, step=1, integer=True,
            tooltip="Sütun sayısı. Yüksek boyutluluk bazı modelleri yavaşlatır.")
        self._cat_ratio = LabeledSlider("Kategorik sütun oranı (%)", 0, 100, 30, step=5, integer=True,
            tooltip="Kategorik sütunlar ne kadar fazla → CatBoost öne çıkar.")
        self._has_gpu = LabeledSlider("GPU mevcut? (0=Hayır, 1=Evet)", 0, 1, 0, step=1, integer=True,
            tooltip="GPU varsa TabNet ve XGBoost/LightGBM GPU modları etkinleşir.")
        self._ram_gb = LabeledSlider("Kullanılabilir RAM (GB)", 1, 512, 16, step=1, integer=True,
            tooltip="Az RAM → LightGBM tercih edin.")
        self._priority = LabeledSlider("Öncelik: 0=Hız, 1=Doğruluk", 0, 1, 1, step=1, integer=True,
            tooltip="Hız öncelikli → LightGBM. Doğruluk öncelikli → XGBoost/CatBoost/TabNet.")

        for s in [self._n_rows, self._n_cols, self._cat_ratio,
                  self._has_gpu, self._ram_gb, self._priority]:
            inp_lay.addWidget(s)

        lay.addWidget(inp_box)

        rec_btn = QPushButton("🔍 Model Öner")
        rec_btn.setObjectName("primary")
        rec_btn.clicked.connect(self._run_recommendation)
        lay.addWidget(rec_btn)

        self._rec_result = InfoBanner("Yukarıdaki bilgileri doldurun ve 'Model Öner' butonuna basın.", "info")
        lay.addWidget(self._rec_result)

        self._rec_ranking = QWidget()
        self._rec_rank_lay = QVBoxLayout(self._rec_ranking)
        lay.addWidget(self._rec_ranking)
        lay.addStretch()
        return w

    def _run_recommendation(self):
        n_rows   = self._n_rows.value() * 1000      # → actual rows
        n_cols   = self._n_cols.value()
        cat_pct  = self._cat_ratio.value()
        has_gpu  = bool(self._has_gpu.value())
        ram_gb   = self._ram_gb.value()
        accuracy_priority = bool(self._priority.value())

        scores = {}

        # XGBoost
        s = 70
        if n_rows > 100_000: s -= 10
        if n_rows > 1_000_000: s -= 15
        if cat_pct > 50: s -= 10
        if ram_gb < 8: s -= 10
        if accuracy_priority: s += 15
        scores["XGBoost"] = s

        # LightGBM
        s = 65
        if n_rows > 100_000: s += 20
        if n_rows > 1_000_000: s += 20
        if ram_gb < 8: s += 15
        if not accuracy_priority: s += 10
        if cat_pct > 30: s += 5
        scores["LightGBM"] = s

        # CatBoost
        s = 60
        if cat_pct > 30: s += 25
        if cat_pct > 60: s += 15
        if n_rows < 10_000: s += 10
        if accuracy_priority: s += 10
        if ram_gb < 4: s -= 10
        scores["CatBoost"] = s

        # Random Forest
        s = 50
        if n_rows < 50_000: s += 10
        if not accuracy_priority: s += 5
        if n_cols < 50: s += 5
        scores["Random Forest"] = s

        # Sklearn GBM
        s = 35
        if n_rows < 10_000: s += 15
        if not accuracy_priority: s += 5
        scores["Sklearn GBM"] = s

        # TabNet
        s = 30
        if n_rows > 500_000: s += 30
        if has_gpu: s += 25
        if accuracy_priority: s += 15
        if n_rows < 10_000: s -= 20
        if not has_gpu: s -= 10
        scores["TabNet"] = s

        # Clamp
        scores = {k: max(0, min(100, v)) for k, v in scores.items()}
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        winner = ranked[0][0]

        reasons = {
            "XGBoost": "dengeli performans, geniş ekosistem ve Kaggle kanıtlı doğruluk.",
            "LightGBM": "çok hızlı eğitim, düşük bellek kullanımı ve büyük veri performansı.",
            "CatBoost": "yüksek kategorik sütun oranı ve az ön işleme ihtiyacı.",
            "Random Forest": "hızlı baseline, yorumlanabilirlik ve az tuning ihtiyacı.",
            "Sklearn GBM": "ek kurulum gerektirmeyen, küçük veri için yeterli performans.",
            "TabNet": "çok büyük veri seti, GPU varlığı ve derin örüntü yakalama kapasitesi.",
        }
        self._rec_result.findChild(QLabel).setText(
            f"✅ <b>Önerilen: {MODELS[winner]['icon']} {winner}</b> — "
            f"Çünkü: {reasons.get(winner, '')}")

        # Clear ranking
        while self._rec_rank_lay.count():
            item = self._rec_rank_lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        self._rec_rank_lay.addWidget(QLabel("<b>Tam Sıralama:</b>"))
        colors = [COLORS['green'], COLORS['yellow'], COLORS['accent'],
                  COLORS['text_muted'], COLORS['text_muted'], COLORS['text_muted']]
        for i, (model, score) in enumerate(ranked):
            row = QHBoxLayout()
            rank_lbl = QLabel(f"  #{i+1}")
            rank_lbl.setStyleSheet(f"color: {colors[i]}; font-weight: bold; min-width: 30px;")
            name_lbl = QLabel(f"{MODELS[model]['icon']} {model}")
            name_lbl.setStyleSheet(f"color: {COLORS['text']}; min-width: 130px;")
            bar_frame = QFrame()
            bar_w = max(4, int(score * 2.5))
            bar_frame.setFixedSize(bar_w, 12)
            bar_frame.setStyleSheet(f"background: {colors[i]}; border-radius: 3px;")
            score_lbl = QLabel(f"{score}")
            score_lbl.setStyleSheet(f"color: {colors[i]}; min-width: 30px;")
            row.addWidget(rank_lbl)
            row.addWidget(name_lbl)
            row.addWidget(bar_frame)
            row.addWidget(score_lbl)
            row.addStretch()
            container = QWidget()
            container.setLayout(row)
            self._rec_rank_lay.addWidget(container)

        # Auto-select recommended model in tuning tab
        self._model_combo.setCurrentText(winner)

    # ── Code generation ────────────────────────────────────────────────────────

    def _gen_code(self):
        model = self._current_model
        code  = self._make_code(model)
        if hasattr(self, '_code_view'):
            self._code_view.set_code(code)

    def _make_code(self, model: str = None) -> str:
        model = model or self._current_model
        vals  = self._slider_values.get(model, {})
        params = MODELS[model]["params"]

        def v(param):
            default = params[param][2]
            val = vals.get(param, default)
            return int(val) if params[param][4] else val

        if model == "XGBoost":
            task_str = self._task_str("XGBRegressor", "XGBClassifier")
            return (f"import xgboost as xgb\n\n"
                    f"model = xgb.{task_str}(\n"
                    f"    n_estimators={v('n_estimators')},\n"
                    f"    learning_rate={v('learning_rate')},\n"
                    f"    max_depth={v('max_depth')},\n"
                    f"    subsample={v('subsample')},\n"
                    f"    colsample_bytree={v('colsample_bytree')},\n"
                    f"    reg_alpha={v('reg_alpha')},\n"
                    f"    reg_lambda={v('reg_lambda')},\n"
                    f"    min_child_weight={v('min_child_weight')},\n"
                    f"    random_state=42, n_jobs=-1,\n"
                    f"    # device='cuda',  # GPU için uncomment edin\n"
                    f")\n\n"
                    f"model.fit(X_train, y_train,\n"
                    f"    eval_set=[(X_val, y_val)],\n"
                    f"    verbose=50)\n\n"
                    f"# Feature importance\n"
                    f"import matplotlib.pyplot as plt\n"
                    f"xgb.plot_importance(model, max_num_features=20)\n"
                    f"plt.tight_layout(); plt.show()")

        elif model == "LightGBM":
            task_str = self._task_str("LGBMRegressor", "LGBMClassifier")
            return (f"import lightgbm as lgb\n\n"
                    f"model = lgb.{task_str}(\n"
                    f"    n_estimators={v('n_estimators')},\n"
                    f"    learning_rate={v('learning_rate')},\n"
                    f"    max_depth={v('max_depth')},\n"
                    f"    num_leaves={v('num_leaves')},\n"
                    f"    min_child_samples={v('min_child_samples')},\n"
                    f"    subsample={v('subsample')},\n"
                    f"    colsample_bytree={v('colsample_bytree')},\n"
                    f"    reg_alpha={v('reg_alpha')},\n"
                    f"    random_state=42, n_jobs=-1, verbose=-1,\n"
                    f"    # device='gpu',  # GPU için uncomment edin\n"
                    f")\n\n"
                    f"model.fit(X_train, y_train,\n"
                    f"    eval_set=[(X_val, y_val)],\n"
                    f"    callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)])\n\n"
                    f"lgb.plot_importance(model, max_num_features=20)\n"
                    f"import matplotlib.pyplot as plt; plt.show()")

        elif model == "CatBoost":
            task_str = self._task_str("CatBoostRegressor", "CatBoostClassifier")
            return (f"from catboost import {task_str}, Pool\n\n"
                    f"# Kategorik sütunları otomatik algılar!\n"
                    f"cat_features = [i for i, col in enumerate(feature_cols)\n"
                    f"    if df[col].dtype == 'object']\n\n"
                    f"train_pool = Pool(X_train, y_train, cat_features=cat_features)\n"
                    f"val_pool   = Pool(X_val,   y_val,   cat_features=cat_features)\n\n"
                    f"model = {task_str}(\n"
                    f"    iterations={v('iterations')},\n"
                    f"    learning_rate={v('learning_rate')},\n"
                    f"    depth={v('depth')},\n"
                    f"    l2_leaf_reg={v('l2_leaf_reg')},\n"
                    f"    border_count={v('border_count')},\n"
                    f"    bagging_temperature={v('bagging_temperature')},\n"
                    f"    random_strength={v('random_strength')},\n"
                    f"    random_seed=42, verbose=100,\n"
                    f"    # task_type='GPU',  # GPU için uncomment edin\n"
                    f")\n"
                    f"model.fit(train_pool, eval_set=val_pool, early_stopping_rounds=50)\n\n"
                    f"print('Feature importances:')\n"
                    f"fi = dict(zip(feature_cols, model.get_feature_importance()))\n"
                    f"print(sorted(fi.items(), key=lambda x: -x[1])[:10])")

        elif model == "Random Forest":
            task_str = self._task_str("RandomForestRegressor", "RandomForestClassifier")
            return (f"from sklearn.ensemble import {task_str}\n\n"
                    f"model = {task_str}(\n"
                    f"    n_estimators={v('n_estimators')},\n"
                    f"    max_depth={v('max_depth') if v('max_depth') > 1 else 'None'},\n"
                    f"    min_samples_split={v('min_samples_split')},\n"
                    f"    min_samples_leaf={v('min_samples_leaf')},\n"
                    f"    max_features={v('max_features')},\n"
                    f"    bootstrap=bool({v('bootstrap')}),\n"
                    f"    random_state=42, n_jobs=-1\n"
                    f")\n"
                    f"model.fit(X_train, y_train)\n\n"
                    f"# Feature importance\n"
                    f"import numpy as np, matplotlib.pyplot as plt\n"
                    f"fi = model.feature_importances_\n"
                    f"top = np.argsort(fi)[-20:]\n"
                    f"plt.barh([feature_cols[i] for i in top], fi[top])\n"
                    f"plt.title('Feature Importance'); plt.tight_layout(); plt.show()")

        elif model == "Sklearn GBM":
            task_str = self._task_str("GradientBoostingRegressor", "GradientBoostingClassifier")
            return (f"from sklearn.ensemble import {task_str}\n\n"
                    f"model = {task_str}(\n"
                    f"    n_estimators={v('n_estimators')},\n"
                    f"    learning_rate={v('learning_rate')},\n"
                    f"    max_depth={v('max_depth')},\n"
                    f"    subsample={v('subsample')},\n"
                    f"    min_samples_split={v('min_samples_split')},\n"
                    f"    max_features={v('max_features')},\n"
                    f"    random_state=42\n"
                    f")\n"
                    f"model.fit(X_train, y_train)\n"
                    f"print('Train score:', model.score(X_train, y_train))\n"
                    f"print('Val score:  ', model.score(X_val, y_val))")

        elif model == "TabNet":
            task_str = self._task_str("TabNetRegressor", "TabNetClassifier")
            return (f"# pip install pytorch-tabnet\n"
                    f"from pytorch_tabnet.tab_model import {task_str}\n"
                    f"import numpy as np\n\n"
                    f"model = {task_str}(\n"
                    f"    n_d={v('n_d')}, n_a={v('n_a')},\n"
                    f"    n_steps={v('n_steps')},\n"
                    f"    gamma={v('gamma')},\n"
                    f"    momentum={v('momentum')},\n"
                    f"    optimizer_fn=__import__('torch').optim.Adam,\n"
                    f"    optimizer_params=dict(lr=2e-2),\n"
                    f"    scheduler_params={{'step_size':50,'gamma':0.9}},\n"
                    f"    scheduler_fn=__import__('torch').optim.lr_scheduler.StepLR,\n"
                    f"    verbose=10, seed=42\n"
                    f")\n\n"
                    f"model.fit(\n"
                    f"    X_train=X_train.astype(np.float32),\n"
                    f"    y_train=y_train.reshape(-1,1).astype(np.float32),\n"
                    f"    eval_set=[(X_val.astype(np.float32),\n"
                    f"               y_val.reshape(-1,1).astype(np.float32))],\n"
                    f"    patience=30, max_epochs=200\n"
                    f")")
        return f"# {model} kodu burada"

    def _task_str(self, reg: str, cls: str) -> str:
        try:
            from core.state_manager import MLTask
            task = self._state.task
            if task == MLTask.REGRESSION:
                return reg
        except Exception:
            pass
        return cls

    def on_step_enter(self, state) -> None:
        self._state = state

    def generate_code(self, state) -> str:
        return self._make_code(self._current_model)
