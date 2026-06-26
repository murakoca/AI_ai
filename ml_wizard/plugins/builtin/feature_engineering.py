"""
Plugin: Feature Engineering
Polynomial features, feature selection, PCA/UMAP, encoding strategies.
"""
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QComboBox, QLabel,
                              QGroupBox, QCheckBox, QTabWidget)
from plugins.base import MLPlugin, PluginMeta
from ui.widgets import CodeEditor, InfoBanner, SectionHeader, LabeledSlider


class FeatureEngineeringPlugin(MLPlugin):

    @property
    def meta(self) -> PluginMeta:
        return PluginMeta(
            id="feature_engineering",
            name="Feature Engineering",
            description="Polynomial · PCA/UMAP · Selection · Encoding · Interaction features",
            icon="⚗️",
            adds_wizard_step=True,
        )

    def activate(self, state) -> None:
        self._state = state

    def build_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(SectionHeader("⚗️ Feature Engineering",
                                    "Ham özelliklerden daha iyi özellikler türetin"))

        tabs = QTabWidget()

        # ── Selection tab ──────────────────────────────────────────────────
        sel_tab = QWidget()
        sl = QVBoxLayout(sel_tab)
        sl.addWidget(InfoBanner("Gereksiz özellikleri eleme → overfitting azalır, hız artar", "info"))
        self._sel_method = QComboBox()
        self._sel_method.addItems(["SelectKBest (f_regression)", "SelectKBest (chi2)",
                                    "Recursive Feature Elimination (RFE)",
                                    "SelectFromModel (L1)", "Variance Threshold",
                                    "BORUTA"])
        sl.addWidget(QLabel("Yöntem:"))
        sl.addWidget(self._sel_method)
        self._k_features = LabeledSlider("Seçilecek özellik sayısı", 1, 100, 10, step=1, integer=True,
            tooltip="Seçim yönteminin tutacağı özellik sayısı.")
        sl.addWidget(self._k_features)
        self._sel_code = CodeEditor()
        self._sel_code.set_code(self._sel_make_code())
        sl.addWidget(QLabel("Kod:"))
        sl.addWidget(self._sel_code)
        self._sel_method.currentTextChanged.connect(lambda _: self._sel_code.set_code(self._sel_make_code()))
        self._k_features.valueChanged.connect(lambda _: self._sel_code.set_code(self._sel_make_code()))
        tabs.addTab(sel_tab, "🎯 Selection")

        # ── Transform tab ──────────────────────────────────────────────────
        tr_tab = QWidget()
        tl = QVBoxLayout(tr_tab)
        tl.addWidget(InfoBanner("Özellik dönüşümleri → lineer modellerde doğrusal olmayan ilişki yakalanır", "info"))
        self._poly_deg = LabeledSlider("Polynomial degree", 2, 4, 2, step=1, integer=True,
            tooltip="2 = kareleme + çarpım. 3+ çok özellikte kombinatoryal patlama olur.")
        self._log_transform = QCheckBox("Log transform (sağa çarpık dağılımlar için)")
        self._sqrt_transform = QCheckBox("Sqrt transform")
        self._box_cox = QCheckBox("Box-Cox transform (pozitif özellikler)")
        tl.addWidget(self._poly_deg)
        for c in [self._log_transform, self._sqrt_transform, self._box_cox]:
            tl.addWidget(c)
        self._tr_code = CodeEditor()
        self._tr_code.set_code(self._tr_make_code())
        tl.addWidget(QLabel("Kod:"))
        tl.addWidget(self._tr_code)
        tabs.addTab(tr_tab, "🔄 Transform")

        # ── Dim Reduction tab ──────────────────────────────────────────────
        dr_tab = QWidget()
        dl = QVBoxLayout(dr_tab)
        dl.addWidget(InfoBanner("Boyut indirgeme → görselleştirme ve hız iyileştirme", "info"))
        self._dr_method = QComboBox()
        self._dr_method.addItems(["PCA", "UMAP", "t-SNE", "ICA",
                                   "Kernel PCA", "Autoencoder (PyTorch)"])
        self._dr_method.currentTextChanged.connect(self._on_dr_change)
        dl.addWidget(QLabel("Yöntem:"))
        dl.addWidget(self._dr_method)
        self._n_components = LabeledSlider("n_components", 2, 128, 32, step=2, integer=True,
            tooltip="Hedef boyut. PCA için varyans grafiğine bakın.")
        dl.addWidget(self._n_components)
        self._dr_info = InfoBanner("PCA: doğrusal, hızlı. Varyans korunumu garantili.", "info")
        dl.addWidget(self._dr_info)
        self._dr_code = CodeEditor()
        self._dr_code.set_code(self._dr_make_code())
        dl.addWidget(QLabel("Kod:"))
        dl.addWidget(self._dr_code)
        self._dr_method.currentTextChanged.connect(lambda _: self._dr_code.set_code(self._dr_make_code()))
        self._n_components.valueChanged.connect(lambda _: self._dr_code.set_code(self._dr_make_code()))
        tabs.addTab(dr_tab, "📉 Dim Reduction")

        # ── Encoding tab ───────────────────────────────────────────────────
        enc_tab = QWidget()
        el = QVBoxLayout(enc_tab)
        el.addWidget(InfoBanner("Kategorik sütunlar için encoding stratejisi", "info"))
        self._enc_method = QComboBox()
        self._enc_method.addItems(["One-Hot Encoding", "Label Encoding",
                                    "Ordinal Encoding", "Target Encoding",
                                    "Binary Encoding", "Frequency Encoding"])
        el.addWidget(QLabel("Yöntem:"))
        el.addWidget(self._enc_method)
        self._enc_code = CodeEditor()
        self._enc_code.set_code(self._enc_make_code())
        el.addWidget(QLabel("Kod:"))
        el.addWidget(self._enc_code)
        self._enc_method.currentTextChanged.connect(lambda _: self._enc_code.set_code(self._enc_make_code()))
        tabs.addTab(enc_tab, "🔤 Encoding")

        lay.addWidget(tabs)
        return w

    def _sel_make_code(self) -> str:
        m = self._sel_method.currentText() if hasattr(self, '_sel_method') else "SelectKBest (f_regression)"
        k = int(self._k_features.value()) if hasattr(self, '_k_features') else 10
        if "f_regression" in m:
            return (f"from sklearn.feature_selection import SelectKBest, f_regression\n\n"
                    f"selector = SelectKBest(f_regression, k={k})\n"
                    f"X_selected = selector.fit_transform(X_train, y_train)\n"
                    f"print('Selected features:', selector.get_feature_names_out(feature_cols))")
        elif "chi2" in m:
            return (f"from sklearn.feature_selection import SelectKBest, chi2\n\n"
                    f"selector = SelectKBest(chi2, k={k})\n"
                    f"X_selected = selector.fit_transform(X_train, y_train)")
        elif "RFE" in m:
            return (f"from sklearn.feature_selection import RFE\n\n"
                    f"selector = RFE(model, n_features_to_select={k}, step=1)\n"
                    f"selector.fit(X_train, y_train)\n"
                    f"print('Selected:', [f for f,s in zip(feature_cols, selector.support_) if s])")
        elif "L1" in m:
            return (f"from sklearn.feature_selection import SelectFromModel\n"
                    f"from sklearn.linear_model import Lasso\n\n"
                    f"lasso = Lasso(alpha=0.01)\n"
                    f"selector = SelectFromModel(lasso, max_features={k})\n"
                    f"X_selected = selector.fit_transform(X_train, y_train)")
        elif "Variance" in m:
            return (f"from sklearn.feature_selection import VarianceThreshold\n\n"
                    f"selector = VarianceThreshold(threshold=0.01)\n"
                    f"X_selected = selector.fit_transform(X_train)")
        return ("# pip install boruta-py\nfrom boruta import BorutaPy\n\n"
                "boruta = BorutaPy(model, n_estimators='auto', random_state=42)\n"
                "boruta.fit(X_train, y_train)\n"
                "X_selected = boruta.transform(X_train)")

    def _tr_make_code(self) -> str:
        deg = int(self._poly_deg.value()) if hasattr(self, '_poly_deg') else 2
        parts = [f"from sklearn.preprocessing import PolynomialFeatures\n\n"
                 f"poly = PolynomialFeatures(degree={deg}, include_bias=False)\n"
                 f"X_poly = poly.fit_transform(X_train)\n"
                 f"print('Features:', X_train.shape[1], '→', X_poly.shape[1])"]
        if hasattr(self, '_log_transform') and self._log_transform.isChecked():
            parts.append("\nimport numpy as np\nX_log = np.log1p(X_train)  # log(1+x)")
        if hasattr(self, '_box_cox') and self._box_cox.isChecked():
            parts.append("\nfrom scipy.stats import boxcox\nX_bc, _ = boxcox(X_train + 1e-6)")
        return "\n".join(parts)

    def _dr_make_code(self) -> str:
        m = self._dr_method.currentText() if hasattr(self, '_dr_method') else "PCA"
        n = int(self._n_components.value()) if hasattr(self, '_n_components') else 32
        if m == "PCA":
            return (f"from sklearn.decomposition import PCA\nimport matplotlib.pyplot as plt\n\n"
                    f"pca = PCA(n_components={n})\nX_reduced = pca.fit_transform(X_train)\n"
                    f"print(f'Explained variance: {{pca.explained_variance_ratio_.cumsum()[-1]:.3f}}')\n"
                    f"plt.plot(pca.explained_variance_ratio_.cumsum())\nplt.xlabel('Components'); plt.show()")
        elif m == "UMAP":
            return (f"# pip install umap-learn\nimport umap\n\n"
                    f"reducer = umap.UMAP(n_components={n}, random_state=42)\n"
                    f"X_reduced = reducer.fit_transform(X_train)")
        elif m == "t-SNE":
            return (f"from sklearn.manifold import TSNE\n\n"
                    f"tsne = TSNE(n_components=min({n},3), random_state=42, perplexity=30)\n"
                    f"X_reduced = tsne.fit_transform(X_train[:2000])")
        elif m == "ICA":
            return (f"from sklearn.decomposition import FastICA\n\n"
                    f"ica = FastICA(n_components={n}, random_state=42)\n"
                    f"X_reduced = ica.fit_transform(X_train)")
        return f"# Kernel PCA\nfrom sklearn.decomposition import KernelPCA\nkpca = KernelPCA(n_components={n}, kernel='rbf')\nX_reduced = kpca.fit_transform(X_train)"

    def _on_dr_change(self, m: str):
        tips = {
            "PCA":              "Doğrusal, hızlı. Varyansı maksimize eder. Skalasız veride iyi.",
            "UMAP":             "Doğrusal olmayan. t-SNE'den hızlı. Kümeleme yapısını korur.",
            "t-SNE":            "Görselleştirme için mükemmel. Büyük veride yavaş.",
            "ICA":              "Bağımsız bileşenler. Kaynak ayrıştırma (ses, fMRI).",
            "Kernel PCA":       "RBF kernel ile doğrusal olmayan PCA.",
            "Autoencoder (PyTorch)": "Derin boyut indirgeme. En güçlü ama en yavaş.",
        }
        if hasattr(self, '_dr_info'):
            self._dr_info.findChild(QLabel).setText(tips.get(m, ""))

    def _enc_make_code(self) -> str:
        m = self._enc_method.currentText() if hasattr(self, '_enc_method') else "One-Hot Encoding"
        if "One-Hot" in m:
            return ("from sklearn.preprocessing import OneHotEncoder\nfrom sklearn.compose import ColumnTransformer\n\n"
                    "cat_cols = df.select_dtypes(include='object').columns.tolist()\n"
                    "ohe = ColumnTransformer([('ohe', OneHotEncoder(handle_unknown='ignore'), cat_cols)], remainder='passthrough')\n"
                    "X_enc = ohe.fit_transform(X_train)")
        elif "Target" in m:
            return ("# pip install category_encoders\nimport category_encoders as ce\n\n"
                    "encoder = ce.TargetEncoder(cols=cat_cols)\nX_enc = encoder.fit_transform(X_train, y_train)")
        elif "Binary" in m:
            return ("import category_encoders as ce\n\nencoder = ce.BinaryEncoder(cols=cat_cols)\nX_enc = encoder.fit_transform(X_train)")
        elif "Frequency" in m:
            return ("freq_map = X_train[col].value_counts() / len(X_train)\nX_train[col+'_freq'] = X_train[col].map(freq_map)")
        return ("from sklearn.preprocessing import LabelEncoder\n\nle = LabelEncoder()\nX_train[col] = le.fit_transform(X_train[col])")

    def generate_code(self, state) -> str:
        return self._sel_make_code()
