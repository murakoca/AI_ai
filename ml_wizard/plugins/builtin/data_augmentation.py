"""
Plugin: Data Augmentation
Tabular (SMOTE/noise), Image (torchvision transforms), Text (back-translation/synonym).
"""
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QComboBox, QLabel,
                              QGroupBox, QCheckBox, QTabWidget)
from plugins.base import MLPlugin, PluginMeta
from ui.widgets import CodeEditor, InfoBanner, SectionHeader, LabeledSlider, COLORS


class DataAugmentationPlugin(MLPlugin):

    @property
    def meta(self) -> PluginMeta:
        return PluginMeta(
            id="data_augmentation",
            name="Data Augmentation",
            description="SMOTE · Image transforms · Text augmentation · Noise injection",
            icon="🔀",
            adds_wizard_step=True,
        )

    def activate(self, state) -> None:
        self._state = state

    def build_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(SectionHeader("🔀 Data Augmentation",
                                    "Veri setini yapay örneklerle genişletin"))

        tabs = QTabWidget()

        # ── Tabular tab ────────────────────────────────────────────────────
        tab_tab = QWidget()
        tl = QVBoxLayout(tab_tab)
        tl.addWidget(InfoBanner(
            "Tabular augmentation: dengesiz sınıflar için SMOTE veya gürültü ekleme", "info"))

        self._tab_method = QComboBox()
        self._tab_method.addItems(["SMOTE", "ADASYN", "Gaussian Noise",
                                   "Mixup", "Feature Dropout"])
        tl.addWidget(QLabel("Yöntem:"))
        tl.addWidget(self._tab_method)

        self._smote_k = LabeledSlider("k_neighbors", 3, 10, 5, step=1, integer=True,
            tooltip="SMOTE komşu sayısı. Az komşu = daha lokal interpolasyon.")
        self._noise_std = LabeledSlider("Noise Std", 0.001, 0.5, 0.05, step=0.001,
            tooltip="Gaussian gürültü standart sapması. Yüksek = daha agresif augmentation.")
        self._aug_ratio = LabeledSlider("Augmentation Oranı", 0.1, 5.0, 1.0, step=0.1,
            tooltip="1.0 = veri setini ikiye katla. 0.5 = %50 artır.")
        tl.addWidget(self._smote_k)
        tl.addWidget(self._noise_std)
        tl.addWidget(self._aug_ratio)

        self._tab_code = CodeEditor()
        self._tab_code.set_code(self._tabular_code())
        tl.addWidget(QLabel("Kod:"))
        tl.addWidget(self._tab_code)
        self._tab_method.currentTextChanged.connect(lambda _: self._tab_code.set_code(self._tabular_code()))
        tabs.addTab(tab_tab, "📊 Tabular")

        # ── Image tab ──────────────────────────────────────────────────────
        img_tab = QWidget()
        il = QVBoxLayout(img_tab)
        il.addWidget(InfoBanner("torchvision transforms pipeline", "info"))

        self._flip_h = QCheckBox("Horizontal Flip")
        self._flip_h.setChecked(True)
        self._flip_v = QCheckBox("Vertical Flip")
        self._rotation = LabeledSlider("Rotation (derece)", 0, 90, 15, step=5, integer=True,
            tooltip="Görüntüyü rastgele döndür. Yüksek = daha agresif.")
        self._color_jitter = LabeledSlider("Color Jitter", 0.0, 1.0, 0.2, step=0.05,
            tooltip="Renk, parlaklık, kontrast bozma gücü.")
        self._crop = QCheckBox("Random Crop")
        self._crop.setChecked(True)
        self._normalize = QCheckBox("ImageNet Normalization")
        self._normalize.setChecked(True)
        for chk in [self._flip_h, self._flip_v, self._crop, self._normalize]:
            il.addWidget(chk)
        il.addWidget(self._rotation)
        il.addWidget(self._color_jitter)

        self._img_code = CodeEditor()
        self._img_code.set_code(self._image_code())
        il.addWidget(QLabel("Kod:"))
        il.addWidget(self._img_code)
        tabs.addTab(img_tab, "🖼️ Image")

        # ── Text tab ───────────────────────────────────────────────────────
        txt_tab = QWidget()
        txtl = QVBoxLayout(txt_tab)
        txtl.addWidget(InfoBanner("NLP augmentation: eş anlamlı sözcük, back-translation, maskeleme", "info"))

        self._txt_method = QComboBox()
        self._txt_method.addItems(["Synonym Replacement", "Random Deletion",
                                   "Random Swap", "Back-Translation (opus-mt)"])
        txtl.addWidget(QLabel("Yöntem:"))
        txtl.addWidget(self._txt_method)

        self._txt_aug_p = LabeledSlider("Augmentation P", 0.05, 0.5, 0.1, step=0.05,
            tooltip="Her token'ın dönüştürülme olasılığı.")
        txtl.addWidget(self._txt_aug_p)

        self._txt_code = CodeEditor()
        self._txt_code.set_code(self._text_code())
        txtl.addWidget(QLabel("Kod:"))
        txtl.addWidget(self._txt_code)
        self._txt_method.currentTextChanged.connect(lambda _: self._txt_code.set_code(self._text_code()))
        tabs.addTab(txt_tab, "📝 Text")

        lay.addWidget(tabs)
        return w

    def _tabular_code(self) -> str:
        method = self._tab_method.currentText() if hasattr(self, '_tab_method') else "SMOTE"
        k = int(self._smote_k.value()) if hasattr(self, '_smote_k') else 5
        if method == "SMOTE":
            return (f"# pip install imbalanced-learn\n"
                    f"from imblearn.over_sampling import SMOTE\n\n"
                    f"sm = SMOTE(k_neighbors={k}, random_state=42)\n"
                    f"X_res, y_res = sm.fit_resample(X_train, y_train)\n"
                    f"print(f'Before: {{len(X_train)}} → After: {{len(X_res)}}')")
        elif method == "ADASYN":
            return (f"from imblearn.over_sampling import ADASYN\n\n"
                    f"ada = ADASYN(n_neighbors={k}, random_state=42)\n"
                    f"X_res, y_res = ada.fit_resample(X_train, y_train)")
        elif method == "Gaussian Noise":
            std = self._noise_std.value() if hasattr(self, '_noise_std') else 0.05
            return (f"import numpy as np\n\n"
                    f"noise = np.random.normal(0, {std:.4f}, X_train.shape)\n"
                    f"X_aug = np.vstack([X_train, X_train + noise])\n"
                    f"y_aug = np.concatenate([y_train, y_train])\n"
                    f"print('Augmented:', X_aug.shape)")
        elif method == "Mixup":
            return (f"import numpy as np\n\n"
                    f"def mixup(X, y, alpha=0.2):\n"
                    f"    lam = np.random.beta(alpha, alpha)\n"
                    f"    idx = np.random.permutation(len(X))\n"
                    f"    return lam*X + (1-lam)*X[idx], lam*y + (1-lam)*y[idx]\n\n"
                    f"X_mix, y_mix = mixup(X_train, y_train)")
        return "# Feature Dropout: drop random features per sample during training"

    def _image_code(self) -> str:
        rot = int(self._rotation.value()) if hasattr(self, '_rotation') else 15
        cj = self._color_jitter.value() if hasattr(self, '_color_jitter') else 0.2
        transforms = ["transforms.RandomHorizontalFlip(p=0.5)"]
        if hasattr(self, '_flip_v') and self._flip_v.isChecked():
            transforms.append("transforms.RandomVerticalFlip(p=0.5)")
        if rot > 0:
            transforms.append(f"transforms.RandomRotation({rot})")
        if cj > 0:
            transforms.append(f"transforms.ColorJitter({cj}, {cj}, {cj}, {cj/4:.2f})")
        if hasattr(self, '_crop') and self._crop.isChecked():
            transforms.append("transforms.RandomResizedCrop(224, scale=(0.8, 1.0))")
        transforms.append("transforms.ToTensor()")
        if hasattr(self, '_normalize') and self._normalize.isChecked():
            transforms.append("transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])")
        t_str = ",\n    ".join(transforms)
        return (f"from torchvision import transforms\n\n"
                f"train_transform = transforms.Compose([\n    {t_str}\n])\n\n"
                f"val_transform = transforms.Compose([\n"
                f"    transforms.Resize(256), transforms.CenterCrop(224),\n"
                f"    transforms.ToTensor(),\n"
                f"    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])\n])")

    def _text_code(self) -> str:
        method = self._txt_method.currentText() if hasattr(self, '_txt_method') else "Synonym Replacement"
        p = self._txt_aug_p.value() if hasattr(self, '_txt_aug_p') else 0.1
        if "Synonym" in method:
            return (f"# pip install nlpaug\nimport nlpaug.augmenter.word as naw\n\n"
                    f"aug = naw.SynonymAug(aug_p={p})\n"
                    f"augmented = aug.augment(texts)")
        elif "Deletion" in method:
            return (f"import nlpaug.augmenter.word as naw\n\n"
                    f"aug = naw.RandomWordAug(action='delete', aug_p={p})\n"
                    f"augmented = aug.augment(texts)")
        elif "Back-Translation" in method:
            return (f"# pip install transformers sentencepiece\n"
                    f"from transformers import MarianMTModel, MarianTokenizer\n\n"
                    f"# EN → DE → EN back-translation\n"
                    f"en2de = MarianMTModel.from_pretrained('Helsinki-NLP/opus-mt-en-de')\n"
                    f"de2en = MarianMTModel.from_pretrained('Helsinki-NLP/opus-mt-de-en')\n"
                    f"# translate batch and use as augmented samples")
        return "# Random swap: exchange word positions randomly"

    def generate_code(self, state) -> str:
        from core.state_manager import MLTask
        if state.task == MLTask.IMAGE_CLASSIFICATION:
            return self._image_code()
        elif state.task == MLTask.NLP_TEXT_CLASSIFICATION:
            return self._text_code()
        return self._tabular_code()
