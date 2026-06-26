"""
Plugin: Pretrained Models
Transfer learning from HuggingFace, torchvision, timm, and Keras Applications.
"""
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QComboBox, QLabel,
                              QGroupBox, QCheckBox, QLineEdit, QHBoxLayout)
from plugins.base import MLPlugin, PluginMeta
from ui.widgets import CodeEditor, InfoBanner, SectionHeader, LabeledSlider


class PretrainedModelsPlugin(MLPlugin):

    @property
    def meta(self) -> PluginMeta:
        return PluginMeta(
            id="pretrained_models",
            name="Pretrained Models",
            description="HuggingFace · torchvision · timm · Keras Applications transfer learning",
            icon="🤗",
            adds_wizard_step=True,
        )

    def activate(self, state) -> None:
        self._state = state

    def build_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(SectionHeader("🤗 Pretrained Models",
                                    "Hazır ağırlıklar ile transfer learning"))

        src_box = QGroupBox("Model Kaynağı")
        sl = QVBoxLayout(src_box)
        self._source = QComboBox()
        self._source.addItems(["torchvision (Image)", "HuggingFace Transformers (NLP)",
                                "timm (Image)", "Keras Applications (Image)",
                                "HuggingFace (Tabular - TabPFN)", "OpenAI CLIP"])
        self._source.currentTextChanged.connect(self._on_source_change)
        sl.addWidget(self._source)
        self._src_info = InfoBanner("torchvision: ResNet/EfficientNet görüntü modelleri", "info")
        sl.addWidget(self._src_info)
        lay.addWidget(src_box)

        model_box = QGroupBox("Model Seçimi")
        ml = QVBoxLayout(model_box)
        self._model_name = QComboBox()
        self._model_name.addItems(["resnet50", "efficientnet_b0", "vgg16",
                                    "mobilenet_v3_large", "vit_b_16"])
        ml.addWidget(self._model_name)
        lay.addWidget(model_box)

        ft_box = QGroupBox("Fine-Tuning Stratejisi")
        fl = QVBoxLayout(ft_box)
        self._strategy = QComboBox()
        self._strategy.addItems(["Feature Extraction (son katman)",
                                  "Partial Fine-Tune (son N katman)",
                                  "Full Fine-Tune"])
        self._strategy.currentTextChanged.connect(self._on_strategy_change)
        fl.addWidget(self._strategy)
        self._strat_info = InfoBanner("Feature Extraction: base model dondurulur, sadece head eğitilir", "info")
        fl.addWidget(self._strat_info)
        self._unfreeze_n = LabeledSlider("Son N katman çöz", 1, 20, 3, step=1, integer=True,
            tooltip="Partial fine-tune modunda kaç katman açılsın.")
        fl.addWidget(self._unfreeze_n)
        lay.addWidget(ft_box)

        self._num_classes = LabeledSlider("Sınıf sayısı", 2, 1000, 10, step=1, integer=True,
            tooltip="Çıkış katmanı bu sayıya göre yeniden oluşturulur.")
        lay.addWidget(self._num_classes)

        self._code = CodeEditor()
        self._code.set_code(self._make_code())
        lay.addWidget(QLabel("Kod:"))
        lay.addWidget(self._code)
        self._source.currentTextChanged.connect(lambda _: self._code.set_code(self._make_code()))
        self._model_name.currentTextChanged.connect(lambda _: self._code.set_code(self._make_code()))
        self._strategy.currentTextChanged.connect(lambda _: self._code.set_code(self._make_code()))
        return w

    def _on_source_change(self, s: str):
        tips = {
            "torchvision (Image)":              "ResNet, EfficientNet, ViT. ImageNet ağırlıkları.",
            "HuggingFace Transformers (NLP)":   "BERT, GPT2, RoBERTa. 50k+ model.",
            "timm (Image)":                     "1000+ görüntü modeli. SOTA mimariler.",
            "Keras Applications (Image)":       "VGG, InceptionV3, MobileNet. TF/Keras için.",
            "HuggingFace (Tabular - TabPFN)":   "TabPFN: küçük tabular veri için SOTA transformer.",
            "OpenAI CLIP":                      "Görüntü-metin çift encoder. Zero-shot sınıflandırma.",
        }
        self._src_info.findChild(QLabel).setText(tips.get(s, ""))
        model_options = {
            "torchvision (Image)":              ["resnet50","efficientnet_b0","vgg16","mobilenet_v3_large","vit_b_16"],
            "HuggingFace Transformers (NLP)":   ["bert-base-uncased","roberta-base","distilbert-base-uncased","xlm-roberta-base"],
            "timm (Image)":                     ["efficientnetv2_s","convnext_small","swin_tiny_patch4_window7_224"],
            "Keras Applications (Image)":       ["ResNet50","EfficientNetB0","InceptionV3","MobileNetV2"],
            "HuggingFace (Tabular - TabPFN)":   ["TabPFNClassifier"],
            "OpenAI CLIP":                      ["openai/clip-vit-base-patch32","openai/clip-vit-large-patch14"],
        }
        self._model_name.clear()
        self._model_name.addItems(model_options.get(s, []))

    def _on_strategy_change(self, s: str):
        tips = {
            "Feature Extraction (son katman)":  "En hızlı. Temel özellikler değişmez, sadece sınıflandırıcı öğrenir.",
            "Partial Fine-Tune (son N katman)": "Orta yol. Son N katman eğitilir, geri kalanlar dondurulur.",
            "Full Fine-Tune":                   "En güçlü ama en yavaş ve overfitting riski yüksek. Çok veri şart.",
        }
        self._strat_info.findChild(QLabel).setText(tips.get(s, ""))

    def _make_code(self) -> str:
        src = self._source.currentText() if hasattr(self, '_source') else "torchvision (Image)"
        mn = self._model_name.currentText() if hasattr(self, '_model_name') else "resnet50"
        strat = self._strategy.currentText() if hasattr(self, '_strategy') else "Feature Extraction (son katman)"
        nc = int(self._num_classes.value()) if hasattr(self, '_num_classes') else 10

        if "torchvision" in src:
            freeze = "for param in model.parameters():\n        param.requires_grad = False\n" if "Feature" in strat else ""
            return (f"import torch, torchvision\nfrom torchvision import models\n\n"
                    f"model = models.{mn}(weights='IMAGENET1K_V1')\n"
                    f"{freeze}\n"
                    f"# Replace classifier head\n"
                    f"in_features = model.fc.in_features\n"
                    f"model.fc = torch.nn.Linear(in_features, {nc})\n"
                    f"model = model.to(DEVICE)\n"
                    f"print('Parameters:', sum(p.numel() for p in model.parameters() if p.requires_grad):,)")
        elif "HuggingFace Transformers" in src:
            return (f"from transformers import AutoTokenizer, AutoModelForSequenceClassification\n\n"
                    f"tokenizer = AutoTokenizer.from_pretrained('{mn}')\n"
                    f"model = AutoModelForSequenceClassification.from_pretrained(\n"
                    f"    '{mn}', num_labels={nc})\n\n"
                    f"# {'Freeze base' if 'Feature' in strat else 'Full fine-tune'}\n"
                    + ("for param in model.base_model.parameters():\n    param.requires_grad = False\n"
                       if "Feature" in strat else "")
                    + f"model = model.to(DEVICE)")
        elif "timm" in src:
            return (f"import timm\n\n"
                    f"model = timm.create_model('{mn}', pretrained=True, num_classes={nc})\n"
                    + ("# Freeze except classifier\n"
                       "for name, param in model.named_parameters():\n"
                       "    if 'classifier' not in name and 'head' not in name:\n"
                       "        param.requires_grad = False\n" if "Feature" in strat else "")
                    + f"model = model.to(DEVICE)")
        elif "Keras" in src:
            return (f"from tensorflow.keras.applications import {mn}\n"
                    f"from tensorflow.keras import layers, Model\n\n"
                    f"base = {mn}(weights='imagenet', include_top=False, input_shape=(224,224,3))\n"
                    + ("base.trainable = False\n" if "Feature" in strat else "base.trainable = True\n")
                    + f"x = layers.GlobalAveragePooling2D()(base.output)\n"
                    f"out = layers.Dense({nc}, activation='softmax')(x)\n"
                    f"model = Model(base.input, out)")
        elif "TabPFN" in src:
            return (f"# pip install tabpfn\n"
                    f"from tabpfn import TabPFNClassifier\n\n"
                    f"model = TabPFNClassifier(device='cpu', N_ensemble_configurations=32)\n"
                    f"model.fit(X_train, y_train)\n"
                    f"y_pred = model.predict(X_test)")
        elif "CLIP" in src:
            return (f"from transformers import CLIPModel, CLIPProcessor\n\n"
                    f"model = CLIPModel.from_pretrained('{mn}')\n"
                    f"processor = CLIPProcessor.from_pretrained('{mn}')\n\n"
                    f"# Zero-shot classification\n"
                    f"inputs = processor(text=class_names, images=image,\n"
                    f"    return_tensors='pt', padding=True)\n"
                    f"outputs = model(**inputs)\n"
                    f"probs = outputs.logits_per_image.softmax(dim=1)")
        return ""

    def generate_code(self, state) -> str:
        return self._make_code()
