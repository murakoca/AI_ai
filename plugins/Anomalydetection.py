"""
Plugin: Anomaly Detection
Adds IsolationForest, OneClassSVM, AutoEncoder-based anomaly detection.
"""
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QComboBox, QLabel,
                              QGroupBox, QHBoxLayout)
from PyQt6.QtCore import pyqtSignal

from plugins.base import MLPlugin, PluginMeta
from ui.widgets import (LabeledSlider, CodeEditor, InfoBanner,
                        SectionHeader, COLORS)


class AnomalyDetectionPlugin(MLPlugin):

    @property
    def meta(self) -> PluginMeta:
        return PluginMeta(
            id="anomaly_detection",
            name="Anomaly Detection",
            description="IsolationForest · OneClassSVM · AutoEncoder tabanlı anomali tespiti",
            icon="🔍",
            adds_wizard_step=True,
        )

    def activate(self, state) -> None:
        self._state = state

    def build_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(10)
        lay.addWidget(SectionHeader("🔍 Anomaly Detection",
                                    "Aykırı değerleri tespit edin"))

        # Algorithm
        alg_box = QGroupBox("Algoritma")
        alg_lay = QVBoxLayout(alg_box)
        self._alg = QComboBox()
        self._alg.addItems(["IsolationForest", "OneClassSVM",
                             "LocalOutlierFactor", "AutoEncoder (PyTorch)"])
        self._alg.currentTextChanged.connect(self._on_alg_change)
        alg_lay.addWidget(self._alg)
        self._alg_info = InfoBanner("IsolationForest: hızlı, yüksek boyutlu veride güçlü", "info")
        alg_lay.addWidget(self._alg_info)
        lay.addWidget(alg_box)

        # Params
        param_box = QGroupBox("Parametreler")
        param_lay = QVBoxLayout(param_box)
        self._contamination = LabeledSlider(
            "Contamination (anomali oranı)", 0.01, 0.5, 0.05, step=0.01,
            tooltip="Verideki beklenen anomali yüzdesi. Artırınca daha fazla nokta anomali sayılır.")
        self._n_estimators = LabeledSlider(
            "n_estimators", 50, 500, 100, step=10, integer=True,
            tooltip="Daha fazla ağaç → daha stabil sonuç ama yavaş.")
        self._max_samples = LabeledSlider(
            "max_samples", 64, 1024, 256, step=64, integer=True,
            tooltip="Her ağaç için örneklenen nokta sayısı.")
        param_lay.addWidget(self._contamination)
        param_lay.addWidget(self._n_estimators)
        param_lay.addWidget(self._max_samples)
        lay.addWidget(param_box)

        # Code preview
        self._code = CodeEditor()
        self._code.set_code(self._make_code())
        lay.addWidget(QLabel("Üretilen Kod:"))
        lay.addWidget(self._code)

        self._contamination.valueChanged.connect(lambda _: self._refresh_code())
        self._n_estimators.valueChanged.connect(lambda _: self._refresh_code())
        self._alg.currentTextChanged.connect(lambda _: self._refresh_code())

        return w

    def _on_alg_change(self, alg: str):
        tips = {
            "IsolationForest":          "Hızlı, yüksek boyutlu veride güçlü. Varsayılan öneri.",
            "OneClassSVM":              "Küçük veri için iyi. Büyük veride yavaş.",
            "LocalOutlierFactor":       "Yerel yoğunluk bazlı. Kümeleme yapısı olan veride iyi.",
            "AutoEncoder (PyTorch)":    "Derin öğrenme tabanlı. Karmaşık örüntüler için.",
        }
        self._alg_info.findChild(QLabel).setText(tips.get(alg, ""))

    def _make_code(self) -> str:
        alg = self._alg.currentText() if hasattr(self, '_alg') else "IsolationForest"
        cont = self._contamination.value() if hasattr(self, '_contamination') else 0.05
        n_est = int(self._n_estimators.value()) if hasattr(self, '_n_estimators') else 100

        if alg == "IsolationForest":
            return (f"from sklearn.ensemble import IsolationForest\n\n"
                    f"detector = IsolationForest(\n"
                    f"    contamination={cont},\n"
                    f"    n_estimators={n_est},\n"
                    f"    random_state=42\n)\n"
                    f"detector.fit(X_train)\n"
                    f"preds = detector.predict(X_test)  # 1=normal, -1=anomaly\n"
                    f"scores = detector.decision_function(X_test)\n"
                    f"print('Anomaly count:', (preds == -1).sum())")
        elif alg == "OneClassSVM":
            return (f"from sklearn.svm import OneClassSVM\n\n"
                    f"detector = OneClassSVM(nu={cont}, kernel='rbf', gamma='scale')\n"
                    f"detector.fit(X_train)\n"
                    f"preds = detector.predict(X_test)  # 1=normal, -1=anomaly\n"
                    f"print('Anomaly count:', (preds == -1).sum())")
        elif alg == "LocalOutlierFactor":
            return (f"from sklearn.neighbors import LocalOutlierFactor\n\n"
                    f"detector = LocalOutlierFactor(contamination={cont}, novelty=True)\n"
                    f"detector.fit(X_train)\n"
                    f"preds = detector.predict(X_test)\n"
                    f"print('Anomaly count:', (preds == -1).sum())")
        else:
            return (f"import torch, torch.nn as nn\n\n"
                    f"class AnomalyAutoEncoder(nn.Module):\n"
                    f"    def __init__(self, n_features):\n"
                    f"        super().__init__()\n"
                    f"        self.encoder = nn.Sequential(\n"
                    f"            nn.Linear(n_features, 32), nn.ReLU(),\n"
                    f"            nn.Linear(32, 8), nn.ReLU())\n"
                    f"        self.decoder = nn.Sequential(\n"
                    f"            nn.Linear(8, 32), nn.ReLU(),\n"
                    f"            nn.Linear(32, n_features))\n"
                    f"    def forward(self, x):\n"
                    f"        return self.decoder(self.encoder(x))\n\n"
                    f"model = AnomalyAutoEncoder(X_train.shape[1])\n"
                    f"threshold = {cont}  # reconstruction error threshold\n"
                    f"# train with MSE loss, flag points where loss > threshold")

    def _refresh_code(self):
        self._code.set_code(self._make_code())

    def on_step_enter(self, state) -> None:
        self._refresh_code()

    def generate_code(self, state) -> str:
        return self._make_code()
