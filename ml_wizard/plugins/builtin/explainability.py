"""
Plugin: Model Explainability
SHAP values, LIME, Permutation Importance, Partial Dependence Plots.
"""
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QComboBox, QLabel,
                              QGroupBox, QCheckBox, QSpinBox, QHBoxLayout)
from plugins.base import MLPlugin, PluginMeta
from ui.widgets import CodeEditor, InfoBanner, SectionHeader, LabeledSlider


class ExplainabilityPlugin(MLPlugin):

    @property
    def meta(self) -> PluginMeta:
        return PluginMeta(
            id="explainability",
            name="Model Explainability",
            description="SHAP · LIME · Permutation Importance · PDP · Grad-CAM",
            icon="🔬",
            adds_wizard_step=True,
        )

    def activate(self, state) -> None:
        self._state = state

    def build_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(SectionHeader("🔬 Model Explainability",
                                    "Modelin kararlarını açıklayın"))

        method_box = QGroupBox("Yöntem")
        ml = QVBoxLayout(method_box)
        self._method = QComboBox()
        self._method.addItems(["SHAP (TreeExplainer)", "SHAP (KernelExplainer)",
                                "SHAP (DeepExplainer)", "LIME",
                                "Permutation Importance", "Partial Dependence Plot",
                                "Grad-CAM (CNN)", "Integrated Gradients (PyTorch)"])
        self._method.currentTextChanged.connect(self._on_method_change)
        ml.addWidget(self._method)
        self._method_info = InfoBanner("SHAP TreeExplainer: ağaç modeller için O(n) hız", "info")
        ml.addWidget(self._method_info)
        lay.addWidget(method_box)

        opt_box = QGroupBox("Seçenekler")
        ol = QVBoxLayout(opt_box)
        self._n_samples = LabeledSlider("Background samples", 50, 1000, 100, step=50, integer=True,
            tooltip="SHAP/LIME için arka plan veri sayısı. Fazla = doğru ama yavaş.")
        self._top_k = LabeledSlider("Top-K özellik göster", 5, 50, 10, step=1, integer=True,
            tooltip="Kaç özelliği görselleştir.")
        self._plot_summary = QCheckBox("Summary plot (bar)")
        self._plot_summary.setChecked(True)
        self._plot_waterfall = QCheckBox("Waterfall / force plot (tek örnek)")
        self._plot_beeswarm = QCheckBox("Beeswarm plot (dağılım)")
        for c in [self._plot_summary, self._plot_waterfall, self._plot_beeswarm]:
            ol.addWidget(c)
        ol.addWidget(self._n_samples)
        ol.addWidget(self._top_k)
        lay.addWidget(opt_box)

        self._code = CodeEditor()
        self._code.set_code(self._make_code())
        lay.addWidget(QLabel("Kod:"))
        lay.addWidget(self._code)
        self._method.currentTextChanged.connect(lambda _: self._code.set_code(self._make_code()))
        return w

    def _on_method_change(self, m: str):
        tips = {
            "SHAP (TreeExplainer)":        "RandomForest, GBM için hızlı ve kesin. Önerilen sklearn modeller için.",
            "SHAP (KernelExplainer)":      "Model-agnostic. Yavaş ama her modele uyar.",
            "SHAP (DeepExplainer)":        "PyTorch/TF sinir ağları için. Gradient-based.",
            "LIME":                        "Lokal linear approximation. Herhangi modele uyar.",
            "Permutation Importance":      "Özelliği karıştır, performans düşüşü = önem. Yorumu kolay.",
            "Partial Dependence Plot":     "Bir özelliğin marjinal etkisini gösterir.",
            "Grad-CAM (CNN)":              "Görüntü modelleri için aktivasyon haritası.",
            "Integrated Gradients (PyTorch)": "Captum kütüphanesi. Her girdi için katkı.",
        }
        self._method_info.findChild(QLabel).setText(tips.get(m, ""))

    def _make_code(self) -> str:
        m = self._method.currentText() if hasattr(self, '_method') else "SHAP (TreeExplainer)"
        k = int(self._top_k.value()) if hasattr(self, '_top_k') else 10
        n = int(self._n_samples.value()) if hasattr(self, '_n_samples') else 100

        if "TreeExplainer" in m:
            return (f"import shap\n\n"
                    f"explainer = shap.TreeExplainer(model)\n"
                    f"shap_values = explainer.shap_values(X_test)\n\n"
                    f"# Summary bar plot\n"
                    f"shap.summary_plot(shap_values, X_test,\n"
                    f"    feature_names=feature_cols, max_display={k})\n\n"
                    f"# Force plot for single sample\n"
                    f"shap.force_plot(explainer.expected_value,\n"
                    f"    shap_values[0], X_test[0],\n"
                    f"    feature_names=feature_cols)")
        elif "KernelExplainer" in m:
            return (f"import shap\n\n"
                    f"background = shap.sample(X_train, {n})\n"
                    f"explainer = shap.KernelExplainer(model.predict, background)\n"
                    f"shap_values = explainer.shap_values(X_test[:50], nsamples=100)\n"
                    f"shap.summary_plot(shap_values, X_test[:50], max_display={k})")
        elif "DeepExplainer" in m:
            return (f"import shap, torch\n\n"
                    f"background = torch.FloatTensor(X_train[:100])\n"
                    f"explainer = shap.DeepExplainer(model, background)\n"
                    f"shap_values = explainer.shap_values(torch.FloatTensor(X_test[:50]))\n"
                    f"shap.summary_plot(shap_values, X_test[:50], max_display={k})")
        elif "LIME" in m:
            return (f"# pip install lime\n"
                    f"from lime.lime_tabular import LimeTabularExplainer\n\n"
                    f"explainer = LimeTabularExplainer(\n"
                    f"    X_train, feature_names=feature_cols,\n"
                    f"    mode='regression'  # or 'classification'\n)\n\n"
                    f"exp = explainer.explain_instance(X_test[0], model.predict, num_features={k})\n"
                    f"exp.show_in_notebook()\n"
                    f"exp.as_pyplot_figure().savefig('lime_explanation.png')")
        elif "Permutation" in m:
            return (f"from sklearn.inspection import permutation_importance\n"
                    f"import matplotlib.pyplot as plt\n\n"
                    f"result = permutation_importance(\n"
                    f"    model, X_test, y_test, n_repeats=10, random_state=42)\n\n"
                    f"sorted_idx = result.importances_mean.argsort()[-{k}:]\n"
                    f"plt.barh(range({k}), result.importances_mean[sorted_idx])\n"
                    f"plt.yticks(range({k}), [feature_cols[i] for i in sorted_idx])\n"
                    f"plt.title('Permutation Importance'); plt.tight_layout(); plt.show()")
        elif "Partial" in m:
            return (f"from sklearn.inspection import PartialDependenceDisplay\n\n"
                    f"features = list(range(min({k}, len(feature_cols))))\n"
                    f"PartialDependenceDisplay.from_estimator(\n"
                    f"    model, X_test, features=features,\n"
                    f"    feature_names=feature_cols)\n"
                    f"import matplotlib.pyplot as plt; plt.tight_layout(); plt.show()")
        elif "Grad-CAM" in m:
            return (f"# pip install grad-cam\n"
                    f"from pytorch_grad_cam import GradCAM\n"
                    f"from pytorch_grad_cam.utils.image import show_cam_on_image\n\n"
                    f"target_layers = [model.layer4[-1]]  # adjust to your CNN\n"
                    f"cam = GradCAM(model=model, target_layers=target_layers)\n"
                    f"grayscale_cam = cam(input_tensor=input_batch)\n"
                    f"visualization = show_cam_on_image(rgb_img, grayscale_cam[0])")
        elif "Integrated" in m:
            return (f"# pip install captum\n"
                    f"from captum.attr import IntegratedGradients\n\n"
                    f"ig = IntegratedGradients(model)\n"
                    f"attributions = ig.attribute(\n"
                    f"    torch.FloatTensor(X_test[:5]),\n"
                    f"    n_steps=200\n)\n"
                    f"print('Attribution shape:', attributions.shape)")
        return ""

    def generate_code(self, state) -> str:
        return self._make_code()
