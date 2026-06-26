"""
Plugin: Model Export
ONNX, TorchScript, TFLite, PMML, joblib export pipeline.
"""
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QComboBox, QLabel,
                              QGroupBox, QPushButton, QFileDialog,
                              QCheckBox, QHBoxLayout, QLineEdit)
from plugins.base import MLPlugin, PluginMeta
from ui.widgets import CodeEditor, InfoBanner, SectionHeader, COLORS, LabeledSlider


class ModelExportPlugin(MLPlugin):

    @property
    def meta(self) -> PluginMeta:
        return PluginMeta(
            id="model_export",
            name="Model Export",
            description="ONNX · TorchScript · TFLite · PMML · joblib dışa aktarma",
            icon="📦",
            adds_wizard_step=True,
        )

    def activate(self, state) -> None:
        self._state = state

    def build_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(10)
        lay.addWidget(SectionHeader("📦 Model Export",
                                    "Modeli üretim ortamına hazırlayın"))

        # Format selector
        fmt_box = QGroupBox("Export Formatı")
        fmt_lay = QVBoxLayout(fmt_box)
        self._fmt = QComboBox()
        self._fmt.addItems(["ONNX", "TorchScript", "TensorFlow SavedModel",
                             "TFLite", "joblib / pickle", "PMML (sklearn)"])
        self._fmt.currentTextChanged.connect(self._on_fmt_change)
        fmt_lay.addWidget(self._fmt)
        self._fmt_info = InfoBanner("ONNX: framework-agnostic, üretim standarttı", "info")
        fmt_lay.addWidget(self._fmt_info)
        lay.addWidget(fmt_box)

        # Output path
        path_box = QGroupBox("Çıktı Yolu")
        path_lay = QHBoxLayout(path_box)
        self._out_path = QLineEdit("./exported_model.onnx")
        browse = QPushButton("📁")
        browse.clicked.connect(self._browse)
        path_lay.addWidget(self._out_path)
        path_lay.addWidget(browse)
        lay.addWidget(path_box)

        # Options
        opt_box = QGroupBox("Seçenekler")
        opt_lay = QVBoxLayout(opt_box)
        self._quantize = QCheckBox("INT8 Quantization (model boyutunu küçültür ~4x)")
        self._dynamic_axes = QCheckBox("Dynamic axes (batch size esnek)")
        self._dynamic_axes.setChecked(True)
        self._optimize = QCheckBox("Graph optimization (ONNX Runtime)")
        self._optimize.setChecked(True)
        opt_lay.addWidget(self._quantize)
        opt_lay.addWidget(self._dynamic_axes)
        opt_lay.addWidget(self._optimize)
        lay.addWidget(opt_box)

        # Code
        self._code = CodeEditor()
        self._code.set_code(self._make_code("ONNX"))
        lay.addWidget(QLabel("Üretilen Kod:"))
        lay.addWidget(self._code)

        self._fmt.currentTextChanged.connect(lambda f: self._code.set_code(self._make_code(f)))
        return w

    def _on_fmt_change(self, fmt: str):
        tips = {
            "ONNX":                        "Framework bağımsız. C++/Java/mobile deployment için ideal.",
            "TorchScript":                 "PyTorch modeli C++ runtime'da çalıştırma. Production PyTorch.",
            "TensorFlow SavedModel":       "TF Serving ile REST API deployment için standart format.",
            "TFLite":                      "Mobil ve edge cihazlar için optimize edilmiş TF formatı.",
            "joblib / pickle":             "sklearn modelleri için hızlı, basit serialization.",
            "PMML (sklearn)":              "Vendor-neutral XML. BI araçlarıyla entegrasyon.",
        }
        self._fmt_info.findChild(QLabel).setText(tips.get(fmt, ""))
        self._out_path.setText(f"./exported_model.{self._ext(fmt)}")

    def _ext(self, fmt):
        return {"ONNX": "onnx", "TorchScript": "pt", "TensorFlow SavedModel": "",
                "TFLite": "tflite", "joblib / pickle": "pkl", "PMML (sklearn)": "pmml"}.get(fmt, "bin")

    def _browse(self):
        path, _ = QFileDialog.getSaveFileName(None, "Export Yolu Seç")
        if path:
            self._out_path.setText(path)

    def _make_code(self, fmt: str = None) -> str:
        fmt = fmt or self._fmt.currentText()
        out = self._out_path.text() if hasattr(self, '_out_path') else "model.onnx"
        if fmt == "ONNX":
            return (f"import torch\nimport onnx\n\n"
                    f"dummy = torch.randn(1, input_size)\n"
                    f"torch.onnx.export(\n"
                    f"    model, dummy, '{out}',\n"
                    f"    input_names=['input'], output_names=['output'],\n"
                    f"    dynamic_axes={{'input': {{0: 'batch'}}, 'output': {{0: 'batch'}}}},\n"
                    f"    opset_version=17\n)\n"
                    f"print('ONNX exported:', '{out}')\n\n"
                    f"# Verify\n# onnx_model = onnx.load('{out}')\n"
                    f"onnx.checker.check_model(onnx_model)")
        elif fmt == "TorchScript":
            return (f"import torch\n\n"
                    f"model.eval()\n"
                    f"scripted = torch.jit.script(model)\n"
                    f"scripted.save('{out}')\n"
                    f"print('TorchScript saved:', '{out}')\n\n"
                    f"# Load back\n"
                    f"loaded = torch.jit.load('{out}')")
        elif fmt == "TensorFlow SavedModel":
            return (f"import tensorflow as tf\n\n"
                    f"model.save('{out or 'saved_model'}')\n"
                    f"print('SavedModel exported.')\n\n"
                    f"# Serve with: tensorflow_model_server \\\n"
                    f"#   --model_base_path=$(pwd)/{out or 'saved_model'}")
        elif fmt == "TFLite":
            return (f"import tensorflow as tf\n\n"
                    f"converter = tf.lite.TFLiteConverter.from_keras_model(model)\n"
                    f"converter.optimizations = [tf.lite.Optimize.DEFAULT]  # quantize\n"
                    f"tflite_model = converter.convert()\n"
                    f"with open('{out}', 'wb') as f:\n"
                    f"    f.write(tflite_model)\n"
                    f"print('TFLite size:', len(tflite_model) // 1024, 'KB')")
        elif fmt == "joblib / pickle":
            return (f"import joblib\n\n"
                    f"joblib.dump(model, '{out}')\n"
                    f"print('Model saved:', '{out}')\n\n"
                    f"# Load\n"
                    f"loaded_model = joblib.load('{out}')\n"
                    f"loaded_model.predict(X_test[:5])")
        elif fmt == "PMML (sklearn)":
            return (f"# pip install sklearn2pmml\n"
                    f"from sklearn2pmml import sklearn2pmml\n"
                    f"from sklearn2pmml.pipeline import PMMLPipeline\n\n"
                    f"pipeline = PMMLPipeline([('model', model)])\n"
                    f"pipeline.fit(X_train, y_train)\n"
                    f"sklearn2pmml(pipeline, '{out}', with_repr=True)\n"
                    f"print('PMML exported:', '{out}')")
        return "# Format not supported"

    def on_step_enter(self, state) -> None:
        fw = getattr(state, 'framework', None)
        if fw:
            from core.state_manager import Framework
            if fw == Framework.SKLEARN:
                self._fmt.setCurrentText("joblib / pickle")
            elif fw == Framework.PYTORCH:
                self._fmt.setCurrentText("ONNX")
            elif fw == Framework.TENSORFLOW:
                self._fmt.setCurrentText("TFLite")

    def generate_code(self, state) -> str:
        fmt = self._fmt.currentText() if hasattr(self, "_fmt") else "ONNX"
        return self._make_code(fmt)
