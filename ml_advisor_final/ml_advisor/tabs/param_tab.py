"""
Tab 3 — Parametre Etkisi
Slider ile parametreyi değiştir → anlık train/test skoru + learning curve
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFrame, QScrollArea, QComboBox, QSlider, QSizePolicy,
    QSplitter, QDoubleSpinBox, QSpinBox, QProgressBar, QFileDialog, QMessageBox
)
from PyQt5.QtCore import Qt, pyqtSignal, QThread, QTimer

from core.algorithms import ALGORITHMS
from core.runner import run_model, compute_param_sweep, optimize_hyperparams, save_model


class ModelRunThread(QThread):
    finished = pyqtSignal(dict)

    def __init__(self, df, target_col, algo_name, params, task):
        super().__init__()
        self.df = df
        self.target_col = target_col
        self.algo_name = algo_name
        self.params = params
        self.task = task

    def run(self):
        result = run_model(self.df, self.target_col, self.algo_name, self.params, self.task)
        self.finished.emit(result)



class OptimizeThread(QThread):
    finished = pyqtSignal(dict)

    def __init__(self, df, target_col, algo_name, params, task, n_iter=20):
        super().__init__()
        self.df = df
        self.target_col = target_col
        self.algo_name = algo_name
        self.params = params
        self.task = task
        self.n_iter = n_iter

    def run(self):
        result = optimize_hyperparams(
            self.df, self.target_col, self.algo_name,
            self.params, self.task, self.n_iter
        )
        self.finished.emit(result)


class SweepThread(QThread):
    finished = pyqtSignal(list, list, list)

    def __init__(self, df, target_col, algo_name, params, task, param_name, values):
        super().__init__()
        self.df = df
        self.target_col = target_col
        self.algo_name = algo_name
        self.params = params
        self.task = task
        self.param_name = param_name
        self.values = values

    def run(self):
        vals, train, test = compute_param_sweep(
            self.df, self.target_col, self.algo_name,
            self.params, self.task, self.param_name, self.values
        )
        self.finished.emit(vals, train, test)


class ParamControl(QFrame):
    """Single parameter control widget."""
    value_changed = pyqtSignal(str, object)

    def __init__(self, param_name: str, param_info: dict, parent=None):
        super().__init__(parent)
        self.param_name = param_name
        self.param_info = param_info
        self.current_value = param_info["default"]
        self._build()

    def _build(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        # Label row
        lbl_row = QHBoxLayout()
        name_lbl = QLabel(self.param_info["label"])
        name_lbl.setStyleSheet("color: #e6edf3; font-size: 13px; font-weight: 500;")
        lbl_row.addWidget(name_lbl)
        lbl_row.addStretch()

        self.val_lbl = QLabel(str(self.param_info["default"]))
        self.val_lbl.setStyleSheet("color: #1f6feb; font-size: 13px; font-weight: bold; min-width: 60px;")
        self.val_lbl.setAlignment(Qt.AlignRight)
        lbl_row.addWidget(self.val_lbl)
        layout.addLayout(lbl_row)

        ptype = self.param_info["type"]

        if ptype == "float":
            self._build_float_slider()
        elif ptype == "int":
            self._build_int_slider()
        elif ptype == "choice":
            self._build_choice()
        elif ptype == "bool":
            self._build_bool()

        # Help text
        help_lbl = QLabel(self.param_info.get("help", ""))
        help_lbl.setWordWrap(True)
        help_lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
        layout.addWidget(help_lbl)

    def _build_float_slider(self):
        info = self.param_info
        use_log = info.get("log", False)

        if use_log:
            lo = np.log10(max(info["min"], 1e-9))
            hi = np.log10(info["max"])
            steps = 200
            self._log_lo = lo
            self._log_hi = hi
            self._log_steps = steps
        else:
            steps = int((info["max"] - info["min"]) / info["step"])
            steps = max(steps, 10)

        slider = QSlider(Qt.Horizontal)
        slider.setMinimum(0)
        slider.setMaximum(steps)

        # Set initial
        def to_slider(v):
            if use_log:
                return int((np.log10(max(v, 1e-9)) - lo) / (hi - lo) * steps)
            else:
                return int((v - info["min"]) / info["step"])

        def from_slider(s):
            if use_log:
                return float(10 ** (lo + s / steps * (hi - lo)))
            else:
                return float(info["min"] + s * info["step"])

        slider.setValue(to_slider(info["default"]))
        self._float_from_slider = from_slider

        slider.valueChanged.connect(lambda s: self._on_float_changed(s, from_slider))
        self.layout().addWidget(slider)
        self._slider = slider

        # Range labels
        range_row = QHBoxLayout()
        range_row.addWidget(QLabel(str(info["min"])))
        range_row.addStretch()
        range_row.addWidget(QLabel(str(info["max"])))
        self.layout().addLayout(range_row)

    def _on_float_changed(self, s, from_slider):
        v = from_slider(s)
        self.current_value = v
        self.val_lbl.setText(f"{v:.4g}")
        self.value_changed.emit(self.param_name, v)

    def _build_int_slider(self):
        info = self.param_info
        slider = QSlider(Qt.Horizontal)
        slider.setMinimum(info["min"])
        slider.setMaximum(info["max"])
        slider.setSingleStep(info["step"])
        slider.setValue(info["default"])
        slider.valueChanged.connect(lambda v: self._on_int_changed(v))
        self.layout().addWidget(slider)
        self._slider = slider

        range_row = QHBoxLayout()
        range_row.addWidget(QLabel(str(info["min"])))
        range_row.addStretch()
        range_row.addWidget(QLabel(str(info["max"])))
        self.layout().addLayout(range_row)

    def _on_int_changed(self, v):
        self.current_value = v
        self.val_lbl.setText(str(v))
        self.value_changed.emit(self.param_name, v)

    def _build_choice(self):
        info = self.param_info
        combo = QComboBox()
        combo.addItems([str(c) for c in info["choices"]])
        idx = info["choices"].index(info["default"]) if info["default"] in info["choices"] else 0
        combo.setCurrentIndex(idx)
        combo.currentTextChanged.connect(lambda t: self._on_choice_changed(t, info["choices"]))
        self.layout().addWidget(combo)

    def _on_choice_changed(self, text, choices):
        # Try to find original typed value
        for c in choices:
            if str(c) == text:
                self.current_value = c
                break
        self.val_lbl.setText(text)
        self.value_changed.emit(self.param_name, self.current_value)

    def _build_bool(self):
        info = self.param_info
        combo = QComboBox()
        combo.addItems(["True", "False"])
        combo.setCurrentText(str(info["default"]))
        combo.currentTextChanged.connect(lambda t: self._on_bool_changed(t))
        self.layout().addWidget(combo)

    def _on_bool_changed(self, text):
        self.current_value = text == "True"
        self.val_lbl.setText(text)
        self.value_changed.emit(self.param_name, self.current_value)

    def get_value(self):
        return self.current_value


class ParamTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.df = None
        self.target_col = None
        self.algo_name = None
        self.current_params = {}
        self.param_controls = {}
        self._pending_run = False
        self.last_result = None
        self._run_timer = QTimer()
        self._run_timer.setSingleShot(True)
        self._run_timer.timeout.connect(self._run_model)
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        hdr = QHBoxLayout()
        t = QLabel("⚙ Parametre Etkisi")
        t.setObjectName("title")
        hdr.addWidget(t)
        hdr.addStretch()

        self.run_btn = QPushButton("▶ Modeli Çalıştır")
        self.run_btn.setObjectName("primary")
        self.run_btn.setEnabled(False)
        self.run_btn.clicked.connect(self._run_model)
        hdr.addWidget(self.run_btn)

        self.opt_btn = QPushButton("🔍 Otomatik Optimize")
        self.opt_btn.setObjectName("secondary")
        self.opt_btn.setEnabled(False)
        self.opt_btn.clicked.connect(self._run_optimize)
        hdr.addWidget(self.opt_btn)

        self.save_btn = QPushButton("💾 Modeli Kaydet")
        self.save_btn.setObjectName("secondary")
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self._save_model)
        hdr.addWidget(self.save_btn)
        layout.addLayout(hdr)

        self.status_lbl = QLabel("Önce 'Algoritma' sekmesinden algoritma seçin.")
        self.status_lbl.setStyleSheet("color: #8b949e; font-size: 12px;")
        layout.addWidget(self.status_lbl)

        splitter = QSplitter(Qt.Horizontal)

        # ── SOL: Parametre slider'ları
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFixedWidth(340)

        self.params_widget = QWidget()
        self.params_layout = QVBoxLayout(self.params_widget)
        self.params_layout.setContentsMargins(8, 8, 8, 8)
        self.params_layout.setSpacing(14)
        self.params_layout.addStretch()
        left_scroll.setWidget(self.params_widget)
        splitter.addWidget(left_scroll)

        # ── SAĞ: Grafikler + metrikler
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)

        self.charts_widget = QWidget()
        self.charts_layout = QVBoxLayout(self.charts_widget)
        self.charts_layout.setContentsMargins(8, 0, 0, 0)
        self.charts_layout.setSpacing(12)
        self._build_chart_placeholder()
        right_scroll.setWidget(self.charts_widget)
        splitter.addWidget(right_scroll)
        splitter.setSizes([340, 860])

        layout.addWidget(splitter, 1)

        # Loading bar
        self.loading_bar = QProgressBar()
        self.loading_bar.setRange(0, 0)
        self.loading_bar.setFixedHeight(4)
        self.loading_bar.setVisible(False)
        layout.addWidget(self.loading_bar)

    def _build_chart_placeholder(self):
        ph = QLabel("📊 Model çalıştırıldığında sonuçlar burada görünecek\n\nSol taraftan parametreleri ayarlayın\nve '▶ Modeli Çalıştır'a basın.")
        ph.setAlignment(Qt.AlignCenter)
        ph.setStyleSheet("color: #30363d; font-size: 15px; padding: 60px;")
        self.charts_layout.addWidget(ph)
        self.charts_layout.addStretch()

    def _clear_charts(self):
        while self.charts_layout.count():
            item = self.charts_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _clear_params(self):
        while self.params_layout.count():
            item = self.params_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.param_controls.clear()

    def set_algorithm(self, algo_name: str):
        self.algo_name = algo_name
        algo_info = ALGORITHMS.get(algo_name, {})

        # Determine task
        task = algo_info.get("task", "classification")
        if task == "both":
            if self.df is not None and self.target_col:
                import pandas as pd
                if self.target_col in self.df.columns:
                    col = self.df[self.target_col]
                    task = "regression" if pd.api.types.is_numeric_dtype(col) else "classification"
                else:
                    task = "classification"
            else:
                task = "classification"
        self.task = task

        self._clear_params()

        title = QLabel(f"⚙ {algo_name}")
        title.setObjectName("section")
        title.setStyleSheet("color: #58a6ff; font-size: 14px; font-weight: bold;")
        self.params_layout.addWidget(title)

        task_lbl = QLabel(f"Görev: {task.title()}")
        task_lbl.setStyleSheet("color: #8b949e; font-size: 12px;")
        self.params_layout.addWidget(task_lbl)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("background: #30363d;")
        sep.setFixedHeight(1)
        self.params_layout.addWidget(sep)

        params = algo_info.get("params", {})
        self.current_params = {k: v["default"] for k, v in params.items()}

        for param_name, param_info in params.items():
            ctrl = ParamControl(param_name, param_info)
            ctrl.value_changed.connect(self._on_param_changed)
            self.params_controls_frame = ctrl
            self.params_layout.addWidget(ctrl)
            self.param_controls[param_name] = ctrl

            sep2 = QFrame()
            sep2.setFrameShape(QFrame.HLine)
            sep2.setStyleSheet("background: #21262d;")
            sep2.setFixedHeight(1)
            self.params_layout.addWidget(sep2)

        self.params_layout.addStretch()
        self.run_btn.setEnabled(self.df is not None)
        self.opt_btn.setEnabled(self.df is not None)
        self.status_lbl.setText(f"✅ Algoritma: {algo_name} | Parametreleri ayarlayın.")

    def set_data(self, df, target_col):
        self.df = df
        self.target_col = target_col if target_col else None
        if self.algo_name:
            self.run_btn.setEnabled(True)
            self.opt_btn.setEnabled(True)

    def _on_param_changed(self, name, value):
        self.current_params[name] = value
        # Auto-run after 800ms debounce
        self._run_timer.start(800)

    def _run_model(self):
        if self.df is None or self.algo_name is None:
            return
        self.run_btn.setEnabled(False)
        self.opt_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        self.loading_bar.setVisible(True)
        self.status_lbl.setText("⏳ Model eğitiliyor...")

        params = {k: ctrl.get_value() for k, ctrl in self.param_controls.items()}
        self.current_params = params

        task = getattr(self, "task", "classification")
        self._thread = ModelRunThread(
            self.df, self.target_col, self.algo_name, params, task
        )
        self._thread.finished.connect(self._on_model_done)
        self._thread.start()

    def _on_model_done(self, result):
        self.run_btn.setEnabled(True)
        self.opt_btn.setEnabled(True)
        self.last_result = result
        self.save_btn.setEnabled(result.get('success', False))
        self.loading_bar.setVisible(False)
        self._clear_charts()

        if not result["success"]:
            err = QLabel(f"❌ Hata: {result['error']}")
            err.setStyleSheet("color: #f85149; font-size: 13px; padding: 20px;")
            self.charts_layout.addWidget(err)
            self.status_lbl.setText(f"❌ {result['error']}")
            return

        self.status_lbl.setText(
            f"✅ Train: {result['train_score']:.4f}  |  "
            f"Test: {result['test_score']:.4f}  |  "
            f"CV: {result['cv_mean']:.4f} ± {result['cv_std']:.4f}"
        )

        # Metric cards
        self._add_metric_cards(result)

        # Overfitting uyarısı
        self._add_overfit_banner(result)

        # Learning curve
        if result.get("learning_curve"):
            self._add_learning_curve(result["learning_curve"])

        # Parametre sweep grafiği
        self._add_param_sweep_chart(result)

        self.charts_layout.addStretch()

    def _add_metric_cards(self, result):
        frame = QFrame()
        frame.setObjectName("card")
        fl = QVBoxLayout(frame)
        fl.setContentsMargins(14, 12, 14, 12)
        fl.setSpacing(8)

        title = QLabel("📊 Model Metrikleri")
        title.setObjectName("section")
        fl.addWidget(title)

        metrics = result.get("metrics", {})
        row = QHBoxLayout()
        row.setSpacing(10)

        for name, val in metrics.items():
            card = QFrame()
            card.setObjectName("card")
            card.setFixedHeight(80)
            cl = QVBoxLayout(card)
            cl.setContentsMargins(10, 8, 10, 8)

            is_good = True
            if "R²" in name and val < 0.5:
                is_good = False
            elif "Accuracy" in name and val < 0.6:
                is_good = False
            elif "F1" in name and val < 0.5:
                is_good = False
            elif "RMSE" in name or "MAE" in name:
                is_good = None  # neutral

            color = "#3fb950" if is_good is True else "#f85149" if is_good is False else "#d29922"

            v = QLabel(str(val))
            v.setStyleSheet(f"color: {color}; font-size: 18px; font-weight: bold;")
            v.setAlignment(Qt.AlignCenter)
            cl.addWidget(v)

            l = QLabel(name)
            l.setStyleSheet("color: #8b949e; font-size: 11px;")
            l.setAlignment(Qt.AlignCenter)
            cl.addWidget(l)
            row.addWidget(card)

        # Train/Test comparison
        gap = result.get("gap", 0)
        for label, val in [
            ("Train Score", result["train_score"]),
            ("Test Score", result["test_score"]),
            (f"CV Mean (±{result['cv_std']:.3f})", result["cv_mean"]),
            ("Gap (Train-Test)", gap),
        ]:
            card = QFrame()
            card.setObjectName("card")
            card.setFixedHeight(80)
            cl = QVBoxLayout(card)
            cl.setContentsMargins(10, 8, 10, 8)
            color = "#f85149" if (label == "Gap (Train-Test)" and abs(gap) > 0.15) else "#58a6ff"
            v = QLabel(f"{val:.4f}")
            v.setStyleSheet(f"color: {color}; font-size: 17px; font-weight: bold;")
            v.setAlignment(Qt.AlignCenter)
            cl.addWidget(v)
            l = QLabel(label)
            l.setStyleSheet("color: #8b949e; font-size: 11px;")
            l.setAlignment(Qt.AlignCenter)
            cl.addWidget(l)
            row.addWidget(card)

        fl.addLayout(row)
        self.charts_layout.addWidget(frame)

    def _add_overfit_banner(self, result):
        status = result.get("overfit_status", "normal")
        gap = result.get("gap", 0)

        messages = {
            "overfit": (
                f"🔴 OVERFIT: Train ({result['train_score']:.3f}) ile Test ({result['test_score']:.3f}) arası fark büyük (gap={gap:.3f}). "
                "max_depth azaltın, regularization artırın veya daha fazla veri ekleyin.",
                "#2d0f0e", "#da3633"
            ),
            "underfit": (
                "🟡 UNDERFIT: Model yetersiz öğreniyor. Model karmaşıklığını artırın, "
                "daha fazla özellik ekleyin veya regularization azaltın.",
                "#2d1f00", "#d29922"
            ),
            "normal": (
                f"🟢 Model dengeli görünüyor (gap={gap:.3f}). "
                "Train ve test skorları birbirine yakın.",
                "#0f2d1a", "#3fb950"
            ),
        }
        msg, bg, color = messages.get(status, messages["normal"])

        banner = QLabel(msg)
        banner.setWordWrap(True)
        banner.setStyleSheet(f"""
            background: {bg}; color: {color};
            border: 1px solid {color}44;
            border-radius: 6px; padding: 10px 14px; font-size: 12px;
        """)
        self.charts_layout.addWidget(banner)

    def _add_learning_curve(self, lc):
        fig = Figure(figsize=(7, 3), facecolor="#161b22")
        ax = fig.add_subplot(111)
        ax.set_facecolor("#161b22")

        sizes = lc["train_sizes"]
        tm = np.array(lc["train_mean"])
        ts = np.array(lc["train_std"])
        vm = np.array(lc["val_mean"])
        vs = np.array(lc["val_std"])

        ax.plot(sizes, tm, "o-", color="#1f6feb", label="Eğitim Skoru", linewidth=2)
        ax.fill_between(sizes, tm - ts, tm + ts, alpha=0.15, color="#1f6feb")
        ax.plot(sizes, vm, "o-", color="#3fb950", label="Validation Skoru", linewidth=2)
        ax.fill_between(sizes, vm - vs, vm + vs, alpha=0.15, color="#3fb950")

        ax.set_xlabel("Eğitim Örnek Sayısı", color="#8b949e", fontsize=10)
        ax.set_ylabel("Skor", color="#8b949e", fontsize=10)
        ax.set_title("Öğrenme Eğrisi", color="#e6edf3", fontsize=11)
        ax.legend(facecolor="#21262d", labelcolor="#c9d1d9", fontsize=9)
        ax.tick_params(colors="#8b949e")
        for spine in ax.spines.values():
            spine.set_color("#30363d")
        ax.grid(True, alpha=0.1, color="#30363d")
        fig.tight_layout()

        canvas = FigureCanvas(fig)
        canvas.setFixedHeight(220)

        frame = QFrame()
        frame.setObjectName("card")
        fl = QVBoxLayout(frame)
        fl.setContentsMargins(12, 10, 12, 10)
        lbl = QLabel("📈 Öğrenme Eğrisi")
        lbl.setObjectName("section")
        fl.addWidget(lbl)
        hint = QLabel("Eğitim ve validation eğrileri birbirine yakınsa: iyi denge. Aralarında büyük fark: overfit.")
        hint.setStyleSheet("color: #8b949e; font-size: 11px;")
        fl.addWidget(hint)
        fl.addWidget(canvas)
        self.charts_layout.addWidget(frame)

    def _run_optimize(self):
        if self.df is None or self.algo_name is None:
            return
        self.opt_btn.setEnabled(False)
        self.run_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        self.loading_bar.setVisible(True)
        self.status_lbl.setText("🔍 Hiperparametre optimizasyonu çalışıyor (20 kombinasyon)...")
        params = {k: ctrl.get_value() for k, ctrl in self.param_controls.items()}
        task   = getattr(self, "task", "classification")
        self._opt_thread = OptimizeThread(
            self.df, self.target_col, self.algo_name, params, task, n_iter=20
        )
        self._opt_thread.finished.connect(self._on_optimize_done)
        self._opt_thread.start()

    def _on_optimize_done(self, result):
        self.opt_btn.setEnabled(True)
        self.run_btn.setEnabled(True)
        self.loading_bar.setVisible(False)
        if not result.get("success"):
            self.status_lbl.setText(f"❌ Optimize hatası: {result.get('error','?')[:120]}")
            return
        best = result["best_params"]
        score = result["best_score"]
        self.status_lbl.setText(
            f"✅ Optimizasyon tamamlandı! En iyi CV skoru: {score:.4f} — "
            f"Parametreler güncellendi."
        )
        # Param kontrollerini güncelle
        for k, v in best.items():
            if k in self.param_controls:
                ctrl = self.param_controls[k]
                if hasattr(ctrl, "_slider"):
                    ptype = ctrl.param_info["type"]
                    if ptype == "int":
                        ctrl._slider.setValue(int(v) if v is not None else ctrl.param_info["default"])
                    elif ptype == "float":
                        try:
                            import numpy as np
                            use_log = ctrl.param_info.get("log", False)
                            info = ctrl.param_info
                            if use_log:
                                lo = np.log10(max(info["min"], 1e-9))
                                hi = np.log10(info["max"])
                                s  = int((np.log10(max(float(v), 1e-9)) - lo) / (hi - lo) * 200)
                            else:
                                s = int((float(v) - info["min"]) / info["step"])
                            ctrl._slider.setValue(max(0, s))
                        except Exception:
                            pass
        # Optimize sonrası modeli çalıştır
        self._run_model()

    def _save_model(self):
        result = getattr(self, "last_result", None)
        if not result or not result.get("success"):
            return
        pipeline = result.get("model_pipeline")
        if pipeline is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Modeli Kaydet", f"{self.algo_name or 'model'}.pkl",
            "Pickle dosyaları (*.pkl);;Tüm dosyalar (*.*)"
        )
        if not path:
            return
        metadata = {
            "algo_name":  self.algo_name,
            "task":       getattr(self, "task", "classification"),
            "test_score": result.get("test_score"),
            "cv_mean":    result.get("cv_mean"),
            "metrics":    result.get("metrics"),
        }
        ok = save_model(pipeline, path, metadata)
        if ok:
            QMessageBox.information(self, "Kayıt Başarılı",
                f"Model kaydedildi:\n{path}\n\n"
                f"Test Skoru: {metadata['test_score']:.4f}\n"
                f"CV Skoru: {metadata['cv_mean']:.4f}")
        else:
            QMessageBox.critical(self, "Kayıt Hatası", "Model kaydedilemedi.")

    def _add_param_sweep_chart(self, result):
        """Sweep en önemli parametreyi ve skoru göster."""
        if self.algo_name is None:
            return
        algo_info = ALGORITHMS.get(self.algo_name, {})
        params_def = algo_info.get("params", {})
        if not params_def:
            return

        # En önemli sweep parametresini seç
        sweep_order = ["alpha", "C", "n_neighbors", "max_depth", "n_estimators",
                       "learning_rate", "eps", "n_clusters"]
        sweep_param = None
        for p in sweep_order:
            if p in params_def and params_def[p]["type"] in ("float", "int"):
                sweep_param = p
                break

        if sweep_param is None:
            return

        pinfo = params_def[sweep_param]
        ptype = pinfo["type"]
        use_log = pinfo.get("log", False)

        if use_log:
            values = list(np.logspace(
                np.log10(max(pinfo["min"], 1e-6)),
                np.log10(pinfo["max"]), 15
            ))
        elif ptype == "int":
            values = list(np.linspace(pinfo["min"], pinfo["max"], min(15, pinfo["max"] - pinfo["min"] + 1), dtype=int))
            values = list(dict.fromkeys(values))
        else:
            values = list(np.linspace(pinfo["min"], pinfo["max"], 15))

        params = {k: ctrl.get_value() for k, ctrl in self.param_controls.items()}
        task = getattr(self, "task", "classification")

        self._sweep_thread = SweepThread(
            self.df, self.target_col, self.algo_name,
            params, task, sweep_param, values
        )
        self._sweep_thread.finished.connect(
            lambda v, tr, te: self._draw_sweep(v, tr, te, sweep_param, pinfo)
        )
        self._sweep_thread.start()

    def _draw_sweep(self, values, train_scores, test_scores, param_name, pinfo):
        if not values:
            return

        fig = Figure(figsize=(7, 3), facecolor="#161b22")
        ax = fig.add_subplot(111)
        ax.set_facecolor("#161b22")

        ax.plot(values, train_scores, "o-", color="#1f6feb", label="Eğitim", linewidth=2)
        ax.plot(values, test_scores, "o-", color="#3fb950", label="Test/Val", linewidth=2)

        # Current value line
        cur_val = self.current_params.get(param_name)
        if cur_val is not None:
            try:
                ax.axvline(x=float(cur_val), color="#d29922", linestyle="--", alpha=0.8, linewidth=1.5, label=f"Mevcut={cur_val:.4g}")
            except Exception:
                pass

        if pinfo.get("log"):
            ax.set_xscale("log")

        ax.set_xlabel(pinfo["label"], color="#8b949e", fontsize=10)
        ax.set_ylabel("Skor", color="#8b949e", fontsize=10)
        ax.set_title(f"{param_name} → Model Performansı", color="#e6edf3", fontsize=11)
        ax.legend(facecolor="#21262d", labelcolor="#c9d1d9", fontsize=9)
        ax.tick_params(colors="#8b949e")
        for spine in ax.spines.values():
            spine.set_color("#30363d")
        ax.grid(True, alpha=0.1, color="#30363d")
        fig.tight_layout()

        canvas = FigureCanvas(fig)
        canvas.setFixedHeight(220)

        frame = QFrame()
        frame.setObjectName("card")
        fl = QVBoxLayout(frame)
        fl.setContentsMargins(12, 10, 12, 10)
        lbl = QLabel(f"🎛 {param_name} Sweep — Train vs Test Skoru")
        lbl.setObjectName("section")
        fl.addWidget(lbl)
        hint = QLabel(
            "Eğitim skoru yüksek ama test düşükse: overfit. "
            "İkisi de düşükse: underfit. Sarı çizgi: mevcut değer."
        )
        hint.setStyleSheet("color: #8b949e; font-size: 11px;")
        fl.addWidget(hint)
        fl.addWidget(canvas)

        # Insert before stretch
        self.charts_layout.insertWidget(self.charts_layout.count() - 1, frame)
