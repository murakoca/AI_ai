"""
Plugin: Experiment Tracking
MLflow, Weights & Biases, TensorBoard, or local SQLite run registry.
"""
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QComboBox, QLabel,
                              QGroupBox, QLineEdit, QCheckBox, QHBoxLayout,
                              QPushButton, QTableWidget, QTableWidgetItem,
                              QHeaderView)
from plugins.base import MLPlugin, PluginMeta
from ui.widgets import CodeEditor, InfoBanner, SectionHeader, COLORS


class ExperimentTrackingPlugin(MLPlugin):

    @property
    def meta(self) -> PluginMeta:
        return PluginMeta(
            id="experiment_tracking",
            name="Experiment Tracking",
            description="MLflow · Weights & Biases · TensorBoard · Local SQLite run log",
            icon="📋",
            adds_wizard_step=True,
        )

    def activate(self, state) -> None:
        self._state = state
        self._runs = []

    def build_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(SectionHeader("📋 Experiment Tracking",
                                    "Her deney otomatik kayıt altına alınsın"))

        # Backend
        be_box = QGroupBox("Tracking Backend")
        be_lay = QVBoxLayout(be_box)
        self._backend = QComboBox()
        self._backend.addItems(["Local SQLite (built-in)", "MLflow",
                                 "Weights & Biases", "TensorBoard", "Neptune.ai"])
        self._backend.currentTextChanged.connect(self._on_backend_change)
        be_lay.addWidget(self._backend)
        self._be_info = InfoBanner("Local SQLite: kurulum gerektirmez, JSON + DB log", "info")
        be_lay.addWidget(self._be_info)
        lay.addWidget(be_box)

        # Config
        cfg_box = QGroupBox("Yapılandırma")
        cfg_lay = QVBoxLayout(cfg_box)
        row = QHBoxLayout()
        row.addWidget(QLabel("Proje/Experiment Adı:"))
        self._exp_name = QLineEdit("ml_wizard_experiment")
        row.addWidget(self._exp_name)
        cfg_lay.addLayout(row)

        self._log_params = QCheckBox("Hiperparametreleri kaydet")
        self._log_params.setChecked(True)
        self._log_metrics = QCheckBox("Metrikleri kaydet")
        self._log_metrics.setChecked(True)
        self._log_artifacts = QCheckBox("Model artifact'larını kaydet")
        self._log_artifacts.setChecked(True)
        self._log_code = QCheckBox("Üretilen kodu kaydet")
        self._log_code.setChecked(True)
        for c in [self._log_params, self._log_metrics,
                  self._log_artifacts, self._log_code]:
            cfg_lay.addWidget(c)
        lay.addWidget(cfg_box)

        # Run table
        self._table = QTableWidget(0, 5)
        self._table.setHorizontalHeaderLabels(["Run ID", "Model", "LR", "Val Loss", "Status"])
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._table.setMaximumHeight(160)
        lay.addWidget(QLabel("Geçmiş Denemeler:"))
        lay.addWidget(self._table)

        # Code
        self._code = CodeEditor()
        self._code.set_code(self._make_code("Local SQLite (built-in)"))
        lay.addWidget(QLabel("Entegrasyon Kodu:"))
        lay.addWidget(self._code)
        self._backend.currentTextChanged.connect(
            lambda b: self._code.set_code(self._make_code(b)))

        return w

    def _on_backend_change(self, b: str):
        tips = {
            "Local SQLite (built-in)": "Kurulum yok. JSON + SQLite log. Lokal geliştirme için ideal.",
            "MLflow":                  "pip install mlflow. UI: mlflow ui komutu. Lokal veya sunucu.",
            "Weights & Biases":        "pip install wandb. wandb login. Online dashboard.",
            "TensorBoard":             "PyTorch/TF ile entegre. pip install tensorboard.",
            "Neptune.ai":              "pip install neptune. Online ML experiment platform.",
        }
        self._be_info.findChild(QLabel).setText(tips.get(b, ""))

    def _make_code(self, backend: str) -> str:
        exp = self._exp_name.text() if hasattr(self, '_exp_name') else "ml_wizard_experiment"
        if "SQLite" in backend:
            return (f"import sqlite3, json, uuid\nfrom datetime import datetime\n\n"
                    f"conn = sqlite3.connect('experiments.db')\n"
                    f"conn.execute('''CREATE TABLE IF NOT EXISTS runs\n"
                    f"    (id TEXT, experiment TEXT, params TEXT,\n"
                    f"     metrics TEXT, timestamp TEXT)''')\n\n"
                    f"def log_run(params, metrics):\n"
                    f"    conn.execute('INSERT INTO runs VALUES (?,?,?,?,?)',\n"
                    f"        (str(uuid.uuid4()), '{exp}',\n"
                    f"         json.dumps(params), json.dumps(metrics),\n"
                    f"         str(datetime.now())))\n"
                    f"    conn.commit()\n\n"
                    f"# Usage\n"
                    f"log_run({{'lr': 0.001, 'epochs': 50}}, {{'val_loss': 0.12, 'r2': 0.95}})")
        elif backend == "MLflow":
            return (f"import mlflow\nimport mlflow.sklearn  # or mlflow.pytorch\n\n"
                    f"mlflow.set_experiment('{exp}')\n\n"
                    f"with mlflow.start_run():\n"
                    f"    mlflow.log_params({{'lr': lr, 'epochs': epochs, 'batch': batch_size}})\n"
                    f"    # ... training loop ...\n"
                    f"    mlflow.log_metric('val_loss', val_loss, step=epoch)\n"
                    f"    mlflow.log_metric('val_acc', val_acc, step=epoch)\n"
                    f"    mlflow.sklearn.log_model(model, 'model')\n\n"
                    f"# View: mlflow ui  →  http://localhost:5000")
        elif "Biases" in backend:
            return (f"import wandb\n\n"
                    f"wandb.init(project='{exp}',\n"
                    f"    config={{'lr': lr, 'epochs': epochs, 'batch': batch_size}})\n\n"
                    f"for epoch in range(epochs):\n"
                    f"    # ... train ...\n"
                    f"    wandb.log({{'train_loss': tl, 'val_loss': vl}}, step=epoch)\n\n"
                    f"wandb.save('best_model.pt')\n"
                    f"wandb.finish()")
        elif "TensorBoard" in backend:
            return (f"from torch.utils.tensorboard import SummaryWriter\n\n"
                    f"writer = SummaryWriter(log_dir='runs/{exp}')\n\n"
                    f"for epoch in range(epochs):\n"
                    f"    writer.add_scalar('Loss/train', train_loss, epoch)\n"
                    f"    writer.add_scalar('Loss/val', val_loss, epoch)\n"
                    f"    writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)\n\n"
                    f"writer.close()\n"
                    f"# View: tensorboard --logdir=runs")
        elif "Neptune" in backend:
            return (f"import neptune\n\n"
                    f"run = neptune.init_run(project='workspace/{exp}')\n"
                    f"run['params'] = {{'lr': lr, 'epochs': epochs}}\n\n"
                    f"for epoch in range(epochs):\n"
                    f"    run['train/loss'].append(train_loss)\n"
                    f"    run['val/loss'].append(val_loss)\n\n"
                    f"run.stop()")
        return ""

    def generate_code(self, state) -> str:
        b = self._backend.currentText() if hasattr(self, '_backend') else "Local SQLite (built-in)"
        return self._make_code(b)
