"""
Plugin: Cross-Validation
K-Fold, Stratified K-Fold, Time Series Split, Leave-One-Out, Group K-Fold.
"""
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QComboBox, QLabel,
                              QGroupBox, QCheckBox, QHBoxLayout)
from plugins.base import MLPlugin, PluginMeta
from ui.widgets import CodeEditor, InfoBanner, SectionHeader, LabeledSlider


class CrossValidationPlugin(MLPlugin):

    @property
    def meta(self) -> PluginMeta:
        return PluginMeta(
            id="cross_validation",
            name="Cross-Validation",
            description="K-Fold · Stratified · TimeSeriesSplit · LOO · Nested CV",
            icon="🔁",
            adds_wizard_step=True,
        )

    def activate(self, state) -> None:
        self._state = state

    def build_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(SectionHeader("🔁 Cross-Validation",
                                    "Modelin genelleme gücünü ölçün"))

        cv_box = QGroupBox("CV Stratejisi")
        cl = QVBoxLayout(cv_box)
        self._strategy = QComboBox()
        self._strategy.addItems(["K-Fold", "Stratified K-Fold",
                                  "Time Series Split", "Leave-One-Out",
                                  "Group K-Fold", "Repeated K-Fold"])
        self._strategy.currentTextChanged.connect(self._on_strategy_change)
        cl.addWidget(self._strategy)
        self._strat_info = InfoBanner("K-Fold: standart, regression için uygun", "info")
        cl.addWidget(self._strat_info)
        lay.addWidget(cv_box)

        param_box = QGroupBox("Parametreler")
        pl = QVBoxLayout(param_box)
        self._k = LabeledSlider("K (fold sayısı)", 2, 20, 5, step=1, integer=True,
            tooltip="5 veya 10 standarttır. LOO'da bu parametre geçersizdir. "
                    "Yüksek K = daha stabil ama daha yavaş.")
        self._repeats = LabeledSlider("Tekrar sayısı (Repeated KFold)", 1, 10, 3, step=1, integer=True,
            tooltip="Repeated KFold için kaç kez tekrar edilsin. Daha güvenilir ama çok yavaş.")
        self._shuffle = QCheckBox("Shuffle before splitting")
        self._shuffle.setChecked(True)
        pl.addWidget(self._k)
        pl.addWidget(self._repeats)
        pl.addWidget(self._shuffle)
        lay.addWidget(param_box)

        score_box = QGroupBox("Scoring")
        sl = QVBoxLayout(score_box)
        self._scoring = QComboBox()
        self._scoring.addItems(["neg_mean_squared_error", "r2", "neg_mean_absolute_error",
                                  "accuracy", "f1_weighted", "roc_auc",
                                  "precision_weighted", "recall_weighted"])
        sl.addWidget(self._scoring)
        lay.addWidget(score_box)

        self._code = CodeEditor()
        self._code.set_code(self._make_code())
        lay.addWidget(QLabel("Kod:"))
        lay.addWidget(self._code)
        self._strategy.currentTextChanged.connect(lambda _: self._code.set_code(self._make_code()))
        self._k.valueChanged.connect(lambda _: self._code.set_code(self._make_code()))
        return w

    def _on_strategy_change(self, s: str):
        tips = {
            "K-Fold":              "Standart. Regression için ideal.",
            "Stratified K-Fold":   "Sınıf dağılımını korur. Classification için şart.",
            "Time Series Split":   "Zaman sırası bozulmaz. Gelecekten veri sızıntısı engellenir.",
            "Leave-One-Out":       "Her örnek bir kez test. Küçük veri için. Çok yavaş.",
            "Group K-Fold":        "Grup bütünlüğü korunur (hasta/müşteri bazlı bölme).",
            "Repeated K-Fold":     "Farklı random seed ile K-Fold tekrar. En stabil tahmin.",
        }
        self._strat_info.findChild(QLabel).setText(tips.get(s, ""))

    def _make_code(self) -> str:
        s = self._strategy.currentText() if hasattr(self, '_strategy') else "K-Fold"
        k = int(self._k.value()) if hasattr(self, '_k') else 5
        scoring = self._scoring.currentText() if hasattr(self, '_scoring') else "r2"

        if s == "K-Fold":
            return (f"from sklearn.model_selection import KFold, cross_val_score\n\n"
                    f"cv = KFold(n_splits={k}, shuffle=True, random_state=42)\n"
                    f"scores = cross_val_score(model, X, y, cv=cv, scoring='{scoring}', n_jobs=-1)\n"
                    f"print(f'CV scores: {{scores}}')\n"
                    f"print(f'Mean: {{scores.mean():.4f}} ± {{scores.std():.4f}}')")
        elif s == "Stratified K-Fold":
            return (f"from sklearn.model_selection import StratifiedKFold, cross_val_score\n\n"
                    f"cv = StratifiedKFold(n_splits={k}, shuffle=True, random_state=42)\n"
                    f"scores = cross_val_score(model, X, y, cv=cv, scoring='{scoring}', n_jobs=-1)\n"
                    f"print(f'Mean: {{scores.mean():.4f}} ± {{scores.std():.4f}}')")
        elif s == "Time Series Split":
            return (f"from sklearn.model_selection import TimeSeriesSplit, cross_val_score\n\n"
                    f"cv = TimeSeriesSplit(n_splits={k})\n"
                    f"scores = cross_val_score(model, X, y, cv=cv, scoring='{scoring}')\n"
                    f"print(f'TimeSeriesCV scores: {{scores}}')\n"
                    f"print(f'Mean: {{scores.mean():.4f}} ± {{scores.std():.4f}}')")
        elif s == "Leave-One-Out":
            return (f"from sklearn.model_selection import LeaveOneOut, cross_val_score\n\n"
                    f"cv = LeaveOneOut()\n"
                    f"scores = cross_val_score(model, X, y, cv=cv, scoring='{scoring}', n_jobs=-1)\n"
                    f"print(f'LOO Mean: {{scores.mean():.4f}} ± {{scores.std():.4f}}')")
        elif s == "Group K-Fold":
            return (f"from sklearn.model_selection import GroupKFold, cross_val_score\n\n"
                    f"cv = GroupKFold(n_splits={k})\n"
                    f"# groups = array indicating group membership for each sample\n"
                    f"scores = cross_val_score(model, X, y, groups=groups, cv=cv,\n"
                    f"    scoring='{scoring}', n_jobs=-1)\n"
                    f"print(f'GroupKFold Mean: {{scores.mean():.4f}}')")
        elif s == "Repeated K-Fold":
            rep = int(self._repeats.value()) if hasattr(self, '_repeats') else 3
            return (f"from sklearn.model_selection import RepeatedKFold, cross_val_score\n\n"
                    f"cv = RepeatedKFold(n_splits={k}, n_repeats={rep}, random_state=42)\n"
                    f"scores = cross_val_score(model, X, y, cv=cv, scoring='{scoring}', n_jobs=-1)\n"
                    f"print(f'{k}x{rep} Repeated KFold: {{scores.mean():.4f}} ± {{scores.std():.4f}}')")
        return ""

    def generate_code(self, state) -> str:
        return self._make_code()
